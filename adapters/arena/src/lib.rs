//! Quota-bounded per-step bump arena implementing `core::alloc::Allocator`.
//!
//! Backs `hexcore_kernel::context::project_context_in` so per-turn Zone 2 projections
//! draw from a pre-allocated cache-line-aligned slab with zero unbounded heap
//! fragmentation and static borrow-checker enforcement of reset safety (`&mut self`).
//!
//! Time complexity: `O(1)` worst-case and amortized per allocation and deallocation;
//! `O(1)` reset without scrubbing or `O(B_dirty)` volatile zeroization when
//! `scrub_on_reset` is enabled.
//! Space complexity: `O(Q)` fixed resident slab capped at `quota_bytes`.

use core::alloc::{AllocError, Allocator, Layout};
use core::cell::Cell;
use core::ptr::NonNull;
use core::sync::atomic::{Ordering, compiler_fence};
use std::alloc::{alloc_zeroed, dealloc};
use std::collections::VecDeque;
use std::fmt;

/// Required base alignment (`64 B`, cache-line boundary) for the backing slab.
pub const SLAB_ALIGNMENT: usize = 64;

/// Statistics returned after resetting a [`StepArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaResetStats {
    pub reclaimed_bytes: usize,
    pub peak_bytes: usize,
}

/// Opaque monotonic handle referencing a spilled payload stored inside [`SessionSpillStore`].
///
/// Survives per-step [`StepArena::reset`] calls across turns within a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArenaHandle(pub u64);

impl ArenaHandle {
    /// Returns the canonical ledger locator string (`"handle:<id>"`) (`O(1)`).
    #[must_use]
    pub fn to_locator(self) -> String {
        format!("handle:{}", self.0)
    }

    /// Parses a canonical ledger locator string (`"handle:<id>"`) (`O(L)`).
    #[must_use]
    pub fn from_locator(locator: &str) -> Option<Self> {
        let raw = locator.strip_prefix("handle:")?;
        let id = raw.parse::<u64>().ok()?;
        (id > 0).then_some(Self(id))
    }
}

/// Line-window slice extracted from a [`SessionSpillStore`] entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpillLineSlice {
    pub handle: ArenaHandle,
    pub start_line: usize,
    pub end_line: usize,
    pub total_lines: usize,
    pub total_bytes: usize,
    pub truncated: bool,
    pub content: String,
}

/// Errors emitted when constructing, inserting into, or resetting a [`StepArena`] or [`SessionSpillStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArenaError {
    ZeroQuota,
    BackingAllocationFailed {
        quota_bytes: usize,
    },
    LiveAllocationsRemaining(usize),
    SpillEntryExceedsQuota {
        entry_bytes: usize,
        quota_bytes: usize,
    },
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroQuota => f.write_str("arena quota must be non-zero"),
            Self::BackingAllocationFailed { quota_bytes } => {
                write!(f, "failed to allocate {quota_bytes}-byte step arena slab")
            }
            Self::LiveAllocationsRemaining(n) => {
                write!(f, "cannot reset step arena with {n} live allocation(s)")
            }
            Self::SpillEntryExceedsQuota {
                entry_bytes,
                quota_bytes,
            } => write!(
                f,
                "spill entry size {entry_bytes} exceeds store quota {quota_bytes}"
            ),
        }
    }
}

impl std::error::Error for ArenaError {}

/// Single-threaded, quota-bounded bump arena implementing [`core::alloc::Allocator`].
///
/// Pass `&arena` to `project_context_in` (`&T` implements `Allocator` for every `T: Allocator`).
/// Dropping the projected `StratifiedContext<&StepArena>` releases the shared borrow so
/// [`StepArena::reset`] can be invoked cleanly before the next turn.
pub struct StepArena {
    base: NonNull<u8>,
    quota_bytes: usize,
    cursor: Cell<usize>,
    dirty_high_water: Cell<usize>,
    peak_bytes: Cell<usize>,
    live_allocations: Cell<usize>,
    last_alloc_start: Cell<usize>,
    last_alloc_end: Cell<usize>,
    scrub_on_reset: bool,
}

impl StepArena {
    /// Allocates a cache-line-aligned backing slab rounded up to a multiple of `64` bytes.
    #[allow(unsafe_code)]
    pub fn new(quota_bytes: usize, scrub_on_reset: bool) -> Result<Self, ArenaError> {
        if quota_bytes == 0 {
            return Err(ArenaError::ZeroQuota);
        }
        let rounded = quota_bytes
            .checked_next_multiple_of(SLAB_ALIGNMENT)
            .ok_or(ArenaError::BackingAllocationFailed { quota_bytes })?
            .max(SLAB_ALIGNMENT);
        let layout = Layout::from_size_align(rounded, SLAB_ALIGNMENT)
            .map_err(|_| ArenaError::BackingAllocationFailed { quota_bytes })?;
        // SAFETY: `layout` has non-zero size `rounded` aligned to power-of-two `64`.
        let raw = unsafe { alloc_zeroed(layout) };
        let base = NonNull::new(raw).ok_or(ArenaError::BackingAllocationFailed {
            quota_bytes: rounded,
        })?;
        Ok(Self {
            base,
            quota_bytes: rounded,
            cursor: Cell::new(0),
            dirty_high_water: Cell::new(0),
            peak_bytes: Cell::new(0),
            live_allocations: Cell::new(0),
            last_alloc_start: Cell::new(0),
            last_alloc_end: Cell::new(0),
            scrub_on_reset,
        })
    }

    /// Configured capacity of the arena in bytes.
    #[must_use]
    pub const fn quota_bytes(&self) -> usize {
        self.quota_bytes
    }

    /// Current bump cursor offset in bytes.
    #[must_use]
    pub fn used_bytes(&self) -> usize {
        self.cursor.get()
    }

    /// High-water byte offset dirtied during the current turn epoch (preserved across LIFO rewinds).
    #[must_use]
    pub fn dirty_bytes(&self) -> usize {
        self.dirty_high_water.get()
    }

    /// Peak watermark reached across all turns executed in this arena.
    #[must_use]
    pub fn peak_bytes(&self) -> usize {
        self.peak_bytes.get()
    }

    /// Number of non-zero-sized allocations not yet deallocated.
    #[must_use]
    pub fn live_allocations(&self) -> usize {
        self.live_allocations.get()
    }

    /// Resets the bump cursor to zero once all arena-backed containers have been dropped,
    /// scrubbing all bytes dirtied during the epoch even if LIFO drops rewound `cursor` to `0`.
    #[allow(unsafe_code)]
    pub fn reset(&mut self) -> Result<ArenaResetStats, ArenaError> {
        let live = self.live_allocations.get();
        if live != 0 {
            return Err(ArenaError::LiveAllocationsRemaining(live));
        }
        let reclaimed_bytes = self.dirty_high_water.get().max(self.cursor.get());
        if self.scrub_on_reset && reclaimed_bytes > 0 {
            let base_ptr = self.base.as_ptr();
            for offset in 0..reclaimed_bytes {
                // SAFETY: `&mut self` guarantees exclusive access; `offset < reclaimed_bytes <= self.quota_bytes`.
                // `write_volatile` prevents LLVM from eliding zeroization prior to reuse or drop.
                unsafe {
                    base_ptr.add(offset).write_volatile(0);
                }
            }
            compiler_fence(Ordering::SeqCst);
        }
        self.cursor.set(0);
        self.dirty_high_water.set(0);
        self.last_alloc_start.set(0);
        self.last_alloc_end.set(0);
        Ok(ArenaResetStats {
            reclaimed_bytes,
            peak_bytes: self.peak_bytes.get(),
        })
    }

    fn record_high_water(&self, end: usize) {
        if end > self.dirty_high_water.get() {
            self.dirty_high_water.set(end);
        }
        if end > self.peak_bytes.get() {
            self.peak_bytes.set(end);
        }
    }

    fn ptr_offset(&self, ptr: NonNull<u8>) -> Option<usize> {
        let base_addr = self.base.as_ptr() as usize;
        let ptr_addr = ptr.as_ptr() as usize;
        let offset = ptr_addr.checked_sub(base_addr)?;
        (offset <= self.quota_bytes).then_some(offset)
    }

    fn clear_tail_marker(&self) {
        self.last_alloc_start.set(0);
        self.last_alloc_end.set(0);
    }
}

impl Drop for StepArena {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        let dirty = self.dirty_high_water.get().max(self.cursor.get());
        if self.scrub_on_reset && dirty > 0 {
            let base_ptr = self.base.as_ptr();
            for offset in 0..dirty {
                // SAFETY: `offset < dirty <= self.quota_bytes` within owned slab.
                unsafe {
                    base_ptr.add(offset).write_volatile(0);
                }
            }
            compiler_fence(Ordering::SeqCst);
        }
        let layout = Layout::from_size_align(self.quota_bytes, SLAB_ALIGNMENT)
            .expect("quota_bytes was validated on construction");
        // SAFETY: `self.base` was allocated with `alloc_zeroed(layout)` and `&mut self` is exclusive.
        unsafe {
            dealloc(self.base.as_ptr(), layout);
        }
    }
}

impl fmt::Debug for StepArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StepArena")
            .field("quota_bytes", &self.quota_bytes)
            .field("used_bytes", &self.cursor.get())
            .field("dirty_bytes", &self.dirty_high_water.get())
            .field("peak_bytes", &self.peak_bytes.get())
            .field("live_allocations", &self.live_allocations.get())
            .finish()
    }
}

// SAFETY: `StepArena` uses `Cell<usize>` counters (so it is `!Sync`) and serves every
// non-zero block inside `[base, base + quota_bytes)` aligned up to `SLAB_ALIGNMENT = 64`.
// Quota overflow returns `Err(AllocError)` without touching memory out of bounds.
#[allow(unsafe_code)]
unsafe impl Allocator for StepArena {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        if layout.size() == 0 {
            let dangling = NonNull::new(core::ptr::without_provenance_mut(layout.align()))
                .ok_or(AllocError)?;
            return Ok(NonNull::slice_from_raw_parts(dangling, 0));
        }
        let align = layout.align();
        if align > SLAB_ALIGNMENT || !align.is_power_of_two() {
            return Err(AllocError);
        }
        let cur = self.cursor.get();
        let mask = align - 1;
        let aligned = cur.checked_add(mask).ok_or(AllocError)? & !mask;
        let end = aligned.checked_add(layout.size()).ok_or(AllocError)?;
        if end > self.quota_bytes {
            return Err(AllocError);
        }
        self.cursor.set(end);
        self.last_alloc_start.set(aligned);
        self.last_alloc_end.set(end);
        self.live_allocations
            .set(self.live_allocations.get().saturating_add(1));
        self.record_high_water(end);
        // SAFETY: `aligned + layout.size() <= self.quota_bytes`, and `self.base` is valid for
        // `self.quota_bytes` bytes at `SLAB_ALIGNMENT >= align`.
        let ptr = unsafe { NonNull::new_unchecked(self.base.as_ptr().add(aligned)) };
        Ok(NonNull::slice_from_raw_parts(ptr, layout.size()))
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        if layout.size() == 0 {
            return;
        }
        let live = self.live_allocations.get();
        debug_assert!(live > 0, "deallocate called with zero live allocations");
        self.live_allocations.set(live.saturating_sub(1));

        if let Some(offset) = self.ptr_offset(ptr)
            && offset == self.last_alloc_start.get()
            && offset.saturating_add(layout.size()) == self.cursor.get()
        {
            self.cursor.set(offset);
            self.clear_tail_marker();
        }
    }

    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert!(new_layout.size() >= old_layout.size());
        if old_layout.size() > 0
            && new_layout.align() <= SLAB_ALIGNMENT
            && let Some(offset) = self.ptr_offset(ptr)
            && offset == self.last_alloc_start.get()
            && self.last_alloc_end.get() == self.cursor.get()
            && (offset & (new_layout.align() - 1)) == 0
        {
            let new_end = offset.checked_add(new_layout.size()).ok_or(AllocError)?;
            if new_end > self.quota_bytes {
                return Err(AllocError);
            }
            self.cursor.set(new_end);
            self.last_alloc_end.set(new_end);
            self.record_high_water(new_end);
            return Ok(NonNull::slice_from_raw_parts(ptr, new_layout.size()));
        }

        let new_ptr = self.allocate(new_layout)?;
        if old_layout.size() > 0 {
            // SAFETY: Caller guarantees `ptr` is valid for `old_layout.size()`; `new_ptr` is
            // freshly allocated with size `new_layout.size() >= old_layout.size()` and disjoint.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    ptr.as_ptr(),
                    new_ptr.as_ptr().cast::<u8>(),
                    old_layout.size(),
                );
                self.deallocate(ptr, old_layout);
            }
        }
        Ok(new_ptr)
    }

    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert!(new_layout.size() <= old_layout.size());
        if new_layout.size() == 0 {
            if old_layout.size() > 0 {
                // SAFETY: Caller guarantees `ptr` was allocated with `old_layout`.
                unsafe {
                    self.deallocate(ptr, old_layout);
                }
            }
            let dangling = NonNull::new(core::ptr::without_provenance_mut(new_layout.align()))
                .ok_or(AllocError)?;
            return Ok(NonNull::slice_from_raw_parts(dangling, 0));
        }
        if let Some(offset) = self.ptr_offset(ptr)
            && offset == self.last_alloc_start.get()
            && self.last_alloc_end.get() == self.cursor.get()
            && (offset & (new_layout.align() - 1)) == 0
        {
            let new_end = offset.saturating_add(new_layout.size());
            self.cursor.set(new_end);
            self.last_alloc_end.set(new_end);
            return Ok(NonNull::slice_from_raw_parts(ptr, new_layout.size()));
        }
        if new_layout.align() <= old_layout.align() {
            return Ok(NonNull::slice_from_raw_parts(ptr, new_layout.size()));
        }
        let new_ptr = self.allocate(new_layout)?;
        // SAFETY: Disjoint valid blocks, `new_layout.size() <= old_layout.size()`.
        unsafe {
            core::ptr::copy_nonoverlapping(
                ptr.as_ptr(),
                new_ptr.as_ptr().cast::<u8>(),
                new_layout.size(),
            );
            self.deallocate(ptr, old_layout);
        }
        Ok(new_ptr)
    }
}

struct SpillEntry {
    id: u64,
    bytes: Vec<u8>,
    /// Byte offset of each 1-based line start (length == number of lines; empty payload has 0 entries).
    line_starts: Vec<usize>,
}

impl SpillEntry {
    fn index_lines(bytes: &[u8]) -> Vec<usize> {
        if bytes.is_empty() {
            return Vec::new();
        }
        let mut starts = Vec::with_capacity(1 + bytes.len() / 48);
        starts.push(0);
        for (idx, &b) in bytes.iter().enumerate() {
            if b == b'\n' && idx + 1 < bytes.len() {
                starts.push(idx + 1);
            }
        }
        starts
    }

    #[allow(unsafe_code)]
    fn scrub(&mut self) {
        if !self.bytes.is_empty() {
            let ptr = self.bytes.as_mut_ptr();
            for i in 0..self.bytes.len() {
                // SAFETY: `i < self.bytes.len()` inside owned Vec allocation.
                unsafe {
                    ptr.add(i).write_volatile(0);
                }
            }
            compiler_fence(Ordering::SeqCst);
        }
        self.bytes.clear();
        self.line_starts.clear();
    }
}

/// Quota-bounded cross-step spill store surviving [`StepArena::reset`] across turns.
///
/// Stores oversized command and tool outputs in a FIFO ring capped at `quota_bytes`.
/// Oldest entries are deterministically evicted when inserting new payloads that
/// would exceed `quota_bytes`, and monotonic [`ArenaHandle`] IDs are never reused.
///
/// Time complexity:
/// - `put`: `O(B_entry)` to copy and index line offsets plus `O(K_evicted)` ring pops.
/// - `get` / `entry_len`: `O(log N)` binary search over active ring entries.
/// - `slice_lines` / `slice_lines_bounded`: `O(log N + B_slice)`.
///
/// Space complexity: `O(Q_spill)` bounded strictly by `quota_bytes` plus line-offset indices.
pub struct SessionSpillStore {
    quota_bytes: usize,
    used_bytes: usize,
    next_id: u64,
    evicted_count: u64,
    scrub_on_evict: bool,
    entries: VecDeque<SpillEntry>,
}

impl SessionSpillStore {
    /// Creates a new [`SessionSpillStore`] with the given byte quota and volatile zeroization enabled (`O(1)`).
    pub fn new(quota_bytes: usize) -> Result<Self, ArenaError> {
        Self::with_scrub(quota_bytes, true)
    }

    /// Creates a new [`SessionSpillStore`] with explicit `scrub_on_evict` control (`O(1)`).
    pub fn with_scrub(quota_bytes: usize, scrub_on_evict: bool) -> Result<Self, ArenaError> {
        if quota_bytes == 0 {
            return Err(ArenaError::ZeroQuota);
        }
        Ok(Self {
            quota_bytes,
            used_bytes: 0,
            next_id: 1,
            evicted_count: 0,
            scrub_on_evict,
            entries: VecDeque::new(),
        })
    }

    /// Configured resident byte cap (`O(1)`).
    #[must_use]
    pub const fn quota_bytes(&self) -> usize {
        self.quota_bytes
    }

    /// Total payload bytes currently retained (`O(1)`).
    #[must_use]
    pub const fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Number of live entries currently retained (`O(1)`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when zero entries are retained (`O(1)`).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total number of entries deterministically evicted due to quota pressure (`O(1)`).
    #[must_use]
    pub const fn evicted_count(&self) -> u64 {
        self.evicted_count
    }

    /// Byte length of the payload addressed by `handle`, or `None` if unknown/evicted (`O(log N)`).
    #[must_use]
    pub fn entry_len(&self, handle: ArenaHandle) -> Option<usize> {
        self.find_entry(handle).map(|e| e.bytes.len())
    }

    /// Borrows the raw payload bytes addressed by `handle`, or `None` if unknown/evicted (`O(log N)`).
    #[must_use]
    pub fn get(&self, handle: ArenaHandle) -> Option<&[u8]> {
        self.find_entry(handle).map(|e| e.bytes.as_slice())
    }

    /// Stores `bytes` in the spill ring, evicting oldest entries FIFO if required (`O(B_entry)`).
    pub fn put(&mut self, bytes: &[u8]) -> Result<ArenaHandle, ArenaError> {
        if bytes.len() > self.quota_bytes {
            return Err(ArenaError::SpillEntryExceedsQuota {
                entry_bytes: bytes.len(),
                quota_bytes: self.quota_bytes,
            });
        }

        while self.used_bytes.saturating_add(bytes.len()) > self.quota_bytes {
            let Some(mut oldest) = self.entries.pop_front() else {
                break;
            };
            self.used_bytes = self.used_bytes.saturating_sub(oldest.bytes.len());
            self.evicted_count = self.evicted_count.saturating_add(1);
            if self.scrub_on_evict {
                oldest.scrub();
            }
        }

        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let line_starts = SpillEntry::index_lines(bytes);
        let stored = bytes.to_vec();
        self.used_bytes = self.used_bytes.saturating_add(stored.len());
        self.entries.push_back(SpillEntry {
            id,
            bytes: stored,
            line_starts,
        });
        Ok(ArenaHandle(id))
    }

    /// Extracts 1-based inclusive line range `[start_line, end_line]` without byte cap (`O(log N + B_slice)`).
    #[must_use]
    pub fn slice_lines(
        &self,
        handle: ArenaHandle,
        start_line: usize,
        end_line: usize,
    ) -> Option<SpillLineSlice> {
        self.slice_lines_bounded(handle, start_line, end_line, usize::MAX)
    }

    /// Extracts 1-based inclusive line range `[start_line, end_line]` capped at `max_bytes` (`O(log N + B_slice)`).
    #[must_use]
    pub fn slice_lines_bounded(
        &self,
        handle: ArenaHandle,
        start_line: usize,
        end_line: usize,
        max_bytes: usize,
    ) -> Option<SpillLineSlice> {
        let entry = self.find_entry(handle)?;
        let total_lines = entry.line_starts.len();
        let total_bytes = entry.bytes.len();
        if total_lines == 0 {
            return Some(SpillLineSlice {
                handle,
                start_line: 1,
                end_line: 0,
                total_lines: 0,
                total_bytes,
                truncated: false,
                content: String::new(),
            });
        }

        let clamped_start = start_line.max(1).min(total_lines);
        let clamped_end = end_line.max(clamped_start).min(total_lines);
        let mut rendered = String::new();
        let mut truncated = end_line > total_lines;
        let mut last_rendered = clamped_start.saturating_sub(1);

        for line_no in clamped_start..=clamped_end {
            let start_off = entry.line_starts[line_no - 1];
            let next_off = if line_no < total_lines {
                entry.line_starts[line_no]
            } else {
                total_bytes
            };
            let raw_line = &entry.bytes[start_off..next_off];
            let trimmed = strip_line_ending(raw_line);
            let line_str = String::from_utf8_lossy(trimmed);
            let formatted = format!("{line_no}: {line_str}\n");
            if rendered.len().saturating_add(formatted.len()) > max_bytes {
                truncated = true;
                break;
            }
            rendered.push_str(&formatted);
            last_rendered = line_no;
        }

        Some(SpillLineSlice {
            handle,
            start_line: clamped_start,
            end_line: last_rendered,
            total_lines,
            total_bytes,
            truncated,
            content: rendered,
        })
    }

    fn find_entry(&self, handle: ArenaHandle) -> Option<&SpillEntry> {
        let idx = self
            .entries
            .binary_search_by_key(&handle.0, |entry| entry.id)
            .ok()?;
        self.entries.get(idx)
    }
}

impl Drop for SessionSpillStore {
    fn drop(&mut self) {
        if self.scrub_on_evict {
            for entry in &mut self.entries {
                entry.scrub();
            }
        }
    }
}

impl fmt::Debug for SessionSpillStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionSpillStore")
            .field("quota_bytes", &self.quota_bytes)
            .field("used_bytes", &self.used_bytes)
            .field("entries", &self.entries.len())
            .field("next_id", &self.next_id)
            .field("evicted_count", &self.evicted_count)
            .finish()
    }
}

fn strip_line_ending(mut line: &[u8]) -> &[u8] {
    if let Some(rest) = line.strip_suffix(b"\n") {
        line = rest;
    }
    if let Some(rest) = line.strip_suffix(b"\r") {
        line = rest;
    }
    line
}

#[cfg(test)]
mod tests {
    extern crate alloc;

    use alloc::alloc::Global;
    use core::alloc::{AllocError, Allocator, Layout};

    use hexcore_kernel::context::{
        ContextError, DerivedTurnEntry, ProjectionConfig, RuleOverflowPolicy, SessionPrefix,
        VolatileTail, encode_zone1_bytes, encode_zone2_bytes, project_context_in,
    };
    use hexcore_kernel::lease::{ActiveLeaseProof, LeaseState};
    use hexcore_kernel::ledger::{
        RequestId, SessionEvent, SessionEventRecord, SessionLedger, StepId, ToolCallId, TurnId,
        TurnStatus, WorkItemId, WorkerId,
    };

    use super::{ArenaError, ArenaHandle, SessionSpillStore, StepArena};

    fn push_event(
        ledger: &mut SessionLedger,
        lease: &ActiveLeaseProof,
        turn_id: Option<TurnId>,
        step_id: Option<StepId>,
        kind: SessionEvent,
    ) {
        let seq = ledger.len() as u64;
        let rec = SessionEventRecord {
            id: ledger.next_event_id(),
            parent_id: ledger.active_head,
            seq,
            turn_id,
            step_id,
            composite_id: None,
            visibility: kind.expected_visibility(),
            kind,
        };
        ledger.append_with_proof(rec, lease).unwrap();
    }

    fn sample_ledger() -> (SessionLedger, SessionPrefix, TurnId) {
        let work_item = WorkItemId(1);
        let mut lease_state = LeaseState::new(work_item);
        let guard = lease_state.claim_lease(WorkerId(1), 0).unwrap();
        let mut ledger = SessionLedger::new(work_item);
        let t1 = TurnId(1);

        push_event(
            &mut ledger,
            guard.proof(),
            None,
            None,
            SessionEvent::SessionHeader {
                work_item_id: work_item,
                schema_version: 1,
            },
        );
        push_event(
            &mut ledger,
            guard.proof(),
            Some(t1),
            None,
            SessionEvent::UserMessage {
                content: String::from("Inspect workspace kernel bounds."),
            },
        );
        push_event(
            &mut ledger,
            guard.proof(),
            Some(t1),
            Some(StepId(1)),
            SessionEvent::AssistantMessage {
                visible_text: String::new(),
                reasoning_content: Some(String::from("Thinking about kernel bounds")),
                interrupted: false,
            },
        );
        push_event(
            &mut ledger,
            guard.proof(),
            Some(t1),
            Some(StepId(1)),
            SessionEvent::ToolCallProposed {
                tool_call_id: ToolCallId(1),
                tool_name: String::from("read_file_slice"),
                concrete_args_json: String::from("{\"rel_path\":\"Cargo.toml\"}"),
            },
        );
        push_event(
            &mut ledger,
            guard.proof(),
            Some(t1),
            Some(StepId(1)),
            SessionEvent::ToolCallSettled {
                tool_call_id: ToolCallId(1),
                inline_preview: String::from("1: [workspace]"),
                handle_ref: None,
                is_error: false,
            },
        );
        push_event(
            &mut ledger,
            guard.proof(),
            Some(t1),
            None,
            SessionEvent::TurnSealed { turn_id: t1 },
        );
        let t2 = TurnId(2);
        push_event(
            &mut ledger,
            guard.proof(),
            Some(t2),
            None,
            SessionEvent::SubmissionAccepted {
                request_id: RequestId(2),
                turn_id: t2,
            },
        );
        push_event(
            &mut ledger,
            guard.proof(),
            Some(t2),
            None,
            SessionEvent::UserMessage {
                content: String::from("Summarize verified bounds."),
            },
        );
        let _ = guard.commit(&mut lease_state);
        let z1 = SessionPrefix::new(
            String::from("You are a concise verifier."),
            String::from("read-only"),
            &[],
            RuleOverflowPolicy::Reject,
            vec![],
            vec![],
        )
        .unwrap();
        (ledger, z1, t2)
    }

    #[test]
    fn project_context_in_step_arena_matches_global_allocator_byte_for_byte() {
        let (ledger, z1, t2) = sample_ledger();
        let cfg = ProjectionConfig::default();

        let ctx_global = project_context_in(
            &ledger,
            &z1,
            Some(t2),
            TurnStatus::Active,
            VolatileTail::default(),
            &cfg,
            Global,
        )
        .expect("global projection succeeds");

        let mut arena = StepArena::new(64 * 1024, true).expect("arena initializes");
        {
            let ctx_arena = project_context_in(
                &ledger,
                &z1,
                Some(t2),
                TurnStatus::Active,
                VolatileTail::default(),
                &cfg,
                &arena,
            )
            .expect("arena projection succeeds");

            assert_eq!(ctx_arena.cache_breakpoint, ctx_global.cache_breakpoint);
            assert_eq!(ctx_arena.active_open_turn, ctx_global.active_open_turn);
            assert_eq!(
                encode_zone1_bytes(&ctx_arena.zone1),
                encode_zone1_bytes(&ctx_global.zone1)
            );
            assert_eq!(
                encode_zone2_bytes(&ctx_arena.zone2_entries),
                encode_zone2_bytes(&ctx_global.zone2_entries)
            );
            assert!(arena.used_bytes() > 0 || ctx_arena.zone2_entries.is_empty());
        }
        let stats = arena.reset().expect("all arena allocations dropped");
        assert!(
            stats.reclaimed_bytes > 0,
            "LIFO rewind must still report and scrub dirtied bytes"
        );
        assert_eq!(arena.used_bytes(), 0);
        assert_eq!(arena.dirty_bytes(), 0);
        assert_eq!(arena.live_allocations(), 0);
        assert!(stats.peak_bytes <= arena.quota_bytes());
    }

    #[test]
    #[allow(unsafe_code)]
    fn lifo_drop_before_reset_still_scrubs_dirty_arena_bytes_and_reports_reclaimed() {
        let mut arena = StepArena::new(256, true).unwrap();
        {
            let mut secret_buf: alloc::vec::Vec<u8, &StepArena> =
                alloc::vec::Vec::with_capacity_in(64, &arena);
            secret_buf.extend_from_slice(&[0xA5; 64]);
            assert_eq!(arena.used_bytes(), 64);
            assert_eq!(arena.dirty_bytes(), 64);
        }
        // LIFO deallocation rewinds `cursor` to 0, while `dirty_bytes` preserves 64.
        assert_eq!(arena.used_bytes(), 0);
        assert_eq!(arena.dirty_bytes(), 64);

        let stats = arena.reset().expect("reset succeeds");
        assert_eq!(stats.reclaimed_bytes, 64);
        assert_eq!(arena.dirty_bytes(), 0);

        // SAFETY: `arena.base` owns `arena.quota_bytes() >= 64` initialized bytes.
        let slab = unsafe { core::slice::from_raw_parts(arena.base.as_ptr(), 64) };
        assert!(
            slab.iter().all(|&b| b == 0),
            "scrub_on_reset must zero LIFO-rewound arena bytes"
        );
    }

    #[test]
    fn repeated_turn_resets_bound_peak_memory_with_zero_drift() {
        let (ledger, z1, t2) = sample_ledger();
        let cfg = ProjectionConfig::default();
        let mut arena = StepArena::new(64 * 1024, false).unwrap();

        let first_peak = {
            let ctx = project_context_in(
                &ledger,
                &z1,
                Some(t2),
                TurnStatus::Active,
                VolatileTail::default(),
                &cfg,
                &arena,
            )
            .unwrap();
            let used = arena.used_bytes();
            drop(ctx);
            used
        };
        arena.reset().unwrap();

        for _ in 0..100 {
            let ctx = project_context_in(
                &ledger,
                &z1,
                Some(t2),
                TurnStatus::Active,
                VolatileTail::default(),
                &cfg,
                &arena,
            )
            .unwrap();
            assert_eq!(arena.used_bytes(), first_peak);
            drop(ctx);
            arena.reset().unwrap();
        }
        assert_eq!(arena.peak_bytes(), first_peak);
        assert_eq!(arena.live_allocations(), 0);
    }

    #[test]
    fn tight_quota_returns_deterministic_alloc_error_without_panicking() {
        let (ledger, z1, t2) = sample_ledger();
        let cfg = ProjectionConfig::default();
        let mut tiny = StepArena::new(256, false).unwrap();
        {
            let layout = Layout::from_size_align(512, 8).unwrap();
            assert_eq!(tiny.allocate(layout).unwrap_err(), AllocError);

            let mut entries: alloc::vec::Vec<DerivedTurnEntry, &StepArena> =
                alloc::vec::Vec::new_in(&tiny);
            assert!(entries.try_reserve(16).is_err());

            let overflow = project_context_in(
                &ledger,
                &z1,
                Some(t2),
                TurnStatus::Active,
                VolatileTail::default(),
                &cfg,
                &tiny,
            );
            assert_eq!(overflow.unwrap_err(), ContextError::ArenaExhausted);
        }
        tiny.reset()
            .expect("failed allocations leave zero live blocks");
    }

    #[test]
    #[allow(unsafe_code)]
    fn enforces_alignments_zsts_lifo_rewind_and_live_reset_guard() {
        assert_eq!(StepArena::new(0, false).unwrap_err(), ArenaError::ZeroQuota);

        let mut arena = StepArena::new(256, true).unwrap();
        for align in [1usize, 2, 4, 8, 16, 32, 64] {
            let layout = Layout::from_size_align(17, align).unwrap();
            let block = arena.allocate(layout).expect("aligned alloc fits");
            assert_eq!((block.as_ptr() as *const u8 as usize) % align, 0);
            // SAFETY: `block` was just allocated with `layout` in `arena`.
            unsafe {
                arena.deallocate(block.cast(), layout);
            }
            assert_eq!(arena.used_bytes(), 0);
        }

        let over_align = Layout::from_size_align(8, 128).unwrap();
        assert_eq!(arena.allocate(over_align).unwrap_err(), AllocError);

        let zst_layout = Layout::from_size_align(0, 8).unwrap();
        let zst = arena.allocate(zst_layout).expect("ZST succeeds");
        assert_eq!(arena.live_allocations(), 0);
        // SAFETY: `zst` was allocated with `zst_layout`.
        unsafe {
            arena.deallocate(zst.cast(), zst_layout);
        }

        let mut v: alloc::vec::Vec<u64, &StepArena> = alloc::vec::Vec::new_in(&arena);
        v.push(1);
        v.push(2);
        v.push(3);
        drop(v);
        arena.reset().unwrap();

        let layout = Layout::from_size_align(32, 8).unwrap();
        let leaked = arena.allocate(layout).unwrap();
        assert_eq!(
            arena.reset().unwrap_err(),
            ArenaError::LiveAllocationsRemaining(1)
        );
        // SAFETY: cleaning up explicit allocation before drop.
        unsafe {
            arena.deallocate(leaked.cast(), layout);
        }
        arena.reset().unwrap();
    }

    #[test]
    fn session_spill_store_survives_step_arena_resets_and_evicts_deterministically() {
        assert_eq!(
            SessionSpillStore::new(0).unwrap_err(),
            ArenaError::ZeroQuota
        );

        let mut arena = StepArena::new(4096, true).unwrap();
        let mut spill = SessionSpillStore::new(32).unwrap();
        assert!(spill.is_empty());
        assert_eq!(spill.len(), 0);

        let h1 = spill.put(b"alpha\nbeta\ngamma\n").unwrap(); // 17 bytes
        assert_eq!(h1, ArenaHandle(1));
        assert_eq!(ArenaHandle::from_locator(&h1.to_locator()), Some(h1));
        assert_eq!(spill.len(), 1);
        assert_eq!(spill.used_bytes(), 17);
        assert_eq!(spill.entry_len(h1), Some(17));

        // Resetting StepArena across turns must leave SessionSpillStore intact.
        {
            let mut tmp: alloc::vec::Vec<u8, &StepArena> = alloc::vec::Vec::new_in(&arena);
            tmp.extend_from_slice(b"ephemeral");
        }
        arena.reset().unwrap();
        assert_eq!(spill.get(h1), Some(b"alpha\nbeta\ngamma\n".as_slice()));

        let slice = spill.slice_lines(h1, 2, 3).unwrap();
        assert_eq!(slice.total_lines, 3);
        assert_eq!(slice.start_line, 2);
        assert_eq!(slice.end_line, 3);
        assert!(!slice.truncated);
        assert_eq!(slice.content, "2: beta\n3: gamma\n");

        let bounded = spill.slice_lines_bounded(h1, 1, 3, 10).unwrap();
        assert!(bounded.truncated);
        assert_eq!(bounded.end_line, 1);
        assert_eq!(bounded.content, "1: alpha\n");

        // Inserting 20 bytes exceeds 32-byte quota (17 + 20 = 37 > 32), so h1 evicts deterministically.
        let h2 = spill.put(b"01234567890123456789").unwrap();
        assert_eq!(h2, ArenaHandle(2));
        assert_eq!(spill.len(), 1);
        assert_eq!(spill.used_bytes(), 20);
        assert_eq!(spill.evicted_count(), 1);
        assert!(spill.get(h1).is_none());
        assert_eq!(spill.slice_lines(h1, 1, 1), None);
        assert_eq!(spill.get(h2), Some(b"01234567890123456789".as_slice()));

        let too_big = [b'x'; 33];
        assert_eq!(
            spill.put(&too_big).unwrap_err(),
            ArenaError::SpillEntryExceedsQuota {
                entry_bytes: 33,
                quota_bytes: 32,
            }
        );
        // Failed put must not evict existing entries.
        assert_eq!(spill.len(), 1);
        assert_eq!(spill.get(h2), Some(b"01234567890123456789".as_slice()));

        let empty_handle = spill.put(b"").unwrap();
        let empty_slice = spill.slice_lines(empty_handle, 1, 10).unwrap();
        assert_eq!(empty_slice.total_lines, 0);
        assert_eq!(empty_slice.content, "");
    }
}
