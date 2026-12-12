#![forbid(unsafe_code)]

//! Binary Indexed Tree (`FenwickViewport`) for `O(log N)` virtualized timeline
//! height updates and viewport slice queries across terminal rows or CSS pixels.
//!
//! Time complexity:
//! - `push` / `set_height`: `O(log N)`
//! - `prefix_height` / `visible_range`: `O(log N)` via binary lifting
//! - `clear`: `O(1)`
//!   Space complexity: `O(N)` (`heights` + 1-indexed `tree` array).

/// Visible index window `[start_idx..end_idx)` and top spacer offset returned by [`FenwickViewport`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisibleRange {
    pub start_idx: usize,
    pub end_idx: usize,
    pub offset_before_start: u32,
    pub total_height: u32,
}

/// Fenwick prefix-sum index over timeline card heights (measured in rows or pixels).
#[derive(Clone, Debug, Default)]
pub struct FenwickViewport {
    heights: Vec<u32>,
    tree: Vec<u64>,
    total: u64,
}

impl FenwickViewport {
    /// Creates an empty [`FenwickViewport`] (`O(1)`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            heights: Vec::new(),
            tree: vec![0],
            total: 0,
        }
    }

    /// Number of indexed timeline items (`O(1)`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.heights.len()
    }

    /// Returns `true` when empty (`O(1)`).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.heights.is_empty()
    }

    /// Total cumulative height across all items (`O(1)`).
    #[must_use]
    pub fn total_height(&self) -> u32 {
        self.total.min(u64::from(u32::MAX)) as u32
    }

    /// Clears all items (`O(1)` amortized).
    pub fn clear(&mut self) {
        self.heights.clear();
        self.tree.clear();
        self.tree.push(0);
        self.total = 0;
    }

    /// Appends a new item with `height` (`>= 1` clamped) in `O(log N)`.
    pub fn push(&mut self, height: u32) -> usize {
        let h = height.max(1);
        let idx = self.heights.len();
        self.heights.push(h);
        let one_idx = idx + 1;
        self.tree.push(0);
        self.total = self.total.saturating_add(u64::from(h));
        // Reconstruct new Fenwick slot from already-populated children in O(log N)
        let mut sum = u64::from(h);
        let lowbit = one_idx.isolate_lowest_one();
        let mut step = 1usize;
        while step < lowbit {
            sum = sum.saturating_add(self.tree[one_idx - step]);
            step <<= 1;
        }
        self.tree[one_idx] = sum;
        idx
    }

    /// Updates an existing item's measured `height` in `O(log N)`.
    pub fn set_height(&mut self, idx: usize, height: u32) {
        let Some(old) = self.heights.get(idx).copied() else {
            return;
        };
        let h = height.max(1);
        if old == h {
            return;
        }
        self.heights[idx] = h;
        let n = self.heights.len();
        let mut i = idx + 1;
        if h > old {
            let diff = u64::from(h - old);
            self.total = self.total.saturating_add(diff);
            while i <= n {
                self.tree[i] = self.tree[i].saturating_add(diff);
                i += i.isolate_lowest_one();
            }
        } else {
            let diff = u64::from(old - h);
            self.total = self.total.saturating_sub(diff);
            while i <= n {
                self.tree[i] = self.tree[i].saturating_sub(diff);
                i += i.isolate_lowest_one();
            }
        }
    }

    /// Cumulative height of `[0..end_exclusive)` in `O(log N)`.
    #[must_use]
    pub fn prefix_height(&self, end_exclusive: usize) -> u32 {
        let mut i = end_exclusive.min(self.heights.len());
        let mut sum = 0u64;
        while i > 0 {
            sum = sum.saturating_add(self.tree[i]);
            i &= i - 1;
        }
        sum.min(u64::from(u32::MAX)) as u32
    }

    /// Finds the largest index `k` whose prefix height `< target` via `O(log N)` binary lifting.
    fn lower_bound_offset(&self, target: u64) -> usize {
        let n = self.heights.len();
        if n == 0 || target == 0 {
            return 0;
        }
        let mut pos = 0usize;
        let mut acc = 0u64;
        let mut bit = 1usize << (usize::BITS - 1 - n.leading_zeros());
        while bit > 0 {
            let next = pos + bit;
            if next <= n && acc + self.tree[next] <= target {
                pos = next;
                acc += self.tree[next];
            }
            bit >>= 1;
        }
        pos.min(n.saturating_sub(1))
    }

    /// Computes the visible `[start_idx..end_idx)` slice for `(scroll_offset, viewport_span)`
    /// with optional `overscan` items on each side in `O(log N)`.
    #[must_use]
    pub fn visible_range(
        &self,
        scroll_offset: u32,
        viewport_span: u32,
        overscan: usize,
    ) -> VisibleRange {
        let n = self.heights.len();
        if n == 0 {
            return VisibleRange {
                start_idx: 0,
                end_idx: 0,
                offset_before_start: 0,
                total_height: 0,
            };
        }
        let clamped_top = u64::from(scroll_offset).min(self.total.saturating_sub(1));
        let first_hit = self.lower_bound_offset(clamped_top);
        let end_offset = u64::from(scroll_offset).saturating_add(u64::from(viewport_span.max(1)));
        let last_hit = if end_offset >= self.total {
            n.saturating_sub(1)
        } else {
            self.lower_bound_offset(end_offset)
        };
        let start_idx = first_hit.saturating_sub(overscan);
        let end_idx = (last_hit + 1 + overscan).min(n);
        VisibleRange {
            start_idx,
            end_idx,
            offset_before_start: self.prefix_height(start_idx),
            total_height: self.total_height(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fenwick_viewport_updates_and_queries_in_logarithmic_time() {
        let mut vp = FenwickViewport::new();
        for h in [40, 120, 60, 90, 50, 110] {
            vp.push(h);
        }
        assert_eq!(vp.total_height(), 470);
        assert_eq!(vp.prefix_height(3), 220);

        let win = vp.visible_range(50, 180, 0);
        // Item 0 ends at 40, Item 1 is [40..160), Item 2 is [160..220), Item 3 is [220..310)
        // [50..230] intersects items 1, 2, 3 -> [1..4)
        assert_eq!(win.start_idx, 1);
        assert_eq!(win.end_idx, 4);
        assert_eq!(win.offset_before_start, 40);

        vp.set_height(1, 20);
        assert_eq!(vp.total_height(), 370);
        assert_eq!(vp.prefix_height(3), 120);
    }
}
