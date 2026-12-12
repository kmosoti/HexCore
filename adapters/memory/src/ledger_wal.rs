#![forbid(unsafe_code)]

//! Pure-Rust zero-FFI framed WAL implementation of [`LedgerStorePort`] (`Slice S3`).
//!
//! Shares the newline-framed deterministic JSONL + `sync_data` / atomic-rename pattern
//! established in [`crate::store::PersistentMemoryStore`], persisting:
//! - Append-only [`SessionEventRecord`] deltas (`O(Delta * B_frame)`),
//! - Phase 7 [`PreExecClaimRecord`] entries keyed on `(WorkItemId, CompositeEntryId)`,
//! - Zero-thread [`ParkedTurnCheckpoint`] records.
//!
//! Directly feeds `hexcore_kernel::step::replay_from_log` on crash recovery with zero
//! SQLite or C/FFI dependencies.
//!
//! Time complexity:
//! - `append_events`: `O(Delta * B_frame)` incremental tail write.
//! - `persist_pre_exec_claim` / `mark_claim_settled`: `O(log C_open)`.
//! - `load_recovery_bundle`: `O(N_events + C_open)` in-memory clone (`O(N_wal)` on cold `open`).
//!
//! Space complexity: `O(N_events + C_open)` across tracked work items.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use hexcore_kernel::json::{Json, push_json_escaped};
use hexcore_kernel::lease::{ParkReason, ParkedToolSpec, ParkedTurnCheckpoint};
use hexcore_kernel::ledger::{
    AttemptId, CompositeEntryId, EventId, EventVisibility, HookDirection, RequestId, SessionEvent,
    SessionEventRecord, StepId, ToolCallId, TurnId, WorkItemId, WorkerId,
};
use hexcore_kernel::step::StepPhase;
use hexcore_ports::ledger_store::{
    LedgerRecoveryBundle, LedgerStoreError, LedgerStorePort, PreExecClaimRecord,
};

#[derive(Default)]
struct WorkItemWalState {
    events: Vec<SessionEventRecord>,
    claims: BTreeMap<CompositeEntryId, PreExecClaimRecord>,
    claim_slot_by_tool: BTreeMap<ToolCallId, Vec<CompositeEntryId>>,
    parked: Option<ParkedTurnCheckpoint>,
}

/// Crash-safe zero-FFI WAL store implementing [`LedgerStorePort`].
pub struct WalLedgerStore {
    wal_path: Option<PathBuf>,
    writer: Option<BufWriter<File>>,
    items: BTreeMap<WorkItemId, WorkItemWalState>,
}

impl WalLedgerStore {
    /// Opens or recovers a [`WalLedgerStore`] backed by `path` (`O(N_wal)`).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, LedgerStoreError> {
        let wal_path = path.as_ref().to_path_buf();
        if let Some(parent) = wal_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| LedgerStoreError::Io(e.to_string()))?;
        }

        let mut store = Self {
            wal_path: Some(wal_path.clone()),
            writer: None,
            items: BTreeMap::new(),
        };

        if wal_path.exists() {
            let file = File::open(&wal_path).map_err(|e| LedgerStoreError::Io(e.to_string()))?;
            let reader = BufReader::new(file);
            for (idx, line_res) in reader.lines().enumerate() {
                let seq = (idx + 1) as u64;
                let line = line_res.map_err(|e| LedgerStoreError::Io(e.to_string()))?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                store.replay_wal_line(seq, trimmed)?;
            }
        }

        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&wal_path)
            .map_err(|e| LedgerStoreError::Io(e.to_string()))?;
        store.writer = Some(BufWriter::new(file));
        Ok(store)
    }

    /// Creates an ephemeral in-memory [`WalLedgerStore`] for fast offline tests (`O(1)`).
    #[must_use]
    pub fn in_memory() -> Self {
        Self {
            wal_path: None,
            writer: None,
            items: BTreeMap::new(),
        }
    }

    /// Returns the backing WAL path if file-backed (`O(1)`).
    #[must_use]
    pub fn wal_path(&self) -> Option<&Path> {
        self.wal_path.as_deref()
    }

    fn write_frame(&mut self, json_line: &str) -> Result<(), LedgerStoreError> {
        if let Some(ref mut w) = self.writer {
            writeln!(w, "{json_line}").map_err(|e| LedgerStoreError::Io(e.to_string()))?;
            w.flush().map_err(|e| LedgerStoreError::Io(e.to_string()))?;
            w.get_ref()
                .sync_data()
                .map_err(|e| LedgerStoreError::Io(e.to_string()))?;
        }
        Ok(())
    }

    fn replay_wal_line(&mut self, seq: u64, raw: &str) -> Result<(), LedgerStoreError> {
        let root =
            Json::parse(raw).map_err(|detail| LedgerStoreError::CorruptRecord { seq, detail })?;
        let frame_kind = root.field("frame").and_then(Json::as_str).ok_or_else(|| {
            LedgerStoreError::CorruptRecord {
                seq,
                detail: String::from("missing `frame` tag"),
            }
        })?;
        let work_item_id = WorkItemId(req_u128(&root, "work_item", seq)?);
        let state = self.items.entry(work_item_id).or_default();

        match frame_kind {
            "event" => {
                let rec = decode_event_record(&root, seq)?;
                state.events.push(rec);
            }
            "claim" => {
                let claim = decode_claim(&root, work_item_id, seq)?;
                let slots = state
                    .claim_slot_by_tool
                    .entry(claim.tool_call_id)
                    .or_default();
                if !slots.contains(&claim.slot) {
                    slots.push(claim.slot);
                }
                state.claims.insert(claim.slot, claim);
            }
            "claim_settled" => {
                let tc = ToolCallId(req_u64(&root, "tool_call_id", seq)?);
                if let Some(slots) = state.claim_slot_by_tool.get(&tc) {
                    for slot in slots {
                        if let Some(entry) = state.claims.get_mut(slot) {
                            entry.settled = true;
                        }
                    }
                }
            }
            "parked_set" => {
                let cp = decode_parked(&root, work_item_id, seq)?;
                state.parked = Some(cp);
            }
            "parked_clear" => {
                state.parked = None;
            }
            other => {
                return Err(LedgerStoreError::CorruptRecord {
                    seq,
                    detail: format!("unknown WAL frame `{other}`"),
                });
            }
        }
        Ok(())
    }
}

impl LedgerStorePort for WalLedgerStore {
    fn append_events(
        &mut self,
        work_item_id: WorkItemId,
        records: &[SessionEventRecord],
    ) -> Result<Option<EventId>, LedgerStoreError> {
        let already = self.items.get(&work_item_id).map_or(0, |s| s.events.len());
        if records.len() < already {
            return Err(LedgerStoreError::CorruptRecord {
                seq: already as u64,
                detail: String::from("caller ledger shrank below persisted WAL length"),
            });
        }
        if already > 0
            && records[already - 1].id != self.items[&work_item_id].events[already - 1].id
        {
            return Err(LedgerStoreError::CorruptRecord {
                seq: already as u64,
                detail: String::from("persisted prefix EventId mismatch"),
            });
        }
        let mut frames = Vec::with_capacity(records.len().saturating_sub(already));
        for rec in &records[already..] {
            frames.push(encode_event_frame(work_item_id, rec));
        }
        for line in &frames {
            self.write_frame(line)?;
        }
        let state = self.items.entry(work_item_id).or_default();
        state.events.extend_from_slice(&records[already..]);
        Ok(state.events.last().map(|r| r.id))
    }

    fn persist_pre_exec_claim(
        &mut self,
        claim: PreExecClaimRecord,
    ) -> Result<bool, LedgerStoreError> {
        if let Some(existing) = self
            .items
            .get(&claim.work_item_id)
            .and_then(|s| s.claims.get(&claim.slot))
        {
            if existing.args_hash == claim.args_hash && existing.tool_name == claim.tool_name {
                return Ok(false);
            }
            return Err(LedgerStoreError::DuplicateConflictingClaim {
                work_item_id: claim.work_item_id,
                slot: claim.slot,
            });
        }
        let line = encode_claim_frame(&claim);
        self.write_frame(&line)?;
        let state = self.items.entry(claim.work_item_id).or_default();
        let slots = state
            .claim_slot_by_tool
            .entry(claim.tool_call_id)
            .or_default();
        if !slots.contains(&claim.slot) {
            slots.push(claim.slot);
        }
        state.claims.insert(claim.slot, claim);
        Ok(true)
    }

    fn mark_claim_settled(
        &mut self,
        work_item_id: WorkItemId,
        tool_call_id: ToolCallId,
    ) -> Result<(), LedgerStoreError> {
        let mut out = String::with_capacity(96);
        out.push_str(r#"{"frame":"claim_settled","work_item":"#);
        push_json_escaped(&mut out, &work_item_id.0.to_string());
        out.push_str(r#","tool_call_id":"#);
        out.push_str(&tool_call_id.0.to_string());
        out.push('}');
        self.write_frame(&out)?;

        let state = self.items.entry(work_item_id).or_default();
        if let Some(slots) = state.claim_slot_by_tool.get(&tool_call_id) {
            for slot in slots {
                if let Some(c) = state.claims.get_mut(slot) {
                    c.settled = true;
                }
            }
        }
        Ok(())
    }

    fn save_parked_checkpoint(
        &mut self,
        work_item_id: WorkItemId,
        checkpoint: Option<&ParkedTurnCheckpoint>,
    ) -> Result<(), LedgerStoreError> {
        match checkpoint {
            Some(cp) => {
                let line = encode_parked_frame(work_item_id, cp);
                self.write_frame(&line)?;
                self.items.entry(work_item_id).or_default().parked = Some(cp.clone());
            }
            None => {
                let mut out = String::with_capacity(80);
                out.push_str(r#"{"frame":"parked_clear","work_item":"#);
                push_json_escaped(&mut out, &work_item_id.0.to_string());
                out.push('}');
                self.write_frame(&out)?;
                self.items.entry(work_item_id).or_default().parked = None;
            }
        }
        Ok(())
    }

    fn load_recovery_bundle(
        &self,
        work_item_id: WorkItemId,
    ) -> Result<LedgerRecoveryBundle, LedgerStoreError> {
        let Some(state) = self.items.get(&work_item_id) else {
            return Ok(LedgerRecoveryBundle::default());
        };
        let open_claims = state
            .claims
            .values()
            .filter(|c| !c.settled)
            .cloned()
            .collect();
        Ok(LedgerRecoveryBundle {
            events: state.events.clone(),
            open_claims,
            parked_checkpoint: state.parked.clone(),
        })
    }
}

fn hex_encode_32(bytes: &[u8; 32]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0f) as usize] as char);
    }
    out
}

fn hex_decode_32(raw: &str, seq: u64) -> Result<[u8; 32], LedgerStoreError> {
    if raw.len() != 64 {
        return Err(LedgerStoreError::CorruptRecord {
            seq,
            detail: String::from("expected 64-char hex digest"),
        });
    }
    let mut out = [0u8; 32];
    let bytes = raw.as_bytes();
    for i in 0..32 {
        let hi = from_hex_nibble(bytes[i * 2], seq)?;
        let lo = from_hex_nibble(bytes[i * 2 + 1], seq)?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn from_hex_nibble(b: u8, seq: u64) -> Result<u8, LedgerStoreError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(LedgerStoreError::CorruptRecord {
            seq,
            detail: String::from("invalid hex nibble"),
        }),
    }
}

fn req_str<'a>(obj: &'a Json, key: &str, seq: u64) -> Result<&'a str, LedgerStoreError> {
    obj.field(key)
        .and_then(Json::as_str)
        .ok_or_else(|| LedgerStoreError::CorruptRecord {
            seq,
            detail: format!("missing string field `{key}`"),
        })
}

fn req_u64(obj: &Json, key: &str, seq: u64) -> Result<u64, LedgerStoreError> {
    obj.field(key)
        .and_then(Json::as_u64)
        .ok_or_else(|| LedgerStoreError::CorruptRecord {
            seq,
            detail: format!("missing u64 field `{key}`"),
        })
}

fn req_bool(obj: &Json, key: &str, seq: u64) -> Result<bool, LedgerStoreError> {
    obj.field(key)
        .and_then(Json::as_bool)
        .ok_or_else(|| LedgerStoreError::CorruptRecord {
            seq,
            detail: format!("missing bool field `{key}`"),
        })
}

fn req_u128(obj: &Json, key: &str, seq: u64) -> Result<u128, LedgerStoreError> {
    let raw = req_str(obj, key, seq)?;
    raw.parse::<u128>()
        .map_err(|_| LedgerStoreError::CorruptRecord {
            seq,
            detail: format!("invalid u128 string in `{key}`"),
        })
}

fn encode_claim_frame(c: &PreExecClaimRecord) -> String {
    let mut out = String::with_capacity(c.tool_name.len() + 220);
    out.push_str(r#"{"frame":"claim","work_item":"#);
    push_json_escaped(&mut out, &c.work_item_id.0.to_string());
    out.push_str(&format!(
        r#","turn_seq":{},"step_seq":{},"attempt_seq":{},"slot":{},"tool_call_id":{},"tool_name":"#,
        c.slot.turn_seq, c.slot.step_seq, c.slot.attempt_seq, c.slot.slot, c.tool_call_id.0
    ));
    push_json_escaped(&mut out, &c.tool_name);
    out.push_str(r#","args_hash":"#);
    push_json_escaped(&mut out, &hex_encode_32(&c.args_hash));
    out.push_str(&format!(r#","settled":{}}}"#, c.settled));
    out
}

fn decode_claim(
    obj: &Json,
    work_item_id: WorkItemId,
    seq: u64,
) -> Result<PreExecClaimRecord, LedgerStoreError> {
    Ok(PreExecClaimRecord {
        work_item_id,
        slot: CompositeEntryId {
            turn_seq: req_u64(obj, "turn_seq", seq)? as u32,
            step_seq: req_u64(obj, "step_seq", seq)? as u32,
            attempt_seq: req_u64(obj, "attempt_seq", seq)? as u16,
            slot: req_u64(obj, "slot", seq)? as u16,
        },
        tool_call_id: ToolCallId(req_u64(obj, "tool_call_id", seq)?),
        tool_name: req_str(obj, "tool_name", seq)?.to_owned(),
        args_hash: hex_decode_32(req_str(obj, "args_hash", seq)?, seq)?,
        settled: req_bool(obj, "settled", seq)?,
    })
}

const fn encode_phase_code(p: StepPhase) -> u8 {
    match p {
        StepPhase::Phase1DeduplicateFence => 1,
        StepPhase::Phase2AuditTokenPressure => 2,
        StepPhase::Phase3DeriveStratifiedContext => 3,
        StepPhase::Phase4ForwardPreModelHooks => 4,
        StepPhase::Phase5StreamDualChannelInference => 5,
        StepPhase::Phase6GateConcreteArgs => 6,
        StepPhase::Phase7ParkOrDispatchSandboxed => 7,
        StepPhase::Phase8SplitOutputAndAfterHooks => 8,
        StepPhase::Phase9VerifySealReclaim => 9,
    }
}

fn decode_phase_code(code: u64, seq: u64) -> Result<StepPhase, LedgerStoreError> {
    match code {
        1 => Ok(StepPhase::Phase1DeduplicateFence),
        2 => Ok(StepPhase::Phase2AuditTokenPressure),
        3 => Ok(StepPhase::Phase3DeriveStratifiedContext),
        4 => Ok(StepPhase::Phase4ForwardPreModelHooks),
        5 => Ok(StepPhase::Phase5StreamDualChannelInference),
        6 => Ok(StepPhase::Phase6GateConcreteArgs),
        7 => Ok(StepPhase::Phase7ParkOrDispatchSandboxed),
        8 => Ok(StepPhase::Phase8SplitOutputAndAfterHooks),
        9 => Ok(StepPhase::Phase9VerifySealReclaim),
        _ => Err(LedgerStoreError::CorruptRecord {
            seq,
            detail: format!("invalid StepPhase code {code}"),
        }),
    }
}

fn encode_tool_spec_json(out: &mut String, t: &ParkedToolSpec) {
    out.push_str(&format!(
        r#"{{"tool_call_id":{},"tool_name":"#,
        t.tool_call_id.0
    ));
    push_json_escaped(out, &t.tool_name);
    out.push_str(r#","args_json":"#);
    push_json_escaped(out, &t.args_json);
    out.push('}');
}

fn decode_tool_spec_json(obj: &Json, seq: u64) -> Result<ParkedToolSpec, LedgerStoreError> {
    Ok(ParkedToolSpec {
        tool_call_id: ToolCallId(req_u64(obj, "tool_call_id", seq)?),
        tool_name: req_str(obj, "tool_name", seq)?.to_owned(),
        args_json: req_str(obj, "args_json", seq)?.to_owned(),
    })
}

fn encode_parked_frame(work_item_id: WorkItemId, cp: &ParkedTurnCheckpoint) -> String {
    let mut out = String::with_capacity(320);
    out.push_str(r#"{"frame":"parked_set","work_item":"#);
    push_json_escaped(&mut out, &work_item_id.0.to_string());
    out.push_str(&format!(
        r#","turn_id":{},"step_id":{},"step_seq":{},"resume_phase":{},"checkpoint_epoch":{}"#,
        cp.turn_id.0,
        cp.step_id.0,
        cp.step_seq,
        encode_phase_code(cp.resume_phase),
        cp.checkpoint_epoch
    ));
    if let Some(exp) = cp.expires_at_ms {
        out.push_str(&format!(r#","expires_at_ms":{exp}"#));
    }
    match &cp.reason {
        ParkReason::HumanConfirm {
            tool_call_id,
            prompt_digest,
        } => {
            out.push_str(&format!(
                r#","reason_tag":"confirm","reason_tc":{},"prompt_digest":"#,
                tool_call_id.0
            ));
            push_json_escaped(&mut out, &hex_encode_32(prompt_digest));
        }
        ParkReason::ChildAgent { child_work_item } => {
            out.push_str(r#","reason_tag":"child","child_work_item":"#);
            push_json_escaped(&mut out, &child_work_item.0.to_string());
        }
        ParkReason::ExternalSignal { signal_key } => {
            out.push_str(r#","reason_tag":"signal","signal_key":"#);
            push_json_escaped(&mut out, signal_key);
        }
    }
    if let Some(ref pt) = cp.pending_tool {
        out.push_str(r#","pending_tool":"#);
        encode_tool_spec_json(&mut out, pt);
    }
    out.push_str(r#","siblings":["#);
    for (idx, sib) in cp.queued_sibling_tools.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        encode_tool_spec_json(&mut out, sib);
    }
    out.push_str("]}");
    out
}

fn decode_parked(
    obj: &Json,
    work_item_id: WorkItemId,
    seq: u64,
) -> Result<ParkedTurnCheckpoint, LedgerStoreError> {
    let reason = match req_str(obj, "reason_tag", seq)? {
        "confirm" => ParkReason::HumanConfirm {
            tool_call_id: ToolCallId(req_u64(obj, "reason_tc", seq)?),
            prompt_digest: hex_decode_32(req_str(obj, "prompt_digest", seq)?, seq)?,
        },
        "child" => ParkReason::ChildAgent {
            child_work_item: WorkItemId(req_u128(obj, "child_work_item", seq)?),
        },
        "signal" => ParkReason::ExternalSignal {
            signal_key: req_str(obj, "signal_key", seq)?.to_owned(),
        },
        other => {
            return Err(LedgerStoreError::CorruptRecord {
                seq,
                detail: format!("unknown ParkReason `{other}`"),
            });
        }
    };
    let pending_tool = match obj.field("pending_tool") {
        Some(pt) => Some(decode_tool_spec_json(pt, seq)?),
        None => None,
    };
    let mut queued_sibling_tools = Vec::new();
    if let Some(arr) = obj.field("siblings").and_then(Json::as_array) {
        for item in arr {
            queued_sibling_tools.push(decode_tool_spec_json(item, seq)?);
        }
    }
    Ok(ParkedTurnCheckpoint {
        work_item_id,
        turn_id: TurnId(req_u64(obj, "turn_id", seq)?),
        step_id: StepId(req_u64(obj, "step_id", seq)?),
        step_seq: req_u64(obj, "step_seq", seq)? as u32,
        resume_phase: decode_phase_code(req_u64(obj, "resume_phase", seq)?, seq)?,
        reason,
        pending_tool,
        queued_sibling_tools,
        checkpoint_epoch: req_u64(obj, "checkpoint_epoch", seq)?,
        expires_at_ms: obj.field("expires_at_ms").and_then(Json::as_u64),
    })
}

fn encode_event_frame(work_item_id: WorkItemId, rec: &SessionEventRecord) -> String {
    let mut out = String::with_capacity(256);
    out.push_str(r#"{"frame":"event","work_item":"#);
    push_json_escaped(&mut out, &work_item_id.0.to_string());
    out.push_str(&format!(r#","id":{},"seq":{}"#, rec.id.0, rec.seq));
    if let Some(pid) = rec.parent_id {
        out.push_str(&format!(r#","parent_id":{}"#, pid.0));
    }
    if let Some(tid) = rec.turn_id {
        out.push_str(&format!(r#","turn_id":{}"#, tid.0));
    }
    if let Some(sid) = rec.step_id {
        out.push_str(&format!(r#","step_id":{}"#, sid.0));
    }
    if let Some(cid) = rec.composite_id {
        out.push_str(&format!(
            r#","c_turn":{},"c_step":{},"c_att":{},"c_slot":{}"#,
            cid.turn_seq, cid.step_seq, cid.attempt_seq, cid.slot
        ));
    }
    let vis_code = match rec.visibility {
        EventVisibility::Surface => 1u8,
        EventVisibility::AuditOnly => 0u8,
    };
    out.push_str(&format!(r#","vis":{vis_code},"ev":"#));
    encode_session_event(&mut out, &rec.kind);
    out.push('}');
    out
}

fn encode_session_event(out: &mut String, ev: &SessionEvent) {
    match ev {
        SessionEvent::SessionHeader {
            work_item_id,
            schema_version,
        } => {
            out.push_str(r#"{"t":"SessionHeader","wi":"#);
            push_json_escaped(out, &work_item_id.0.to_string());
            out.push_str(&format!(r#","sv":{schema_version}}}"#));
        }
        SessionEvent::ForkSeedBoundary {
            parent_work_item,
            end_seed_event_id,
        } => {
            out.push_str(r#"{"t":"ForkSeedBoundary","pwi":"#);
            push_json_escaped(out, &parent_work_item.0.to_string());
            out.push_str(&format!(r#","seed":{}}}"#, end_seed_event_id.0));
        }
        SessionEvent::LeaseFenced { epoch, holder } => {
            out.push_str(&format!(
                r#"{{"t":"LeaseFenced","ep":{epoch},"h":{}}}"#,
                holder.0
            ));
        }
        SessionEvent::SubmissionAccepted {
            request_id,
            turn_id,
        } => {
            out.push_str(r#"{"t":"SubmissionAccepted","req":"#);
            push_json_escaped(out, &request_id.0.to_string());
            out.push_str(&format!(r#","tid":{}}}"#, turn_id.0));
        }
        SessionEvent::AttemptFailed {
            attempt_id,
            reason_code,
            detail,
        } => {
            out.push_str(&format!(
                r#"{{"t":"AttemptFailed","aid":{},"rc":{reason_code},"d":"#,
                attempt_id.0
            ));
            push_json_escaped(out, detail);
            out.push('}');
        }
        SessionEvent::HookAudit {
            hook_name,
            direction,
            verdict_code,
        } => {
            let dir = match direction {
                HookDirection::BeforeModel => 0u8,
                HookDirection::AfterTool => 1u8,
            };
            out.push_str(r#"{"t":"HookAudit","n":"#);
            push_json_escaped(out, hook_name);
            out.push_str(&format!(r#","dir":{dir},"vc":{verdict_code}}}"#));
        }
        SessionEvent::ToolCallClaimed {
            tool_call_id,
            tool_name,
            args_hash,
            idempotent_hint,
        } => {
            out.push_str(&format!(
                r#"{{"t":"ToolCallClaimed","tc":{},"n":"#,
                tool_call_id.0
            ));
            push_json_escaped(out, tool_name);
            out.push_str(r#","h":"#);
            push_json_escaped(out, &hex_encode_32(args_hash));
            out.push_str(&format!(r#","idem":{idempotent_hint}}}"#));
        }
        SessionEvent::ToolCancelledBySteer {
            tool_call_id,
            steer_request_id,
        } => {
            out.push_str(&format!(
                r#"{{"t":"ToolCancelledBySteer","tc":{},"req":"#,
                tool_call_id.0
            ));
            push_json_escaped(out, &steer_request_id.0.to_string());
            out.push('}');
        }
        SessionEvent::TurnParked {
            turn_id,
            step_id,
            pending_call_id,
        } => {
            out.push_str(&format!(
                r#"{{"t":"TurnParked","tid":{},"sid":{}"#,
                turn_id.0, step_id.0
            ));
            if let Some(tc) = pending_call_id {
                out.push_str(&format!(r#","tc":{}"#, tc.0));
            }
            out.push('}');
        }
        SessionEvent::TurnResumed { turn_id, epoch } => {
            out.push_str(&format!(
                r#"{{"t":"TurnResumed","tid":{},"ep":{epoch}}}"#,
                turn_id.0
            ));
        }
        SessionEvent::CompactionCommitted {
            covered_through_event,
            summary_event_id,
            pressure_tokens,
        } => {
            out.push_str(&format!(
                r#"{{"t":"CompactionCommitted","cov":{},"sum":{},"pt":{pressure_tokens}}}"#,
                covered_through_event.0, summary_event_id.0
            ));
        }
        SessionEvent::StepSealed {
            step_id,
            attempt_id,
        } => {
            out.push_str(&format!(
                r#"{{"t":"StepSealed","sid":{},"aid":{}}}"#,
                step_id.0, attempt_id.0
            ));
        }
        SessionEvent::TurnSealed { turn_id } => {
            out.push_str(&format!(r#"{{"t":"TurnSealed","tid":{}}}"#, turn_id.0));
        }
        SessionEvent::FactCommitted {
            fact_id,
            status_code,
        } => {
            out.push_str(&format!(
                r#"{{"t":"FactCommitted","fid":{fact_id},"sc":{status_code}}}"#
            ));
        }
        SessionEvent::FactsInvalidatedByDigest {
            repo_hash,
            path_hash,
            count,
        } => {
            out.push_str(&format!(
                r#"{{"t":"FactsInvalidatedByDigest","rh":{repo_hash},"cnt":{count},"ph":"#
            ));
            push_json_escaped(out, &hex_encode_32(path_hash));
            out.push('}');
        }
        SessionEvent::SearchBranchSwitched {
            from_head,
            to_head,
            obligation_id,
        } => {
            out.push_str(&format!(
                r#"{{"t":"SearchBranchSwitched","fh":{},"th":{},"ob":{obligation_id}}}"#,
                from_head.0, to_head.0
            ));
        }
        SessionEvent::PredictionSealed {
            probe_id,
            locus_id,
            hypothesis_id,
            expected_invariants_digest,
            prior_uncertainty_q16,
        } => {
            out.push_str(&format!(
                r#"{{"t":"PredictionSealed","pid":{probe_id},"lid":{locus_id},"hid":{hypothesis_id},"pu":{prior_uncertainty_q16},"dig":"#
            ));
            push_json_escaped(out, &hex_encode_32(expected_invariants_digest));
            out.push('}');
        }
        SessionEvent::PredictionSettled {
            probe_id,
            locus_id,
            prediction_error_q16,
            posterior_uncertainty_q16,
            compression_gain_q16,
            falsified,
        } => {
            out.push_str(&format!(
                r#"{{"t":"PredictionSettled","pid":{probe_id},"lid":{locus_id},"pe":{prediction_error_q16},"po":{posterior_uncertainty_q16},"cg":{compression_gain_q16},"f":{falsified}}}"#
            ));
        }
        SessionEvent::UserMessage { content } => {
            out.push_str(r#"{"t":"UserMessage","c":"#);
            push_json_escaped(out, content);
            out.push('}');
        }
        SessionEvent::SteerInjected {
            request_id,
            content,
        } => {
            out.push_str(r#"{"t":"SteerInjected","req":"#);
            push_json_escaped(out, &request_id.0.to_string());
            out.push_str(r#","c":"#);
            push_json_escaped(out, content);
            out.push('}');
        }
        SessionEvent::AssistantMessage {
            visible_text,
            reasoning_content,
            interrupted,
        } => {
            out.push_str(r#"{"t":"AssistantMessage","v":"#);
            push_json_escaped(out, visible_text);
            if let Some(rc) = reasoning_content {
                out.push_str(r#","r":"#);
                push_json_escaped(out, rc);
            }
            out.push_str(&format!(r#","int":{interrupted}}}"#));
        }
        SessionEvent::ToolCallProposed {
            tool_call_id,
            tool_name,
            concrete_args_json,
        } => {
            out.push_str(&format!(
                r#"{{"t":"ToolCallProposed","tc":{},"n":"#,
                tool_call_id.0
            ));
            push_json_escaped(out, tool_name);
            out.push_str(r#","a":"#);
            push_json_escaped(out, concrete_args_json);
            out.push('}');
        }
        SessionEvent::ToolCallSettled {
            tool_call_id,
            inline_preview,
            handle_ref,
            is_error,
        } => {
            out.push_str(&format!(
                r#"{{"t":"ToolCallSettled","tc":{},"p":"#,
                tool_call_id.0
            ));
            push_json_escaped(out, inline_preview);
            if let Some(hr) = handle_ref {
                out.push_str(r#","hr":"#);
                push_json_escaped(out, hr);
            }
            out.push_str(&format!(r#","err":{is_error}}}"#));
        }
        SessionEvent::CompactionSummary {
            summary_text,
            covered_through_event,
        } => {
            out.push_str(&format!(
                r#"{{"t":"CompactionSummary","cov":{},"s":"#,
                covered_through_event.0
            ));
            push_json_escaped(out, summary_text);
            out.push('}');
        }
    }
}

fn decode_event_record(obj: &Json, seq: u64) -> Result<SessionEventRecord, LedgerStoreError> {
    let id = EventId(req_u64(obj, "id", seq)?);
    let rec_seq = req_u64(obj, "seq", seq)?;
    let parent_id = obj.field("parent_id").and_then(Json::as_u64).map(EventId);
    let turn_id = obj.field("turn_id").and_then(Json::as_u64).map(TurnId);
    let step_id = obj.field("step_id").and_then(Json::as_u64).map(StepId);
    let composite_id = if let Some(ct) = obj.field("c_turn").and_then(Json::as_u64) {
        Some(CompositeEntryId {
            turn_seq: ct as u32,
            step_seq: req_u64(obj, "c_step", seq)? as u32,
            attempt_seq: req_u64(obj, "c_att", seq)? as u16,
            slot: req_u64(obj, "c_slot", seq)? as u16,
        })
    } else {
        None
    };
    let visibility = match req_u64(obj, "vis", seq)? {
        1 => EventVisibility::Surface,
        0 => EventVisibility::AuditOnly,
        other => {
            return Err(LedgerStoreError::CorruptRecord {
                seq,
                detail: format!("invalid EventVisibility code {other}"),
            });
        }
    };
    let ev_obj = obj
        .field("ev")
        .ok_or_else(|| LedgerStoreError::CorruptRecord {
            seq,
            detail: String::from("missing `ev` payload"),
        })?;
    let kind = decode_session_event(ev_obj, seq)?;
    Ok(SessionEventRecord {
        id,
        parent_id,
        seq: rec_seq,
        turn_id,
        step_id,
        composite_id,
        visibility,
        kind,
    })
}

fn decode_session_event(ev: &Json, seq: u64) -> Result<SessionEvent, LedgerStoreError> {
    match req_str(ev, "t", seq)? {
        "SessionHeader" => Ok(SessionEvent::SessionHeader {
            work_item_id: WorkItemId(req_u128(ev, "wi", seq)?),
            schema_version: req_u64(ev, "sv", seq)? as u16,
        }),
        "ForkSeedBoundary" => Ok(SessionEvent::ForkSeedBoundary {
            parent_work_item: WorkItemId(req_u128(ev, "pwi", seq)?),
            end_seed_event_id: EventId(req_u64(ev, "seed", seq)?),
        }),
        "LeaseFenced" => Ok(SessionEvent::LeaseFenced {
            epoch: req_u64(ev, "ep", seq)?,
            holder: WorkerId(req_u64(ev, "h", seq)?),
        }),
        "SubmissionAccepted" => Ok(SessionEvent::SubmissionAccepted {
            request_id: RequestId(req_u128(ev, "req", seq)?),
            turn_id: TurnId(req_u64(ev, "tid", seq)?),
        }),
        "AttemptFailed" => Ok(SessionEvent::AttemptFailed {
            attempt_id: AttemptId(req_u64(ev, "aid", seq)? as u32),
            reason_code: req_u64(ev, "rc", seq)? as u16,
            detail: req_str(ev, "d", seq)?.to_owned(),
        }),
        "HookAudit" => Ok(SessionEvent::HookAudit {
            hook_name: req_str(ev, "n", seq)?.to_owned(),
            direction: match req_u64(ev, "dir", seq)? {
                0 => HookDirection::BeforeModel,
                1 => HookDirection::AfterTool,
                other => {
                    return Err(LedgerStoreError::CorruptRecord {
                        seq,
                        detail: format!("invalid HookDirection code {other}"),
                    });
                }
            },
            verdict_code: req_u64(ev, "vc", seq)? as u8,
        }),
        "ToolCallClaimed" => Ok(SessionEvent::ToolCallClaimed {
            tool_call_id: ToolCallId(req_u64(ev, "tc", seq)?),
            tool_name: req_str(ev, "n", seq)?.to_owned(),
            args_hash: hex_decode_32(req_str(ev, "h", seq)?, seq)?,
            idempotent_hint: req_bool(ev, "idem", seq)?,
        }),
        "ToolCancelledBySteer" => Ok(SessionEvent::ToolCancelledBySteer {
            tool_call_id: ToolCallId(req_u64(ev, "tc", seq)?),
            steer_request_id: RequestId(req_u128(ev, "req", seq)?),
        }),
        "TurnParked" => Ok(SessionEvent::TurnParked {
            turn_id: TurnId(req_u64(ev, "tid", seq)?),
            step_id: StepId(req_u64(ev, "sid", seq)?),
            pending_call_id: ev.field("tc").and_then(Json::as_u64).map(ToolCallId),
        }),
        "TurnResumed" => Ok(SessionEvent::TurnResumed {
            turn_id: TurnId(req_u64(ev, "tid", seq)?),
            epoch: req_u64(ev, "ep", seq)?,
        }),
        "CompactionCommitted" => Ok(SessionEvent::CompactionCommitted {
            covered_through_event: EventId(req_u64(ev, "cov", seq)?),
            summary_event_id: EventId(req_u64(ev, "sum", seq)?),
            pressure_tokens: req_u64(ev, "pt", seq)?,
        }),
        "StepSealed" => Ok(SessionEvent::StepSealed {
            step_id: StepId(req_u64(ev, "sid", seq)?),
            attempt_id: AttemptId(req_u64(ev, "aid", seq)? as u32),
        }),
        "TurnSealed" => Ok(SessionEvent::TurnSealed {
            turn_id: TurnId(req_u64(ev, "tid", seq)?),
        }),
        "FactCommitted" => Ok(SessionEvent::FactCommitted {
            fact_id: req_u64(ev, "fid", seq)?,
            status_code: req_u64(ev, "sc", seq)? as u8,
        }),
        "FactsInvalidatedByDigest" => Ok(SessionEvent::FactsInvalidatedByDigest {
            repo_hash: req_u64(ev, "rh", seq)?,
            path_hash: hex_decode_32(req_str(ev, "ph", seq)?, seq)?,
            count: req_u64(ev, "cnt", seq)? as u32,
        }),
        "SearchBranchSwitched" => Ok(SessionEvent::SearchBranchSwitched {
            from_head: EventId(req_u64(ev, "fh", seq)?),
            to_head: EventId(req_u64(ev, "th", seq)?),
            obligation_id: req_u64(ev, "ob", seq)?,
        }),
        "PredictionSealed" => Ok(SessionEvent::PredictionSealed {
            probe_id: req_u64(ev, "pid", seq)?,
            locus_id: req_u64(ev, "lid", seq)? as u32,
            hypothesis_id: req_u64(ev, "hid", seq)?,
            expected_invariants_digest: hex_decode_32(req_str(ev, "dig", seq)?, seq)?,
            prior_uncertainty_q16: req_u64(ev, "pu", seq)? as u16,
        }),
        "PredictionSettled" => Ok(SessionEvent::PredictionSettled {
            probe_id: req_u64(ev, "pid", seq)?,
            locus_id: req_u64(ev, "lid", seq)? as u32,
            prediction_error_q16: req_u64(ev, "pe", seq)? as u16,
            posterior_uncertainty_q16: req_u64(ev, "po", seq)? as u16,
            compression_gain_q16: req_u64(ev, "cg", seq)? as u16,
            falsified: req_bool(ev, "f", seq)?,
        }),
        "UserMessage" => Ok(SessionEvent::UserMessage {
            content: req_str(ev, "c", seq)?.to_owned(),
        }),
        "SteerInjected" => Ok(SessionEvent::SteerInjected {
            request_id: RequestId(req_u128(ev, "req", seq)?),
            content: req_str(ev, "c", seq)?.to_owned(),
        }),
        "AssistantMessage" => Ok(SessionEvent::AssistantMessage {
            visible_text: req_str(ev, "v", seq)?.to_owned(),
            reasoning_content: ev.field("r").and_then(Json::as_str).map(str::to_owned),
            interrupted: req_bool(ev, "int", seq)?,
        }),
        "ToolCallProposed" => Ok(SessionEvent::ToolCallProposed {
            tool_call_id: ToolCallId(req_u64(ev, "tc", seq)?),
            tool_name: req_str(ev, "n", seq)?.to_owned(),
            concrete_args_json: req_str(ev, "a", seq)?.to_owned(),
        }),
        "ToolCallSettled" => Ok(SessionEvent::ToolCallSettled {
            tool_call_id: ToolCallId(req_u64(ev, "tc", seq)?),
            inline_preview: req_str(ev, "p", seq)?.to_owned(),
            handle_ref: ev.field("hr").and_then(Json::as_str).map(str::to_owned),
            is_error: req_bool(ev, "err", seq)?,
        }),
        "CompactionSummary" => Ok(SessionEvent::CompactionSummary {
            summary_text: req_str(ev, "s", seq)?.to_owned(),
            covered_through_event: EventId(req_u64(ev, "cov", seq)?),
        }),
        other => Err(LedgerStoreError::CorruptRecord {
            seq,
            detail: format!("unknown SessionEvent `{other}`"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hexcore_kernel::step::{
        CoreInput, CoreState, EffectCommand, InterventionVerdict, TokenBudgetSnapshot,
        recover_from_persisted, replay_from_log, step,
    };

    fn budget() -> TokenBudgetSnapshot {
        TokenBudgetSnapshot {
            usable_input_tokens: 32_000,
            pressure_tokens: 1_000,
            shadow_delta_tokens: 0,
        }
    }

    #[test]
    fn wal_ledger_store_persists_events_claims_parked_checkpoints_and_replays_after_crash() {
        let dir =
            std::env::temp_dir().join(format!("hexcore-ledger-wal-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let wal_file = dir.join("session_ledger.wal");

        let wi = WorkItemId(0xDEAD_BEEF_CAFE_0001_u128);
        let slot = CompositeEntryId {
            turn_seq: 1,
            step_seq: 1,
            attempt_seq: 1,
            slot: 0,
        };

        {
            let mut store = WalLedgerStore::open(&wal_file).unwrap();
            let mut state = CoreState::new(wi, 8);
            state.next_park_expires_at_ms = Some(60_000);

            for inp in [
                CoreInput::Submit {
                    request_id: RequestId(1),
                    turn_id: TurnId(1),
                    text: String::from("deploy release"),
                },
                CoreInput::LeaseReady {
                    epoch: 0,
                    budget: budget(),
                },
                CoreInput::ContextProjected {
                    zone1_prefix_hash: 42,
                    zone2_tail_seq: 1,
                },
                CoreInput::PreModelCleared,
                CoreInput::ModelStreamFinished {
                    attempt_id: AttemptId(1),
                    proposed_tools: vec![(
                        ToolCallId(1),
                        String::from("write_file"),
                        String::from("{\"rel_path\":\"a.txt\"}"),
                    )],
                },
                CoreInput::InterventionResolved {
                    tool_call_id: ToolCallId(1),
                    verdict: InterventionVerdict::Confirm {
                        prompt_digest: [0x5A; 32],
                    },
                },
            ] {
                step(&mut state, inp).unwrap();
            }

            let created = store
                .persist_pre_exec_claim(PreExecClaimRecord {
                    work_item_id: wi,
                    slot,
                    tool_call_id: ToolCallId(1),
                    tool_name: String::from("write_file"),
                    args_hash: [0x11; 32],
                    settled: false,
                })
                .unwrap();
            assert!(created);

            // Idempotent retry returns Ok(false); conflicting hash returns DuplicateConflictingClaim.
            let retry = store
                .persist_pre_exec_claim(PreExecClaimRecord {
                    work_item_id: wi,
                    slot,
                    tool_call_id: ToolCallId(1),
                    tool_name: String::from("write_file"),
                    args_hash: [0x11; 32],
                    settled: false,
                })
                .unwrap();
            assert!(!retry);
            assert!(matches!(
                store.persist_pre_exec_claim(PreExecClaimRecord {
                    work_item_id: wi,
                    slot,
                    tool_call_id: ToolCallId(1),
                    tool_name: String::from("write_file"),
                    args_hash: [0x22; 32],
                    settled: false,
                }),
                Err(LedgerStoreError::DuplicateConflictingClaim { .. })
            ));

            step(
                &mut state,
                CoreInput::PreExecClaimPersisted {
                    tool_call_id: ToolCallId(1),
                },
            )
            .unwrap();

            store.append_events(wi, state.ledger.records()).unwrap();
            store
                .save_parked_checkpoint(wi, state.parked_checkpoint.as_ref())
                .unwrap();
        }

        // Simulate process restart: reload cold from WAL and verify replay_from_log succeeds.
        let mut recovered = WalLedgerStore::open(&wal_file).unwrap();
        let bundle = recovered.load_recovery_bundle(wi).unwrap();
        assert_eq!(bundle.open_claims.len(), 1);
        assert!(bundle.parked_checkpoint.is_some());
        let cp = bundle.parked_checkpoint.unwrap();
        assert_eq!(cp.expires_at_ms, Some(60_000));
        assert_eq!(
            cp.reason,
            ParkReason::HumanConfirm {
                tool_call_id: ToolCallId(1),
                prompt_digest: [0x5A; 32],
            }
        );

        replay_from_log(wi, &bundle.events, &[], 8).unwrap();
        let mut rehydrated = recover_from_persisted(wi, &bundle.events, Some(cp), 8).unwrap();
        assert_eq!(rehydrated.ledger.len(), bundle.events.len());

        // Resume the cold-rehydrated CoreState across process boundary using matching Confirm digest!
        step(
            &mut rehydrated,
            CoreInput::ResumeParked {
                turn_id: TurnId(1),
                approved: true,
                note: Some(String::from("approved after cold restart")),
                epoch: 1,
                approved_digest: Some([0x5A; 32]),
                now_ms: 10_000,
            },
        )
        .unwrap();
        let resumed_out = step(
            &mut rehydrated,
            CoreInput::LeaseReady {
                epoch: 1,
                budget: budget(),
            },
        )
        .unwrap();
        assert!(
            resumed_out
                .effects
                .iter()
                .any(|e| matches!(e, EffectCommand::DispatchSandboxedTool { .. }))
        );

        recovered.mark_claim_settled(wi, ToolCallId(1)).unwrap();
        recovered.save_parked_checkpoint(wi, None).unwrap();
        let cleared = recovered.load_recovery_bundle(wi).unwrap();
        assert!(cleared.open_claims.is_empty());
        assert!(cleared.parked_checkpoint.is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_rejects_invalid_hook_direction_and_settles_multi_attempt_claims() {
        let dir = std::env::temp_dir().join(format!(
            "hexcore-ledger-wal-hardening-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let bad_wal = dir.join("bad_hook_dir.wal");
        fs::write(
            &bad_wal,
            r#"{"frame":"event","work_item":"1","id":1,"seq":0,"vis":0,"ev":{"t":"HookAudit","n":"h","dir":99,"vc":0}}"#,
        )
        .unwrap();
        assert!(matches!(
            WalLedgerStore::open(&bad_wal),
            Err(LedgerStoreError::CorruptRecord { seq: 1, .. })
        ));

        let multi_wal = dir.join("multi_slot.wal");
        let wi = WorkItemId(77);
        {
            let mut store = WalLedgerStore::open(&multi_wal).unwrap();
            for attempt_seq in [1u16, 2u16] {
                assert!(
                    store
                        .persist_pre_exec_claim(PreExecClaimRecord {
                            work_item_id: wi,
                            slot: CompositeEntryId {
                                turn_seq: 1,
                                step_seq: 1,
                                attempt_seq,
                                slot: 0,
                            },
                            tool_call_id: ToolCallId(1),
                            tool_name: String::from("patch_apply"),
                            args_hash: [attempt_seq as u8; 32],
                            settled: false,
                        })
                        .unwrap()
                );
            }
            store.mark_claim_settled(wi, ToolCallId(1)).unwrap();
            assert!(
                store
                    .load_recovery_bundle(wi)
                    .unwrap()
                    .open_claims
                    .is_empty()
            );
        }

        let reopened = WalLedgerStore::open(&multi_wal).unwrap();
        assert!(
            reopened
                .load_recovery_bundle(wi)
                .unwrap()
                .open_claims
                .is_empty()
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
