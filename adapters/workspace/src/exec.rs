//! Class D workspace execution and spill-paging tools (`exec::command` and `arena::slice`).
//!
//! Time complexity:
//! - `command`: `O(B_out)` to format the `<= 1,500`-token head/tail summary and spill bulk output.
//! - `arena_slice`: `O(log N + B_slice)` for line-window paging, or `O(B_spilled * S)` for
//!   zero-backtracking PikeVM regex filtering (`S <= 256`).
//!
//! Space complexity: `O(B_summary)` for inline summary (`<= 4,500 B`) plus `O(B_out)` inside [`SpillStore`].

use hexcore_kernel::lease::ActiveLeaseProof;
use hexcore_ports::containment::{
    ConfinedCommand, OsSandboxPort, RuntimeGatedProof, SandboxConfinedProof,
};

use crate::search::PikeVmRegex;
use crate::{SpillHandle, SpillStore, WorkspaceError};

/// Token cap (`1,500` tokens) matching `hexcore_kernel::context::DEFAULT_INLINE_TOOL_TOKEN_CAP`.
pub const INLINE_SUMMARY_TOKEN_CAP: usize = 1_500;
/// Conservative UTF-8 byte-to-token divisor (`3` bytes/token) matching `hexcore-kernel`.
pub const SHADOW_BYTES_PER_TOKEN: usize = 3;
/// Maximum UTF-8 byte length of an inline head/tail summary (`4,500 B` -> `<= 1,500` tokens).
pub const MAX_INLINE_SUMMARY_BYTES: usize = INLINE_SUMMARY_TOKEN_CAP * SHADOW_BYTES_PER_TOKEN;

/// Outcome returned by [`command`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecCommandOutcome {
    pub exit_code: i32,
    pub summary: String,
    pub total_bytes: usize,
    pub spilled_handle: Option<SpillHandle>,
    pub truncated: bool,
}

/// Request for [`arena_slice`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArenaSliceRequest<'a> {
    pub handle: SpillHandle,
    pub start_line: usize,
    pub end_line: usize,
    pub max_bytes: usize,
    pub regex_pattern: Option<&'a str>,
}

/// Response returned by [`arena_slice`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArenaSliceResponse {
    pub handle: SpillHandle,
    pub start_line: usize,
    pub end_line: usize,
    pub total_lines: usize,
    pub total_bytes: usize,
    pub truncated: bool,
    pub content: String,
}

/// Executes `cmd` through [`OsSandboxPort::spawn_confined`] with all three unforgeable proofs,
/// spilling bulk output into `spill` when exceeding `MAX_INLINE_SUMMARY_BYTES` (or when
/// `always_spill` is `true`), and returning a `<= 1,500`-token UTF-8-safe head/tail summary
/// (`O(B_out)`).
pub fn command<P: OsSandboxPort, S: SpillStore>(
    sandbox: &mut P,
    spill: &mut S,
    cmd: ConfinedCommand,
    always_spill: bool,
    lease: &ActiveLeaseProof,
    gate: RuntimeGatedProof,
    confined: &SandboxConfinedProof,
) -> Result<ExecCommandOutcome, WorkspaceError> {
    let out = sandbox.spawn_confined(cmd, lease, gate, confined)?;
    let combined = format_combined_output(&out.stdout_preview, &out.stderr_preview);
    let total_bytes = combined.len();

    if total_bytes <= MAX_INLINE_SUMMARY_BYTES {
        let spilled_handle = if always_spill && total_bytes > 0 {
            Some(spill.put_bytes(combined.as_bytes())?)
        } else {
            None
        };
        return Ok(ExecCommandOutcome {
            exit_code: out.exit_code,
            summary: combined,
            total_bytes,
            spilled_handle,
            truncated: false,
        });
    }

    let handle = spill.put_bytes(combined.as_bytes())?;
    let summary = build_head_tail_summary(&combined, handle, MAX_INLINE_SUMMARY_BYTES);
    Ok(ExecCommandOutcome {
        exit_code: out.exit_code,
        summary,
        total_bytes,
        spilled_handle: Some(handle),
        truncated: true,
    })
}

/// Pages spilled output stored under `req.handle` by 1-based line range and optional
/// bounded-state (`S <= 256`) Thompson PikeVM regex filter (`O(log N + B_slice)` or `O(B * S)`).
pub fn arena_slice<S: SpillStore>(
    spill: &S,
    req: &ArenaSliceRequest<'_>,
) -> Result<ArenaSliceResponse, WorkspaceError> {
    match req.regex_pattern {
        None => {
            let win = spill
                .slice_lines(req.handle, req.start_line, req.end_line, req.max_bytes)
                .ok_or(WorkspaceError::SpillMissing(req.handle))?;
            Ok(ArenaSliceResponse {
                handle: win.handle,
                start_line: win.start_line,
                end_line: win.end_line,
                total_lines: win.total_lines,
                total_bytes: win.total_bytes,
                truncated: win.truncated,
                content: win.content,
            })
        }
        Some(pattern) => {
            let vm = PikeVmRegex::compile(pattern)?;
            let raw = spill
                .get_bytes(req.handle)
                .ok_or(WorkspaceError::SpillMissing(req.handle))?;
            let text = String::from_utf8_lossy(raw);
            let lines: Vec<&str> = text.split('\n').collect();
            let total_lines = if raw.is_empty() {
                0
            } else if raw.ends_with(b"\n") {
                lines.len().saturating_sub(1)
            } else {
                lines.len()
            };
            if total_lines == 0 {
                return Ok(ArenaSliceResponse {
                    handle: req.handle,
                    start_line: 1,
                    end_line: 0,
                    total_lines: 0,
                    total_bytes: raw.len(),
                    truncated: false,
                    content: String::new(),
                });
            }

            let clamped_start = req.start_line.max(1).min(total_lines);
            let clamped_end = req.end_line.max(clamped_start).min(total_lines);
            let mut content = String::new();
            let mut truncated = false;
            let mut last_matched_line = clamped_start.saturating_sub(1);

            for line_no in clamped_start..=clamped_end {
                let clean = lines[line_no - 1].trim_end_matches('\r');
                if vm.is_match_line(clean.as_bytes()) {
                    let formatted = format!("{line_no}: {clean}\n");
                    if content.len().saturating_add(formatted.len()) > req.max_bytes {
                        truncated = true;
                        break;
                    }
                    content.push_str(&formatted);
                    last_matched_line = line_no;
                }
            }

            Ok(ArenaSliceResponse {
                handle: req.handle,
                start_line: clamped_start,
                end_line: last_matched_line,
                total_lines,
                total_bytes: raw.len(),
                truncated,
                content,
            })
        }
    }
}

fn format_combined_output(stdout: &str, stderr: &str) -> String {
    if stderr.is_empty() {
        stdout.to_owned()
    } else if stdout.is_empty() {
        format!("[stderr]\n{stderr}")
    } else {
        format!("{stdout}\n[stderr]\n{stderr}")
    }
}

/// Builds a UTF-8-safe head/tail summary strictly capped at `max_bytes`.
#[must_use]
pub fn build_head_tail_summary(full: &str, handle: SpillHandle, max_bytes: usize) -> String {
    if full.len() <= max_bytes {
        return full.to_owned();
    }
    let marker = format!(
        "\n... [truncated; {} bytes total; use arena::slice handle={}] ...\n",
        full.len(),
        handle.0
    );
    if max_bytes <= marker.len() {
        let end = full.floor_char_boundary(max_bytes);
        return full[..end].to_owned();
    }
    let budget = max_bytes - marker.len();
    let head_budget = budget / 2;
    let tail_budget = budget - head_budget;

    let head_end = full.floor_char_boundary(head_budget);
    let tail_start = full.ceil_char_boundary(full.len().saturating_sub(tail_budget));

    let mut out = String::with_capacity(max_bytes);
    out.push_str(&full[..head_end]);
    out.push_str(&marker);
    out.push_str(&full[tail_start..]);
    out
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use hexcore_kernel::lease::LeaseState;
    use hexcore_kernel::ledger::{WorkItemId, WorkerId};
    use hexcore_ports::containment::{
        ConfinedOutput, ConfinementAttestation, EvaluatorTier, GateDecision, InterventionVerdict,
        PolicyEvaluator, PolicyGate, ResolvedArgs, SandboxConfinedProof, SandboxError,
        SandboxPlatform, attest_sandbox_confined,
    };

    use super::*;
    use crate::SpillLineWindow;

    struct FakeSpillStore {
        next: u64,
        items: VecDeque<(u64, Vec<u8>)>,
    }

    impl FakeSpillStore {
        fn new() -> Self {
            Self {
                next: 1,
                items: VecDeque::new(),
            }
        }
    }

    impl SpillStore for FakeSpillStore {
        fn put_bytes(&mut self, bytes: &[u8]) -> Result<SpillHandle, WorkspaceError> {
            let id = self.next;
            self.next += 1;
            self.items.push_back((id, bytes.to_vec()));
            Ok(SpillHandle(id))
        }

        fn get_bytes(&self, handle: SpillHandle) -> Option<&[u8]> {
            self.items
                .iter()
                .find(|(id, _)| *id == handle.0)
                .map(|(_, b)| b.as_slice())
        }

        fn slice_lines(
            &self,
            handle: SpillHandle,
            start_line: usize,
            end_line: usize,
            max_bytes: usize,
        ) -> Option<SpillLineWindow> {
            let raw = self.get_bytes(handle)?;
            let text = String::from_utf8_lossy(raw);
            let lines: Vec<&str> = text.lines().collect();
            let total = lines.len();
            let s = start_line.max(1).min(total.max(1));
            let e = end_line.max(s).min(total);
            let mut content = String::new();
            let mut last = s.saturating_sub(1);
            let mut truncated = end_line > total;
            for lno in s..=e {
                let row = format!("{lno}: {}\n", lines[lno - 1]);
                if content.len() + row.len() > max_bytes {
                    truncated = true;
                    break;
                }
                content.push_str(&row);
                last = lno;
            }
            Some(SpillLineWindow {
                handle,
                start_line: s,
                end_line: last,
                total_lines: total,
                total_bytes: raw.len(),
                truncated,
                content,
            })
        }
    }

    struct StubSandbox(String);
    impl OsSandboxPort for StubSandbox {
        fn verify_confinement(&self) -> Result<ConfinementAttestation, SandboxError> {
            Ok(ConfinementAttestation {
                platform: SandboxPlatform::LinuxBwrapLandlockSeccomp,
                filesystem_restricted: true,
                network_isolated: true,
                syscall_filtered: true,
                ptrace_disabled: true,
                core_dumps_disabled: true,
                env_secrets_scrubbed: true,
            })
        }

        fn spawn_confined(
            &mut self,
            _cmd: ConfinedCommand,
            _lease: &ActiveLeaseProof,
            _gate: RuntimeGatedProof,
            _confined: &SandboxConfinedProof,
        ) -> Result<ConfinedOutput, SandboxError> {
            Ok(ConfinedOutput {
                exit_code: 0,
                stdout_preview: self.0.clone(),
                stderr_preview: String::new(),
                spilled_handle_id: None,
            })
        }
    }

    struct AllowAll;
    impl PolicyEvaluator for AllowAll {
        fn evaluator_id(&self) -> &'static str {
            "allow"
        }
        fn tier(&self) -> EvaluatorTier {
            EvaluatorTier::Tier0FastPredicate
        }
        fn evaluate(&mut self, _args: &ResolvedArgs) -> InterventionVerdict {
            InterventionVerdict::Proceed
        }
    }

    #[test]
    fn exec_command_spills_bulk_output_and_arena_slice_pages_lines_and_regex() {
        let mut big = String::new();
        for i in 1..=300 {
            if i == 150 {
                big.push_str("line 150: ERROR panic_marker_99\n");
            } else {
                big.push_str(&format!(
                    "line {i:03}: padding payload content 0123456789\n"
                ));
            }
        }
        assert!(big.len() > MAX_INLINE_SUMMARY_BYTES);

        let mut sbx = StubSandbox(big);
        let confined = attest_sandbox_confined(&sbx.verify_confinement().unwrap()).unwrap();
        let mut lease_state = LeaseState::new(WorkItemId(1));
        let lease_guard = lease_state.claim_lease(WorkerId(1), 0).unwrap();
        let mut gate = PolicyGate::new();
        gate.register(Box::new(AllowAll));
        let GateDecision::Cleared { proof, .. } = gate.evaluate(ResolvedArgs {
            tool_name: String::from("exec"),
            call_id: String::from("e1"),
            canonical_json: String::from("{}"),
        }) else {
            panic!("expected cleared");
        };

        let mut spill = FakeSpillStore::new();
        let outcome = command(
            &mut sbx,
            &mut spill,
            ConfinedCommand {
                program: String::from("cargo"),
                args: vec![String::from("test")],
                workspace_root: String::from("."),
                is_mcp_server: false,
                masked_rel_paths: Vec::new(),
            },
            false,
            lease_guard.proof(),
            proof,
            &confined,
        )
        .unwrap();

        assert!(outcome.truncated);
        assert!(outcome.summary.len() <= MAX_INLINE_SUMMARY_BYTES);
        let handle = outcome.spilled_handle.expect("bulk output spilled");

        let page = arena_slice(
            &spill,
            &ArenaSliceRequest {
                handle,
                start_line: 149,
                end_line: 151,
                max_bytes: 1024,
                regex_pattern: None,
            },
        )
        .unwrap();
        assert!(
            page.content
                .contains("150: line 150: ERROR panic_marker_99")
        );

        let filtered = arena_slice(
            &spill,
            &ArenaSliceRequest {
                handle,
                start_line: 1,
                end_line: 300,
                max_bytes: 1024,
                regex_pattern: Some(r"panic_marker_[0-9]+"),
            },
        )
        .unwrap();
        assert_eq!(filtered.content, "150: line 150: ERROR panic_marker_99\n");

        let _ = lease_guard.commit(&mut lease_state);
    }
}
