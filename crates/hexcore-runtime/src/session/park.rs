//! Digest- and expiry-bound zero-thread `Confirm` parking and cross-restart turn resumption (`Slice S5`).
//!
//! Computes SHA-256 prompt digests over `(rule_id, tool_name, canonical_args_json, confirm_prompt)`,
//! exposes read-only parked checkpoint inspection, and drives `CoreInput::ResumeParked` through
//! sandboxed tool dispatch (when approved) or synthetic settlement (when denied).
//!
//! Time complexity: `O(|args| + |prompt|)` for SHA-256 digest binding; `O(B_tool)` on resume.
//! Space complexity: `O(1)` auxiliary stack state (`[u8; 32]` digest).

use std::time::Instant;

use hexcore_kernel::lease::{ParkReason, ParkedTurnCheckpoint};
use hexcore_kernel::ledger::TurnStatus;
use hexcore_kernel::step::{CoreInput, EffectCommand, StepPhase, StepStatus, TokenBudgetSnapshot};
use hexcore_kernel::telemetry::TokenBreakdown;
use hexcore_ports::containment::{GateDecision, OsSandboxPort, PolicyEvaluator, ResolvedArgs};
use hexcore_ports::telemetry::{SessionObservation, TelemetryPort, ToolObservation};
use hexcore_ports::verification::sha256_bytes;
use hexcore_sandbox::LinuxConfinedFs;

use crate::hierarchy::execute_verify_milestone;
use crate::workspace_tools::{execute_workspace_tool, json_error};

use super::PersistentSession;
use super::effects::{
    flush_ledger_events, kernel_step, persist_pre_exec_claim, settle_pre_exec_claim,
};
use super::epistemic::update_blackboard_after_tool;
use super::types::{
    ExtraToolHandler, NeurosymbolicArm, SessionOutcome, ToolExecTrace, TurnTrace, failed_outcome,
};

/// Computes the canonical 32-byte SHA-256 prompt digest binding a `PolicyGate` `ConfirmPending`
/// decision to the exact `(rule_id, tool_name, canonical_args_json, confirm_prompt)` tuple (`O(B)`).
#[must_use]
pub fn compute_confirm_prompt_digest(
    rule_id: &str,
    tool_name: &str,
    canonical_args_json: &str,
    confirm_prompt: &str,
) -> [u8; 32] {
    let mut buf = Vec::with_capacity(
        rule_id.len() + tool_name.len() + canonical_args_json.len() + confirm_prompt.len() + 16,
    );
    buf.extend_from_slice(b"hexcore.confirm.v1\0");
    buf.extend_from_slice(rule_id.as_bytes());
    buf.push(0);
    buf.extend_from_slice(tool_name.as_bytes());
    buf.push(0);
    buf.extend_from_slice(canonical_args_json.as_bytes());
    buf.push(0);
    buf.extend_from_slice(confirm_prompt.as_bytes());
    sha256_bytes(&buf)
}

/// Read-only Tier-0 policy bypass used exclusively when executing a single tool call whose
/// concrete `(tool_name, args_json)` just passed digest-verified `CoreInput::ResumeParked`.
struct ApprovedConfirmOnce {
    expected_tool: String,
    expected_json: String,
    consumed: bool,
}

impl PolicyEvaluator for ApprovedConfirmOnce {
    fn evaluator_id(&self) -> &'static str {
        "confirm_approved_once"
    }

    fn tier(&self) -> hexcore_ports::containment::EvaluatorTier {
        hexcore_ports::containment::EvaluatorTier::Tier0FastPredicate
    }

    fn evaluate(&mut self, args: &ResolvedArgs) -> hexcore_ports::containment::InterventionVerdict {
        if !self.consumed
            && args.tool_name == self.expected_tool
            && args.canonical_json == self.expected_json
        {
            self.consumed = true;
            hexcore_ports::containment::InterventionVerdict::Proceed
        } else {
            hexcore_ports::containment::InterventionVerdict::Deny {
                rule_id: String::from("confirm_scope_mismatch"),
                reason: String::from("resumed tool arguments diverged from approved checkpoint"),
            }
        }
    }
}

impl PersistentSession {
    /// Returns the active zero-thread [`ParkedTurnCheckpoint`] when `TurnStatus::Parked` (`O(1)`).
    #[must_use]
    pub fn parked_checkpoint(&self) -> Option<&ParkedTurnCheckpoint> {
        self.state.parked_checkpoint.as_ref()
    }

    /// Returns the 32-byte SHA-256 `prompt_digest` required to approve a parked `HumanConfirm` turn (`O(1)`).
    #[must_use]
    pub fn parked_confirm_digest(&self) -> Option<[u8; 32]> {
        match self.state.parked_checkpoint.as_ref().map(|cp| &cp.reason) {
            Some(ParkReason::HumanConfirm { prompt_digest, .. }) => Some(*prompt_digest),
            _ => None,
        }
    }

    /// Resumes a parked turn after human `Confirm` approval or denial, enforcing `S1` epoch,
    /// SHA-256 `approved_digest`, and `now_ms <= expires_at_ms` invariants inside `hexcore-kernel`.
    #[allow(clippy::too_many_arguments)]
    pub fn resume_parked_turn<S: OsSandboxPort>(
        &mut self,
        approved: bool,
        approved_digest: Option<[u8; 32]>,
        note: Option<String>,
        now_ms: u64,
        telemetry: &dyn TelemetryPort,
        extra_tools: Option<&mut dyn ExtraToolHandler>,
        sandbox: &mut S,
    ) -> SessionOutcome {
        let t_start = Instant::now();
        let custody_str = self.dialect.custody.as_str();
        let fidelity_str = self.dialect.fidelity.as_str();
        let conv_str = self.convergence.as_str();

        let Some(cp_snapshot) = self.state.parked_checkpoint.clone() else {
            return failed_outcome(
                custody_str,
                fidelity_str,
                conv_str,
                String::from("session has no parked checkpoint to resume"),
                t_start.elapsed().as_millis(),
            );
        };

        if let Err(err) = kernel_step(
            &mut self.state,
            CoreInput::ResumeParked {
                turn_id: cp_snapshot.turn_id,
                approved,
                note,
                epoch: cp_snapshot.checkpoint_epoch,
                approved_digest,
                now_ms,
            },
        ) {
            return failed_outcome(
                custody_str,
                fidelity_str,
                conv_str,
                err,
                t_start.elapsed().as_millis(),
            );
        }

        let lease_out = match kernel_step(
            &mut self.state,
            CoreInput::LeaseReady {
                epoch: cp_snapshot.checkpoint_epoch,
                budget: TokenBudgetSnapshot {
                    usable_input_tokens: self.cfg.usable_input_tokens,
                    pressure_tokens: self.last_pressure.max(1),
                    shadow_delta_tokens: 0,
                },
            },
        ) {
            Ok(out) => out,
            Err(err) => {
                return failed_outcome(
                    custody_str,
                    fidelity_str,
                    conv_str,
                    err,
                    t_start.elapsed().as_millis(),
                );
            }
        };
        self.active_epoch = self.state.lease.epoch;

        if let Some(ref mut store) = self.ledger_store
            && let Err(e) = store.save_parked_checkpoint(self.state.work_item_id, None)
        {
            return failed_outcome(
                custody_str,
                fidelity_str,
                conv_str,
                format!("failed to clear parked checkpoint in WAL: {e:?}"),
                t_start.elapsed().as_millis(),
            );
        }

        let mut tool_executions = Vec::new();
        let mut final_visible = String::new();
        let mut last_err: Option<String> = None;
        let bb_enabled = self
            .cfg
            .neurosymbolic_arm
            .contains(NeurosymbolicArm::RELATIONAL_BLACKBOARD);

        if approved
            && let Some(EffectCommand::DispatchSandboxedTool {
                tool_call_id,
                args_json,
            }) = lease_out
                .effects
                .iter()
                .find(|e| matches!(e, EffectCommand::DispatchSandboxedTool { .. }))
        {
            let tool_name = cp_snapshot
                .pending_tool
                .as_ref()
                .map(|t| t.tool_name.clone())
                .unwrap_or_default();

            if let Err(e) = persist_pre_exec_claim(
                self.ledger_store.as_mut(),
                &self.state,
                0,
                *tool_call_id,
                &tool_name,
                args_json,
            ) {
                return failed_outcome(
                    custody_str,
                    fidelity_str,
                    conv_str,
                    e,
                    t_start.elapsed().as_millis(),
                );
            }

            let mut once_gate = hexcore_ports::containment::PolicyGate::new();
            once_gate.register(Box::new(ApprovedConfirmOnce {
                expected_tool: tool_name.clone(),
                expected_json: args_json.clone(),
                consumed: false,
            }));
            let proof = match once_gate.evaluate(ResolvedArgs {
                tool_name: tool_name.clone(),
                call_id: format!("resume_{}", tool_call_id.0),
                canonical_json: args_json.clone(),
            }) {
                GateDecision::Cleared { proof, .. } => proof,
                other => {
                    return failed_outcome(
                        custody_str,
                        fidelity_str,
                        conv_str,
                        format!("unexpected resume gate rejection: {other:?}"),
                        t_start.elapsed().as_millis(),
                    );
                }
            };

            let lease_proof = match self
                .state
                .lease
                .validate_active_epoch(self.state.lease.epoch)
            {
                Ok(p) => p,
                Err(e) => {
                    return failed_outcome(
                        custody_str,
                        fidelity_str,
                        conv_str,
                        format!("active lease proof unavailable on resume: {e:?}"),
                        t_start.elapsed().as_millis(),
                    );
                }
            };

            let t0 = Instant::now();
            let (mut res, ok) = if tool_name == "verify_milestone"
                && let Some(ref mut h) = self.hierarchy
            {
                match LinuxConfinedFs::new(&h.context_root) {
                    Ok(mut h_fs) => execute_verify_milestone(
                        &mut h_fs,
                        sandbox,
                        h,
                        self.cfg.integrity_mode,
                        args_json,
                        &lease_proof,
                        proof,
                        |op| match self.gate.evaluate(ResolvedArgs {
                            tool_name: String::from(op),
                            call_id: format!("resume_gate_{op}"),
                            canonical_json: String::from("{}"),
                        }) {
                            GateDecision::Cleared { proof: cp, .. } => Ok(cp),
                            other => Err(format!("denied: {other:?}")),
                        },
                    ),
                    Err(e) => (json_error(&format!("confined fs failed: {e:?}")), false),
                }
            } else if let Some(extra) = extra_tools
                && let Some(out) = extra.execute(&tool_name, args_json)
            {
                (out.result_json, out.ok)
            } else {
                let default_roots = self
                    .hierarchy
                    .as_ref()
                    .map(|h| h.allowed_paths.as_slice())
                    .unwrap_or(&[]);
                let (r, ok, _) = execute_workspace_tool(
                    &tool_name,
                    args_json,
                    &self.cfg.repos,
                    default_roots,
                    self.hierarchy.as_ref(),
                    &self.step_arena,
                    &mut self.spill_store,
                    sandbox,
                    &lease_proof,
                    proof,
                    || match self.gate.evaluate(ResolvedArgs {
                        tool_name: tool_name.clone(),
                        call_id: String::from("resume_probe"),
                        canonical_json: args_json.clone(),
                    }) {
                        GateDecision::Cleared { proof: cp, .. } => Ok(cp),
                        other => Err(format!("denied: {other:?}")),
                    },
                    &mut self.verified_read_paths,
                    self.cfg.usable_input_tokens,
                );
                (r, ok)
            };
            let _ = self.step_arena.reset();
            let _ = update_blackboard_after_tool(
                &mut self.blackboard,
                &self.cfg.repos,
                &tool_name,
                args_json,
                &mut res,
                ok,
                bb_enabled,
            );

            let dur_ns = t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
            let _ = telemetry.record_tool(&ToolObservation {
                correlation_id: self.cfg.correlation_id.clone(),
                run_id: self.cfg.run_id.clone(),
                work_item_id: self.cfg.work_item_label.clone(),
                turn_index: 0,
                call_index: 0,
                tool_name: tool_name.clone(),
                arguments_json: args_json.clone(),
                ok,
                policy_denied: false,
                duration_ns: dur_ns,
                result_bytes: res.len(),
                error_code: (!ok).then(|| String::from("tool_error")),
            });

            if let Err(e) = kernel_step(
                &mut self.state,
                CoreInput::ToolResult {
                    tool_call_id: *tool_call_id,
                    inline_preview: res.clone(),
                    handle_ref: None,
                    requires_offload: false,
                    is_error: !ok,
                },
            ) {
                last_err = Some(e);
            } else {
                let _ =
                    settle_pre_exec_claim(self.ledger_store.as_mut(), &self.state, *tool_call_id);
                if let Err(e) = kernel_step(&mut self.state, CoreInput::AfterHooksSettled) {
                    last_err = Some(e);
                } else if let Err(e) = kernel_step(
                    &mut self.state,
                    CoreInput::InboxChecked {
                        steer: None,
                        completion_verified: true,
                    },
                ) {
                    last_err = Some(e);
                }
            }

            final_visible = res.clone();
            tool_executions.push(ToolExecTrace {
                tool_name,
                arguments_json: args_json.clone(),
                result_json: res,
                ok,
                policy_denied: false,
                duration_ns: dur_ns,
            });
        } else {
            // Denied confirm: settle the turn cleanly via Phase 3->4->5->9 empty completion
            // so the lease releases and TurnStatus transitions to Sealed.
            if self.state.phase == StepPhase::Phase3DeriveStratifiedContext {
                let tail_seq = (self.state.ledger.len() as u64).max(1);
                let _ = kernel_step(
                    &mut self.state,
                    CoreInput::ContextProjected {
                        zone1_prefix_hash: self.z1_prefix.prefix_hash,
                        zone2_tail_seq: tail_seq,
                    },
                );
                let _ = kernel_step(&mut self.state, CoreInput::PreModelCleared);
                let _ = kernel_step(
                    &mut self.state,
                    CoreInput::ModelStreamFinished {
                        attempt_id: hexcore_kernel::ledger::AttemptId(1),
                        proposed_tools: Vec::new(),
                    },
                );
                if let Ok(done) = kernel_step(
                    &mut self.state,
                    CoreInput::InboxChecked {
                        steer: None,
                        completion_verified: true,
                    },
                ) && done.status == StepStatus::TurnCompleted
                {
                    final_visible = String::from("confirm_denied_turn_sealed");
                }
            }
        }

        if let Err(e) = flush_ledger_events(self.ledger_store.as_mut(), &self.state)
            && last_err.is_none()
        {
            last_err = Some(e);
        }

        let elapsed = t_start.elapsed();
        let status = if last_err.is_none() && self.state.turn_status == TurnStatus::Sealed {
            "ok"
        } else if last_err.is_none() {
            "partial"
        } else {
            "error"
        };
        let _ = telemetry.record_session(&SessionObservation {
            correlation_id: self.cfg.correlation_id.clone(),
            run_id: self.cfg.run_id.clone(),
            work_item_id: self.cfg.work_item_label.clone(),
            source_ref: self.cfg.source_ref.clone(),
            domain: self.cfg.domain.clone(),
            provider: self.cfg.provider_label.clone(),
            model: self.cfg.model_label.clone(),
            ok: status == "ok",
            turns: 1,
            tool_calls: tool_executions.len() as u32,
            duration_ns: elapsed.as_nanos().min(u128::from(u64::MAX)) as u64,
            tokens: TokenBreakdown::default(),
            verified_citations: 0,
            invalid_citations: 0,
            cost_micro_usd: 0,
            model_inefficiencies: Vec::new(),
            harness_inefficiencies: Vec::new(),
            error: last_err.clone(),
        });

        SessionOutcome {
            status,
            custody: custody_str,
            fidelity: fidelity_str,
            convergence_policy: conv_str,
            turns: 1,
            tool_calls: tool_executions.len() as u64,
            tokens: TokenBreakdown::default(),
            verified_citations: 0,
            ungrounded_citations: 0,
            invalid_citations: 0,
            verified_symbols: 0,
            ungrounded_symbols: 0,
            model_inefficiencies: Vec::new(),
            harness_inefficiencies: Vec::new(),
            trajectory: vec![TurnTrace {
                turn_index: 0,
                tokens: TokenBreakdown::default(),
                ttft_ns: 0,
                stream_ns: 0,
                sse_frames: 0,
                capacity_retries: 0,
                cache_hit_bytes: 0,
                model_fingerprint: String::from("resume_parked"),
                reasoning_content: String::new(),
                visible_output: final_visible.clone(),
                tool_calls: Vec::new(),
                tool_executions,
                model_inefficiencies: Vec::new(),
                harness_inefficiencies: Vec::new(),
            }],
            cost_nusd: 0,
            wall_ms: elapsed.as_millis(),
            final_visible,
            verified_read_paths: self.verified_read_paths.clone(),
            error: last_err,
        }
    }
}
