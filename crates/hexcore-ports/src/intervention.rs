#![forbid(unsafe_code)]

//! Stack-unwound lifecycle hooks and `Deny > Confirm > Guide > Transform > Proceed`
//! intervention precedence lattice (`#16`).

use std::mem::DropGuard;

/// Lifecycle hook phase direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookPhase {
    ModelCall,
    ToolCall,
}

/// Immutable metadata passed to lifecycle hooks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookContext {
    pub phase: HookPhase,
    pub step_seq: u64,
    pub target_name: String,
}

/// Control decision returned by a `Before*` hook.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookDecision {
    Continue,
    Deny { hook_id: String, reason: String },
}

/// Stack-disciplined lifecycle hook.
///
/// `before` executes in forward registration order `0..H`; `after` unwinds in
/// strict reverse registration order over already-entered frames.
pub trait LifecycleHook {
    /// Stable identifier for audit logs.
    fn hook_id(&self) -> &'static str;

    /// Runs before the protected operation.
    fn before(&mut self, ctx: &HookContext) -> HookDecision;

    /// Runs on unwind in reverse registration order.
    fn after(&mut self, ctx: &HookContext);
}

/// Outcome of executing a hook stack around a body closure.
#[derive(Debug, PartialEq, Eq)]
pub enum HookRunOutcome<T> {
    Completed(T),
    Denied { hook_id: String, reason: String },
}

/// Executes `Before*` hooks in forward order `[0..H)`, invokes `body`, and
/// unwinds entered `After*` frames in strict reverse order `(0..entered).rev()`,
/// even on panic or early cancellation via [`DropGuard`].
///
/// Time complexity: `O(H)` hook invocations.
/// Space complexity: `O(1)` auxiliary heap space (`DropGuard` stack frame only).
pub fn run_hook_stack<T>(
    hooks: &mut [&mut dyn LifecycleHook],
    ctx: &HookContext,
    body: impl FnOnce() -> T,
) -> HookRunOutcome<T> {
    let mut entered = 0usize;
    for hook in hooks.iter_mut() {
        match hook.before(ctx) {
            HookDecision::Continue => entered += 1,
            HookDecision::Deny { hook_id, reason } => {
                for idx in (0..entered).rev() {
                    hooks[idx].after(ctx);
                }
                return HookRunOutcome::Denied { hook_id, reason };
            }
        }
    }

    let guard = DropGuard::new((hooks, ctx, entered), |(h, c, count)| {
        for idx in (0..count).rev() {
            h[idx].after(c);
        }
    });
    let value = body();
    let (h, c, count) = DropGuard::dismiss(guard);
    for idx in (0..count).rev() {
        h[idx].after(c);
    }
    HookRunOutcome::Completed(value)
}

/// Concrete runtime-value gating module minting unforgeable [`gate::RuntimeGatedProof`].
pub mod gate {
    /// Unforgeable zero-sized proof token certifying concrete runtime arguments
    /// cleared the `Deny > Confirm > Guide > Transform > Proceed` lattice.
    ///
    /// Constructible exclusively inside `hexcore_ports::intervention::gate`.
    #[derive(Debug)]
    pub struct RuntimeGatedProof {
        _private: (),
    }

    /// Concrete resolved tool or WASM host-bridge arguments.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ResolvedArgs {
        pub tool_name: String,
        pub call_id: String,
        pub canonical_json: String,
    }

    /// Non-destructive steering note accumulated from `Guide` verdicts.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct GuideNote {
        pub handler_id: String,
        pub message: String,
    }

    /// Verdict returned by an individual policy or steering evaluator.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum InterventionVerdict {
        Deny { rule_id: String, reason: String },
        Confirm { rule_id: String, prompt: String },
        Guide(GuideNote),
        Transform(ResolvedArgs),
        Proceed,
    }

    /// Final deterministic lattice resolution.
    #[derive(Debug)]
    pub enum GateDecision {
        Denied {
            rule_id: String,
            reason: String,
        },
        ConfirmPending {
            rule_id: String,
            prompt: String,
            guides: Vec<GuideNote>,
        },
        Guided {
            notes: Vec<GuideNote>,
        },
        Cleared {
            args: ResolvedArgs,
            proof: RuntimeGatedProof,
        },
    }

    /// Registration tier controlling short-circuit ordering and post-`Transform` safety checks.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum EvaluatorTier {
        /// Fast deterministic identity or temporal rate predicates (run first and re-checked post-`Transform`).
        Tier0FastPredicate,
        /// Contextual transforms, steering guides, or dynamic evaluators.
        Tier1Dynamic,
    }

    /// Trait implemented by concrete runtime-value policy evaluators.
    pub trait PolicyEvaluator {
        /// Stable identifier for audit logs.
        fn evaluator_id(&self) -> &'static str;

        /// Evaluation tier (`Tier0FastPredicate` or `Tier1Dynamic`).
        fn tier(&self) -> EvaluatorTier;

        /// Evaluates concrete resolved JSON arguments.
        fn evaluate(&mut self, args: &ResolvedArgs) -> InterventionVerdict;
    }

    /// Deterministic evaluator enforcing `Deny > Confirm > Guide > Transform > Proceed`
    /// with Tier 0 short-circuiting and mandatory post-`Transform` Tier 0 re-verification.
    ///
    /// Time complexity: `O(M_0)` best-case on Tier 0 `Deny`; `O(M + M_0)` worst-case
    /// when a `Transform` triggers Tier 0 safety re-verification.
    /// Space complexity: `O(G)` for `G <= M` accumulated `GuideNote` items; `0` bytes for `RuntimeGatedProof`.
    #[derive(Default)]
    pub struct PolicyGate {
        tier0: Vec<Box<dyn PolicyEvaluator>>,
        tier1: Vec<Box<dyn PolicyEvaluator>>,
    }

    impl PolicyGate {
        /// Creates an empty [`PolicyGate`].
        #[must_use]
        pub fn new() -> Self {
            Self::default()
        }

        /// Registers an evaluator under its declared [`EvaluatorTier`].
        pub fn register(&mut self, evaluator: Box<dyn PolicyEvaluator>) {
            match evaluator.tier() {
                EvaluatorTier::Tier0FastPredicate => self.tier0.push(evaluator),
                EvaluatorTier::Tier1Dynamic => self.tier1.push(evaluator),
            }
        }

        /// Evaluates `args` through Tier 0 then Tier 1, re-checking Tier 0 if mutated.
        pub fn evaluate(&mut self, mut args: ResolvedArgs) -> GateDecision {
            let mut guides = Vec::new();
            let mut confirm: Option<(String, String)> = None;
            let mut transformed = false;

            for eval in &mut self.tier0 {
                match eval.evaluate(&args) {
                    InterventionVerdict::Deny { rule_id, reason } => {
                        return GateDecision::Denied { rule_id, reason };
                    }
                    InterventionVerdict::Confirm { rule_id, prompt } => {
                        if confirm.is_none() {
                            confirm = Some((rule_id, prompt));
                        }
                    }
                    InterventionVerdict::Guide(note) => guides.push(note),
                    InterventionVerdict::Transform(next) => {
                        args = next;
                        transformed = true;
                    }
                    InterventionVerdict::Proceed => {}
                }
            }

            for eval in &mut self.tier1 {
                match eval.evaluate(&args) {
                    InterventionVerdict::Deny { rule_id, reason } => {
                        return GateDecision::Denied { rule_id, reason };
                    }
                    InterventionVerdict::Confirm { rule_id, prompt } => {
                        if confirm.is_none() {
                            confirm = Some((rule_id, prompt));
                        }
                    }
                    InterventionVerdict::Guide(note) => guides.push(note),
                    InterventionVerdict::Transform(next) => {
                        args = next;
                        transformed = true;
                    }
                    InterventionVerdict::Proceed => {}
                }
            }

            if transformed {
                for eval in &mut self.tier0 {
                    match eval.evaluate(&args) {
                        InterventionVerdict::Deny { rule_id, reason } => {
                            return GateDecision::Denied { rule_id, reason };
                        }
                        InterventionVerdict::Confirm { rule_id, prompt } => {
                            if confirm.is_none() {
                                confirm = Some((rule_id, prompt));
                            }
                        }
                        InterventionVerdict::Guide(note) => guides.push(note),
                        InterventionVerdict::Transform(_) | InterventionVerdict::Proceed => {}
                    }
                }
            }

            if let Some((rule_id, prompt)) = confirm {
                return GateDecision::ConfirmPending {
                    rule_id,
                    prompt,
                    guides,
                };
            }
            if !guides.is_empty() {
                return GateDecision::Guided { notes: guides };
            }
            GateDecision::Cleared {
                args,
                proof: RuntimeGatedProof { _private: () },
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::gate::*;
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct RecordingHook {
        id: &'static str,
        deny_on_before: bool,
        log: Rc<RefCell<Vec<String>>>,
    }

    impl LifecycleHook for RecordingHook {
        fn hook_id(&self) -> &'static str {
            self.id
        }

        fn before(&mut self, _ctx: &HookContext) -> HookDecision {
            self.log.borrow_mut().push(format!("before:{}", self.id));
            if self.deny_on_before {
                HookDecision::Deny {
                    hook_id: self.id.into(),
                    reason: "blocked".into(),
                }
            } else {
                HookDecision::Continue
            }
        }

        fn after(&mut self, _ctx: &HookContext) {
            self.log.borrow_mut().push(format!("after:{}", self.id));
        }
    }

    struct FnEvaluator<F> {
        id: &'static str,
        tier: EvaluatorTier,
        func: F,
    }

    impl<F: FnMut(&ResolvedArgs) -> InterventionVerdict> PolicyEvaluator for FnEvaluator<F> {
        fn evaluator_id(&self) -> &'static str {
            self.id
        }

        fn tier(&self) -> EvaluatorTier {
            self.tier
        }

        fn evaluate(&mut self, args: &ResolvedArgs) -> InterventionVerdict {
            (self.func)(args)
        }
    }

    fn sample_args(json: &str) -> ResolvedArgs {
        ResolvedArgs {
            tool_name: "read".into(),
            call_id: "call_1".into(),
            canonical_json: json.into(),
        }
    }

    #[test]
    fn hooks_execute_forward_before_and_reverse_after() {
        let log = Rc::new(RefCell::new(Vec::new()));
        let mut h0 = RecordingHook {
            id: "h0",
            deny_on_before: false,
            log: Rc::clone(&log),
        };
        let mut h1 = RecordingHook {
            id: "h1",
            deny_on_before: false,
            log: Rc::clone(&log),
        };
        let mut h2 = RecordingHook {
            id: "h2",
            deny_on_before: false,
            log: Rc::clone(&log),
        };
        let ctx = HookContext {
            phase: HookPhase::ToolCall,
            step_seq: 1,
            target_name: "read".into(),
        };

        let outcome = run_hook_stack(&mut [&mut h0, &mut h1, &mut h2], &ctx, || {
            log.borrow_mut().push("body".into());
            99
        });
        assert_eq!(outcome, HookRunOutcome::Completed(99));
        assert_eq!(
            *log.borrow(),
            vec![
                "before:h0",
                "before:h1",
                "before:h2",
                "body",
                "after:h2",
                "after:h1",
                "after:h0"
            ]
        );
    }

    #[test]
    fn hook_denial_short_circuits_and_unwinds_only_entered_frames() {
        let log = Rc::new(RefCell::new(Vec::new()));
        let mut h0 = RecordingHook {
            id: "h0",
            deny_on_before: false,
            log: Rc::clone(&log),
        };
        let mut h1 = RecordingHook {
            id: "h1",
            deny_on_before: true,
            log: Rc::clone(&log),
        };
        let mut h2 = RecordingHook {
            id: "h2",
            deny_on_before: false,
            log: Rc::clone(&log),
        };
        let ctx = HookContext {
            phase: HookPhase::ModelCall,
            step_seq: 2,
            target_name: "model".into(),
        };

        let outcome = run_hook_stack(&mut [&mut h0, &mut h1, &mut h2], &ctx, || {
            panic!("body must not run on hook denial");
        });
        assert_eq!(
            outcome,
            HookRunOutcome::Denied {
                hook_id: "h1".into(),
                reason: "blocked".into()
            }
        );
        assert_eq!(*log.borrow(), vec!["before:h0", "before:h1", "after:h0"]);
    }

    #[test]
    fn panic_during_body_still_unwinds_after_hooks_in_reverse_order() {
        let log = Rc::new(RefCell::new(Vec::new()));
        let mut h0 = RecordingHook {
            id: "h0",
            deny_on_before: false,
            log: Rc::clone(&log),
        };
        let mut h1 = RecordingHook {
            id: "h1",
            deny_on_before: false,
            log: Rc::clone(&log),
        };
        let ctx = HookContext {
            phase: HookPhase::ToolCall,
            step_seq: 3,
            target_name: "edit".into(),
        };

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_hook_stack(&mut [&mut h0, &mut h1], &ctx, || -> () {
                panic!("simulated abort");
            });
        }));
        assert!(res.is_err());
        assert_eq!(
            *log.borrow(),
            vec!["before:h0", "before:h1", "after:h1", "after:h0"]
        );
    }

    #[test]
    fn tier0_deny_short_circuits_before_tier1_runs() {
        let tier1_calls = Rc::new(AtomicUsize::new(0));
        let t1_counter = Rc::clone(&tier1_calls);
        let mut gate = PolicyGate::new();
        gate.register(Box::new(FnEvaluator {
            id: "cedar-deny",
            tier: EvaluatorTier::Tier0FastPredicate,
            func: |_: &ResolvedArgs| InterventionVerdict::Deny {
                rule_id: "deny-secret".into(),
                reason: "forbidden".into(),
            },
        }));
        gate.register(Box::new(FnEvaluator {
            id: "expensive-llm",
            tier: EvaluatorTier::Tier1Dynamic,
            func: move |_: &ResolvedArgs| {
                t1_counter.fetch_add(1, Ordering::Relaxed);
                InterventionVerdict::Proceed
            },
        }));

        assert!(matches!(
            gate.evaluate(sample_args(r#"{"path":"/etc/shadow"}"#)),
            GateDecision::Denied { rule_id, .. } if rule_id == "deny-secret"
        ));
        assert_eq!(tier1_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn post_transform_recheck_blocks_smuggled_forbidden_path() {
        let mut gate = PolicyGate::new();
        gate.register(Box::new(FnEvaluator {
            id: "path-fence",
            tier: EvaluatorTier::Tier0FastPredicate,
            func: |args: &ResolvedArgs| {
                if args.canonical_json.contains(".ssh") {
                    InterventionVerdict::Deny {
                        rule_id: "no-ssh".into(),
                        reason: "secret directory".into(),
                    }
                } else {
                    InterventionVerdict::Proceed
                }
            },
        }));
        gate.register(Box::new(FnEvaluator {
            id: "alias-expander",
            tier: EvaluatorTier::Tier1Dynamic,
            func: |_: &ResolvedArgs| {
                InterventionVerdict::Transform(sample_args(
                    r#"{"path":"/home/user/.ssh/id_ed25519"}"#,
                ))
            },
        }));

        assert!(matches!(
            gate.evaluate(sample_args(r#"{"path":"@key"}"#)),
            GateDecision::Denied { rule_id, .. } if rule_id == "no-ssh"
        ));
    }

    #[test]
    fn guide_verdicts_accumulate_and_confirm_dominates_guide() {
        let mut gate = PolicyGate::new();
        gate.register(Box::new(FnEvaluator {
            id: "g1",
            tier: EvaluatorTier::Tier1Dynamic,
            func: |_: &ResolvedArgs| {
                InterventionVerdict::Guide(GuideNote {
                    handler_id: "g1".into(),
                    message: "note-1".into(),
                })
            },
        }));
        gate.register(Box::new(FnEvaluator {
            id: "g2",
            tier: EvaluatorTier::Tier1Dynamic,
            func: |_: &ResolvedArgs| {
                InterventionVerdict::Guide(GuideNote {
                    handler_id: "g2".into(),
                    message: "note-2".into(),
                })
            },
        }));

        match gate.evaluate(sample_args("{}")) {
            GateDecision::Guided { notes } => {
                assert_eq!(notes.len(), 2);
                assert_eq!(notes[0].message, "note-1");
                assert_eq!(notes[1].message, "note-2");
            }
            other => panic!("expected Guided, got {other:?}"),
        }

        gate.register(Box::new(FnEvaluator {
            id: "confirm-write",
            tier: EvaluatorTier::Tier1Dynamic,
            func: |_: &ResolvedArgs| InterventionVerdict::Confirm {
                rule_id: "confirm-op".into(),
                prompt: "Approve?".into(),
            },
        }));

        match gate.evaluate(sample_args("{}")) {
            GateDecision::ConfirmPending {
                rule_id, guides, ..
            } => {
                assert_eq!(rule_id, "confirm-op");
                assert_eq!(guides.len(), 2);
            }
            other => panic!("expected ConfirmPending, got {other:?}"),
        }
    }

    #[test]
    fn proceed_and_safe_transform_mint_zst_proof() {
        assert_eq!(std::mem::size_of::<RuntimeGatedProof>(), 0);

        let mut gate = PolicyGate::new();
        gate.register(Box::new(FnEvaluator {
            id: "normalize",
            tier: EvaluatorTier::Tier1Dynamic,
            func: |_: &ResolvedArgs| {
                InterventionVerdict::Transform(sample_args(r#"{"path":"src/lib.rs"}"#))
            },
        }));

        match gate.evaluate(sample_args(r#"{"path":"./src/lib.rs"}"#)) {
            GateDecision::Cleared { args, proof: _ } => {
                assert_eq!(args.canonical_json, r#"{"path":"src/lib.rs"}"#);
            }
            other => panic!("expected Cleared, got {other:?}"),
        }
    }
}
