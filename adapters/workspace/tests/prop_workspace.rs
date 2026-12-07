use std::alloc::Global;

use hexcore_kernel::lease::LeaseState;
use hexcore_kernel::ledger::{WorkItemId, WorkerId};
use hexcore_ports::containment::{
    EvaluatorTier, GateDecision, InterventionVerdict, PolicyEvaluator, PolicyGate, ResolvedArgs,
};
use hexcore_workspace::fs_port::FakeConfinedFs;
use hexcore_workspace::patch::{self, PatchHunk};
use hexcore_workspace::search::{self, SearchOptions};
use hexcore_workspace::{WorkspaceTools, sha256};
use proptest::prelude::*;
use proptest::test_runner::Config as PropConfig;

struct AllowAll;
impl PolicyEvaluator for AllowAll {
    fn evaluator_id(&self) -> &'static str {
        "allow-all"
    }
    fn tier(&self) -> EvaluatorTier {
        EvaluatorTier::Tier0FastPredicate
    }
    fn evaluate(&mut self, _args: &ResolvedArgs) -> InterventionVerdict {
        InterventionVerdict::Proceed
    }
}

proptest! {
    #![proptest_config(PropConfig {
        failure_persistence: None,
        cases: 64,
        ..PropConfig::default()
    })]

    #[test]
    fn prop_patch_apply_and_rollback_restore_exact_sha256(
        prefix_lines in prop::collection::vec("[a-zA-Z0-9_ ]{4,24}", 1..=5),
        target_line in "[a-zA-Z0-9_]{6,16}",
        suffix_lines in prop::collection::vec("[a-zA-Z0-9_ ]{4,24}", 1..=5),
        replacement in "[a-zA-Z0-9_]{6,20}",
    ) {
        prop_assume!(target_line != replacement);
        let unique_target = format!("UNIQUE_ANCHOR_{target_line}");
        let unique_repl = format!("REPLACED_ANCHOR_{replacement}");
        let mut lines = prefix_lines;
        lines.push(unique_target.clone());
        lines.extend(suffix_lines);
        let original = format!("{}\n", lines.join("\n"));
        let expected_digest = sha256(original.as_bytes());

        let mut fs = FakeConfinedFs::new();
        fs.insert_file("src/mod.rs", original.as_bytes().to_vec());
        let mut tools = WorkspaceTools::new(fs);

        let validated = patch::validate(
            &tools,
            "src/mod.rs",
            &[PatchHunk {
                search: unique_target,
                replace: unique_repl,
            }],
            false,
            Global,
        )
        .expect("validate succeeds");
        prop_assert_eq!(validated.receipt.pre_image_digest, expected_digest);

        let mut lease = LeaseState::new(WorkItemId(1));
        let guard = lease.claim_lease(WorkerId(1), 0).expect("lease");
        let mut gate = PolicyGate::new();
        gate.register(Box::new(AllowAll));
        let GateDecision::Cleared { proof: p_apply, .. } = gate.evaluate(ResolvedArgs {
            tool_name: String::from("patch_apply"),
            call_id: String::from("1"),
            canonical_json: String::from("{}"),
        }) else {
            panic!("expected cleared");
        };
        let (post_digest, inverse) =
            patch::apply(&mut tools, validated, guard.proof(), p_apply).expect("apply succeeds");
        prop_assert_ne!(post_digest, expected_digest);

        let GateDecision::Cleared { proof: p_roll, .. } = gate.evaluate(ResolvedArgs {
            tool_name: String::from("patch_rollback"),
            call_id: String::from("2"),
            canonical_json: String::from("{}"),
        }) else {
            panic!("expected cleared");
        };
        let restored = patch::rollback(&mut tools, &inverse, guard.proof(), p_roll, Global)
            .expect("rollback succeeds");
        prop_assert_eq!(restored, expected_digest);
        prop_assert_eq!(tools.fs().raw_file("src/mod.rs"), Some(original.as_bytes()));
    }

    #[test]
    fn prop_pikevm_regex_matches_aho_corasick_literals(
        doc_lines in prop::collection::vec("[a-zA-Z0-9_ ]{0,40}", 1..=25),
        needle in "[a-zA-Z0-9_]{2,8}",
    ) {
        let content = format!("{}\n", doc_lines.join("\n"));
        let mut fs = FakeConfinedFs::new();
        fs.insert_file("lib.txt", content.as_bytes().to_vec());
        let tools = WorkspaceTools::new(fs);
        let opts = SearchOptions::default();

        let lit_hits = search::literals(&tools, &[&needle], false, &opts).expect("literals ok");
        let re_hits = search::regex(&tools, &needle, &opts).expect("regex ok");
        prop_assert_eq!(re_hits, lit_hits);
    }
}
