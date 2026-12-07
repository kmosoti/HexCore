use core::alloc::{Allocator, Layout};

use hexcore_arena::{ArenaError, StepArena};
use proptest::prelude::*;
use proptest::test_runner::Config as PropConfig;

proptest! {
    #![proptest_config(PropConfig {
        failure_persistence: None,
        cases: 64,
        ..PropConfig::default()
    })]

    #[test]
    fn prop_step_arena_alignment_bounds_and_reset_safety(
        ops in prop::collection::vec((1usize..=2048usize, 0u32..=6u32), 1..=20)
    ) {
        let mut arena = StepArena::new(64 * 1024, true).expect("arena init");
        let mut live = Vec::new();
        for (size, align_pow) in ops {
            let align = 1usize << align_pow;
            let layout = Layout::from_size_align(size, align).expect("valid layout");
            let ptr = arena.allocate(layout).expect("within 64 KiB quota");
            prop_assert_eq!(ptr.cast::<u8>().as_ptr() as usize % align, 0);
            prop_assert!(arena.used_bytes() <= arena.quota_bytes());
            live.push((ptr.cast::<u8>(), layout));
        }
        prop_assert!(matches!(
            arena.reset(),
            Err(ArenaError::LiveAllocationsRemaining(n)) if n == live.len()
        ));
        for (ptr, layout) in live {
            // SAFETY: `ptr` and `layout` match the preceding `arena.allocate(layout)` call.
            #[allow(unsafe_code)]
            unsafe {
                arena.deallocate(ptr, layout);
            }
        }
        let stats = arena.reset().expect("reset succeeds once live == 0");
        prop_assert_eq!(arena.used_bytes(), 0);
        prop_assert!(stats.peak_bytes <= arena.quota_bytes());
    }
}
