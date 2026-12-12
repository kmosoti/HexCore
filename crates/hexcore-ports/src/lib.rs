#![forbid(unsafe_code)]

//! Hexagonal driving and driven ports and Tripartite Capability Seams.
//!
//! `hexcore-ports` enforces `#![forbid(unsafe_code)]` and depends solely on
//! `hexcore-kernel`.

extern crate alloc;

pub use hexcore_kernel::json;

pub mod blackboard;
pub mod compaction;
pub mod containment;
pub mod intervention;
pub mod ledger_store;
pub mod model;
pub mod seam;
pub mod surface;
pub mod telemetry;
pub mod topology;
pub mod verification;
pub mod world_model;
