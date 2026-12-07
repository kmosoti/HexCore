//! Composition-root library wiring adapters, ports, and `hexcore-kernel`.
//!
//! Every CLI and batch workflow executes through this crate over `CoreState` and
//! `SessionLedger` so outer surfaces never maintain parallel conversation state
//! or invoke `ModelStreamPort::stream` outside the kernel lifecycle.

pub mod experiment;
pub mod farm;
pub mod session;

pub use session::{PromptSessionRequest, run_prompt_session};
