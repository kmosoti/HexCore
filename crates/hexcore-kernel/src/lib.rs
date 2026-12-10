#![no_std]
#![forbid(unsafe_code)]
#![deny(clippy::disallowed_methods, clippy::disallowed_types)]

//! Pure Sans-I/O kernel for HexCore.
//!
//! Compiles with `#![no_std]` plus `alloc`, `#![forbid(unsafe_code)]`, and zero
//! workspace or external dependencies. Ambient I/O paths (clocks, filesystem,
//! sockets, processes, environment variables, randomness, stdout/stderr) are
//! structurally absent and additionally denied via `clippy.toml`.

extern crate alloc;

pub mod agenda;
pub mod context;
pub mod epistemic;
pub mod json;
pub mod lease;
pub mod ledger;
pub mod step;
pub mod telemetry;
