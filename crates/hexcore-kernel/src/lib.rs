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

pub mod context;
pub mod lease;
pub mod ledger;
pub mod step;
pub mod telemetry;

use alloc::vec::Vec;

/// Marker type certifying pure-kernel boundary membership.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelBoundary {
    _private: (),
}

impl KernelBoundary {
    /// Returns the canonical kernel boundary marker.
    #[must_use]
    pub const fn new() -> Self {
        Self { _private: () }
    }

    /// Allocates an empty vector using `alloc` to prove `#![no_std]` + `alloc` linkage.
    #[must_use]
    pub fn empty_buffer(&self) -> Vec<u8> {
        Vec::new()
    }
}

impl Default for KernelBoundary {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::KernelBoundary;

    #[test]
    fn kernel_boundary_allocates_empty_buffer() {
        let boundary = KernelBoundary::default();
        assert!(boundary.empty_buffer().is_empty());
    }
}
