#![forbid(unsafe_code)]

//! Hexagonal driving and driven ports and Tripartite Capability Seams.
//!
//! `hexcore-ports` enforces `#![forbid(unsafe_code)]` and depends solely on
//! `hexcore-kernel`.

extern crate alloc;

pub mod compaction;
pub mod containment;
pub mod intervention;
pub mod model;
pub mod seam;
pub mod surface;
pub mod telemetry;
pub mod topology;
pub mod verification;

use hexcore_kernel::KernelBoundary;

/// Marker type binding the ports ring to the pure `hexcore-kernel` boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PortsBoundary {
    kernel: KernelBoundary,
}

impl PortsBoundary {
    /// Constructs a `PortsBoundary` anchored to `hexcore-kernel`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            kernel: KernelBoundary::new(),
        }
    }

    /// Returns the underlying `KernelBoundary`.
    #[must_use]
    pub const fn kernel(&self) -> KernelBoundary {
        self.kernel
    }
}

impl Default for PortsBoundary {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::PortsBoundary;

    #[test]
    fn ports_boundary_links_kernel() {
        let ports = PortsBoundary::default();
        assert!(ports.kernel().empty_buffer().is_empty());
    }
}
