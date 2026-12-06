//! Composition-root library wiring adapters, ports, and the `hexcore-kernel`.

pub mod experiment;
pub mod farm;

use hexcore_kernel::KernelBoundary;
use hexcore_ports::PortsBoundary;

/// Minimal runtime descriptor verifying inward linkage across kernel and ports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeConfig {
    kernel: KernelBoundary,
    ports: PortsBoundary,
}

impl RuntimeConfig {
    /// Constructs a default runtime configuration.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            kernel: KernelBoundary::new(),
            ports: PortsBoundary::new(),
        }
    }

    /// Returns the kernel boundary marker.
    #[must_use]
    pub const fn kernel(&self) -> KernelBoundary {
        self.kernel
    }

    /// Returns the ports boundary marker.
    #[must_use]
    pub const fn ports(&self) -> PortsBoundary {
        self.ports
    }
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::RuntimeConfig;

    #[test]
    fn runtime_config_wires_ports_and_kernel() {
        let cfg = RuntimeConfig::default();
        assert_eq!(cfg.kernel(), cfg.ports().kernel());
    }
}
