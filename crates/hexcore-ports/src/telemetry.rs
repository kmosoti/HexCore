//! Driven telemetry port separating pure kernel classifications and port
//! contracts from runtime sinks (FabricO11y Spindle, in-memory fakes).

use alloc::string::String;
use alloc::vec::Vec;
use hexcore_kernel::telemetry::{HarnessInefficiencyClass, ModelInefficiencyClass, TokenBreakdown};

/// Non-blocking custody and backpressure receipt returned by a telemetry sink.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CustodyReceipt {
    pub accepted: bool,
    pub sequence_id: u64,
    pub queue_wait_ns: u64,
    pub dropped_backpressure: bool,
    pub error: Option<String>,
}

/// Complete telemetry observation for a single grounded tool invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolObservation {
    pub correlation_id: String,
    pub run_id: String,
    pub work_item_id: String,
    pub turn_index: u32,
    pub call_index: u32,
    pub tool_name: String,
    pub arguments_json: String,
    pub ok: bool,
    pub policy_denied: bool,
    pub duration_ns: u64,
    pub result_bytes: usize,
    pub error_code: Option<String>,
}

/// Complete telemetry observation for a single model turn inside a session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnObservation {
    pub correlation_id: String,
    pub run_id: String,
    pub work_item_id: String,
    pub provider: String,
    pub model: String,
    pub service_tier: String,
    pub turn_index: u32,
    pub step_phase: String,
    pub prefix_digest: u64,
    pub prefix_digest_changed: bool,
    pub tokens: TokenBreakdown,
    pub ttft_ns: u64,
    pub stream_ns: u64,
    pub sse_frames: u32,
    pub capacity_retries: u32,
    pub visible_output_chars: usize,
    pub reasoning_chars: usize,
    pub reasoning_preserved_in_payload: bool,
    pub tool_calls_emitted: u32,
    pub stop_reason: String,
    pub model_inefficiencies: Vec<ModelInefficiencyClass>,
    pub harness_inefficiencies: Vec<HarnessInefficiencyClass>,
}

/// Session-level telemetry aggregate emitted once per completed work item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionObservation {
    pub correlation_id: String,
    pub run_id: String,
    pub work_item_id: String,
    pub source_ref: Option<String>,
    pub domain: String,
    pub provider: String,
    pub model: String,
    pub ok: bool,
    pub turns: u32,
    pub tool_calls: u32,
    pub duration_ns: u64,
    pub tokens: TokenBreakdown,
    pub verified_citations: u32,
    pub invalid_citations: u32,
    pub cost_micro_usd: u64,
    pub model_inefficiencies: Vec<ModelInefficiencyClass>,
    pub harness_inefficiencies: Vec<HarnessInefficiencyClass>,
    pub error: Option<String>,
}

/// Driven port through which runtime loops emit lossless turn, tool, and
/// session telemetry without coupling to wire protocols or local sockets.
pub trait TelemetryPort: Send + Sync {
    fn record_turn(&self, obs: &TurnObservation) -> CustodyReceipt;
    fn record_tool(&self, obs: &ToolObservation) -> CustodyReceipt;
    fn record_session(&self, obs: &SessionObservation) -> CustodyReceipt;
    fn flush(&self) -> Result<u64, String>;
}

/// Deterministic no-op telemetry sink used when observability export is disabled.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopTelemetryPort;

impl TelemetryPort for NoopTelemetryPort {
    fn record_turn(&self, _obs: &TurnObservation) -> CustodyReceipt {
        CustodyReceipt {
            accepted: true,
            ..CustodyReceipt::default()
        }
    }

    fn record_tool(&self, _obs: &ToolObservation) -> CustodyReceipt {
        CustodyReceipt {
            accepted: true,
            ..CustodyReceipt::default()
        }
    }

    fn record_session(&self, _obs: &SessionObservation) -> CustodyReceipt {
        CustodyReceipt {
            accepted: true,
            ..CustodyReceipt::default()
        }
    }

    fn flush(&self) -> Result<u64, String> {
        Ok(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noop_telemetry_accepts_and_flushes_zero() {
        let sink = NoopTelemetryPort;
        let receipt = sink.record_tool(&ToolObservation {
            correlation_id: String::from("c1"),
            run_id: String::from("r1"),
            work_item_id: String::from("w1"),
            turn_index: 0,
            call_index: 0,
            tool_name: String::from("read_file_slice"),
            arguments_json: String::from("{}"),
            ok: true,
            policy_denied: false,
            duration_ns: 100,
            result_bytes: 32,
            error_code: None,
        });
        assert!(receipt.accepted);
        assert_eq!(sink.flush(), Ok(0));
    }
}
