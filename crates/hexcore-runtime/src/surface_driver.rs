//! Interactive multi-turn surface controller bridging [`SubmissionPort`] and
//! [`EventStreamPort`] (`BoundedSurfaceQueue`) to [`PersistentSession`] on a
//! synchronous worker thread (zero `tokio` dependency).
//!
//! Time complexity: `O(1)` per submission enqueue/dequeue and event push.
//! Space complexity: `O(Q_sub + Q_evt)` bounded by queue capacities.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use hexcore_kernel::ledger::{ToolCallId, TurnId, TurnStatus, WorkItemId};
use hexcore_ports::containment::OsSandboxPort;
use hexcore_ports::model::ModelStreamDelta;
use hexcore_ports::surface::{
    BoundedSurfaceQueue, DeltaBatch, EventStreamPort, InboxLane, QueueDepth, StreamError,
    Submission, SubmissionError, SubmissionKind, SubmissionPort, SubmissionReceipt, SurfaceEvent,
    SurfaceSnapshot,
};
use hexcore_ports::telemetry::TelemetryPort;
use hexcore_sandbox::LinuxOsSandbox;

use crate::session::{ModelRouter, PersistentSession, SessionConfig};

/// Thread-safe handle over [`BoundedSurfaceQueue`] implementing both
/// [`SubmissionPort`] and [`EventStreamPort`] for driving surfaces (TUI, RPC, tests).
#[derive(Clone, Debug)]
pub struct SurfaceChannel {
    work_item_id: WorkItemId,
    inner: Arc<(Mutex<BoundedSurfaceQueue>, Condvar)>,
    shutdown: Arc<AtomicBool>,
    abort_requested: Arc<AtomicBool>,
}

impl SurfaceChannel {
    /// Creates a bounded surface channel for `work_item_id` (`O(1)`).
    #[must_use]
    pub fn new(work_item_id: WorkItemId, sub_capacity: usize, evt_capacity: usize) -> Self {
        Self {
            work_item_id,
            inner: Arc::new((
                Mutex::new(BoundedSurfaceQueue::new(
                    work_item_id,
                    sub_capacity,
                    evt_capacity,
                )),
                Condvar::new(),
            )),
            shutdown: Arc::new(AtomicBool::new(false)),
            abort_requested: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Returns the `WorkItemId` bound to this channel (`O(1)`).
    #[must_use]
    pub const fn work_item_id(&self) -> WorkItemId {
        self.work_item_id
    }

    /// Signals the background runtime worker to exit cleanly (`O(1)`).
    pub fn request_shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        self.abort_requested.store(true, Ordering::SeqCst);
        self.inner.1.notify_all();
    }

    /// Returns an RAII guard that calls [`Self::request_shutdown`] on drop,
    /// preventing `thread::scope` deadlocks if the UI thread unwinds (`O(1)`).
    #[must_use]
    pub const fn shutdown_guard(&self) -> SurfaceShutdownGuard<'_> {
        SurfaceShutdownGuard { channel: self }
    }

    /// Returns `true` once shutdown has been requested (`O(1)`).
    #[must_use]
    pub fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::SeqCst)
    }

    /// Returns and clears any pending mid-turn abort signal (`O(1)`).
    #[must_use]
    pub fn take_abort(&self) -> bool {
        self.abort_requested.swap(false, Ordering::SeqCst)
    }

    /// Pushes a sequenced [`SurfaceEvent`] to consumers (`O(1)`).
    pub fn push_event(&self, payload: SurfaceEvent) -> u64 {
        let (lock, cvar) = &*self.inner;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        let seq = q.push_event(payload);
        cvar.notify_all();
        seq
    }

    /// Updates observed turn status and active turn ID (`O(1)`).
    pub fn set_turn_state(&self, status: TurnStatus, active_turn: Option<TurnId>) {
        let (lock, _) = &*self.inner;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        let ledger = hexcore_kernel::ledger::SessionLedger::new(self.work_item_id);
        q.sync_from_ledger(status, active_turn, &ledger);
    }

    /// Pops a pending preemptive `Steer` submission if one is queued (`O(1)`).
    #[must_use]
    pub fn pop_steer(&self) -> Option<Submission> {
        let (lock, _) = &*self.inner;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        q.pop_steer()
    }

    /// Blocks until a submission (`Control`, `ImmediateTurn`, or `FollowUp`) arrives or shutdown fires.
    #[must_use]
    pub fn wait_next_submission(&self, poll_interval: Duration) -> Option<Submission> {
        let (lock, cvar) = &*self.inner;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(sub) = q.pop_immediate_or_control().or_else(|| q.pop_followup()) {
                return Some(sub);
            }
            if self.is_shutdown() {
                return None;
            }
            let (guard, _) = cvar
                .wait_timeout(q, poll_interval)
                .unwrap_or_else(|e| e.into_inner());
            q = guard;
        }
    }
}

impl SubmissionPort for SurfaceChannel {
    fn submit(&mut self, submission: Submission) -> Result<SubmissionReceipt, SubmissionError> {
        let is_abort = matches!(submission.kind, SubmissionKind::AbortTurn { .. });
        let (lock, cvar) = &*self.inner;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        let receipt = q.submit(submission)?;
        if is_abort {
            self.abort_requested.store(true, Ordering::SeqCst);
        }
        cvar.notify_all();
        Ok(receipt)
    }

    fn queue_depth(&self, lane: InboxLane) -> QueueDepth {
        let (lock, _) = &*self.inner;
        let q = lock.lock().unwrap_or_else(|e| e.into_inner());
        q.queue_depth(lane)
    }
}

impl EventStreamPort for SurfaceChannel {
    fn snapshot(&self, work_item_id: WorkItemId) -> Result<SurfaceSnapshot, StreamError> {
        let (lock, _) = &*self.inner;
        let q = lock.lock().unwrap_or_else(|e| e.into_inner());
        q.snapshot(work_item_id)
    }

    fn poll_deltas(
        &mut self,
        work_item_id: WorkItemId,
        since_seq: u64,
        max_batch: usize,
    ) -> Result<DeltaBatch, StreamError> {
        let (lock, _) = &*self.inner;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        q.poll_deltas(work_item_id, since_seq, max_batch)
    }
}

/// RAII guard that signals [`SurfaceChannel::request_shutdown`] on drop.
pub struct SurfaceShutdownGuard<'a> {
    channel: &'a SurfaceChannel,
}

impl Drop for SurfaceShutdownGuard<'_> {
    fn drop(&mut self) {
        self.channel.request_shutdown();
    }
}

/// Interactive multi-turn runtime driver consuming [`SurfaceChannel`] submissions
/// and dispatching every turn through [`PersistentSession`] (single-brain invariant).
pub struct InteractiveSurfaceDriver;

impl InteractiveSurfaceDriver {
    /// Runs the blocking interactive loop using the default [`LinuxOsSandbox`]
    /// until `channel.request_shutdown()` is called.
    pub fn run_loop(
        channel: &SurfaceChannel,
        router: &mut ModelRouter<'_>,
        base_cfg: &SessionConfig,
        spent_nusd: &AtomicU64,
        telemetry: &dyn TelemetryPort,
    ) {
        let mut sandbox = LinuxOsSandbox::default();
        Self::run_loop_with_sandbox(
            channel,
            router,
            base_cfg,
            spent_nusd,
            telemetry,
            &mut sandbox,
        );
    }

    /// Runs the blocking interactive loop with an explicit [`OsSandboxPort`]
    /// until `channel.request_shutdown()` is called.
    pub fn run_loop_with_sandbox<S: OsSandboxPort>(
        channel: &SurfaceChannel,
        router: &mut ModelRouter<'_>,
        base_cfg: &SessionConfig,
        spent_nusd: &AtomicU64,
        telemetry: &dyn TelemetryPort,
        sandbox: &mut S,
    ) {
        let mut session = match PersistentSession::open(base_cfg.clone(), router, None) {
            Ok(s) => s,
            Err(err) => {
                channel.push_event(SurfaceEvent::TextDelta {
                    turn_id: TurnId(0),
                    delta: format!("[error] failed to open persistent session: {err}"),
                });
                return;
            }
        };
        let mut turn_counter: u64 = 0;

        while let Some(sub) = channel.wait_next_submission(Duration::from_millis(50)) {
            match sub.kind {
                SubmissionKind::NewTurn { text } | SubmissionKind::FollowUp { text } => {
                    let mut current_prompt = text;
                    loop {
                        turn_counter = turn_counter.saturating_add(1);
                        let turn_id = TurnId(turn_counter);
                        let _ = channel.take_abort();
                        channel.set_turn_state(TurnStatus::Active, Some(turn_id));
                        channel.push_event(SurfaceEvent::TurnStarted { turn_id });

                        let mut aborted = false;
                        let mut tool_seq: u64 = 0;
                        let outcome = session.run_user_turn(
                            &current_prompt,
                            router,
                            spent_nusd,
                            telemetry,
                            None,
                            Some(&mut |delta| {
                                if channel.take_abort() || channel.is_shutdown() {
                                    aborted = true;
                                    return Err(String::from("aborted by user"));
                                }
                                match delta {
                                    ModelStreamDelta::ReasoningDelta(r) => {
                                        channel.push_event(SurfaceEvent::ReasoningDelta {
                                            turn_id,
                                            delta: r.clone(),
                                        });
                                    }
                                    ModelStreamDelta::VisibleTextDelta(v) => {
                                        channel.push_event(SurfaceEvent::TextDelta {
                                            turn_id,
                                            delta: v.clone(),
                                        });
                                    }
                                    ModelStreamDelta::ToolCallFragment { tool_name, .. }
                                        if !tool_name.is_empty() =>
                                    {
                                        tool_seq = tool_seq.saturating_add(1);
                                        channel.push_event(SurfaceEvent::ToolProgress {
                                            tool_call_id: ToolCallId(tool_seq),
                                            preview: format!("tool_call: {tool_name}"),
                                        });
                                    }
                                    ModelStreamDelta::StreamTiming {
                                        stream_ns,
                                        sse_frames,
                                        ..
                                    } if *stream_ns >= 10_000_000_000 => {
                                        channel.push_event(SurfaceEvent::ToolProgress {
                                            tool_call_id: ToolCallId(0),
                                            preview: format!(
                                                "heartbeat: {:.1}s ({sse_frames} frames)",
                                                *stream_ns as f64 / 1_000_000_000.0
                                            ),
                                        });
                                    }
                                    _ => {}
                                }
                                Ok(())
                            }),
                            sandbox,
                        );

                        if let Some(ref err) = outcome.error
                            && !aborted
                        {
                            channel.push_event(SurfaceEvent::TextDelta {
                                turn_id,
                                delta: format!("\n[error] {err}"),
                            });
                        }

                        let final_status = if aborted {
                            TurnStatus::Interrupted
                        } else {
                            TurnStatus::Sealed
                        };
                        channel.set_turn_state(final_status, None);
                        channel.push_event(SurfaceEvent::TurnFinished {
                            turn_id,
                            status: final_status,
                        });

                        if !aborted
                            && !channel.is_shutdown()
                            && let Some(steer_sub) = channel.pop_steer()
                            && let SubmissionKind::Steer { text: steer_text } = steer_sub.kind
                        {
                            current_prompt = steer_text;
                            continue;
                        }
                        break;
                    }
                }
                SubmissionKind::AbortTurn { turn_id } => {
                    channel.set_turn_state(TurnStatus::Interrupted, None);
                    channel.push_event(SurfaceEvent::TurnFinished {
                        turn_id,
                        status: TurnStatus::Interrupted,
                    });
                }
                SubmissionKind::ResolvePark { turn_id, .. } => {
                    channel.set_turn_state(TurnStatus::Sealed, None);
                    channel.push_event(SurfaceEvent::TurnFinished {
                        turn_id,
                        status: TurnStatus::Sealed,
                    });
                }
                SubmissionKind::Steer { .. } | SubmissionKind::ForkSession { .. } => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::thread;

    use hexcore_kernel::ledger::RequestId;
    use hexcore_ports::telemetry::NoopTelemetryPort;
    use llm_fake::FakeLlmAdapter;

    use super::*;

    #[test]
    fn interactive_surface_driver_runs_multi_turn_and_emits_sequenced_events() {
        let work_item = WorkItemId(42);
        let channel = SurfaceChannel::new(work_item, 16, 128);
        let mut client = channel.clone();

        let cfg = SessionConfig::new(
            "tui-test",
            "You are HexCore.",
            "",
            "fake",
            "fake-model",
            4,
            128,
            BTreeMap::new(),
            false,
            true,
        );
        let spent = AtomicU64::new(0);
        let telemetry = NoopTelemetryPort;

        thread::scope(|scope| {
            let _shutdown = channel.shutdown_guard();
            let worker_chan = channel.clone();
            scope.spawn(move || {
                let mut fake = FakeLlmAdapter::new(16);
                fake.push_script(llm_fake::FakeTurnScript::text("echoed: hello turn one"));
                fake.push_script(llm_fake::FakeTurnScript::text("echoed: follow up turn two"));
                let mut router = ModelRouter::new(&mut fake);
                InteractiveSurfaceDriver::run_loop(
                    &worker_chan,
                    &mut router,
                    &cfg,
                    &spent,
                    &telemetry,
                );
            });

            // Turn 1
            client
                .submit(Submission {
                    request_id: RequestId(1),
                    work_item_id: work_item,
                    kind: SubmissionKind::NewTurn {
                        text: String::from("hello turn one"),
                    },
                })
                .expect("submit turn 1");

            let mut cursor = 0u64;
            let mut finished_turns = 0u32;
            let mut saw_text = String::new();
            for _ in 0..100 {
                if let Ok(DeltaBatch::Events { events, head_seq }) =
                    client.poll_deltas(work_item, cursor, 32)
                {
                    cursor = head_seq;
                    for ev in events {
                        match ev.payload {
                            SurfaceEvent::TextDelta { delta, .. } => saw_text.push_str(&delta),
                            SurfaceEvent::TurnFinished { .. } => finished_turns += 1,
                            _ => {}
                        }
                    }
                    if finished_turns >= 1 {
                        break;
                    }
                }
                thread::sleep(Duration::from_millis(10));
            }
            assert_eq!(finished_turns, 1);
            assert!(saw_text.contains("hello turn one"));

            // Turn 2 (carries Turn 1 history!)
            client
                .submit(Submission {
                    request_id: RequestId(2),
                    work_item_id: work_item,
                    kind: SubmissionKind::NewTurn {
                        text: String::from("follow up turn two"),
                    },
                })
                .expect("submit turn 2");

            saw_text.clear();
            for _ in 0..100 {
                if let Ok(DeltaBatch::Events { events, head_seq }) =
                    client.poll_deltas(work_item, cursor, 32)
                {
                    cursor = head_seq;
                    for ev in events {
                        match ev.payload {
                            SurfaceEvent::TextDelta { delta, .. } => saw_text.push_str(&delta),
                            SurfaceEvent::TurnFinished { .. } => finished_turns += 1,
                            _ => {}
                        }
                    }
                    if finished_turns >= 2 {
                        break;
                    }
                }
                thread::sleep(Duration::from_millis(10));
            }
            assert_eq!(finished_turns, 2);
            assert!(
                saw_text.contains("echoed: follow up turn two"),
                "expected turn 2 text, got: {saw_text:?}"
            );
        });
    }
}
