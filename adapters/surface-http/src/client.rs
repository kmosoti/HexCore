#![forbid(unsafe_code)]

//! Remote [`UnixSurfaceClient`] implementing [`SubmissionPort`] and [`EventStreamPort`]
//! directly over the `0600` local Unix Domain Socket.
//!
//! Zero duplicated client types: `hexcore tui --attach` and `hexcore run --attach`
//! pass `UnixSurfaceClient` directly wherever `SubmissionPort` / `EventStreamPort`
//! are expected.
//!
//! Time complexity: `O(|B|)` JSON frame write/read per RPC call.
//! Space complexity: `O(|B|)` single response line buffer.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use hexcore_kernel::json::{Json, push_json_escaped};
use hexcore_ports::surface::{
    DeltaBatch, EventStreamPort, InboxLane, QueueDepth, StreamError, Submission, SubmissionError,
    SubmissionPort, SubmissionReceipt, SurfaceSnapshot, WorkItemId, wire,
};

/// Client adapter implementing [`SubmissionPort`] and [`EventStreamPort`] over a Unix Domain Socket.
#[derive(Clone, Debug)]
pub struct UnixSurfaceClient {
    socket_path: PathBuf,
}

impl UnixSurfaceClient {
    /// Creates a client bound to `socket_path` (`O(1)`).
    #[must_use]
    pub fn new(socket_path: impl AsRef<Path>) -> Self {
        Self {
            socket_path: socket_path.as_ref().to_path_buf(),
        }
    }

    /// Probes whether the resident daemon socket is reachable (`O(1)`).
    #[must_use]
    pub fn is_reachable(&self) -> bool {
        UnixStream::connect(&self.socket_path).is_ok()
    }

    /// Requests a fresh 6-digit LAN pairing code from the running daemon (`O(1)`).
    pub fn request_pair_code(&self) -> Result<String, String> {
        let raw = self.rpc_line("{\"op\":\"mint_pair\"}")?;
        let doc = Json::parse(&raw)?;
        doc.field("code")
            .and_then(Json::as_str)
            .map(str::to_owned)
            .ok_or_else(|| format!("daemon mint_pair failed: {raw}"))
    }

    fn rpc_line(&self, req_json: &str) -> Result<String, String> {
        let mut stream = UnixStream::connect(&self.socket_path).map_err(|e| {
            format!(
                "failed to connect to daemon socket {}: {e}",
                self.socket_path.display()
            )
        })?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
        stream
            .write_all(req_json.as_bytes())
            .and_then(|()| stream.write_all(b"\n"))
            .and_then(|()| stream.flush())
            .map_err(|e| format!("UDS write error: {e}"))?;

        let mut reader = BufReader::new(stream);
        let mut resp = String::new();
        reader
            .read_line(&mut resp)
            .map_err(|e| format!("UDS read error: {e}"))?;
        Ok(resp.trim().to_owned())
    }
}

impl SubmissionPort for UnixSurfaceClient {
    fn submit(&mut self, submission: Submission) -> Result<SubmissionReceipt, SubmissionError> {
        let sub_json = wire::encode_submission(&submission);
        let mut req = String::with_capacity(sub_json.len() + 48);
        req.push_str("{\"op\":\"submit\",\"submission_json\":");
        push_json_escaped(&mut req, &sub_json);
        req.push('}');

        let resp = self.rpc_line(&req).map_err(SubmissionError::Transport)?;
        let doc = Json::parse(&resp).map_err(SubmissionError::Transport)?;
        if doc.field("ok").and_then(Json::as_bool) == Some(true) {
            wire::decode_receipt(&resp).map_err(SubmissionError::Transport)
        } else {
            Err(wire::decode_submission_error(&resp).unwrap_or(SubmissionError::Transport(resp)))
        }
    }

    fn queue_depth(&self, _lane: InboxLane) -> QueueDepth {
        QueueDepth {
            len: 0,
            capacity: 32,
        }
    }
}

impl EventStreamPort for UnixSurfaceClient {
    fn snapshot(&self, work_item_id: WorkItemId) -> Result<SurfaceSnapshot, StreamError> {
        let req = format!(
            "{{\"op\":\"snapshot\",\"work_item_id\":\"{}\"}}",
            work_item_id.0
        );
        let resp = self.rpc_line(&req).map_err(StreamError::Transport)?;
        wire::decode_snapshot(&resp).map_err(StreamError::Transport)
    }

    fn poll_deltas(
        &mut self,
        work_item_id: WorkItemId,
        since_seq: u64,
        max_batch: usize,
    ) -> Result<DeltaBatch, StreamError> {
        let req = format!(
            "{{\"op\":\"poll_deltas\",\"work_item_id\":\"{}\",\"since_seq\":{since_seq},\"max_batch\":{max_batch}}}",
            work_item_id.0
        );
        let resp = self.rpc_line(&req).map_err(StreamError::Transport)?;
        wire::decode_delta_batch(&resp).map_err(StreamError::Transport)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::sync::{Arc, Mutex};

    use hexcore_ports::surface::{
        BoundedSurfaceQueue, InboxLane, QueueDepth, RequestId, SubmissionKind, SurfaceEvent, TurnId,
    };

    use super::*;
    use crate::auth::PairingAuth;
    use crate::server::{StaticWebAsset, SurfaceDaemonConfig, SurfaceDaemonHandle};

    #[derive(Clone)]
    struct SharedQueueHandle(Arc<Mutex<BoundedSurfaceQueue>>);

    impl SubmissionPort for SharedQueueHandle {
        fn submit(&mut self, submission: Submission) -> Result<SubmissionReceipt, SubmissionError> {
            self.0.lock().unwrap().submit(submission)
        }

        fn queue_depth(&self, lane: InboxLane) -> QueueDepth {
            self.0.lock().unwrap().queue_depth(lane)
        }
    }

    impl EventStreamPort for SharedQueueHandle {
        fn snapshot(&self, work_item_id: WorkItemId) -> Result<SurfaceSnapshot, StreamError> {
            self.0.lock().unwrap().snapshot(work_item_id)
        }

        fn poll_deltas(
            &mut self,
            work_item_id: WorkItemId,
            since_seq: u64,
            max_batch: usize,
        ) -> Result<DeltaBatch, StreamError> {
            self.0
                .lock()
                .unwrap()
                .poll_deltas(work_item_id, since_seq, max_batch)
        }
    }

    #[test]
    fn uds_client_and_http_pairing_endpoints_round_trip_over_live_daemon() {
        let wid = WorkItemId(1);
        let shared = SharedQueueHandle(Arc::new(Mutex::new(BoundedSurfaceQueue::new(wid, 8, 32))));
        shared
            .0
            .lock()
            .unwrap()
            .push_event(SurfaceEvent::TextDelta {
                turn_id: TurnId(1),
                delta: String::from("hello over daemon wire"),
            });

        let sock_path =
            std::env::temp_dir().join(format!("hexcore-uds-test-{}.sock", std::process::id()));
        let auth = Arc::new(PairingAuth::new([0x99; 32], true));
        let mut assets = BTreeMap::new();
        assets.insert(
            String::from("/tokens.css"),
            StaticWebAsset {
                content_type: String::from("text/css"),
                body: b":root{}".to_vec(),
            },
        );

        let mut daemon = SurfaceDaemonHandle::start(
            SurfaceDaemonConfig {
                unix_socket_path: Some(sock_path.clone()),
                tcp_bind_addr: Some(String::from("127.0.0.1:0")),
                auth: Arc::clone(&auth),
                static_assets: assets,
                render_index_html: Arc::new(|| String::from("<html>HexCore</html>")),
            },
            shared.clone(),
        )
        .expect("daemon start");

        // 1. UnixSurfaceClient implements SubmissionPort + EventStreamPort seamlessly
        let mut uds = UnixSurfaceClient::new(&sock_path);
        assert!(uds.is_reachable());
        let receipt = uds
            .submit(Submission {
                request_id: RequestId(77),
                work_item_id: wid,
                kind: SubmissionKind::new_turn("from attached tui"),
            })
            .expect("UDS submit");
        assert_eq!(receipt.lane, InboxLane::ImmediateTurn);

        let batch = uds.poll_deltas(wid, 0, 16).expect("UDS poll_deltas");
        assert!(matches!(batch, DeltaBatch::Events { ref events, .. } if events.len() == 1));

        // 2. Mint 6-digit pairing code over UDS, verify HTTP 401 without token & 303 + 200 with pairing!
        let code = uds.request_pair_code().expect("mint_pair_code");
        let tcp_addr = daemon.endpoints().tcp_addr.expect("bound tcp");

        let mut unauth = TcpStream::connect(tcp_addr).unwrap();
        unauth
            .write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .unwrap();
        let mut unauth_resp = String::new();
        unauth.read_to_string(&mut unauth_resp).unwrap();
        assert!(unauth_resp.starts_with("HTTP/1.1 401"));

        let mut pair_conn = TcpStream::connect(tcp_addr).unwrap();
        write!(
            pair_conn,
            "GET /pair?code={code} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
        let mut pair_resp = String::new();
        pair_conn.read_to_string(&mut pair_resp).unwrap();
        assert!(pair_resp.starts_with("HTTP/1.1 303"));
        let cookie_tok = pair_resp
            .lines()
            .find_map(|l| l.strip_prefix("Set-Cookie: hx_session="))
            .and_then(|v| v.split(';').next())
            .expect("hx_session cookie")
            .to_owned();

        let mut authed = TcpStream::connect(tcp_addr).unwrap();
        write!(
            authed,
            "GET / HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {cookie_tok}\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
        let mut authed_resp = String::new();
        authed.read_to_string(&mut authed_resp).unwrap();
        assert!(authed_resp.starts_with("HTTP/1.1 200 OK"));
        assert!(authed_resp.contains("<html>HexCore</html>"));

        daemon.shutdown();
    }
    fn raw_http(addr: std::net::SocketAddr, request: &str) -> String {
        let mut conn = TcpStream::connect(addr).unwrap();
        let _ = conn.write_all(request.as_bytes());
        let mut resp = String::new();
        let _ = conn.read_to_string(&mut resp);
        resp
    }

    #[test]
    fn tokenless_loopback_daemon_refuses_foreign_host_cross_origin_and_oversized_requests() {
        let wid = WorkItemId(1);
        let shared = SharedQueueHandle(Arc::new(Mutex::new(BoundedSurfaceQueue::new(wid, 8, 32))));
        let sock_path =
            std::env::temp_dir().join(format!("hexcore-csrf-test-{}.sock", std::process::id()));
        let mut daemon = SurfaceDaemonHandle::start(
            SurfaceDaemonConfig {
                unix_socket_path: Some(sock_path),
                tcp_bind_addr: Some(String::from("127.0.0.1:0")),
                auth: Arc::new(PairingAuth::new([0x55; 32], false)),
                static_assets: BTreeMap::new(),
                render_index_html: Arc::new(|| String::from("<html>HexCore</html>")),
            },
            shared,
        )
        .expect("daemon start");
        let addr = daemon.endpoints().tcp_addr.expect("bound tcp");

        let ok = raw_http(addr, &format!("GET / HTTP/1.1\r\nHost: {addr}\r\n\r\n"));
        assert!(ok.starts_with("HTTP/1.1 200"), "{ok}");

        // DNS rebinding: attacker-controlled hostname resolving to 127.0.0.1.
        let rebind = raw_http(addr, "GET / HTTP/1.1\r\nHost: evil.example\r\n\r\n");
        assert!(rebind.starts_with("HTTP/1.1 403"), "{rebind}");

        // CSRF: cross-origin "simple" POST from a web page to the loopback daemon.
        let csrf = raw_http(
            addr,
            &format!(
                "POST /api/v1/submit HTTP/1.1\r\nHost: {addr}\r\nOrigin: https://evil.example\r\nContent-Length: 2\r\n\r\n{{}}"
            ),
        );
        assert!(csrf.starts_with("HTTP/1.1 403"), "{csrf}");

        let big = raw_http(
            addr,
            &format!(
                "POST /api/v1/submit HTTP/1.1\r\nHost: {addr}\r\nContent-Length: 999999999\r\n\r\n"
            ),
        );
        assert!(big.starts_with("HTTP/1.1 413"), "{big}");

        // Unbounded request line must drop the connection without a response.
        let long = raw_http(
            addr,
            &format!("GET /{} HTTP/1.1\r\n\r\n", "a".repeat(64 * 1024)),
        );
        assert!(long.is_empty(), "{long}");

        daemon.shutdown();
    }
}
