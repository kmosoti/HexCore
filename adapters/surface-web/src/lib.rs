#![forbid(unsafe_code)]

//! Secure, zero-`tokio`, mobile-first HTTP + SSE driving surface adapter
//! (`hexcore serve`) speaking strictly to [`SubmissionPort`] and
//! [`EventStreamPort`].
//!
//! Zero direct dependencies on `hexcore-kernel`, `hexcore-runtime`, sibling
//! adapters (`adapters/*`), or async runtimes: preserves HexCore's inward-only
//! hexagonal graph and single-brain runtime ownership.
//!
//! Security posture (fail-closed):
//! - Binds loopback (`127.0.0.1`) by default; non-loopback requires explicit opt-in.
//! - Designed to sit behind Tailscale Serve HTTPS (`tailscale serve --https=443`)
//!   with zero open firewall ports.
//! - 256-bit OS CSPRNG per-session token verified in constant time.
//! - Enforces Fetch Metadata (`Sec-Fetch-Site`) before auth on `/api/*`.
//! - Sets `__Host-hexcore_session` (`HttpOnly; SameSite=Strict; Secure; Path=/`)
//!   when behind HTTPS (`X-Forwarded-Proto: https`) and strict CSP
//!   (`require-trusted-types-for 'script'`, zero `'unsafe-inline'`).
//!
//! Time complexity: `O(B_req)` per HTTP request (`<= 64 KiB` cap), `O(B_batch)` per SSE poll.
//! Space complexity: `O(C_max * B_req)` bounded by `MAX_CONCURRENT_CONNS`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use hexcore_ports::surface::{
    DeltaBatch, EventStreamPort, RequestId, Submission, SubmissionKind, SubmissionPort,
    SurfaceEvent, TurnId, WorkItemId,
};

const INDEX_HTML: &str = include_str!("../assets/index.html");
const APP_CSS: &str = include_str!("../assets/app.css");
const APP_JS: &str = include_str!("../assets/app.js");

const MAX_HEADER_BYTES: usize = 8 * 1024;
const MAX_BODY_BYTES: usize = 64 * 1024;
const MAX_CONCURRENT_CONNS: usize = 16;
const MAX_PIN_ATTEMPTS: usize = 5;

const CSP_HEADER: &str = "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; base-uri 'none'; object-src 'none'; form-action 'self'; frame-ancestors 'none'; require-trusted-types-for 'script'";

/// Static configuration for the secure mobile-first web driving surface.
#[derive(Debug, Clone)]
pub struct WebSurfaceConfig {
    pub bind_addr: SocketAddr,
    pub allow_non_loopback: bool,
    pub work_item_id: u128,
    pub provider_label: String,
    pub model_label: String,
    pub posture_label: String,
    pub show_reasoning: bool,
    pub session_token: String,
    /// Optional 6-digit CSPRNG pairing PIN (rate-limited to `MAX_PIN_ATTEMPTS` tries)
    /// that exchanges for the full 256-bit `HttpOnly` session cookie.
    pub pairing_pin: Option<String>,
    /// Optional Tailscale login (e.g. `user@example.com`) trusted via
    /// `Tailscale-User-Login` strictly when bound to loopback (`127.0.0.1`).
    pub tailscale_user: Option<String>,
}

impl WebSurfaceConfig {
    /// Validates security invariants fail-closed before binding a socket (`O(1)`).
    pub fn validate(&self) -> Result<(), String> {
        if !self.bind_addr.ip().is_loopback() && !self.allow_non_loopback {
            return Err(format!(
                "refusing non-loopback bind `{}` without explicit opt-in; bind 127.0.0.1 and use `tailscale serve --bg --https=8443`",
                self.bind_addr
            ));
        }
        if self.tailscale_user.is_some() && !self.bind_addr.ip().is_loopback() {
            return Err(String::from(
                "refusing `--tailscale-user` on non-loopback bind (proxy identity headers are only trustworthy on 127.0.0.1)",
            ));
        }
        if self.session_token.len() < 32 {
            return Err(String::from(
                "session token must be at least 32 characters (256-bit hex recommended)",
            ));
        }
        Ok(())
    }
}

/// Generates a 6-digit CSPRNG pairing PIN (formatted `NNN-NNN`) from `/dev/urandom`
/// using rejection sampling to avoid modulo bias (`O(1)` expected).
pub fn generate_pairing_pin() -> io::Result<String> {
    let mut f = File::open("/dev/urandom")?;
    let mut buf = [0u8; 4];
    let limit = (u32::MAX / 1_000_000) * 1_000_000;
    loop {
        f.read_exact(&mut buf)?;
        let v = u32::from_be_bytes(buf);
        if v < limit {
            let pin = v % 1_000_000;
            return Ok(format!("{:03}-{:03}", pin / 1_000, pin % 1_000));
        }
    }
}

/// Generates a 256-bit (64 lowercase hex char) cryptographically secure session token
/// from `/dev/urandom`, failing closed if OS entropy is unavailable (`O(1)`).
pub fn generate_session_token() -> io::Result<String> {
    let mut raw = [0u8; 32];
    let mut f = File::open("/dev/urandom")?;
    f.read_exact(&mut raw)?;
    let mut hex = String::with_capacity(64);
    for b in raw {
        hex.push(nibble_to_hex(b >> 4));
        hex.push(nibble_to_hex(b & 0x0f));
    }
    Ok(hex)
}

const fn nibble_to_hex(n: u8) -> char {
    match n {
        0..=9 => (b'0' + n) as char,
        10..=15 => (b'a' + (n - 10)) as char,
        _ => '0',
    }
}

/// Constant-time byte-slice comparison preventing timing side-channels (`O(N)`).
#[must_use]
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

struct SharedSurface<S, E> {
    cfg: WebSurfaceConfig,
    sub: Mutex<S>,
    stream: Mutex<E>,
    next_req_id: AtomicU64,
    active_conns: AtomicUsize,
    failed_pin_attempts: AtomicUsize,
    shutdown: Arc<AtomicBool>,
}

struct ConnGuard<'a> {
    counter: &'a AtomicUsize,
}

impl Drop for ConnGuard<'_> {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Runs the blocking loopback HTTP/1.1 + SSE server until `shutdown` is set to `true`.
///
/// Calls `on_bound(actual_addr)` immediately after `TcpListener::bind` so callers
/// (and tests using port `0`) receive the exact bound address.
pub fn run_web_surface<S, E, F>(
    cfg: WebSurfaceConfig,
    sub: S,
    stream: E,
    shutdown: Arc<AtomicBool>,
    on_bound: F,
) -> Result<(), String>
where
    S: SubmissionPort + Send + 'static,
    E: EventStreamPort + Send + 'static,
    F: FnOnce(SocketAddr),
{
    cfg.validate()?;
    let listener = TcpListener::bind(cfg.bind_addr)
        .map_err(|e| format!("bind {} failed: {e}", cfg.bind_addr))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("set_nonblocking failed: {e}"))?;
    let actual_addr = listener
        .local_addr()
        .map_err(|e| format!("local_addr failed: {e}"))?;
    on_bound(actual_addr);

    let shared = Arc::new(SharedSurface {
        cfg,
        sub: Mutex::new(sub),
        stream: Mutex::new(stream),
        next_req_id: AtomicU64::new(1),
        active_conns: AtomicUsize::new(0),
        failed_pin_attempts: AtomicUsize::new(0),
        shutdown: Arc::clone(&shutdown),
    });

    while !shutdown.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((conn, _peer)) => {
                let prev = shared.active_conns.fetch_add(1, Ordering::AcqRel);
                if prev >= MAX_CONCURRENT_CONNS {
                    shared.active_conns.fetch_sub(1, Ordering::AcqRel);
                    let mut c = conn;
                    let _ = write_response(
                        &mut c,
                        "503 Service Unavailable",
                        "text/plain; charset=utf-8",
                        &[],
                        b"too many concurrent connections",
                    );
                    continue;
                }
                let state = Arc::clone(&shared);
                let _ = thread::Builder::new()
                    .name(String::from("hexcore-web-conn"))
                    .spawn(move || {
                        let _guard = ConnGuard {
                            counter: &state.active_conns,
                        };
                        handle_connection(conn, &state);
                    });
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(25));
            }
            Err(_) => {
                thread::sleep(Duration::from_millis(50));
            }
        }
    }
    Ok(())
}

struct HttpRequest {
    method: String,
    path: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, &'static str> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|_| "clone failed")?);
    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line).map_err(|_| "read failed")?;
    if n == 0 || n > MAX_HEADER_BYTES {
        return Err("invalid request line");
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().ok_or("missing method")?.to_owned();
    let raw_target = parts.next().ok_or("missing target")?;
    let path = raw_target
        .split_once('?')
        .map_or(raw_target, |(p, _)| p)
        .to_owned();

    let mut headers = BTreeMap::new();
    let mut total_bytes = n;
    loop {
        let mut line = String::new();
        let read = reader
            .read_line(&mut line)
            .map_err(|_| "header read failed")?;
        if read == 0 {
            break;
        }
        total_bytes = total_bytes.saturating_add(read);
        if total_bytes > MAX_HEADER_BYTES {
            return Err("headers too large");
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
        }
    }

    let content_len = headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    if content_len > MAX_BODY_BYTES {
        return Err("body too large");
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader
            .read_exact(&mut body)
            .map_err(|_| "incomplete request body")?;
    }

    Ok(HttpRequest {
        method,
        path,
        headers,
        body,
    })
}

fn handle_connection<S, E>(mut conn: TcpStream, state: &SharedSurface<S, E>)
where
    S: SubmissionPort,
    E: EventStreamPort,
{
    let _ = conn.set_nonblocking(false);
    let _ = conn.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = conn.set_write_timeout(Some(Duration::from_secs(10)));

    let req = match read_http_request(&mut conn) {
        Ok(r) => r,
        Err(msg) => {
            let _ = write_response(
                &mut conn,
                "400 Bad Request",
                "text/plain; charset=utf-8",
                &[],
                msg.as_bytes(),
            );
            return;
        }
    };

    // Static same-origin assets (no secret data, strict CSP + nosniff)
    if req.method == "GET" {
        match req.path.as_str() {
            "/" | "/index.html" => {
                let _ = write_response(
                    &mut conn,
                    "200 OK",
                    "text/html; charset=utf-8",
                    &[("Cache-Control", "no-store")],
                    INDEX_HTML.as_bytes(),
                );
                return;
            }
            "/app.css" => {
                let _ = write_response(
                    &mut conn,
                    "200 OK",
                    "text/css; charset=utf-8",
                    &[("Cache-Control", "no-store")],
                    APP_CSS.as_bytes(),
                );
                return;
            }
            "/app.js" => {
                let _ = write_response(
                    &mut conn,
                    "200 OK",
                    "application/javascript; charset=utf-8",
                    &[("Cache-Control", "no-store")],
                    APP_JS.as_bytes(),
                );
                return;
            }
            _ => {}
        }
    }

    // Fetch Metadata isolation BEFORE authentication on all /api/* routes
    if req.path.starts_with("/api/")
        && let Some(site) = req.headers.get("sec-fetch-site")
        && site != "same-origin"
        && site != "none"
    {
        let _ = write_response(
            &mut conn,
            "403 Forbidden",
            "text/plain; charset=utf-8",
            &[],
            b"cross-site API request rejected",
        );
        return;
    }

    let is_https = req
        .headers
        .get("x-forwarded-proto")
        .is_some_and(|v| v.eq_ignore_ascii_case("https"));

    // Unauthenticated endpoints: /api/auth and /api/logout
    if req.method == "POST" && req.path == "/api/auth" {
        let body_str = String::from_utf8_lossy(&req.body);
        let supplied = extract_json_string(&body_str, "token").unwrap_or_default();
        let token_ok = constant_time_eq(supplied.as_bytes(), state.cfg.session_token.as_bytes());
        let mut pin_ok = false;
        if !token_ok {
            if state.failed_pin_attempts.load(Ordering::Acquire) >= MAX_PIN_ATTEMPTS {
                let _ = write_response(
                    &mut conn,
                    "429 Too Many Requests",
                    "text/plain; charset=utf-8",
                    &[],
                    b"pairing PIN locked after too many attempts; restart server or use full token",
                );
                return;
            }
            if let Some(ref expected_pin) = state.cfg.pairing_pin {
                let norm_supplied: String = supplied.chars().filter(char::is_ascii_digit).collect();
                let norm_expected: String =
                    expected_pin.chars().filter(char::is_ascii_digit).collect();
                if !norm_expected.is_empty()
                    && constant_time_eq(norm_supplied.as_bytes(), norm_expected.as_bytes())
                {
                    pin_ok = true;
                } else {
                    state.failed_pin_attempts.fetch_add(1, Ordering::AcqRel);
                }
            }
        }
        if !token_ok && !pin_ok {
            let _ = write_response(
                &mut conn,
                "401 Unauthorized",
                "text/plain; charset=utf-8",
                &[],
                b"invalid pairing PIN or token",
            );
            return;
        }
        let cookie = if is_https {
            format!(
                "__Host-hexcore_session={}; SameSite=Strict; HttpOnly; Secure; Path=/",
                state.cfg.session_token
            )
        } else {
            format!(
                "hexcore_session={}; SameSite=Strict; HttpOnly; Path=/",
                state.cfg.session_token
            )
        };
        let meta = format_meta_json(&state.cfg);
        let _ = write_response(
            &mut conn,
            "200 OK",
            "application/json; charset=utf-8",
            &[("Set-Cookie", &cookie), ("Cache-Control", "no-store")],
            meta.as_bytes(),
        );
        return;
    }

    if req.method == "POST" && req.path == "/api/logout" {
        let _ = write_response(
            &mut conn,
            "200 OK",
            "application/json; charset=utf-8",
            &[
                (
                    "Set-Cookie",
                    "__Host-hexcore_session=; Max-Age=0; SameSite=Strict; HttpOnly; Secure; Path=/",
                ),
                (
                    "Set-Cookie",
                    "hexcore_session=; Max-Age=0; SameSite=Strict; HttpOnly; Path=/",
                ),
                ("Clear-Site-Data", "\"cookies\", \"storage\", \"cache\""),
            ],
            b"{\"ok\":true}",
        );
        return;
    }

    // All remaining /api/* endpoints require valid cookie, Bearer token, or trusted loopback Tailscale identity
    if !is_authenticated(&req, &state.cfg) {
        let _ = write_response(
            &mut conn,
            "401 Unauthorized",
            "text/plain; charset=utf-8",
            &[],
            b"authentication required",
        );
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/api/meta") => {
            let meta = format_meta_json(&state.cfg);
            let _ = write_response(
                &mut conn,
                "200 OK",
                "application/json; charset=utf-8",
                &[("Cache-Control", "no-store")],
                meta.as_bytes(),
            );
        }
        ("POST", "/api/submit") => handle_submit(&mut conn, &req.body, state),
        ("GET", "/api/events") => handle_sse(&mut conn, state),
        _ => {
            let _ = write_response(
                &mut conn,
                "404 Not Found",
                "text/plain; charset=utf-8",
                &[],
                b"not found",
            );
        }
    }
}

fn is_authenticated(req: &HttpRequest, cfg: &WebSurfaceConfig) -> bool {
    if cfg.bind_addr.ip().is_loopback()
        && let Some(ref expected_user) = cfg.tailscale_user
        && let Some(ts_login) = req.headers.get("tailscale-user-login")
        && constant_time_eq(
            ts_login.trim().to_ascii_lowercase().as_bytes(),
            expected_user.trim().to_ascii_lowercase().as_bytes(),
        )
    {
        return true;
    }
    let expected_token = &cfg.session_token;
    if let Some(auth) = req.headers.get("authorization")
        && let Some(bearer) = auth.strip_prefix("Bearer ")
        && constant_time_eq(bearer.trim().as_bytes(), expected_token.as_bytes())
    {
        return true;
    }
    if let Some(cookie_hdr) = req.headers.get("cookie") {
        for part in cookie_hdr.split(';') {
            if let Some((k, v)) = part.trim().split_once('=')
                && matches!(k.trim(), "__Host-hexcore_session" | "hexcore_session")
                && constant_time_eq(v.trim().as_bytes(), expected_token.as_bytes())
            {
                return true;
            }
        }
    }
    false
}

fn handle_submit<S, E>(conn: &mut TcpStream, body: &[u8], state: &SharedSurface<S, E>)
where
    S: SubmissionPort,
    E: EventStreamPort,
{
    let raw = String::from_utf8_lossy(body);
    let kind_str = extract_json_string(&raw, "kind").unwrap_or_default();
    let kind = match kind_str.as_str() {
        "new_turn" => {
            let text = extract_json_string(&raw, "text").unwrap_or_default();
            if text.trim().is_empty() {
                let _ = write_response(
                    conn,
                    "400 Bad Request",
                    "text/plain; charset=utf-8",
                    &[],
                    b"empty prompt",
                );
                return;
            }
            SubmissionKind::NewTurn { text }
        }
        "steer" => {
            let text = extract_json_string(&raw, "text").unwrap_or_default();
            if text.trim().is_empty() {
                let _ = write_response(
                    conn,
                    "400 Bad Request",
                    "text/plain; charset=utf-8",
                    &[],
                    b"empty steer text",
                );
                return;
            }
            SubmissionKind::Steer { text }
        }
        "followup" => {
            let text = extract_json_string(&raw, "text").unwrap_or_default();
            if text.trim().is_empty() {
                let _ = write_response(
                    conn,
                    "400 Bad Request",
                    "text/plain; charset=utf-8",
                    &[],
                    b"empty followup text",
                );
                return;
            }
            SubmissionKind::FollowUp { text }
        }
        "abort" => {
            let turn_id = extract_json_u64(&raw, "turn_id").unwrap_or(0);
            SubmissionKind::AbortTurn {
                turn_id: TurnId(turn_id),
            }
        }
        "resolve_park" => {
            let turn_id = extract_json_u64(&raw, "turn_id").unwrap_or(0);
            let approved = extract_json_bool(&raw, "approved").unwrap_or(false);
            SubmissionKind::ResolvePark {
                turn_id: TurnId(turn_id),
                approved,
                note: None,
            }
        }
        _ => {
            let _ = write_response(
                conn,
                "400 Bad Request",
                "text/plain; charset=utf-8",
                &[],
                b"unsupported submission kind",
            );
            return;
        }
    };

    let req_id = u128::from(state.next_req_id.fetch_add(1, Ordering::Relaxed));
    let submission = Submission {
        request_id: RequestId(req_id),
        work_item_id: WorkItemId(state.cfg.work_item_id),
        kind,
    };
    let result = {
        let mut sub = state.sub.lock().unwrap_or_else(|e| e.into_inner());
        sub.submit(submission)
    };
    match result {
        Ok(receipt) => {
            let payload = format!(
                "{{\"ok\":true,\"request_id\":{},\"accepted_seq\":{}}}",
                receipt.request_id.0, receipt.accepted_seq
            );
            let _ = write_response(
                conn,
                "200 OK",
                "application/json; charset=utf-8",
                &[("Cache-Control", "no-store")],
                payload.as_bytes(),
            );
        }
        Err(err) => {
            let msg = format!("submission rejected: {err:?}");
            let _ = write_response(
                conn,
                "409 Conflict",
                "text/plain; charset=utf-8",
                &[],
                msg.as_bytes(),
            );
        }
    }
}

fn handle_sse<S, E>(conn: &mut TcpStream, state: &SharedSurface<S, E>)
where
    S: SubmissionPort,
    E: EventStreamPort,
{
    let headers = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/event-stream; charset=utf-8\r\n\
         Cache-Control: no-cache, no-store\r\n\
         Connection: keep-alive\r\n\
         X-Accel-Buffering: no\r\n\
         Content-Security-Policy: {CSP_HEADER}\r\n\
         X-Frame-Options: DENY\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Referrer-Policy: no-referrer\r\n\
         Cross-Origin-Resource-Policy: same-origin\r\n\
         Vary: Sec-Fetch-Dest, Sec-Fetch-Mode, Sec-Fetch-Site\r\n\r\n"
    );
    if conn.write_all(headers.as_bytes()).is_err() || conn.flush().is_err() {
        return;
    }

    let wi = WorkItemId(state.cfg.work_item_id);
    let mut cursor = 0u64;
    let mut last_ping = Instant::now();

    while !state.shutdown.load(Ordering::Acquire) {
        let batch = {
            let mut stream = state.stream.lock().unwrap_or_else(|e| e.into_inner());
            stream.poll_deltas(wi, cursor, 32)
        };
        let mut wrote_any = false;
        match batch {
            Ok(DeltaBatch::Events { events, head_seq }) => {
                cursor = head_seq;
                for ev in events {
                    let json = format_surface_event_json(&ev.payload);
                    let frame = format!("id: {}\ndata: {json}\n\n", ev.seq);
                    if conn.write_all(frame.as_bytes()).is_err() {
                        return;
                    }
                    wrote_any = true;
                }
            }
            Ok(DeltaBatch::SnapshotRequired {
                earliest_retained_seq,
                head_seq,
            }) => {
                cursor = head_seq;
                let frame = format!(
                    "data: {{\"type\":\"backpressure\",\"dropped\":{earliest_retained_seq}}}\n\n"
                );
                if conn.write_all(frame.as_bytes()).is_err() {
                    return;
                }
                wrote_any = true;
            }
            Err(_) => {}
        }

        if wrote_any {
            if conn.flush().is_err() {
                return;
            }
            last_ping = Instant::now();
        } else if last_ping.elapsed() >= Duration::from_secs(15) {
            if conn.write_all(b": keepalive\n\n").is_err() || conn.flush().is_err() {
                return;
            }
            last_ping = Instant::now();
        } else {
            thread::sleep(Duration::from_millis(40));
        }
    }
}

fn write_response(
    conn: &mut TcpStream,
    status: &str,
    content_type: &str,
    extra_headers: &[(&str, &str)],
    body: &[u8],
) -> io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         Content-Security-Policy: {CSP_HEADER}\r\n\
         X-Frame-Options: DENY\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Referrer-Policy: no-referrer\r\n\
         Permissions-Policy: camera=(), geolocation=(), microphone=()\r\n\
         Cross-Origin-Opener-Policy: same-origin-allow-popups\r\n\
         Cross-Origin-Resource-Policy: same-origin\r\n\
         Vary: Sec-Fetch-Dest, Sec-Fetch-Mode, Sec-Fetch-Site\r\n",
        body.len()
    );
    for (k, v) in extra_headers {
        head.push_str(k);
        head.push_str(": ");
        head.push_str(v);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    conn.write_all(head.as_bytes())?;
    conn.write_all(body)?;
    conn.flush()
}

fn format_meta_json(cfg: &WebSurfaceConfig) -> String {
    format!(
        "{{\"provider\":\"{}\",\"model\":\"{}\",\"posture\":\"{}\",\"show_reasoning\":{}}}",
        json_escape(&cfg.provider_label),
        json_escape(&cfg.model_label),
        json_escape(&cfg.posture_label),
        cfg.show_reasoning
    )
}

fn format_surface_event_json(ev: &SurfaceEvent) -> String {
    match ev {
        SurfaceEvent::TurnStarted { turn_id } => {
            format!("{{\"type\":\"turn_started\",\"turn_id\":{}}}", turn_id.0)
        }
        SurfaceEvent::ReasoningDelta { turn_id, delta } => format!(
            "{{\"type\":\"reasoning_delta\",\"turn_id\":{},\"delta\":\"{}\"}}",
            turn_id.0,
            json_escape(delta)
        ),
        SurfaceEvent::TextDelta { turn_id, delta } => format!(
            "{{\"type\":\"text_delta\",\"turn_id\":{},\"delta\":\"{}\"}}",
            turn_id.0,
            json_escape(delta)
        ),
        SurfaceEvent::ToolProgress { preview, .. } => format!(
            "{{\"type\":\"tool_progress\",\"preview\":\"{}\"}}",
            json_escape(preview)
        ),
        SurfaceEvent::TurnParked {
            turn_id,
            reason_summary,
        } => format!(
            "{{\"type\":\"turn_parked\",\"turn_id\":{},\"reason\":\"{}\"}}",
            turn_id.0,
            json_escape(reason_summary)
        ),
        SurfaceEvent::TurnFinished { turn_id, status } => format!(
            "{{\"type\":\"turn_finished\",\"turn_id\":{},\"status\":\"{status:?}\"}}",
            turn_id.0
        ),
        SurfaceEvent::BackpressureNotice { dropped_or_lagged } => {
            format!("{{\"type\":\"backpressure\",\"dropped\":{dropped_or_lagged}}}")
        }
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let code = c as u32;
                out.push_str(&format!("\\u{code:04x}"));
            }
            c => out.push(c),
        }
    }
    out
}

fn find_json_field_value<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let idx = json.find(&needle)?;
    let rest = &json[idx + needle.len()..];
    let colon = rest.find(':')?;
    Some(rest[colon + 1..].trim_start())
}

fn extract_json_string(json: &str, key: &str) -> Option<String> {
    let rest = find_json_field_value(json, key)?;
    let mut chars = rest.chars();
    if chars.next()? != '"' {
        return None;
    }
    let mut out = String::new();
    let mut escaped = false;
    for ch in chars {
        if escaped {
            match ch {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                other => out.push(other),
            }
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

fn extract_json_u64(json: &str, key: &str) -> Option<u64> {
    let rest = find_json_field_value(json, key)?;
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse::<u64>().ok()
}

fn extract_json_bool(json: &str, key: &str) -> Option<bool> {
    let rest = find_json_field_value(json, key)?;
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use std::net::{IpAddr, Ipv4Addr};
    use std::sync::mpsc;

    use hexcore_ports::surface::BoundedSurfaceQueue;

    use super::*;

    fn test_cfg(token: String) -> WebSurfaceConfig {
        WebSurfaceConfig {
            bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            allow_non_loopback: false,
            work_item_id: 11,
            provider_label: String::from("fireworks"),
            model_label: String::from("deepseek-v4p1-flash-1017-flex"),
            posture_label: String::from("read-only"),
            show_reasoning: true,
            session_token: token,
            pairing_pin: Some(String::from("482-917")),
            tailscale_user: Some(String::from("dev@example.com")),
        }
    }

    fn send_raw_http(addr: SocketAddr, req: &str) -> String {
        let mut s = TcpStream::connect(addr).expect("connect");
        s.set_read_timeout(Some(Duration::from_secs(3))).ok();
        s.write_all(req.as_bytes()).expect("write");
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        out
    }

    #[test]
    fn refuses_non_loopback_bind_without_opt_in_and_short_tokens() {
        let mut cfg = test_cfg(generate_session_token().expect("csprng token"));
        cfg.bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8787);
        assert!(cfg.validate().is_err());

        cfg.bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8787);
        cfg.session_token = String::from("too-short");
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn enforces_fetch_metadata_auth_headers_and_submits_to_port() {
        let token = generate_session_token().expect("csprng token");
        assert_eq!(token.len(), 64);

        let wi = WorkItemId(11);
        let sub_q = BoundedSurfaceQueue::new(wi, 8, 32);
        let evt_q = BoundedSurfaceQueue::new(wi, 8, 32);
        let shutdown = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();

        let cfg = test_cfg(token.clone());
        let shutdown_srv = Arc::clone(&shutdown);
        let handle = thread::spawn(move || {
            let _ = run_web_surface(cfg, sub_q, evt_q, shutdown_srv, move |addr| {
                let _ = tx.send(addr);
            });
        });

        let addr = rx.recv_timeout(Duration::from_secs(3)).expect("bound addr");

        // 1. GET / serves mobile HTML with strict CSP and X-Frame-Options: DENY
        let root = send_raw_http(addr, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(root.starts_with("HTTP/1.1 200 OK"));
        assert!(root.contains("Content-Security-Policy:"));
        assert!(root.contains("require-trusted-types-for 'script'"));
        assert!(root.contains("X-Frame-Options: DENY"));
        assert!(root.contains("viewport-fit=cover"));

        // 2. Cross-site Fetch Metadata rejected BEFORE auth with 403
        let cross = send_raw_http(
            addr,
            "POST /api/submit HTTP/1.1\r\nHost: localhost\r\nSec-Fetch-Site: cross-site\r\nContent-Length: 2\r\n\r\n{}",
        );
        assert!(cross.starts_with("HTTP/1.1 403 Forbidden"));

        // 3. Unauthenticated /api/meta rejected with 401
        let unauth = send_raw_http(addr, "GET /api/meta HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(unauth.starts_with("HTTP/1.1 401 Unauthorized"));

        // 4. POST /api/auth behind HTTPS proxy sets __Host-hexcore_session Secure HttpOnly cookie
        let auth_body = format!("{{\"token\":\"{token}\"}}");
        let auth_req = format!(
            "POST /api/auth HTTP/1.1\r\nHost: localhost\r\nX-Forwarded-Proto: https\r\nContent-Length: {}\r\n\r\n{auth_body}",
            auth_body.len()
        );
        let auth_res = send_raw_http(addr, &auth_req);
        assert!(auth_res.starts_with("HTTP/1.1 200 OK"));
        assert!(auth_res.contains("Set-Cookie: __Host-hexcore_session="));
        assert!(auth_res.contains("SameSite=Strict; HttpOnly; Secure; Path=/"));

        // 5. Authenticated POST /api/submit queues NewTurn via SubmissionPort
        let sub_body = "{\"kind\":\"new_turn\",\"text\":\"hello mobile\"}";
        let sub_req = format!(
            "POST /api/submit HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {token}\r\nContent-Length: {}\r\n\r\n{sub_body}",
            sub_body.len()
        );
        let sub_res = send_raw_http(addr, &sub_req);
        assert!(sub_res.starts_with("HTTP/1.1 200 OK"));
        assert!(sub_res.contains("\"ok\":true"));

        // 6. Tailscale-User-Login header on loopback auto-authenticates without token
        let ts_res = send_raw_http(
            addr,
            "GET /api/meta HTTP/1.1\r\nHost: localhost\r\nTailscale-User-Login: dev@example.com\r\n\r\n",
        );
        assert!(ts_res.starts_with("HTTP/1.1 200 OK"));

        // 7. 6-digit pairing PIN exchanges for 256-bit HttpOnly cookie
        let pin_body = "{\"token\":\"482917\"}";
        let pin_req = format!(
            "POST /api/auth HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{pin_body}",
            pin_body.len()
        );
        let pin_res = send_raw_http(addr, &pin_req);
        assert!(pin_res.starts_with("HTTP/1.1 200 OK"));
        assert!(pin_res.contains("Set-Cookie: hexcore_session="));

        shutdown.store(true, Ordering::Release);
        let _ = handle.join();
    }
}
