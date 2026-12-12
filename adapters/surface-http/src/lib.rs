#![forbid(unsafe_code)]

//! Self-contained native daemon surface adapter (`hexcore-surface-http`) with
//! zero third-party networking or async runtime dependencies:
//! - [`auth`]: Pure-Rust RFC 2104 HMAC-SHA256 pairing & constant-time session token
//!   verifier built directly over `hexcore_ports::verification::sha256_bytes`.
//! - [`server`]: Dual-listener daemon (`0600` Linux Unix Domain Socket + standard
//!   `std::net::TcpListener` HTTP/1.1 + `text/event-stream` SSE with `Last-Event-ID`
//!   delta resync and static Desktop/PWA asset serving).
//! - [`client`]: [`client::UnixSurfaceClient`] implementing `SubmissionPort` and
//!   `EventStreamPort` over the local Unix Domain Socket so `hexcore tui` and
//!   `hexcore run --attach` connect identically to an in-process queue.

pub mod auth;
pub mod client;
pub mod server;

pub use auth::{PairingAuth, hmac_sha256};
pub use client::UnixSurfaceClient;
pub use server::{DaemonEndpoints, StaticWebAsset, SurfaceDaemonConfig, SurfaceDaemonHandle};
