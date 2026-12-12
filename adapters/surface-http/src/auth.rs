#![forbid(unsafe_code)]

//! Pure-Rust RFC 2104 HMAC-SHA256 device pairing and constant-time session
//! authentication built additively on `hexcore_ports::verification::sha256_bytes`.
//!
//! Time complexity: `O(|msg|)` for HMAC-SHA256; `O(1)` constant-time tag verify.
//! Space complexity: `O(P_pending)` bounded pending one-time pairing codes (`<= 8`).

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use hexcore_ports::surface::wire::{decode_hex_32, encode_hex_32};
use hexcore_ports::verification::sha256_bytes;

const MAX_PENDING_CODES: usize = 8;
/// Global failed `/pair` attempts tolerated per [`LOCKOUT_WINDOW`] before all exchanges are refused.
const MAX_FAILED_EXCHANGES: u32 = 5;
const LOCKOUT_WINDOW: Duration = Duration::from_secs(60);

/// Reads `N` bytes from the kernel CSPRNG (`/dev/urandom`) (`O(N)`).
pub fn os_random<const N: usize>() -> std::io::Result<[u8; N]> {
    use std::io::Read;
    let mut buf = [0u8; N];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut buf)?;
    Ok(buf)
}

/// Computes RFC 2104 `HMAC-SHA256(key, message)` in pure safe Rust (`O(|message|)`).
#[must_use]
pub fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let hashed = sha256_bytes(key);
        k_block[..32].copy_from_slice(&hashed);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }

    let mut inner_buf = Vec::with_capacity(64 + message.len());
    inner_buf.extend_from_slice(&ipad);
    inner_buf.extend_from_slice(message);
    let inner_hash = sha256_bytes(&inner_buf);

    let mut outer_buf = [0u8; 96];
    outer_buf[..64].copy_from_slice(&opad);
    outer_buf[64..].copy_from_slice(&inner_hash);
    sha256_bytes(&outer_buf)
}

/// Constant-time 32-byte digest comparison (`O(1)`).
#[must_use]
pub fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

#[derive(Clone, Debug)]
struct PendingCode {
    code: String,
    expires_at: Instant,
}

/// Stateful pairing manager and stateless HMAC session-token validator.
#[derive(Debug)]
pub struct PairingAuth {
    secret: [u8; 32],
    require_on_loopback: bool,
    state: Mutex<AuthState>,
}

#[derive(Debug)]
struct AuthState {
    counter: u64,
    pending: VecDeque<PendingCode>,
    failures: u32,
    window_start: Instant,
}

impl PairingAuth {
    /// Creates a [`PairingAuth`] from a 32-byte master secret (`O(1)`).
    #[must_use]
    pub fn new(secret: [u8; 32], require_on_loopback: bool) -> Self {
        Self {
            secret,
            require_on_loopback,
            state: Mutex::new(AuthState {
                counter: 1,
                pending: VecDeque::with_capacity(MAX_PENDING_CODES),
                failures: 0,
                window_start: Instant::now(),
            }),
        }
    }

    /// Returns `true` when loopback (`127.0.0.1` / `::1`) also requires a token (`O(1)`).
    #[must_use]
    pub const fn require_on_loopback(&self) -> bool {
        self.require_on_loopback
    }

    /// Mints a short-lived 6-digit pairing code valid for `ttl` (`O(1)`).
    #[must_use]
    pub fn mint_pair_code(&self, ttl: Duration) -> String {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let counter = guard.counter;
        guard.counter = counter.wrapping_add(1);
        let now = Instant::now();
        guard.pending.retain(|p| p.expires_at > now);
        if guard.pending.len() >= MAX_PENDING_CODES {
            guard.pending.pop_front();
        }
        // Fresh entropy per code: the counter restarts at 1 on every daemon start, so a
        // counter-only derivation would repeat the same first code after each restart.
        let mut material = counter.to_le_bytes().to_vec();
        match os_random::<16>() {
            Ok(r) => material.extend_from_slice(&r),
            Err(_) => material.extend_from_slice(
                &std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos())
                    .to_le_bytes(),
            ),
        }
        let tag = hmac_sha256(&self.secret, &material);
        let num = u32::from_le_bytes([tag[0], tag[1], tag[2], tag[3]]) % 900_000 + 100_000;
        let code = format!("{num:06}");
        guard.pending.push_back(PendingCode {
            code: code.clone(),
            expires_at: now + ttl,
        });
        code
    }

    /// Consumes a valid one-time pairing code and issues a signed HMAC session token (`O(P)`).
    pub fn exchange_pair_code(&self, candidate: &str) -> Option<String> {
        let trimmed = candidate.trim();
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        if now.duration_since(guard.window_start) >= LOCKOUT_WINDOW {
            guard.window_start = now;
            guard.failures = 0;
        }
        // Bounded online guessing: a 6-digit code space is brute-forceable from a LAN
        // without a global failure budget.
        if guard.failures >= MAX_FAILED_EXCHANGES {
            return None;
        }
        guard.pending.retain(|p| p.expires_at > now);
        let Some(pos) = guard.pending.iter().position(|p| p.code == trimmed) else {
            guard.failures += 1;
            return None;
        };
        guard.pending.remove(pos);
        let nonce = guard.counter;
        guard.counter = nonce.wrapping_add(1);
        Some(self.sign_session_token(&format!("dev-{nonce}")))
    }

    /// Issues an HMAC-signed session token `hx1.<subject>.<hex_hmac>` (`O(|subject|)`).
    #[must_use]
    pub fn sign_session_token(&self, subject: &str) -> String {
        let mac = hmac_sha256(&self.secret, subject.as_bytes());
        format!("hx1.{subject}.{}", encode_hex_32(&mac))
    }

    /// Verifies an `hx1.<subject>.<hex_hmac>` token in constant time (`O(|token|)`).
    #[must_use]
    pub fn verify_session_token(&self, token: &str) -> bool {
        let trimmed = token.trim();
        let Some(rest) = trimmed.strip_prefix("hx1.") else {
            return false;
        };
        let Some((subject, mac_hex)) = rest.rsplit_once('.') else {
            return false;
        };
        if subject.is_empty() {
            return false;
        }
        let Ok(provided) = decode_hex_32(mac_hex) else {
            return false;
        };
        let expected = hmac_sha256(&self.secret, subject.as_bytes());
        ct_eq_32(&provided, &expected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hmac_sha256_matches_rfc4231_test_vector_and_pairing_flows_once() {
        // RFC 4231 Test Case 2: Key = "Jefe", Data = "what do ya want for nothing?"
        let mac = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            encode_hex_32(&mac),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );

        let auth = PairingAuth::new([0x77; 32], true);
        let code = auth.mint_pair_code(Duration::from_secs(60));
        assert_eq!(code.len(), 6);

        let token = auth
            .exchange_pair_code(&code)
            .expect("first exchange succeeds");
        // One-time code cannot be replayed.
        assert!(auth.exchange_pair_code(&code).is_none());
        assert!(auth.verify_session_token(&token));
        assert!(!auth.verify_session_token(
            "hx1.dev-1.0000000000000000000000000000000000000000000000000000000000000000"
        ));
    }

    #[test]
    fn failed_exchanges_lock_out_even_the_valid_code() {
        let auth = PairingAuth::new([0x42; 32], true);
        let code = auth.mint_pair_code(Duration::from_secs(60));
        let wrong = if code == "100000" { "100001" } else { "100000" };
        for _ in 0..MAX_FAILED_EXCHANGES {
            assert!(auth.exchange_pair_code(wrong).is_none());
        }
        assert!(auth.exchange_pair_code(&code).is_none(), "locked out");
    }

    #[test]
    fn minted_codes_are_not_a_pure_function_of_secret_and_counter() {
        let a = PairingAuth::new([0x42; 32], true);
        let b = PairingAuth::new([0x42; 32], true);
        let same = (0..8)
            .filter(|_| {
                a.mint_pair_code(Duration::from_secs(1)) == b.mint_pair_code(Duration::from_secs(1))
            })
            .count();
        assert!(same < 8, "identical secret+counter must not repeat codes");
    }
}
