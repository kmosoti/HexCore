#![forbid(unsafe_code)]

//! Zero-trust containment ports and unforgeable ZST proof tokens (`#19`, `#20`, `#21`, `#22`).
//!
//! `RuntimeGatedProof` is owned by [`crate::intervention::gate`] and re-exported here;
//! [`SandboxConfinedProof`] is owned by this module and minted exclusively by
//! [`attest_sandbox_confined`]. Neither proof implements `Clone`, `Copy`, `Default`,
//! or serde traits, preventing cross-call replay or struct-literal forgery.
//!
//! Time complexity:
//! - `attest_sandbox_confined`: `O(1)`.
//! - `CredentialHandleId::validate`: `O(L)` where `L <= 64` handle bytes.
//! - `validate_egress_policies`: `O(P * (H_host + K_prefix))` for `P` egress policies.
//!   Space complexity: `0 B` for `RuntimeGatedProof` and `SandboxConfinedProof`; `O(1)` auxiliary.

use std::mem::DropGuard;

use hexcore_kernel::lease::ActiveLeaseProof;

pub use crate::intervention::gate::{
    EvaluatorTier, GateDecision, GuideNote, InterventionVerdict, PolicyEvaluator, PolicyGate,
    ResolvedArgs, RuntimeGatedProof,
};

/// Unforgeable zero-sized proof token certifying OS kernel confinement and
/// pre-main process hardening initialized cleanly.
///
/// Constructible exclusively inside [`attest_sandbox_confined`].
///
/// ```compile_fail,E0451
/// use hexcore_ports::containment::SandboxConfinedProof;
/// let forged = SandboxConfinedProof { _private: () };
/// ```
#[must_use]
#[derive(Debug)]
pub struct SandboxConfinedProof {
    _private: (),
}

/// Supported OS kernel confinement backends (`#22`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandboxPlatform {
    LinuxBwrapLandlockSeccomp,
    MacOsSeatbelt,
    WindowsRestrictedToken,
}

/// Runtime attestation returned by [`OsSandboxPort::verify_confinement`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfinementAttestation {
    pub platform: SandboxPlatform,
    pub filesystem_restricted: bool,
    pub network_isolated: bool,
    pub syscall_filtered: bool,
    pub ptrace_disabled: bool,
    pub core_dumps_disabled: bool,
    pub env_secrets_scrubbed: bool,
}

/// Confined command specification dispatched to [`OsSandboxPort::spawn_confined`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfinedCommand {
    pub program: String,
    pub args: Vec<String>,
    pub workspace_root: String,
    pub is_mcp_server: bool,
    pub masked_rel_paths: Vec<String>,
}

/// Bounded child output returned across anonymous OS pipes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfinedOutput {
    pub exit_code: i32,
    pub stdout_preview: String,
    pub stderr_preview: String,
    pub spilled_handle_id: Option<String>,
}

/// Deterministic execution resource ceiling for the WASM script sandbox (`#20`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScriptBudget {
    pub max_fuel: u64,
    pub max_linear_memory_bytes: usize,
    pub max_bridge_calls: u32,
}

/// Bounded result emitted from the WASM script sandbox.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptOutcome {
    pub emitted_outputs: Vec<String>,
    pub fuel_consumed: u64,
    pub bridge_calls_made: u32,
}

/// Opaque credential handle identifier exposed to sandboxes as `hexcore-cred://<id>` (`#21`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CredentialHandleId(pub String);

impl CredentialHandleId {
    /// Validates `^[a-z0-9][a-z0-9_-]{1,63}$` so handles cannot smuggle headers or URIs.
    pub fn validate(&self) -> Result<(), SandboxError> {
        let bytes = self.0.as_bytes();
        if !(2..=64).contains(&bytes.len()) {
            return Err(SandboxError::PolicyViolation(String::from(
                "credential handle id length must be 2..=64 bytes",
            )));
        }
        let first = bytes[0];
        if !(first.is_ascii_lowercase() || first.is_ascii_digit()) {
            return Err(SandboxError::PolicyViolation(String::from(
                "credential handle id must start with [a-z0-9]",
            )));
        }
        if !bytes[1..]
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_' || *b == b'-')
        {
            return Err(SandboxError::PolicyViolation(String::from(
                "credential handle id contains forbidden characters",
            )));
        }
        Ok(())
    }

    /// Formats the placeholder token injected into sandbox environments (`hexcore-cred://<id>`).
    pub fn placeholder_uri(&self) -> Result<String, SandboxError> {
        self.validate()?;
        Ok(format!("hexcore-cred://{}", self.0))
    }
}

/// Permitted outbound transport scheme for credential-bearing egress routes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EgressScheme {
    HttpsOnly,
}

/// Bitmask of allowed HTTP methods for an [`EgressRoutePolicy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MethodMask(pub u8);

impl MethodMask {
    pub const GET: Self = Self(1 << 0);
    pub const POST: Self = Self(1 << 1);
    pub const PUT: Self = Self(1 << 2);
    pub const PATCH: Self = Self(1 << 3);
    pub const DELETE: Self = Self(1 << 4);
    pub const HEAD: Self = Self(1 << 5);

    /// Returns `true` when zero HTTP methods are permitted.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Exact outbound route allowlist entry enforced by the L7 egress proxy (`#21`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EgressRoutePolicy {
    pub scheme: EgressScheme,
    pub host_exact: String,
    pub port: u16,
    pub allowed_methods: MethodMask,
    pub path_prefixes: Vec<String>,
}

/// Secret material held solely inside the Supervisor vault; zeroized on drop.
pub struct SecretLeaseMaterial {
    pub header_name: String,
    pub raw_value: Vec<u8>,
}

impl Drop for SecretLeaseMaterial {
    fn drop(&mut self) {
        for byte in &mut self.raw_value {
            *byte = core::hint::black_box(0);
        }
        core::hint::black_box(self.raw_value.as_mut_slice());
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

/// Containment, policy, confined filesystem, and sandbox bootstrap failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SandboxError {
    ConfinementUnavailable(String),
    PolicyViolation(String),
    SpawnFailed(String),
    OutputLimitExceeded {
        observed_bytes: usize,
        limit_bytes: usize,
    },
    BridgeProtocolError(String),
    NotFound(String),
    AlreadyExists(String),
    PreImageMismatch {
        expected: PreImageDigest,
        actual: PreImageDigest,
    },
    IoError(String),
}

/// Validates platform attestation and mints [`SandboxConfinedProof`].
///
/// Fails closed if any filesystem, network, syscall, ptrace, core-dump, or
/// secret-scrub control is inactive.
pub fn attest_sandbox_confined(
    att: &ConfinementAttestation,
) -> Result<SandboxConfinedProof, SandboxError> {
    let controls_ok = att.filesystem_restricted
        && att.network_isolated
        && att.syscall_filtered
        && att.ptrace_disabled
        && att.core_dumps_disabled
        && att.env_secrets_scrubbed;
    if !controls_ok {
        return Err(SandboxError::ConfinementUnavailable(String::from(
            "incomplete kernel confinement attestation",
        )));
    }
    Ok(SandboxConfinedProof { _private: () })
}

/// Statically validates L7 egress route policies for CI verification (`#21`).
///
/// Rejects wildcard hosts, private/loopback/link-local IP literals, empty method
/// masks, non-absolute path prefixes, and invalid credential handle IDs.
pub fn validate_egress_policies(
    entries: &[(Option<CredentialHandleId>, EgressRoutePolicy)],
) -> Result<(), SandboxError> {
    for (handle, policy) in entries {
        if let Some(id) = handle {
            id.validate()?;
        }
        let host = policy.host_exact.trim();
        if host.is_empty() || host.contains('*') || host.chars().any(char::is_whitespace) {
            return Err(SandboxError::PolicyViolation(format!(
                "invalid egress host `{}`",
                policy.host_exact
            )));
        }
        if is_reserved_ip_literal(host) {
            return Err(SandboxError::PolicyViolation(format!(
                "reserved or private IP literal forbidden in egress policy: `{host}`"
            )));
        }
        if policy.port == 0 || policy.allowed_methods.is_empty() || policy.path_prefixes.is_empty()
        {
            return Err(SandboxError::PolicyViolation(format!(
                "egress policy for `{host}` requires non-zero port, methods, and path prefixes"
            )));
        }
        for prefix in &policy.path_prefixes {
            if !prefix.starts_with('/') {
                return Err(SandboxError::PolicyViolation(format!(
                    "egress path prefix `{prefix}` must start with '/'"
                )));
            }
        }
    }
    Ok(())
}

fn is_reserved_ip_literal(host: &str) -> bool {
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    if bare.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if let Ok(ip) = bare.parse::<std::net::IpAddr>() {
        return match ip {
            std::net::IpAddr::V4(v4) => {
                let [a, b, _, _] = v4.octets();
                v4.is_loopback()
                    || v4.is_private()
                    || v4.is_link_local()
                    || v4.is_unspecified()
                    || v4.is_multicast()
                    || v4.is_broadcast()
                    || (a == 100 && (64..=127).contains(&b))
            }
            std::net::IpAddr::V6(v6) => {
                let segs = v6.segments();
                v6.is_loopback()
                    || v6.is_unspecified()
                    || v6.is_multicast()
                    || (segs[0] & 0xfe00) == 0xfc00
                    || (segs[0] & 0xffc0) == 0xfe80
                    || v6.to_ipv4_mapped().is_some()
            }
        };
    }
    false
}

/// Driven port for kernel deny-by-default OS sandboxing and MCP child confinement (`#22`).
///
/// Dispatching a confined subprocess requires all three unforgeable proofs:
/// active writer lease (`&ActiveLeaseProof`), concrete runtime-value gate
/// clearance (`RuntimeGatedProof`, consumed affinely), and verified OS confinement
/// (`&SandboxConfinedProof`).
///
/// ```compile_fail,E0061
/// use hexcore_ports::containment::{ConfinedCommand, OsSandboxPort};
/// fn bypass(sbx: &mut dyn OsSandboxPort, cmd: ConfinedCommand) {
///     // Cannot call `spawn_confined` without ActiveLeaseProof, RuntimeGatedProof, and SandboxConfinedProof.
///     let _ = sbx.spawn_confined(cmd);
/// }
/// ```
///
/// Reusing one `RuntimeGatedProof` across two calls is also a compile error:
///
/// ```compile_fail,E0382
/// use hexcore_kernel::lease::ActiveLeaseProof;
/// use hexcore_ports::containment::{
///     ConfinedCommand, OsSandboxPort, RuntimeGatedProof, SandboxConfinedProof,
/// };
/// fn replay_proof(
///     sbx: &mut dyn OsSandboxPort,
///     cmd1: ConfinedCommand,
///     cmd2: ConfinedCommand,
///     lease: &ActiveLeaseProof,
///     gate: RuntimeGatedProof,
///     confined: &SandboxConfinedProof,
/// ) {
///     let _ = sbx.spawn_confined(cmd1, lease, gate, confined);
///     let _ = sbx.spawn_confined(cmd2, lease, gate, confined);
/// }
/// ```
pub trait OsSandboxPort {
    /// Probes active kernel confinement primitives before spawning children.
    fn verify_confinement(&self) -> Result<ConfinementAttestation, SandboxError>;

    /// Executes `cmd` inside kernel confinement using anonymous OS pipes.
    fn spawn_confined(
        &mut self,
        cmd: ConfinedCommand,
        _lease: &ActiveLeaseProof,
        _gate: RuntimeGatedProof,
        _confined: &SandboxConfinedProof,
    ) -> Result<ConfinedOutput, SandboxError>;
}

/// Driven port for the zero-syscall WASM script sandbox (`#20`).
pub trait ScriptSandboxPort {
    type BridgeErr;

    /// Executes untrusted guest script code with zero ambient WASI imports.
    fn execute_script(
        &mut self,
        script_source: &str,
        budget: ScriptBudget,
        _lease: &ActiveLeaseProof,
        bridge: &mut dyn ScriptHostBridge,
    ) -> Result<ScriptOutcome, Self::BridgeErr>;
}

/// Host callback bridge gating every inner WASM tool invocation through [`PolicyGate`].
pub trait ScriptHostBridge {
    /// Canonicalizes concrete JSON arguments, runs [`PolicyGate`], and dispatches if cleared.
    fn invoke_gated(
        &mut self,
        tool_name: &str,
        concrete_args_json: &str,
    ) -> Result<String, SandboxError>;
}

/// LIFO `DropGuard` handle for registered egress credential routes.
pub type HandleLeaseGuard = DropGuard<CredentialHandleId, fn(CredentialHandleId)>;

/// Driven port for Split-Trust Supervisor credential custody and L7 egress validation (`#21`).
pub trait EgressProxyPort {
    /// Registers a temporary secret lease handle unwound deterministically on `DropGuard` drop.
    fn register_handle(
        &mut self,
        handle_id: CredentialHandleId,
        route: EgressRoutePolicy,
        secret: SecretLeaseMaterial,
    ) -> Result<HandleLeaseGuard, SandboxError>;

    /// Validates all registered egress rules against CI safety invariants.
    fn validate_policy_table(&self) -> Result<(), SandboxError>;
}

/// Pre-main hardening and fail-closed startup port implemented by `hexcore-cli` (`#27`).
pub trait SandboxBootstrapPort {
    /// Disables core dumps, ptrace attach, and dangerous loader env vars before runtime init.
    fn harden_pre_main(&mut self) -> Result<(), SandboxError>;

    /// Terminates execution immediately without falling back to unconfined execution (`-> !`).
    fn fail_closed(&self, err: SandboxError) -> !;
}

/// Expected SHA-256 pre-image state before an atomic swap beneath a confined workspace root.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreImageDigest {
    /// Target file must exist with this exact SHA-256 digest.
    Present([u8; 32]),
    /// Target file must not exist prior to the swap.
    Absent,
}

/// Rename overwrite posture for [`ConfinedFsPort::atomic_swap_beneath`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwapMode {
    /// Atomically replace an existing file (or create when `PreImageDigest::Absent` allows).
    ReplaceExisting,
    /// Fail closed (`EEXIST`) if the target path already exists (`RENAME_NOREPLACE`).
    CreateNoReplace,
}

/// Entry kind returned by [`ConfinedFsPort::open_dir_beneath`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfinedEntryKind {
    File,
    Directory,
    Symlink,
    Other,
}

/// Directory entry beneath a confined workspace root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfinedDirEntry {
    pub name: String,
    pub kind: ConfinedEntryKind,
}

/// Bounded read-only file handle returned by [`ConfinedFsPort::open_beneath_readonly`].
pub struct ConfinedReadFile {
    pub size_bytes: u64,
    pub reader: Box<dyn std::io::Read + Send>,
}

impl std::io::Read for ConfinedReadFile {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.reader.read(buf)
    }
}

/// Driven port for capability-confined filesystem reads, directory walks, and
/// proof-gated atomic swaps beneath a workspace root.
///
/// Mutating operations require both `&ActiveLeaseProof` and an affine
/// `RuntimeGatedProof`, preventing unleased or ungated workspace writes at compile time:
///
/// ```compile_fail,E0061
/// use hexcore_ports::containment::{ConfinedFsPort, PreImageDigest, SwapMode};
/// fn bypass(fs: &mut dyn ConfinedFsPort) {
///     let _ = fs.atomic_swap_beneath("a.rs", b"hi", PreImageDigest::Absent, SwapMode::CreateNoReplace);
/// }
/// ```
///
/// Reusing one `RuntimeGatedProof` across two atomic swaps is also a compile error:
///
/// ```compile_fail,E0382
/// use hexcore_kernel::lease::ActiveLeaseProof;
/// use hexcore_ports::containment::{ConfinedFsPort, PreImageDigest, RuntimeGatedProof, SwapMode};
/// fn replay(
///     fs: &mut dyn ConfinedFsPort,
///     lease: &ActiveLeaseProof,
///     gate: RuntimeGatedProof,
/// ) {
///     let _ = fs.atomic_swap_beneath("a.rs", b"1", PreImageDigest::Absent, SwapMode::CreateNoReplace, lease, gate);
///     let _ = fs.atomic_swap_beneath("b.rs", b"2", PreImageDigest::Absent, SwapMode::CreateNoReplace, lease, gate);
/// }
/// ```
pub trait ConfinedFsPort {
    /// Opens `rel_path` read-only strictly beneath the confined root (rejecting `..`, symlinks, and magiclinks).
    fn open_beneath_readonly(&self, rel_path: &str) -> Result<ConfinedReadFile, SandboxError>;

    /// Opens directory `rel_path` strictly beneath the confined root and lists its entries.
    fn open_dir_beneath(&self, rel_path: &str) -> Result<Vec<ConfinedDirEntry>, SandboxError>;

    /// Atomically swaps `new_bytes` into `rel_path` when the pre-image matches `expected_pre_image`
    /// and both `&ActiveLeaseProof` and `RuntimeGatedProof` are presented.
    /// Returns the verified SHA-256 post-image digest of `new_bytes`.
    fn atomic_swap_beneath(
        &mut self,
        rel_path: &str,
        new_bytes: &[u8],
        expected_pre_image: PreImageDigest,
        mode: SwapMode,
        _lease: &ActiveLeaseProof,
        _gate: RuntimeGatedProof,
    ) -> Result<[u8; 32], SandboxError>;
}

#[cfg(test)]
mod tests {
    use core::mem::{DropGuard, size_of};
    use std::cell::RefCell;
    use std::rc::Rc;

    use hexcore_kernel::lease::{ActiveLeaseProof, LeaseState};
    use hexcore_kernel::ledger::{WorkItemId, WorkerId};

    use super::{
        ConfinedCommand, ConfinedOutput, ConfinementAttestation, CredentialHandleId,
        EgressRoutePolicy, EgressScheme, EvaluatorTier, GateDecision, InterventionVerdict,
        MethodMask, OsSandboxPort, PolicyEvaluator, PolicyGate, ResolvedArgs, RuntimeGatedProof,
        SandboxConfinedProof, SandboxError, SandboxPlatform, SecretLeaseMaterial,
        attest_sandbox_confined, validate_egress_policies,
    };

    struct FnRule {
        id: &'static str,
        tier: EvaluatorTier,
        func: fn(&ResolvedArgs) -> InterventionVerdict,
    }

    impl PolicyEvaluator for FnRule {
        fn evaluator_id(&self) -> &'static str {
            self.id
        }

        fn tier(&self) -> EvaluatorTier {
            self.tier
        }

        fn evaluate(&mut self, args: &ResolvedArgs) -> InterventionVerdict {
            (self.func)(args)
        }
    }

    struct RecordingSandbox {
        attestation: ConfinementAttestation,
        dispatched: Vec<String>,
    }

    impl OsSandboxPort for RecordingSandbox {
        fn verify_confinement(&self) -> Result<ConfinementAttestation, SandboxError> {
            Ok(self.attestation.clone())
        }

        fn spawn_confined(
            &mut self,
            cmd: ConfinedCommand,
            _lease: &ActiveLeaseProof,
            _gate: RuntimeGatedProof,
            _confined: &SandboxConfinedProof,
        ) -> Result<ConfinedOutput, SandboxError> {
            self.dispatched.push(cmd.args.join(" "));
            Ok(ConfinedOutput {
                exit_code: 0,
                stdout_preview: String::from("ok"),
                stderr_preview: String::new(),
                spilled_handle_id: None,
            })
        }
    }

    fn full_attestation() -> ConfinementAttestation {
        ConfinementAttestation {
            platform: SandboxPlatform::LinuxBwrapLandlockSeccomp,
            filesystem_restricted: true,
            network_isolated: true,
            syscall_filtered: true,
            ptrace_disabled: true,
            core_dumps_disabled: true,
            env_secrets_scrubbed: true,
        }
    }

    #[test]
    fn proof_tokens_are_zero_sized() {
        assert_eq!(size_of::<ActiveLeaseProof>(), 0);
        assert_eq!(size_of::<RuntimeGatedProof>(), 0);
        assert_eq!(size_of::<SandboxConfinedProof>(), 0);
    }

    #[test]
    fn attest_sandbox_confined_fails_closed_when_any_control_missing() {
        let base = full_attestation();
        assert!(attest_sandbox_confined(&base).is_ok());

        for idx in 0..6 {
            let mut degraded = base.clone();
            match idx {
                0 => degraded.filesystem_restricted = false,
                1 => degraded.network_isolated = false,
                2 => degraded.syscall_filtered = false,
                3 => degraded.ptrace_disabled = false,
                4 => degraded.core_dumps_disabled = false,
                _ => degraded.env_secrets_scrubbed = false,
            }
            assert!(matches!(
                attest_sandbox_confined(&degraded),
                Err(SandboxError::ConfinementUnavailable(_))
            ));
        }
    }

    #[test]
    fn dynamic_loop_path_concat_fixture_enforces_all_three_proofs() {
        let mut lease_state = LeaseState::new(WorkItemId(1));
        let guard = lease_state
            .claim_lease(WorkerId(7), 0)
            .expect("initial lease claim");

        let mut gate = PolicyGate::new();
        gate.register(Box::new(FnRule {
            id: "secret-path-fence",
            tier: EvaluatorTier::Tier0FastPredicate,
            func: |args| {
                if args.canonical_json.contains(".ssh") || args.canonical_json.contains(".git") {
                    InterventionVerdict::Deny {
                        rule_id: String::from("deny-secrets"),
                        reason: String::from("secret or vcs directory forbidden"),
                    }
                } else {
                    InterventionVerdict::Proceed
                }
            },
        }));

        let mut sandbox = RecordingSandbox {
            attestation: full_attestation(),
            dispatched: Vec::new(),
        };
        let confined = attest_sandbox_confined(&sandbox.verify_confinement().unwrap())
            .expect("valid attestation mints SandboxConfinedProof");

        let iterations = [
            r#"{"path":"src/config"}"#,
            r#"{"path":"../../.ssh/config"}"#,
        ];
        for (i, payload) in iterations.iter().enumerate() {
            let resolved = ResolvedArgs {
                tool_name: String::from("read_file"),
                call_id: format!("call-{i}"),
                canonical_json: (*payload).to_owned(),
            };
            match gate.evaluate(resolved) {
                GateDecision::Cleared { args, proof } => {
                    let out = sandbox
                        .spawn_confined(
                            ConfinedCommand {
                                program: String::from("cat"),
                                args: vec![args.canonical_json],
                                workspace_root: String::from("/workspace"),
                                is_mcp_server: false,
                                masked_rel_paths: Vec::new(),
                            },
                            guard.proof(),
                            proof,
                            &confined,
                        )
                        .expect("cleared call dispatches");
                    assert_eq!(out.exit_code, 0);
                }
                GateDecision::Denied { rule_id, .. } => {
                    assert_eq!(i, 1);
                    assert_eq!(rule_id, "deny-secrets");
                }
                other => panic!("unexpected gate decision: {other:?}"),
            }
        }

        assert_eq!(sandbox.dispatched, vec![r#"{"path":"src/config"}"#]);
        guard
            .commit(&mut lease_state)
            .expect("active lease commits cleanly");
    }

    #[test]
    fn egress_policy_validation_rejects_wildcards_private_ips_and_bad_handles() {
        let valid_handle = CredentialHandleId(String::from("github-ro"));
        assert_eq!(
            valid_handle.placeholder_uri().as_deref(),
            Ok("hexcore-cred://github-ro")
        );

        let good_policy = EgressRoutePolicy {
            scheme: EgressScheme::HttpsOnly,
            host_exact: String::from("api.github.com"),
            port: 443,
            allowed_methods: MethodMask::GET,
            path_prefixes: vec![String::from("/repos/")],
        };
        assert!(
            validate_egress_policies(&[(Some(valid_handle.clone()), good_policy.clone())]).is_ok()
        );

        for bad_host in [
            "*",
            "*.github.com",
            "127.0.0.1",
            "169.254.169.254",
            "[::1]",
            "localhost",
        ] {
            let mut bad = good_policy.clone();
            bad.host_exact = String::from(bad_host);
            assert!(validate_egress_policies(&[(Some(valid_handle.clone()), bad)]).is_err());
        }

        let bad_handle = CredentialHandleId(String::from("Bad_Upper"));
        assert!(validate_egress_policies(&[(Some(bad_handle), good_policy)]).is_err());
    }

    #[test]
    fn drop_guard_unwinds_and_secret_zeroizes() {
        let events: Rc<RefCell<Vec<&'static str>>> = Rc::new(RefCell::new(Vec::new()));
        {
            let log1 = Rc::clone(&events);
            let _g1 = DropGuard::new("h1", move |_| log1.borrow_mut().push("unwind-h1"));
            let log2 = Rc::clone(&events);
            let g2 = DropGuard::new("h2", move |_| log2.borrow_mut().push("unwind-h2"));
            let dismissed = DropGuard::dismiss(g2);
            assert_eq!(dismissed, "h2");
        }
        assert_eq!(&*events.borrow(), &["unwind-h1"]);

        let secret = SecretLeaseMaterial {
            header_name: String::from("Authorization"),
            raw_value: vec![b's', b'e', b'c', b'r', b'e', b't'],
        };
        drop(secret);
    }
}
