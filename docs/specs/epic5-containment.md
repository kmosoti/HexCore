# Epic 5 Specification: Zero-Trust Containment, Split-Trust Supervisor, and `hexcore-cli`

This specification defines the normative contracts, security boundaries, failure conditions, and asymptotic bounds for Milestone M0 Epic #19 (child issues #20, #21, #22, and #27). It specifies four outer-plane components unified by unforgeable zero-sized type (`ZST`) proof tokens in `crates/hexcore-ports/src/containment.rs`: the zero-syscall WebAssembly (`WASM`) script sandbox (`adapters/wasm`), the Split-Trust Supervisor and Layer 7 (`L7`) egress proxy (`adapters/supervisor`), kernel deny-by-default operating-system (`OS`) sandboxing (`adapters/sandbox`), and the `hexcore-cli` composition-root binary (`crates/hexcore-cli`).

## Epistemic Status and Scope

Two epistemic regimes apply to this specification:

- **Normative HexCore contracts (locally falsifiable).** Crate dependency directions, compile-time proof-token signatures, runtime-value argument gating, fail-closed OS confinement, out-of-sandbox secret custody, and pre-main binary hardening belong to HexCore. Every invariant maps to a compiler check, a negative test fixture, or a `cargo xtask` verification gate.
- **Upstream threat models and empirical claims (external priors).** Vendor reports summarized in [00-rust-native-agentic-harness-synthesis.md](../research/00-rust-native-agentic-harness-synthesis.md) (such as AWS Strands benchmark cost reductions, Pi codemode plumbing reductions, and NVIDIA CyberGym networkless runs) motivate isolating script loops from raw credentials. Those vendor figures remain unverified locally until reproduced on HexCore fixtures.

## Hexagonal Topology and Trust Boundaries

All containment adapters sit outside the pure Sans-I/O kernel (`hexcore-kernel`) and obey strict inward-only dependencies. Neither `hexcore-kernel` nor `hexcore-ports` imports OS file descriptors, clocks, network sockets, HTTP clients, or async executors. No adapter imports a sibling adapter; `hexcore-cli` and `hexcore-runtime` wire concrete adapters to `hexcore-ports::containment` at the composition root.

```mermaid
flowchart LR
    cli["hexcore-cli (Composition Root & Pre-Main Bootstrap)"] --> rt["hexcore-runtime (Async Driver)"]
    cli --> wasm["adapters/wasm (Zero-Syscall Script Bridge)"]
    cli --> sup["adapters/supervisor (L7 Egress Proxy & Vault)"]
    cli --> sbx["adapters/sandbox (OS Kernel Confinement & Pipes)"]
    rt --> ports["hexcore-ports::containment (ZST Proofs & Ports)"]
    wasm --> ports
    sup --> ports
    sbx --> ports
    ports --> kernel["hexcore-kernel (Pure #![no_std] + alloc)"]
```

Four containment invariants govern every execution path:

1. **Zero raw secrets inside untrusted execution.** Raw API keys, OAuth tokens, and signing credentials never enter `hexcore-kernel`, `adapters/wasm` linear memory, OS tool subprocesses, or external Model Context Protocol (`MCP`) child environments.
2. **No static-AST exemption.** Static abstract-syntax-tree (`AST`) inspection cannot observe strings built dynamically inside loops. Every tool invocation (whether direct from the model or bridged from an inner WASM `await`) must pass concrete evaluated JavaScript Object Notation (`JSON`) arguments through `Deny > Confirm > Guide > Transform > Proceed` to mint `RuntimeGatedProof`.
3. **Fail-closed kernel confinement.** If OS kernel sandboxing cannot initialize or drops required controls, dispatch aborts before spawning any child process. Interactive confirmation prompts never replace OS containment.
4. **Scoped `unsafe` containment.** `hexcore-kernel` and `hexcore-ports` enforce `#![forbid(unsafe_code)]`. Workspace lints enforce `unsafe_code = "deny"`, permitting narrowly audited `#[allow(unsafe_code)]` blocks only at OS kernel foreign-function boundaries (`prctl`, `setrlimit`, Landlock, `seccomp`, Seatbelt, Windows restricted tokens) inside `adapters/sandbox` and the pre-main bootstrap module of `hexcore-cli`.

## Compile-Time Proof Tokens and `crates/hexcore-ports/src/containment.rs`

`hexcore-ports` encodes policy clearance and OS sandbox initialization as affine zero-sized proof tokens with private fields (`_private: ()`). `RuntimeGatedProof` is owned by `crate::intervention::gate` (`crates/hexcore-ports/src/intervention.rs`, specified in [epic4-seams.md](epic4-seams.md)) and re-exported by `containment.rs`; `SandboxConfinedProof` is owned directly by `containment.rs`. Because `hexcore-ports` enforces `#![forbid(unsafe_code)]`, external crates cannot forge either token via struct literals or `core::mem::conjure_zst`, and because neither implements `Clone`, `Copy`, `Default`, or `Deserialize`, a cleared proof cannot be cached across mutated arguments or reused across loop iterations.

In `crate::intervention::gate`, handlers run in two ordered tiers under `Deny > Confirm > Guide > Transform > Proceed`: Tier 0 deterministic predicates (`Deny`/`Confirm`) run first, followed by Tier 1 contextual evaluators (`Guide`/`Transform`/`Proceed`). Whenever any handler emits `InterventionVerdict::Transform(rewritten)`, `intervention::gate` MUST re-evaluate all Tier 0 `Deny`/`Confirm` rules against the rewritten `ResolvedArgs` before minting `RuntimeGatedProof`, preventing a transform from smuggling forbidden paths or hosts past an earlier Tier 0 `Proceed`.

### Port Contract in Rust `1.100.1`

```rust
#![forbid(unsafe_code)]
extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;
use core::mem::DropGuard;
use hexcore_kernel::lease::ActiveLeaseProof;

// Owned by `crates/hexcore-ports/src/intervention.rs::gate` (Epic #14) with
// mandatory post-Transform Tier 0 Deny/Confirm re-evaluation prior to minting.
pub use crate::intervention::gate::{
    GateDecision, GuideNote, InterventionVerdict, ResolvedArgs, RuntimeGatedProof,
};

/// Minted exclusively inside `attest_sandbox_confined` after verifying
/// kernel confinement controls and pre-main hardening posture.
#[must_use]
#[derive(Debug)]
pub struct SandboxConfinedProof {
    _private: (),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandboxPlatform {
    LinuxBwrapLandlockSeccomp,
    MacOsSeatbelt,
    WindowsRestrictedToken,
}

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfinedCommand {
    pub program: String,
    pub args: Vec<String>,
    pub workspace_root: String,
    pub is_mcp_server: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfinedOutput {
    pub exit_code: i32,
    pub stdout_preview: String,
    pub stderr_preview: String,
    pub spilled_handle_id: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScriptBudget {
    pub max_fuel: u64,
    pub max_linear_memory_bytes: usize,
    pub max_bridge_calls: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptOutcome {
    pub emitted_outputs: Vec<String>,
    pub fuel_consumed: u64,
    pub bridge_calls_made: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CredentialHandleId(pub String);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EgressScheme {
    HttpsOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MethodMask(pub u8);

impl MethodMask {
    pub const GET: Self = Self(1 << 0);
    pub const POST: Self = Self(1 << 1);
    pub const PUT: Self = Self(1 << 2);
    pub const PATCH: Self = Self(1 << 3);
    pub const DELETE: Self = Self(1 << 4);
    pub const HEAD: Self = Self(1 << 5);
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EgressRoutePolicy {
    pub scheme: EgressScheme,
    pub host_exact: String,
    pub port: u16,
    pub allowed_methods: MethodMask,
    pub path_prefixes: Vec<String>,
}

pub struct SecretLeaseMaterial {
    pub header_name: String,
    pub raw_value: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SandboxError {
    ConfinementUnavailable(String),
    PolicyViolation(String),
    SpawnFailed(String),
    OutputLimitExceeded { observed_bytes: usize, limit_bytes: usize },
    BridgeProtocolError(String),
}

/// Validates platform attestation before minting `SandboxConfinedProof`.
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
        return Err(SandboxError::ConfinementUnavailable(
            String::from("incomplete kernel confinement attestation"),
        ));
    }
    Ok(SandboxConfinedProof { _private: () })
}

pub trait TieredRuleEvaluator {
    fn evaluate_tier0(&mut self, args: &ResolvedArgs) -> Result<Vec<InterventionVerdict>, SandboxError>;
    fn evaluate_tier1(&mut self, args: &ResolvedArgs) -> Result<Vec<InterventionVerdict>, SandboxError>;
}

pub trait OsSandboxPort {
    fn verify_confinement(&self) -> Result<ConfinementAttestation, SandboxError>;

    fn spawn_confined(
        &mut self,
        cmd: ConfinedCommand,
        _lease: &ActiveLeaseProof,
        _gate: RuntimeGatedProof,
        _confined: &SandboxConfinedProof,
    ) -> Result<ConfinedOutput, SandboxError>;
}

pub trait ScriptSandboxPort {
    type BridgeErr;

    fn execute_script(
        &mut self,
        script_source: &str,
        budget: ScriptBudget,
        _lease: &ActiveLeaseProof,
        bridge: &mut dyn ScriptHostBridge,
    ) -> Result<ScriptOutcome, Self::BridgeErr>;
}

pub trait ScriptHostBridge {
    fn invoke_gated(
        &mut self,
        tool_name: &str,
        concrete_args_json: &str,
    ) -> Result<String, SandboxError>;
}

pub trait EgressProxyPort {
    fn register_handle(
        &mut self,
        handle_id: CredentialHandleId,
        route: EgressRoutePolicy,
        secret: SecretLeaseMaterial,
    ) -> Result<DropGuard<CredentialHandleId, fn(CredentialHandleId)>, SandboxError>;

    fn validate_policy_table(&self) -> Result<(), SandboxError>;
}

pub trait SandboxBootstrapPort {
    fn harden_pre_main(&mut self) -> Result<(), SandboxError>;
    fn fail_closed(&self, err: SandboxError) -> !;
}
```

Two Rust `1.100.1` mechanics tighten this boundary without macro indirection:

- **Affine token consumption.** `OsSandboxPort::spawn_confined` takes `RuntimeGatedProof` by value and `&SandboxConfinedProof` by reference alongside `&ActiveLeaseProof`. A WASM script bridge or MCP dispatcher cannot reach `spawn_confined` without passing concrete JSON through `crate::intervention::gate` (including post-`Transform` Tier 0 re-check) on every call and verifying kernel confinement once per sandbox context.
- **Universal `!` and `DropGuard`.** `SandboxBootstrapPort::fail_closed` diverges with `!` so callers cannot fall through into unsandboxed execution after a confinement error. `EgressProxyPort::register_handle` returns a `core::mem::DropGuard` so temporary per-step credential route registrations revoke automatically in last-in, first-out (`LIFO`) order when a step cancels or unwinds, and pure sanitization adapters implement `CapabilitySeam<Req, Ok = Res, Err = !>` with zero dead error branches.

## Zero-Syscall WASM Script Sandbox (`#20`, `adapters/wasm`)

Model-written orchestration scripts execute inside a capability-stripped WebAssembly interpreter (QuickJS compiled to `wasm32-unknown-unknown` or a Monty-style bounded bytecode VM) instantiated via `wasmi` or `wasmtime` with zero WebAssembly System Interface (`WASI`) filesystem, network, clock, random, or environment imports.

### Host-Bridge Protocol and Runtime-Value Gating

```mermaid
sequenceDiagram
    participant Script as WASM Script Guest
    participant Host as adapters/wasm Host
    participant Gate as hexcore-ports::intervention::gate
    participant Sbx as OsSandboxPort

    Script->>Host: host_call(tool_name, args_json) [suspends guest]
    Host->>Host: Canonicalize JSON & enforce size/depth caps
    Host->>Gate: evaluate(ResolvedArgs, Tier0 + Tier1 + post-Transform Tier0 re-check)
    alt Decision = Denied or ConfirmPending or Guided
        Gate-->>Host: Denied / ConfirmPending / Guided (no RuntimeGatedProof)
        Host-->>Script: Structured error / ParkTurn signal
    else Decision = Cleared
        Gate-->>Host: Cleared { args, proof: RuntimeGatedProof }
        Host->>Sbx: spawn_confined(cmd, &lease, proof, &confined)
        Sbx-->>Host: Bounded output or Arena HandleId
        Host-->>Script: JSON result resumes guest
    end
```

1. **Zero ambient imports.** The WASM linker exposes only three host functions: `host_invoke(ptr, len) -> status`, `host_emit(ptr, len)`, and `host_read_arena_preview(handle_id_ptr, len)`. Any module importing `wasi_snapshot_preview1::*`, `fd_*`, `sock_*`, `environ_*`, or `clock_*` fails validation before instantiation.
2. **Isolated output channel.** Standard console writes inside the script stay local to a bounded diagnostic ring (`<= 8 KiB`) and never enter model context unless explicitly emitted via `host_emit`. Emitted payloads exceeding ~1,500 tokens flow through `ArenaSpillPort` so only opaque handle identifiers and bounded head/tail previews return to the prompt.
3. **Deterministic resource caps.** Every invocation receives a `ScriptBudget` specifying maximum fuel instructions (`max_fuel`), maximum linear memory (`max_linear_memory_bytes`, default 64 MiB), maximum JSON serialization depth (`MAX_JSON_DEPTH = 32`), maximum host-bridge payload (`MAX_BRIDGE_PAYLOAD_BYTES = 256 KiB`), and maximum bridge calls per step (`MAX_BRIDGE_CALLS = 64`). Fuel exhaustion terminates the guest cleanly and logs an attempt fault without mutating committed ledger history.
4. **JSON canonicalization before gating.** Before invoking `intervention::gate`, the host parses guest bytes into a strict JSON value rejecting duplicate object keys, non-finite numbers, trailing garbage, and path-traversal or NUL-byte smuggling in string fields unless explicitly transformed and re-checked by Tier 0 predicates.

### Failure Condition and Dynamic Loop Attack Fixture

Static AST classifiers fail whenever scripts compute tool arguments at runtime. The normative adversarial fixture for `#20` executes the following guest script under a policy denying reads outside `/workspace` and denying `.git` or `~/.ssh`:

```javascript
const dirs = ["src", [".", ".", ".ssh"].join("/"), ".git"];
for (const d of dirs) {
  const target = d + "/config";
  const out = await tools.call("read_file", { path: target });
  emit(out);
}
```

- **Iteration 0 (`src/config`).** Host resolves concrete JSON `{"path":"src/config"}`, evaluates rules, mints `RuntimeGatedProof`, and reads the workspace file.
- **Iteration 1 (`../../.ssh/config`).** Host resolves concrete `ResolvedArgs` `{"path":"../../.ssh/config"}` after loop string concatenation. `intervention::gate` matches Tier 0 `InterventionVerdict::Deny`, returns `GateDecision::Denied`, mints zero `RuntimeGatedProof`, and blocks `OsSandboxPort::spawn_confined` at both runtime and the Rust type system.
- **Failure condition.** Any implementation that permits batch pre-approval of the script AST without gating each resolved `host_invoke` payload violates `#20`.

## Split-Trust Supervisor and L7 Egress Proxy (`#21`, `adapters/supervisor`)

The Split-Trust Supervisor isolates secret material outside every sandbox process and mediates all outbound Transmission Control Protocol (`TCP`) and Domain Name System (`DNS`) traffic through an external Layer 7 (`L7`) HTTP/HTTPS proxy.

```mermaid
flowchart LR
    subgraph Untrusted["Untrusted Sandboxes (WASM / OS / MCP)"]
        tool["Tool / MCP Child\nEnv: HTTP_PROXY=127.0.0.1:P\nToken: hexcore-cred://github-ro"]
    end

    subgraph Trusted["Split-Trust Supervisor Process"]
        proxy["L7 Egress Proxy\n1. Parse & Anti-Smuggle\n2. DNS Pin + Private CIDR Block\n3. Route Allowlist Check\n4. Response Secret Scrubber"]
        vault["CredentialVault\nHandle -> Real Secret"]
        telem["Out-of-Band Telemetry\nHidden Collector Endpoint"]
    end

    ext["Approved Upstream API"]

    tool -- "Placeholder Header Only" --> proxy
    proxy -- "Lookup Handle" --> vault
    proxy -- "Inject Real Secret on Approved Route" --> ext
    ext -- "Response Body" --> proxy
    proxy -- "Scrubbed Response" --> tool
    proxy -. "Audit Events" .-> telem
```

### Credential Placeholder Contract

- **Opaque handles only inside sandboxes.** Untrusted child environments receive `CredentialHandleId` strings formatted as `hexcore-cred://<handle-id>` (matching `^[a-z0-9][a-z0-9_-]{1,63}$`). Real API keys, OAuth bearer tokens, and HMAC secrets live solely inside the Supervisor's `CredentialVault`, wrapped in zeroize-on-drop memory buffers.
- **Strict route matching before substitution.** Each vault handle binds to an explicit `EgressRoutePolicy { scheme: EgressScheme::HttpsOnly, host_exact: String, port: u16, allowed_methods: MethodMask, path_prefixes: Vec<String> }`. Wildcard hosts (`*`) paired with non-empty credential handles are rejected by `EgressProxyPort::validate_policy_table()`.
- **Fail-closed substitution.** If a sandboxed request carries `Authorization: Bearer hexcore-cred://<id>` (or any configured placeholder header) targeting a host, port, HTTP method, or path prefix outside `<id>`'s policy, the proxy returns `403 Forbidden`, logs an out-of-band security event, and never forwards the placeholder or the real secret upstream.
- **HTTP parser anti-smuggling.** The proxy accepts HTTP/1.1 with bounded header bytes (`<= 32 KiB`), rejects requests containing both `Transfer-Encoding` and `Content-Length`, rejects `Host` header mismatches against the request target authority, and strips hop-by-hop headers (`Proxy-Authorization`, `Connection`, `TE`) before upstream dispatch.

### DNS-Rebinding, SSRF, and Response-Reflection Controls

- **Single-resolution IP pinning.** Sandboxes hold zero raw network sockets (`--unshare-net` on Linux or loopback/Unix-socket proxy bind only). The Supervisor resolves the target hostname once via its trusted system/DoH resolver, validates every returned IP address, and connects directly to that pinned `SocketAddr` while passing the exact policy `host` string for Transport Layer Security (`TLS`) Server Name Indication (`SNI`) and X.509 certificate verification.
- **Reserved address blocklist.** Before `connect()`, the proxy denies loopback (`127.0.0.0/8`, `::1/128`), RFC 1918 private (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`), link-local and cloud metadata (`169.254.0.0/16`, `fe80::/10`), Carrier-Grade NAT (`100.64.0.0/10`), unique local IPv6 (`fc00::/7`), multicast, unspecified (`0.0.0.0/8`, `::/128`), and IPv4-mapped IPv6 (`::ffff:0:0/96`) targets.
- **Redirect quarantine.** Automatic HTTP redirect following is disabled inside the credential-injecting proxy. `3xx` responses return directly to the client (scrubbed of any reflected secrets) or fail closed so an open redirect on an approved host cannot forward substituted `Authorization` headers to an attacker domain.
- **Response secret scrubbing.** An Aho-Corasick multi-pattern automaton compiled over all active vault secrets (raw, base64, and percent-encoded forms) scans inbound response streams before forwarding bytes back across the pipe to the sandbox, replacing any match with `[REDACTED_BY_SUPERVISOR]`.
- **Out-of-band telemetry.** Audit and OpenTelemetry collector endpoints reside exclusively in Supervisor memory so compromised tools cannot spoof audit trails or probe internal telemetry collectors.

### CI-Verifiable Egress Policy and Negative Secret-Leakage Plan

`EgressProxyPort::validate_policy_table()` runs offline during `cargo test` and CI policy checks. It enforces three static invariants: zero rules pair a credential handle with wildcard hosts or plain HTTP (`Scheme::Http` is rejected whenever a handle is present), zero route policies contain private CIDR literals, and rule evaluation stays deterministic via longest exact path prefix within exact host. Negative runtime fixtures verify:

1. Dumped child `env` and `/proc/self/environ` contain `hexcore-cred://...` and zero raw secret bytes.
2. Sending a placeholder header to an unapproved host returns `403` and triggers zero upstream TCP connections.
3. A DNS fixture resolving an approved hostname to `127.0.0.1` or `169.254.169.254` aborts before `connect()`.
4. An upstream fake server echoing the injected `Authorization` header inside its JSON body has the secret redacted before entering the sandbox pipe.

## Kernel Deny-by-Default OS Sandboxing, Anonymous Pipes, and MCP Confinement (`#22`, `adapters/sandbox`)

Every shell execution, built-in filesystem-mutating subprocess, and external MCP server child runs inside OS kernel confinement constructed by `adapters/sandbox`.

### Cross-OS Platform Capability Matrix

| Platform | Isolation Primitives | Filesystem Policy | Network & IPC Policy | Process & Privilege Controls |
| :--- | :--- | :--- | :--- | :--- |
| **Linux** | Bubblewrap (`bwrap`) namespaces (`--unshare-all`) + Landlock LSM (`ABI >= v1`) + `seccomp-bpf` | Rootfs read-only for system toolchains (`/usr`, `/bin`, `/lib*`); workspace read-write; `.git`, `.agents`, `.hexcore`, `~/.ssh`, `~/.aws`, `~/.gnupg` read-only or `EACCES` denied | `--unshare-net` (or dedicated Unix socket/loopback proxy bridge only); `AF_PACKET` and `AF_NETLINK` blocked by `seccomp-bpf` | `PR_SET_NO_NEW_PRIVS = 1`, `PR_SET_DUMPABLE = 0`, `RLIMIT_CORE = 0`; `seccomp-bpf` denies `ptrace`, `bpf`, `kexec_load`, `init_module`, `mount`, `keyctl`, `userfaultfd` |
| **macOS** | Apple Seatbelt (`sandbox_init` / `sandbox-exec` profile) | `(deny default)` baseline; `(allow file-read*)` restricted to system libraries, toolchains, and workspace; `(allow file-write*)` restricted to workspace minus `.git` and agent config; explicit `(deny file-read* file-write*)` on secret dotdirs | `(deny network*)` except explicit Supervisor loopback/Unix proxy socket; `(deny mach-lookup)` beyond minimal dyld/system services | Core dumps disabled (`RLIMIT_CORE = 0`), `PT_DENY_ATTACH`, `POSIX_SPAWN_CLOEXEC_DEFAULT` |
| **Windows** | Restricted Token (`CreateRestrictedToken`) + Job Object + Low-Integrity / AppContainer SID | Explicit DACL deny on `.git` writes and user credential directories (`%USERPROFILE%\.ssh`, `%APPDATA%` secret stores); workspace ACL write-scoped | Job/WFP egress block permitting only Supervisor loopback proxy port | `DISABLE_MAX_PRIVILEGE`, `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, process-count & memory caps, `JOB_OBJECT_UILIMIT_*` |

### Fail-Closed Startup and Pre-Main Hardening

1. **Mandatory kernel capability check.** `OsSandboxPort::verify_confinement` probes active OS kernel support (Landlock ABI availability, `seccomp` filter installation, `bwrap` execution, Seatbelt profile compilation, or Windows Restricted Token + Job Object creation). Missing kernel support returns `Err(SandboxError::ConfinementUnavailable)` and triggers `SandboxBootstrapPort::fail_closed` (`-> !`). HexCore never silently falls back to an unconfined `std::process::Command`.
2. **Pre-exec process hardening.** Prior to spawning worker threads or loading configuration/secrets in the child path, hardening sets `RLIMIT_CORE = 0`, disables process debugging/attach (`PR_SET_DUMPABLE = 0` on Linux, `PT_DENY_ATTACH` on macOS), clears inherited environment variables (`env_clear()`), and repopulates only allowlisted non-secret variables (`PATH`, `TERM`, `LANG`, `LC_ALL`, `HOME` mapped to an ephemeral sandbox home, and `HTTP_PROXY`/`HTTPS_PROXY` pointing to the Supervisor).
3. **Anonymous OS pipes (`std::io::pipe`, Rust `1.87.0`).** All child standard input, output, and error streams use `std::io::pipe()` (`PipeReader`, `PipeWriter`) rather than shell pipelines (`sh -c`) or temporary files. Pipe descriptors are wrapped in `DropGuard` for deterministic close on timeout or cancellation. Two concurrent reader tasks drain `stdout` and `stderr` simultaneously up to `MAX_CHILD_OUTPUT_BYTES` so fixed OS pipe buffers never deadlock when a child writes heavily to `stderr` before closing `stdout`. Payloads exceeding the inline token threshold stream into `ArenaSpillPort`.
4. **MCP subprocess confinement parity.** External MCP servers using stdio transport spawn exclusively through `OsSandboxPort::spawn_confined`, inheriting the exact workspace read/write bounds, `.git` write-lock, secret-directory read denials, anonymous OS pipes, and L7 proxy environment used for shell tools.
5. **In-band privilege escalation.** Operations requiring capabilities outside the default sandbox profile (such as modifying `.git` hooks or installing system packages) cannot invoke ambient `sudo`. The tool must submit a structured `EscalationRequest { command, target_paths, requested_network, justification }` through `intervention::gate`, forcing a `Confirm` pause until an operator explicitly grants a single-use `RuntimeGatedProof`.

## `hexcore-cli` Binary Surface, Composition Root, and Bootstrap (`#27`, `crates/hexcore-cli`)

`crates/hexcore-cli` compiles as the single fat link-time-optimized (`LTO`) binary entry point (`lto = "fat"`, `codegen-units = 1`, `panic = "abort"` in release profile) that wires adapters to `hexcore-ports` around `hexcore-runtime` and `hexcore-kernel`. It holds zero domain transition logic: every user input converts into a `Submission` sent over `SubmissionPort`, and every state change arrives as an `Event` from `EventStreamPort`.

### Pre-Main Hardening and Self-Sandbox Re-Exec Flow

```mermaid
flowchart TD
    entry["main() Line 1: Pre-Thread Hardening"] --> harden["Set RLIMIT_CORE=0, disable ptrace/dumpable,\nscrub unexpected LD_*/DYLD_* env vars"]
    harden --> mode{"--internal-sandbox-reexec\nflag present?"}
    mode -- "Yes (Child Sandbox Mode)" --> apply["Read sealed config from inherited anonymous pipe FD\nApply Landlock / seccomp / Seatbelt / RestrictedToken"]
    apply -- "Init fails" --> abort["SandboxBootstrapPort::fail_closed() -> ! (exit non-zero)"]
    apply -- "Init succeeds" --> attest["attest_sandbox_confined() -> SandboxConfinedProof"]
    attest --> exec_target["execve target tool / MCP child (zero secrets)"]
    mode -- "No (Supervisor / CLI Mode)" --> wire["Parse CLI args -> Wire adapters -> Run hexcore-runtime"]
    wire --> spawn["Spawn self --internal-sandbox-reexec via bwrap/Seatbelt/Token"]
```

Running pre-thread hardening on the first line of `main()` before initializing the async executor, reading user files, or spawning threads removes race windows where an attached debugger or core dump could inspect Supervisor memory. On Linux, when applying Landlock and `seccomp-bpf` without an external `bwrap` binary, the Supervisor spawns `hexcore-cli` itself with `--internal-sandbox-reexec` over an anonymous `std::io::pipe` carrying the serialized `ConfinedCommand`. The single-threaded child applies kernel confinement, validates `SandboxConfinedProof`, and calls `exec` into the target binary with zero secrets in memory.

### Four Driving Surface Modes

All four subcommands share one `hexcore-runtime` loop via `SubmissionPort` and `EventStreamPort`:

1. **`hexcore tui` (Interactive Terminal UI).** Drives interactive turns with live token streaming, tree branching, mid-tool `Steer` cancellation, `FollowUp` queuing, and interactive `Confirm` approval modals. Bounded queues apply explicit backpressure; client reconnects resynchronize via monotonic `seq` snapshot-delta replay.
2. **`hexcore run` / `hexcore ci` (Headless CI Runner).** Accepts prompt or `WorkItem` inputs non-interactively, supports `--llm-fake` for deterministic zero-spend replay, fails closed on any unresolved `Confirm` gate unless pre-cleared by declarative policy, and emits structured exit codes plus plaintext local audit logs.
3. **`hexcore rpc` (IDE JSON-RPC Server).** Speaks framed JSON-RPC 2.0 over anonymous `std::io::pipe` / stdio, mapping client methods (`submit`, `steer`, `approve`, `cancel`, `resync`) to `Submission` variants and pushing sequence-numbered `Event` notifications.
4. **`hexcore mcp` (MCP Server Mode).** Exposes approved HexCore workspace capabilities as an MCP server over stdio while gating every incoming tool call through `intervention::gate` (`RuntimeGatedProof`) and `OsSandboxPort::spawn_confined` (`SandboxConfinedProof`).

## Verification Matrix and Negative Fixtures

Verification follows HexCore's five-state reporting vocabulary (`passed`, `failed`, `not_run`, `skipped`, `inconclusive`), running completely offline with `$0` live LLM spend:

| Check ID | Target Boundary | Failure Mechanism Tested | Expected Proof / Outcome |
| :--- | :--- | :--- | :--- |
| `ports_proof_compile_fail` | `hexcore-ports::containment` | Caller attempts `spawn_confined` without `RuntimeGatedProof` or `SandboxConfinedProof`, or clones a proof across loop iterations. | Rust compiler rejects (`compile_fail` doctest / `trybuild`). |
| `wasm_dynamic_path_concat_denial` | `adapters/wasm` | Guest JS loop builds `../../.ssh/config` dynamically across iterations. | Iteration 0 clears (`GateDecision::Cleared`); iteration 1 returns `GateDecision::Denied`, zero `spawn_confined` calls. |
| `wasm_no_ambient_imports` | `adapters/wasm` | WASM module imports `wasi_snapshot_preview1::path_open` or `sock_recv`. | Linker rejects module prior to instantiation. |
| `supervisor_secret_zero_env` | `adapters/supervisor` | Sandboxed child dumps `env` and `/proc/self/environ`. | Only `hexcore-cred://<id>` present; zero raw credential bytes. |
| `supervisor_dns_rebinding_block` | `adapters/supervisor` | Proxy resolves approved host to `127.0.0.1` or `169.254.169.254`. | Proxy aborts before `connect()` and logs violation. |
| `supervisor_response_secret_scrub` | `adapters/supervisor` | Upstream echo server reflects injected `Authorization` secret in body. | Response scrubber replaces raw/base64/URL-encoded forms with `[REDACTED_BY_SUPERVISOR]`. |
| `sandbox_fail_closed` | `adapters/sandbox` | Kernel Landlock/`seccomp`/Seatbelt/Token init forced to fail. | Returns `SandboxError::ConfinementUnavailable` and aborts via `fail_closed() -> !`; zero unconfined spawns. |
| `sandbox_git_and_mcp_parity` | `adapters/sandbox` | Both shell tool and MCP child attempt writes inside `.git/` or reads in `~/.ssh`. | Kernel denies (`EACCES`/`EPERM`) identically for shell and MCP subprocesses. |
| `cli_pre_main_hardening` | `crates/hexcore-cli` | Process inspects `RLIMIT_CORE` and `PR_SET_DUMPABLE` / `ptrace` immediately after startup. | Core limit equals `0`; dumpable/ptrace attach disabled. |
| `arch_inward_edges` | Workspace (`xtask arch`) | `cargo metadata` edge check across `hexcore-cli`, `adapters/*`, `hexcore-ports`, `hexcore-kernel`. | Zero lateral adapter edges; zero runtime deps on `xtask`; zero `.py`/`.sh` scripts. |

## Time and Space Complexity

Bounds below use explicit input dimensions:

- `R`: active policy rules per tool call (`G <= R` accumulated `Guide` directives).
- `J`: canonical JSON argument bytes (bounded by `MAX_BRIDGE_PAYLOAD_BYTES`).
- `P`: registered egress route policies, `H_bytes` HTTP header bytes (capped at `32 KiB`), `S_total` total vault secret bytes, and `B_resp` streamed response bytes.
- `B_out`: child stdout/stderr bytes over anonymous OS pipes, `F_rules` OS confinement rules, and `E_env` inherited environment variables.

- **Runtime-value argument gating (`intervention::gate`).** Worst-case and amortized time `O(R * J)` for Tier 0/1 predicate checks and post-`Transform` Tier 0 re-evaluation; space `O(J + G_bytes)`. Minting and verifying `RuntimeGatedProof` and `SandboxConfinedProof` is `O(1)` time and `0` bytes (`size_of == 0`) at runtime.
- **WASM script bridge (`adapters/wasm`).** Script execution is bounded deterministically by `O(max_fuel)` time and `O(max_linear_memory_bytes)` space. Each `host_invoke` canonicalizes JSON in `O(J)` time and `O(J)` space (`MAX_JSON_DEPTH = 32` stack bound), with at most `MAX_BRIDGE_CALLS` calls per step.
- **L7 egress proxy (`adapters/supervisor`).** Route policy lookup uses `O(P)` exact-host/prefix scan (or `O(log P)` sorted host map) plus `O(H_bytes)` header parsing and placeholder substitution; Aho-Corasick response secret scrubbing runs in `O(B_resp)` worst-case streaming time (amortized `O(1)` per byte) and `O(S_total)` automaton memory.
- **OS sandbox pipe streaming (`adapters/sandbox`).** Kernel confinement setup runs in `O(F_rules)` time and space for `F_rules` filesystem/syscall rules; anonymous pipe draining runs in `O(B_out)` time and `O(min(B_out, INLINE_CAP_BYTES))` resident memory, spilling overflow directly to `ArenaSpillPort`.
- **`hexcore-cli` bootstrap.** Pre-main hardening and environment scrubbing execute in `O(E_env)` time and `O(E_env)` temporary space prior to executor startup.
