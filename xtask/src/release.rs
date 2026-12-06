//! Pure-Rust release channel preflight, binary path-leak scan, and SHA-256 packaging.
//!
//! Supported tag grammar:
//! - Alpha:  `vX.Y.Z-alpha.N` (N >= 1, pre-release from `develop`)
//! - Beta:   `vX.Y.Z-beta.N`  (N >= 1, pre-release from `develop` or `release/*`)
//! - RC:     `vX.Y.Z-rc.N`    (N >= 1, pre-release from `release/*`)
//! - Stable: `vX.Y.Z`         (full release from `main`)
//!
//! Time complexity: O(B_bin) for single-pass streaming SHA-256 and host-path leak scan
//! over the compiled release binary of size B_bin; O(|tag|) for tag parsing.
//! Space complexity: O(1) fixed 64-byte SHA-256 state + O(64 KiB) streaming read buffer.

use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReleaseChannel {
    Alpha,
    Beta,
    Rc,
    Stable,
}

impl ReleaseChannel {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Alpha => "alpha",
            Self::Beta => "beta",
            Self::Rc => "rc",
            Self::Stable => "stable",
        }
    }

    pub(crate) const fn is_prerelease(self) -> bool {
        !matches!(self, Self::Stable)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedTag {
    pub(crate) raw: String,
    pub(crate) major: u64,
    pub(crate) minor: u64,
    pub(crate) patch: u64,
    pub(crate) channel: ReleaseChannel,
    pub(crate) pre_num: Option<u64>,
}

impl ParsedTag {
    pub(crate) fn base_version(&self) -> String {
        format!("{}.{}.{}", self.major, self.minor, self.patch)
    }
}

pub(crate) fn parse_release_tag(tag: &str) -> Result<ParsedTag, String> {
    let rest = tag
        .strip_prefix('v')
        .ok_or_else(|| format!("release tag must start with 'v': {tag}"))?;
    let (core, pre) = match rest.split_once('-') {
        Some((c, p)) => (c, Some(p)),
        None => (rest, None),
    };

    let mut nums = core.split('.');
    let major = parse_semver_num(nums.next(), "major", tag)?;
    let minor = parse_semver_num(nums.next(), "minor", tag)?;
    let patch = parse_semver_num(nums.next(), "patch", tag)?;
    if nums.next().is_some() {
        return Err(format!("unexpected extra version component in tag: {tag}"));
    }

    let (channel, pre_num) = match pre {
        None => (ReleaseChannel::Stable, None),
        Some(suffix) => {
            let (chan_str, num_str) = suffix.split_once('.').ok_or_else(|| {
                format!("prerelease suffix must be <alpha|beta|rc>.<N> in tag: {tag}")
            })?;
            let channel = match chan_str {
                "alpha" => ReleaseChannel::Alpha,
                "beta" => ReleaseChannel::Beta,
                "rc" => ReleaseChannel::Rc,
                other => {
                    return Err(format!(
                        "unsupported release channel '{other}' in tag {tag}; expected alpha, beta, or rc"
                    ));
                }
            };
            let n = parse_semver_num(Some(num_str), "prerelease", tag)?;
            if n == 0 {
                return Err(format!(
                    "prerelease sequence number must be >= 1 in tag: {tag}"
                ));
            }
            (channel, Some(n))
        }
    };

    Ok(ParsedTag {
        raw: tag.to_string(),
        major,
        minor,
        patch,
        channel,
        pre_num,
    })
}

fn parse_semver_num(part: Option<&str>, label: &str, tag: &str) -> Result<u64, String> {
    let s = part.ok_or_else(|| format!("missing {label} component in tag: {tag}"))?;
    if s.is_empty() || (s.len() > 1 && s.starts_with('0')) {
        return Err(format!("invalid {label} component '{s}' in tag: {tag}"));
    }
    s.parse::<u64>()
        .map_err(|_| format!("non-numeric {label} component '{s}' in tag: {tag}"))
}

fn read_workspace_version(root: &Path) -> Result<String, String> {
    let cargo_toml = fs::read_to_string(root.join("Cargo.toml"))
        .map_err(|e| format!("failed to read root Cargo.toml: {e}"))?;
    let mut in_ws_pkg = false;
    for raw_line in cargo_toml.lines() {
        let line = raw_line.trim();
        if line.starts_with('[') {
            in_ws_pkg = line == "[workspace.package]";
            continue;
        }
        if in_ws_pkg && let Some(rest) = line.strip_prefix("version") {
            let rest = rest.trim_start();
            if let Some(val) = rest.strip_prefix('=') {
                let val = val.trim().trim_matches('"');
                if !val.is_empty() {
                    return Ok(val.to_string());
                }
            }
        }
    }
    Err("missing [workspace.package].version in root Cargo.toml".into())
}

pub(crate) fn preflight_tag(root: &Path, tag: &str) -> Result<ParsedTag, String> {
    let parsed = parse_release_tag(tag)?;
    let ws_version = read_workspace_version(root)?;
    let expected = parsed.base_version();
    if ws_version != expected {
        return Err(format!(
            "tag {tag} base version {expected} does not match Cargo.toml [workspace.package].version {ws_version}"
        ));
    }

    if parsed.channel == ReleaseChannel::Stable {
        verify_main_ancestry(root, tag)?;
    }

    write_github_output(&parsed)?;
    println!(
        "[passed] preflight_tag: tag={} channel={} prerelease={} base_version={}",
        parsed.raw,
        parsed.channel.as_str(),
        parsed.channel.is_prerelease(),
        expected
    );
    Ok(parsed)
}

fn verify_main_ancestry(root: &Path, tag: &str) -> Result<(), String> {
    let ref_check = Command::new("git")
        .args([
            "rev-parse",
            "--verify",
            "--quiet",
            "refs/remotes/origin/main",
        ])
        .current_dir(root)
        .output();
    let Ok(ref_out) = ref_check else {
        return Ok(());
    };
    if !ref_out.status.success() {
        return Ok(());
    }
    let status = Command::new("git")
        .args([
            "merge-base",
            "--is-ancestor",
            "HEAD",
            "refs/remotes/origin/main",
        ])
        .current_dir(root)
        .status()
        .map_err(|e| format!("failed to run git merge-base: {e}"))?;
    if !status.success() {
        return Err(format!(
            "stable tag {tag} must be cut from a commit reachable from origin/main"
        ));
    }
    Ok(())
}

fn write_github_output(parsed: &ParsedTag) -> Result<(), String> {
    let Ok(out_path) = env::var("GITHUB_OUTPUT") else {
        return Ok(());
    };
    if out_path.is_empty() {
        return Ok(());
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&out_path)
        .map_err(|e| format!("failed to open GITHUB_OUTPUT: {e}"))?;
    writeln!(file, "tag={}", parsed.raw).map_err(|e| e.to_string())?;
    writeln!(file, "channel={}", parsed.channel.as_str()).map_err(|e| e.to_string())?;
    writeln!(file, "prerelease={}", parsed.channel.is_prerelease()).map_err(|e| e.to_string())?;
    writeln!(file, "base_version={}", parsed.base_version()).map_err(|e| e.to_string())?;
    Ok(())
}

pub(crate) fn package_release(root: &Path, tag: &str, out_dir: &Path) -> Result<(), String> {
    let parsed = preflight_tag(root, tag)?;
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create {}: {e}", out_dir.display()))?;

    let mut rustflags = env::var("RUSTFLAGS").unwrap_or_default();
    if !rustflags.is_empty() {
        rustflags.push(' ');
    }
    rustflags.push_str(&format!("--remap-path-prefix={}=/hexcore", root.display()));
    if let Ok(home) = env::var("HOME")
        && !home.is_empty()
    {
        rustflags.push_str(&format!(" --remap-path-prefix={home}=/build-home"));
    }

    let status = Command::new("cargo")
        .args(["build", "--release", "--locked", "-p", "hexcore-cli"])
        .env("RUSTFLAGS", &rustflags)
        .current_dir(root)
        .status()
        .map_err(|e| format!("failed to spawn cargo build --release: {e}"))?;
    if !status.success() {
        return Err("cargo build --release --locked -p hexcore-cli failed".into());
    }

    let target_dir = resolve_target_dir(root)?;
    let bin_ext = if cfg!(windows) { ".exe" } else { "" };
    let built_bin = target_dir
        .join("release")
        .join(format!("hexcore-cli{bin_ext}"));
    if !built_bin.is_file() {
        return Err(format!("expected built binary at {}", built_bin.display()));
    }

    let (sha256, size_bytes) = scan_and_hash_binary(&built_bin)?;
    let artifact_name = format!(
        "hexcore-cli-{}-{}-{}{}",
        parsed.raw,
        env::consts::OS,
        env::consts::ARCH,
        bin_ext
    );
    let artifact_path = out_dir.join(&artifact_name);
    fs::copy(&built_bin, &artifact_path)
        .map_err(|e| format!("failed to copy binary to {}: {e}", artifact_path.display()))?;

    let sums_path = out_dir.join("SHA256SUMS");
    fs::write(&sums_path, format!("{sha256}  {artifact_name}\n"))
        .map_err(|e| format!("failed to write {}: {e}", sums_path.display()))?;

    let manifest_path = out_dir.join("RELEASE-MANIFEST.json");
    let manifest = format!(
        "{{\n  \"tag\": \"{}\",\n  \"channel\": \"{}\",\n  \"prerelease\": {},\n  \"base_version\": \"{}\",\n  \"artifact\": \"{}\",\n  \"sha256\": \"{}\",\n  \"size_bytes\": {}\n}}\n",
        parsed.raw,
        parsed.channel.as_str(),
        parsed.channel.is_prerelease(),
        parsed.base_version(),
        artifact_name,
        sha256,
        size_bytes
    );
    fs::write(&manifest_path, manifest)
        .map_err(|e| format!("failed to write {}: {e}", manifest_path.display()))?;

    println!(
        "[passed] package: artifact={} size_bytes={} sha256={}",
        artifact_name, size_bytes, sha256
    );
    Ok(())
}

/// Resolves Cargo's effective target directory via `cargo metadata`, honoring
/// `CARGO_TARGET_DIR`, `.cargo/config.toml`, and user-level Cargo config.
fn resolve_target_dir(root: &Path) -> Result<PathBuf, String> {
    let output = Command::new("cargo")
        .args(["metadata", "--no-deps", "--format-version", "1"])
        .current_dir(root)
        .output()
        .map_err(|e| format!("failed to run cargo metadata: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "cargo metadata failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let stdout = String::from_utf8(output.stdout)
        .map_err(|e| format!("cargo metadata output is not valid UTF-8: {e}"))?;
    let json = crate::json::Json::parse(&stdout)?;
    let dir = json
        .field("target_directory")
        .and_then(crate::json::Json::as_str)
        .ok_or_else(|| "cargo metadata missing target_directory".to_string())?;
    Ok(PathBuf::from(dir))
}

/// Streams the binary in 64 KiB chunks to compute SHA-256 and detect leaked host paths.
fn scan_and_hash_binary(path: &Path) -> Result<(String, u64), String> {
    let mut file =
        File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    let mut tail = Vec::new();
    let mut total = 0u64;

    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        let chunk = &buf[..n];
        hasher.update(chunk);
        total = total.saturating_add(n as u64);

        // Overlap 16 bytes across chunk boundaries so needles never split across reads.
        let mut window = Vec::with_capacity(tail.len() + n);
        window.extend_from_slice(&tail);
        window.extend_from_slice(chunk);
        if let Some(leaked) = find_host_path_leak(&window) {
            return Err(format!(
                "leaked host path prefix '{leaked}' found in release binary {}",
                path.display()
            ));
        }
        tail.clear();
        let keep = window.len().min(16);
        tail.extend_from_slice(&window[window.len() - keep..]);
    }

    Ok((hasher.finalize_hex(), total))
}

fn find_host_path_leak(bytes: &[u8]) -> Option<&'static str> {
    const NEEDLES: &[(&[u8], &str)] = &[(b"/home/", "/home/"), (b"/Users/", "/Users/")];
    for &(needle, label) in NEEDLES {
        if bytes.windows(needle.len()).any(|w| w == needle) {
            return Some(label);
        }
    }
    None
}

/// Minimal FIPS 180-4 SHA-256 implementation (`#![forbid(unsafe_code)]`, zero external deps).
struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    const fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            block: [0u8; 64],
            block_len: 0,
            total_bytes: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.saturating_add(data.len() as u64);
        if self.block_len > 0 {
            let take = (64 - self.block_len).min(data.len());
            self.block[self.block_len..self.block_len + take].copy_from_slice(&data[..take]);
            self.block_len += take;
            data = &data[take..];
            if self.block_len == 64 {
                let blk = self.block;
                self.compress(&blk);
                self.block_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[..64]);
            self.compress(&blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.block[..data.len()].copy_from_slice(data);
            self.block_len = data.len();
        }
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.block[self.block_len] = 0x80;
        self.block_len += 1;
        if self.block_len > 56 {
            self.block[self.block_len..64].fill(0);
            let blk = self.block;
            self.compress(&blk);
            self.block_len = 0;
        }
        self.block[self.block_len..56].fill(0);
        self.block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.block;
        self.compress(&blk);

        let mut out = String::with_capacity(64);
        for word in self.state {
            use std::fmt::Write as _;
            let _ = write!(out, "{word:08x}");
        }
        out
    }

    fn compress(&mut self, blk: &[u8; 64]) {
        let mut w = [0u32; 64];
        let (words, _) = blk.as_chunks::<4>();
        for (slot, chunk) in w.iter_mut().take(16).zip(words) {
            *slot = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for (&wi, &ki) in w.iter().zip(Self::K.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(ki)
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_alpha_beta_rc_and_stable_tags() {
        let a = parse_release_tag("v0.1.0-alpha.1").expect("alpha tag");
        assert_eq!(a.channel, ReleaseChannel::Alpha);
        assert!(a.channel.is_prerelease());
        assert_eq!(a.pre_num, Some(1));
        assert_eq!(a.base_version(), "0.1.0");

        let b = parse_release_tag("v0.1.0-beta.3").expect("beta tag");
        assert_eq!(b.channel, ReleaseChannel::Beta);
        assert!(b.channel.is_prerelease());
        assert_eq!(b.pre_num, Some(3));

        let rc = parse_release_tag("v1.2.3-rc.2").expect("rc tag");
        assert_eq!(rc.channel, ReleaseChannel::Rc);
        assert!(rc.channel.is_prerelease());

        let s = parse_release_tag("v1.2.3").expect("stable tag");
        assert_eq!(s.channel, ReleaseChannel::Stable);
        assert!(!s.channel.is_prerelease());
        assert_eq!(s.pre_num, None);
    }

    #[test]
    fn rejects_invalid_release_tags() {
        for bad in [
            "0.1.0",
            "v0.1",
            "v0.1.0-alpha.0",
            "v0.1.0-alpha.01",
            "v0.1.0-nightly.1",
            "v0.1.0-beta",
            "v01.0.0",
        ] {
            assert!(
                parse_release_tag(bad).is_err(),
                "expected tag '{bad}' to be rejected"
            );
        }
    }

    #[test]
    fn sha256_matches_fips_180_4_vectors() {
        assert_eq!(
            Sha256::new().finalize_hex(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let mut h = Sha256::new();
        h.update(b"abc");
        assert_eq!(
            h.finalize_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn detects_host_path_leaks() {
        assert_eq!(find_host_path_leak(b"clean /hexcore/bin"), None);
        assert_eq!(
            find_host_path_leak(b"oops /home/dev/HexCore"),
            Some("/home/")
        );
        assert_eq!(
            find_host_path_leak(b"oops /Users/dev/HexCore"),
            Some("/Users/")
        );
    }
}
