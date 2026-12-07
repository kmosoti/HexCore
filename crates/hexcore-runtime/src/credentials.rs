//! Non-interactive owner-only (`0600`) credential storage and zeroizing resolution
//! shared across `hexcore-cli` and `xtask`.
//!
//! Security invariants:
//! - Credentials live solely in outer composition roots and are wrapped into
//!   zeroizing [`ZeroizingString`] / [`SecretLeaseMaterial`] values before
//!   entering L7 egress adapters.
//! - Every loaded or serialized secret buffer uses `core::hint::black_box` and
//!   `compiler_fence(Ordering::SeqCst)` inside `Drop` so LTO dead-store
//!   elimination cannot elide zeroization across normal or `?` early-return paths.
//! - On Unix, the store directory is enforced `0700` and the credential file is
//!   written atomically via a `0600` temp file + rename; loading fails closed
//!   if group or world permission bits (`0o077`) are set.
//!
//! Time complexity: `O(K + B)`, where `K` is stored providers and `B` is file size.
//! Space complexity: `O(B)` in-memory map, zeroized on drop.

use core::fmt;
use core::ops::Deref;
use core::sync::atomic::{Ordering, compiler_fence};
use std::collections::BTreeMap;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use hexcore_ports::containment::SecretLeaseMaterial;
use llm_openai_compat::{OpenAiCompatConfig, ProviderPreset};

/// RAII secret string wrapper that zeroizes its backing buffer on [`Drop`]
/// using volatile/black-box writes and a compiler fence.
pub struct ZeroizingString(String);

impl ZeroizingString {
    /// Wraps `secret` in an RAII zeroizing guard (`O(1)`).
    #[must_use]
    pub const fn new(secret: String) -> Self {
        Self(secret)
    }

    /// Borrows the underlying secret slice (`O(1)`).
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Deref for ZeroizingString {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for ZeroizingString {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for ZeroizingString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ZeroizingString([REDACTED])")
    }
}

impl Drop for ZeroizingString {
    fn drop(&mut self) {
        zeroize_string(&mut self.0);
    }
}

/// Resolves the canonical credential store path without hardcoded host paths.
pub fn default_store_path() -> Result<PathBuf, String> {
    if let Ok(explicit) = env::var("HEXCORE_CREDENTIALS_PATH")
        && !explicit.trim().is_empty()
    {
        return Ok(PathBuf::from(explicit));
    }
    #[cfg(unix)]
    {
        if let Ok(xdg) = env::var("XDG_CONFIG_HOME")
            && !xdg.trim().is_empty()
        {
            return Ok(PathBuf::from(xdg).join("hexcore").join("credentials.env"));
        }
        if let Ok(home) = env::var("HOME")
            && !home.trim().is_empty()
        {
            return Ok(PathBuf::from(home)
                .join(".config")
                .join("hexcore")
                .join("credentials.env"));
        }
        Err(String::from(
            "cannot resolve credential store path: neither XDG_CONFIG_HOME nor HOME is set",
        ))
    }
    #[cfg(windows)]
    {
        if let Ok(appdata) = env::var("APPDATA")
            && !appdata.trim().is_empty()
        {
            return Ok(PathBuf::from(appdata)
                .join("hexcore")
                .join("credentials.env"));
        }
        Err(String::from(
            "cannot resolve credential store path: APPDATA is not set",
        ))
    }
    #[cfg(not(any(unix, windows)))]
    {
        Err(String::from(
            "credential store path requires HEXCORE_CREDENTIALS_PATH on this platform",
        ))
    }
}

/// Validates a provider name and raw secret before storing.
fn validate_entry(provider: &str, secret: &str) -> Result<(), String> {
    if provider.is_empty()
        || !provider
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(format!("invalid provider identifier `{provider}`"));
    }
    if secret.is_empty() {
        return Err(String::from("API key must not be empty"));
    }
    if secret.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(String::from(
            "API key contains control characters or newlines",
        ));
    }
    Ok(())
}

/// Loads all stored credentials from `path`, enforcing owner-only permissions on Unix
/// and wrapping every secret in [`ZeroizingString`].
pub fn load_store(path: &Path) -> Result<BTreeMap<String, ZeroizingString>, String> {
    if !path.exists() {
        return Ok(BTreeMap::new());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(path)
            .map_err(|e| format!("failed to stat {}: {e}", path.display()))?
            .permissions()
            .mode();
        if (mode & 0o077) != 0 {
            return Err(format!(
                "refusing to read credential store {} with insecure mode {:04o}; run `chmod 600 {}`",
                path.display(),
                mode & 0o777,
                path.display()
            ));
        }
    }
    let raw = ZeroizingString::new(
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?,
    );
    let mut entries = BTreeMap::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = trimmed.split_once('=') {
            let key = k.trim();
            let val = v.trim();
            if !key.is_empty() && !val.is_empty() {
                entries.insert(key.to_owned(), ZeroizingString::new(val.to_owned()));
            }
        }
    }
    Ok(entries)
}

/// Atomically writes `entries` to `path` with `0700` dir and `0600` file permissions on Unix.
pub fn save_store(path: &Path, entries: &BTreeMap<String, ZeroizingString>) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
            if !parent.exists() {
                fs::DirBuilder::new()
                    .recursive(true)
                    .mode(0o700)
                    .create(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
            fs::set_permissions(parent, fs::Permissions::from_mode(0o700))
                .map_err(|e| format!("failed to chmod 700 {}: {e}", parent.display()))?;
        }
        #[cfg(not(unix))]
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
    }

    let tmp_path = path.with_extension(format!("tmp.{}", std::process::id()));
    let mut buf = String::from("# HexCore local API credentials (owner-only 0600)\n");
    for (k, v) in entries {
        if let Err(err) = validate_entry(k, v) {
            zeroize_string(&mut buf);
            return Err(err);
        }
        buf.push_str(k);
        buf.push('=');
        buf.push_str(v);
        buf.push('\n');
    }
    let serialized = ZeroizingString::new(buf);

    let write_res = (|| -> Result<(), String> {
        let mut opts = OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts
            .open(&tmp_path)
            .map_err(|e| format!("failed to create {}: {e}", tmp_path.display()))?;
        file.write_all(serialized.as_bytes())
            .map_err(|e| format!("failed to write {}: {e}", tmp_path.display()))?;
        file.sync_all()
            .map_err(|e| format!("failed to sync {}: {e}", tmp_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600))
                .map_err(|e| format!("failed to chmod 600 {}: {e}", tmp_path.display()))?;
        }
        fs::rename(&tmp_path, path)
            .map_err(|e| format!("failed to rename into {}: {e}", path.display()))?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

/// Stores or replaces a provider's API key in the local credential store.
pub fn store_provider_key(path: &Path, provider: &str, raw_key: &str) -> Result<(), String> {
    let trimmed = raw_key.trim();
    validate_entry(provider, trimmed)?;
    let mut entries = load_store(path)?;
    entries.insert(
        provider.to_owned(),
        ZeroizingString::new(trimmed.to_owned()),
    );
    save_store(path, &entries)
}

/// Removes a provider's API key from the local credential store.
pub fn clear_provider_key(path: &Path, provider: &str) -> Result<bool, String> {
    if !path.exists() {
        return Ok(false);
    }
    let mut entries = load_store(path)?;
    let removed = entries.remove(provider).is_some();
    if removed {
        save_store(path, &entries)?;
    }
    Ok(removed)
}

/// Loads a single provider's API key into a zeroizing [`SecretLeaseMaterial`].
pub fn load_provider_secret(
    path: &Path,
    provider: &str,
) -> Result<Option<SecretLeaseMaterial>, String> {
    let mut entries = load_store(path)?;
    Ok(entries
        .remove(provider)
        .map(|raw| OpenAiCompatConfig::bearer_secret(&raw)))
}

/// Resolves an API key non-interactively from environment or owner-only `0600` credential store.
pub fn resolve_api_key_noninteractive(
    preset: ProviderPreset,
) -> Result<Option<SecretLeaseMaterial>, String> {
    if let Ok(env_raw) = env::var(preset.env_var_name()) {
        let env_val = ZeroizingString::new(env_raw);
        if !env_val.trim().is_empty() {
            return Ok(Some(OpenAiCompatConfig::bearer_secret(&env_val)));
        }
    }

    let store_path = default_store_path()?;
    let provider_name = preset.as_str();
    if let Some(secret) = load_provider_secret(&store_path, provider_name)? {
        return Ok(Some(secret));
    }

    if !preset.requires_api_key() {
        return Ok(None);
    }

    Err(format!(
        "missing API key for `{provider_name}`: set {}, run `hexcore auth set {provider_name}`, or pass `--ask-key`",
        preset.env_var_name()
    ))
}

/// Overwrites string buffer bytes in place with zeroes before dropping, using
/// `black_box` + `compiler_fence(SeqCst)` so LTO cannot elide the stores.
pub fn zeroize_string(s: &mut String) {
    let mut bytes = std::mem::take(s).into_bytes();
    for byte in &mut bytes {
        *byte = core::hint::black_box(0);
    }
    core::hint::black_box(bytes.as_mut_slice());
    compiler_fence(Ordering::SeqCst);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store_path(label: &str) -> PathBuf {
        let dir = env::temp_dir().join(format!("hexcore-cred-test-{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir.join("credentials.env")
    }

    #[test]
    fn round_trips_store_load_and_clear_with_owner_only_permissions() {
        let path = temp_store_path("roundtrip");
        store_provider_key(&path, "fireworks", "fw_secret_12345").expect("store");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let file_mode = fs::metadata(&path).expect("meta").permissions().mode() & 0o777;
            assert_eq!(file_mode, 0o600);
            let dir_mode = fs::metadata(path.parent().expect("parent"))
                .expect("dir meta")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(dir_mode, 0o700);
        }

        let loaded = load_provider_secret(&path, "fireworks")
            .expect("load")
            .expect("present");
        assert_eq!(loaded.header_name, "Authorization");
        assert_eq!(loaded.raw_value, b"Bearer fw_secret_12345");

        assert!(clear_provider_key(&path, "fireworks").expect("clear"));
        assert!(
            load_provider_secret(&path, "fireworks")
                .expect("reload")
                .is_none()
        );

        let _ = fs::remove_dir_all(path.parent().expect("parent"));
    }

    #[cfg(unix)]
    #[test]
    fn rejects_world_readable_credential_store_fail_closed() {
        use std::os::unix::fs::PermissionsExt;

        let path = temp_store_path("perms");
        store_provider_key(&path, "fireworks", "fw_secret_999").expect("store");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).expect("chmod 644");

        let err = load_provider_secret(&path, "fireworks")
            .err()
            .expect("must reject 0644");
        assert!(err.contains("insecure mode 0644"));

        let _ = fs::remove_dir_all(path.parent().expect("parent"));
    }

    #[test]
    fn rejects_newline_and_control_char_injection_and_redacts_debug() {
        let path = temp_store_path("control");
        assert!(store_provider_key(&path, "fireworks", "fw_key\nlocal=evil").is_err());
        assert!(store_provider_key(&path, "fireworks", "").is_err());
        assert!(store_provider_key(&path, "bad/provider", "fw_key").is_err());

        let z = ZeroizingString::new(String::from("super_secret_token"));
        let dbg = format!("{z:?}");
        assert!(!dbg.contains("super_secret_token"));
        assert!(dbg.contains("REDACTED"));
    }
}
