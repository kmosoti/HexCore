//! Secure local API key prompting and owner-only (`0600`) credential storage
//! for `hexcore-cli`.
//!
//! Security invariants:
//! - Credentials live solely in the parent CLI composition root and are wrapped
//!   into zeroizing [`SecretLeaseMaterial`] before entering L7 egress adapters.
//! - On Unix, the store directory is enforced `0700` and the credential file is
//!   written atomically via a `0600` temp file + rename; loading fails closed
//!   if group or world permission bits (`0o077`) are set.
//! - Interactive TTY prompting disables terminal echo via an RAII `termios`
//!   guard so raw keys never echo on screen and terminal state is always
//!   restored on exit or error.
//!
//! Time complexity: O(K + B), where K is stored providers and B is file size.
//! Space complexity: O(B) in-memory map, zeroized before drop.

use std::collections::BTreeMap;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};

use hexcore_ports::containment::SecretLeaseMaterial;
use llm_openai_compat::{OpenAiCompatConfig, ProviderPreset};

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

/// Loads all stored credentials from `path`, enforcing owner-only permissions on Unix.
pub fn load_store(path: &Path) -> Result<BTreeMap<String, String>, String> {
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
    let mut raw =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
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
                entries.insert(key.to_owned(), val.to_owned());
            }
        }
    }
    zeroize_string(&mut raw);
    Ok(entries)
}

/// Atomically writes `entries` to `path` with `0700` dir and `0600` file permissions on Unix.
pub fn save_store(path: &Path, entries: &BTreeMap<String, String>) -> Result<(), String> {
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
    let mut serialized = String::from("# HexCore local API credentials (owner-only 0600)\n");
    for (k, v) in entries {
        validate_entry(k, v)?;
        serialized.push_str(k);
        serialized.push('=');
        serialized.push_str(v);
        serialized.push('\n');
    }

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

    zeroize_string(&mut serialized);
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
    entries.insert(provider.to_owned(), trimmed.to_owned());
    let res = save_store(path, &entries);
    for mut v in entries.into_values() {
        zeroize_string(&mut v);
    }
    res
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
    for mut v in entries.into_values() {
        zeroize_string(&mut v);
    }
    Ok(removed)
}

/// Loads a single provider's API key into a zeroizing [`SecretLeaseMaterial`].
pub fn load_provider_secret(
    path: &Path,
    provider: &str,
) -> Result<Option<SecretLeaseMaterial>, String> {
    let mut entries = load_store(path)?;
    let found = entries.remove(provider).map(|mut raw| {
        let secret = OpenAiCompatConfig::bearer_secret(&raw);
        zeroize_string(&mut raw);
        secret
    });
    for mut v in entries.into_values() {
        zeroize_string(&mut v);
    }
    Ok(found)
}

/// Resolves an API key for `preset` in precedence order:
/// 1. Explicit interactive prompt (`ask_key == true`)
/// 2. Provider environment variable (`FIREWORKS_API_KEY` / `OPENAI_API_KEY`)
/// 3. Owner-only local credential store (`credentials.env`)
/// 4. Interactive TTY prompt when `preset.requires_api_key()` is true
pub fn resolve_api_key(
    preset: ProviderPreset,
    ask_key: bool,
    save_key: bool,
) -> Result<Option<SecretLeaseMaterial>, String> {
    let store_path = default_store_path()?;
    let provider_name = preset.as_str();

    if ask_key {
        let mut raw = prompt_secret(&format!("Enter API key for {provider_name}: "))?;
        let should_save = save_key
            || (io::stdin().is_terminal()
                && prompt_yes_no(&format!(
                    "Save API key securely to {} (0600)? [y/N]: ",
                    store_path.display()
                ))?);
        if should_save {
            store_provider_key(&store_path, provider_name, &raw)?;
            eprintln!(
                "Stored {provider_name} API key in {} (0600).",
                store_path.display()
            );
        }
        let secret = OpenAiCompatConfig::bearer_secret(&raw);
        zeroize_string(&mut raw);
        return Ok(Some(secret));
    }

    if let Ok(mut env_val) = env::var(preset.env_var_name())
        && !env_val.trim().is_empty()
    {
        let secret = OpenAiCompatConfig::bearer_secret(&env_val);
        zeroize_string(&mut env_val);
        return Ok(Some(secret));
    }

    if let Some(secret) = load_provider_secret(&store_path, provider_name)? {
        return Ok(Some(secret));
    }

    if !preset.requires_api_key() {
        return Ok(None);
    }

    if io::stdin().is_terminal() {
        eprintln!(
            "No API key found for `{provider_name}` ({} unset and not in {}).",
            preset.env_var_name(),
            store_path.display()
        );
        let mut raw = prompt_secret(&format!("Enter API key for {provider_name}: "))?;
        let should_save = save_key
            || prompt_yes_no(&format!(
                "Save API key securely to {} (0600)? [y/N]: ",
                store_path.display()
            ))?;
        if should_save {
            store_provider_key(&store_path, provider_name, &raw)?;
            eprintln!(
                "Stored {provider_name} API key in {} (0600).",
                store_path.display()
            );
        }
        let secret = OpenAiCompatConfig::bearer_secret(&raw);
        zeroize_string(&mut raw);
        return Ok(Some(secret));
    }

    Err(format!(
        "missing API key for `{provider_name}`: set {}, run `hexcore-cli auth set {provider_name}`, or pass `--ask-key`",
        preset.env_var_name()
    ))
}

/// Prompts on `stderr` and reads a secret from `stdin` with TTY echo disabled.
pub fn prompt_secret(prompt: &str) -> Result<String, String> {
    let mut stderr = io::stderr().lock();
    write!(stderr, "{prompt}").map_err(|e| format!("failed to write prompt: {e}"))?;
    stderr
        .flush()
        .map_err(|e| format!("failed to flush prompt: {e}"))?;
    drop(stderr);

    let stdin = io::stdin();
    let is_tty = stdin.is_terminal();
    let _echo_guard = if is_tty {
        Some(tty_echo::disable_echo()?)
    } else {
        None
    };

    let mut line = String::new();
    let read_res = stdin
        .lock()
        .read_line(&mut line)
        .map_err(|e| format!("failed to read API key from stdin: {e}"));
    drop(_echo_guard);

    if is_tty {
        let _ = writeln!(io::stderr());
    }
    read_res?;

    let trimmed = line.trim().to_owned();
    zeroize_string(&mut line);
    if trimmed.is_empty() {
        return Err(String::from("API key input was empty"));
    }
    Ok(trimmed)
}

/// Prompts a yes/no confirmation on `stderr` and reads a single line from `stdin`.
pub fn prompt_yes_no(prompt: &str) -> Result<bool, String> {
    let mut stderr = io::stderr().lock();
    write!(stderr, "{prompt}").map_err(|e| format!("failed to write prompt: {e}"))?;
    stderr
        .flush()
        .map_err(|e| format!("failed to flush prompt: {e}"))?;
    drop(stderr);

    let mut line = String::new();
    io::stdin()
        .lock()
        .read_line(&mut line)
        .map_err(|e| format!("failed to read confirmation: {e}"))?;
    Ok(matches!(
        line.trim().to_ascii_lowercase().as_str(),
        "y" | "yes"
    ))
}

/// Overwrites string buffer bytes in place with zeroes before dropping.
fn zeroize_string(s: &mut String) {
    // SAFETY-free zeroization: write_volatile is unnecessary for our safe
    // zeroing helper; `clear` + fill on owned Vec<u8> overwrites backing bytes.
    let mut bytes = std::mem::take(s).into_bytes();
    bytes.fill(0);
}

#[cfg(unix)]
#[allow(unsafe_code)]
mod tty_echo {
    use std::io;
    use std::mem::MaybeUninit;
    use std::os::fd::AsRawFd;

    pub(super) struct EchoGuard {
        fd: i32,
        orig: libc::termios,
    }

    pub(super) fn disable_echo() -> Result<EchoGuard, String> {
        let fd = io::stdin().as_raw_fd();
        let mut orig = MaybeUninit::<libc::termios>::uninit();
        // SAFETY: `fd` is stdin's raw descriptor and `orig` is valid writable storage.
        if unsafe { libc::tcgetattr(fd, orig.as_mut_ptr()) } != 0 {
            return Err(format!("tcgetattr failed: {}", io::Error::last_os_error()));
        }
        // SAFETY: `tcgetattr` succeeded, initializing `orig`.
        let orig = unsafe { orig.assume_init() };
        let mut no_echo = orig;
        no_echo.c_lflag &= !libc::ECHO;
        // SAFETY: `no_echo` is a valid `termios` struct derived from `orig`.
        if unsafe { libc::tcsetattr(fd, libc::TCSANOW, &raw const no_echo) } != 0 {
            return Err(format!(
                "tcsetattr(-ECHO) failed: {}",
                io::Error::last_os_error()
            ));
        }
        Ok(EchoGuard { fd, orig })
    }

    impl Drop for EchoGuard {
        fn drop(&mut self) {
            // SAFETY: Restores the original `termios` captured before disabling echo.
            let _ = unsafe { libc::tcsetattr(self.fd, libc::TCSANOW, &raw const self.orig) };
        }
    }
}

#[cfg(not(unix))]
mod tty_echo {
    pub(super) struct EchoGuard;
    pub(super) fn disable_echo() -> Result<EchoGuard, String> {
        Ok(EchoGuard)
    }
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
    fn rejects_newline_and_control_char_injection() {
        let path = temp_store_path("control");
        assert!(store_provider_key(&path, "fireworks", "fw_key\nlocal=evil").is_err());
        assert!(store_provider_key(&path, "fireworks", "").is_err());
        assert!(store_provider_key(&path, "bad/provider", "fw_key").is_err());
    }
}
