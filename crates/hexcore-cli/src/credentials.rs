//! Interactive TTY prompting layered atop [`hexcore_runtime::credentials`].
//!
//! Security invariants:
//! - Non-interactive `0600` credential storage and zeroizing resolution live in
//!   `hexcore_runtime::credentials` so `hexcore-cli` and `xtask` share one path.
//! - Prompted secrets are returned in [`ZeroizingString`] and terminal echo is
//!   disabled via an RAII `termios` guard so raw keys never echo on screen and
//!   terminal state is always restored on exit or error.
//!
//! Time complexity: `O(B_key)` to read and zeroize stdin input.
//! Space complexity: `O(B_key)` temporary buffer, zeroized on drop.

use std::io::{self, BufRead, IsTerminal, Write};

use hexcore_ports::containment::SecretLeaseMaterial;
pub use hexcore_runtime::credentials::{
    ZeroizingString, clear_provider_key, default_store_path, load_store,
    resolve_api_key_noninteractive, store_provider_key,
};
use llm_openai_compat::{OpenAiCompatConfig, ProviderPreset};

/// Resolves an API key for `preset` in precedence order:
/// 1. Explicit interactive prompt (`ask_key == true`)
/// 2. Non-interactive env var / `0600` store (`resolve_api_key_noninteractive`)
/// 3. Interactive TTY prompt when `preset.requires_api_key()` is true
pub fn resolve_api_key(
    preset: ProviderPreset,
    ask_key: bool,
    save_key: bool,
) -> Result<Option<SecretLeaseMaterial>, String> {
    let store_path = default_store_path()?;
    let provider_name = preset.as_str();

    if ask_key {
        let raw = prompt_secret(&format!("Enter API key for {provider_name}: "))?;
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
        return Ok(Some(OpenAiCompatConfig::bearer_secret(&raw)));
    }

    match resolve_api_key_noninteractive(preset) {
        Ok(secret) => return Ok(secret),
        Err(err) => {
            if !io::stdin().is_terminal() {
                return Err(err);
            }
        }
    }

    eprintln!(
        "No API key found for `{provider_name}` ({} unset and not in {}).",
        preset.env_var_name(),
        store_path.display()
    );
    let raw = prompt_secret(&format!("Enter API key for {provider_name}: "))?;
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
    Ok(Some(OpenAiCompatConfig::bearer_secret(&raw)))
}

/// Prompts on `stderr` and reads a secret from `stdin` with TTY echo disabled,
/// returning an RAII [`ZeroizingString`].
pub fn prompt_secret(prompt: &str) -> Result<ZeroizingString, String> {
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
    let line_guard = ZeroizingString::new(line);
    read_res?;

    let trimmed = line_guard.trim().to_owned();
    if trimmed.is_empty() {
        return Err(String::from("API key input was empty"));
    }
    Ok(ZeroizingString::new(trimmed))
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
