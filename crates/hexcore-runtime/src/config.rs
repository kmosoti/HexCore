//! Persistent user defaults (`config.toml`) shared across `hexcore-cli` and `xtask`.
//!
//! Stores non-secret defaults (`provider`, `model`, `base_url`, `service_tier`,
//! `spot_fallback`, `max_tokens`, `max_retries`, `show_reasoning`). API keys
//! never enter this file — they remain isolated in `credentials.env` (`0600`).
//!
//! Time complexity: `O(B_cfg)` to parse or serialize `config.toml`.
//! Space complexity: `O(B_cfg)`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use llm_openai_compat::{ProviderPreset, ServiceTier, SpotFallback};

/// Saved non-secret defaults for `hexcore`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UserConfig {
    pub provider: Option<ProviderPreset>,
    pub model: Option<String>,
    pub base_url: Option<String>,
    pub service_tier: Option<ServiceTier>,
    pub spot_fallback: Option<SpotFallback>,
    pub max_tokens: Option<u32>,
    pub max_retries: Option<u32>,
    pub show_reasoning: Option<bool>,
}

/// Resolves the canonical `config.toml` path without hardcoded host paths.
pub fn default_config_path() -> Result<PathBuf, String> {
    if let Ok(explicit) = env::var("HEXCORE_CONFIG_PATH")
        && !explicit.trim().is_empty()
    {
        return Ok(PathBuf::from(explicit));
    }
    #[cfg(unix)]
    {
        if let Ok(xdg) = env::var("XDG_CONFIG_HOME")
            && !xdg.trim().is_empty()
        {
            return Ok(PathBuf::from(xdg).join("hexcore").join("config.toml"));
        }
        if let Ok(home) = env::var("HOME")
            && !home.trim().is_empty()
        {
            return Ok(PathBuf::from(home)
                .join(".config")
                .join("hexcore")
                .join("config.toml"));
        }
        Err(String::from(
            "cannot resolve config path: neither XDG_CONFIG_HOME nor HOME is set",
        ))
    }
    #[cfg(windows)]
    {
        if let Ok(appdata) = env::var("APPDATA")
            && !appdata.trim().is_empty()
        {
            return Ok(PathBuf::from(appdata).join("hexcore").join("config.toml"));
        }
        Err(String::from(
            "cannot resolve config path: APPDATA is not set",
        ))
    }
    #[cfg(not(any(unix, windows)))]
    {
        Err(String::from(
            "config path requires HEXCORE_CONFIG_PATH on this platform",
        ))
    }
}

/// Loads `UserConfig` from `path`, returning defaults when the file does not exist.
pub fn load_config(path: &Path) -> Result<UserConfig, String> {
    if !path.exists() {
        return Ok(UserConfig::default());
    }
    let raw =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let mut cfg = UserConfig::default();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('[') {
            continue;
        }
        let Some((k, v)) = trimmed.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim().trim_matches('"');
        match key {
            "provider" => cfg.provider = Some(ProviderPreset::parse(val)?),
            "model" if !val.is_empty() => cfg.model = Some(val.to_owned()),
            "base_url" if !val.is_empty() => cfg.base_url = Some(val.to_owned()),
            "service_tier" => cfg.service_tier = Some(ServiceTier::parse(val)?),
            "spot_fallback" => cfg.spot_fallback = Some(SpotFallback::parse(val)?),
            "max_tokens" => {
                let n = val
                    .parse::<u32>()
                    .map_err(|_| format!("invalid max_tokens `{val}` in {}", path.display()))?;
                cfg.max_tokens = Some(n);
            }
            "max_retries" => {
                let n = val
                    .parse::<u32>()
                    .map_err(|_| format!("invalid max_retries `{val}` in {}", path.display()))?;
                cfg.max_retries = Some(n);
            }
            "show_reasoning" => {
                cfg.show_reasoning = Some(match val {
                    "true" => true,
                    "false" => false,
                    other => {
                        return Err(format!(
                            "invalid show_reasoning `{other}` in {}",
                            path.display()
                        ));
                    }
                });
            }
            _ => {}
        }
    }
    Ok(cfg)
}

/// Writes `cfg` to `path` as clean TOML.
pub fn save_config(path: &Path, cfg: &UserConfig) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let mut out = String::from("# HexCore user defaults (non-secret)\n");
    if let Some(p) = cfg.provider {
        out.push_str(&format!("provider = \"{}\"\n", p.as_str()));
    }
    if let Some(m) = &cfg.model {
        out.push_str(&format!("model = \"{}\"\n", escape_toml(m)));
    }
    if let Some(u) = &cfg.base_url {
        out.push_str(&format!("base_url = \"{}\"\n", escape_toml(u)));
    }
    if let Some(t) = cfg.service_tier {
        out.push_str(&format!("service_tier = \"{}\"\n", t.as_str()));
    }
    if let Some(f) = cfg.spot_fallback {
        out.push_str(&format!("spot_fallback = \"{}\"\n", f.as_str()));
    }
    if let Some(n) = cfg.max_tokens {
        out.push_str(&format!("max_tokens = {n}\n"));
    }
    if let Some(n) = cfg.max_retries {
        out.push_str(&format!("max_retries = {n}\n"));
    }
    if let Some(b) = cfg.show_reasoning {
        out.push_str(&format!("show_reasoning = {b}\n"));
    }
    fs::write(path, out).map_err(|e| format!("failed to write {}: {e}", path.display()))
}

fn escape_toml(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_user_config_toml() {
        let dir = env::temp_dir().join(format!("hexcore-cfg-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("config.toml");

        let cfg = UserConfig {
            provider: Some(ProviderPreset::Fireworks),
            model: Some(String::from(
                "accounts/fireworks/models/nemotron-3-5-lightning-30b-a3b",
            )),
            base_url: None,
            service_tier: Some(ServiceTier::Spot),
            spot_fallback: Some(SpotFallback::None),
            max_tokens: Some(512),
            max_retries: Some(4),
            show_reasoning: Some(true),
        };
        save_config(&path, &cfg).expect("save");
        let loaded = load_config(&path).expect("load");
        assert_eq!(loaded, cfg);

        let _ = fs::remove_dir_all(&dir);
    }
}
