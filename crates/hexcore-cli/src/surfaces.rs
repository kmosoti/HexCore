//! Composition-root orchestration for `hexcore daemon`, `hexcore pair`,
//! `hexcore attach` (`UnixSurfaceClient` TUI), and `hexcore desktop` (Linux XDG
//! `.desktop` launcher + desktop notification bridge).
//!
//! Zero direct `hexcore-kernel` edges: satisfies `verify_single_brain_invariants`.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use hexcore_ports::seam::SeamDirectory;
use hexcore_ports::surface::WorkItemId;
use hexcore_ports::telemetry::TelemetryPort;
use hexcore_runtime::{InteractiveSurfaceDriver, ModelRouter, SessionConfig, SurfaceChannel};
use hexcore_surface_http::server::default_daemon_socket_path;
use hexcore_surface_http::{
    PairingAuth, StaticWebAsset, SurfaceDaemonConfig, SurfaceDaemonHandle, UnixSurfaceClient,
};
use hexcore_surface_tui::{TuiConfig, run_tui};
use hexcore_surface_web::{HEXCORE_ICON_SVG, build_static_bundle, render_workspace_html};
use hexcore_ui::{UiConfig, UiWorkspaceStore, mount_default_ui_seams};

/// Builds the static asset map served by [`SurfaceDaemonHandle`] from [`hexcore_surface_web`].
#[must_use]
pub fn build_http_asset_map() -> BTreeMap<String, StaticWebAsset> {
    let bundle = build_static_bundle();
    let mut map = BTreeMap::new();
    map.insert(
        String::from("/tokens.css"),
        StaticWebAsset {
            content_type: String::from("text/css; charset=utf-8"),
            body: bundle.tokens_css.into_bytes(),
        },
    );
    map.insert(
        String::from("/app.css"),
        StaticWebAsset {
            content_type: String::from("text/css; charset=utf-8"),
            body: bundle.app_css.as_bytes().to_vec(),
        },
    );
    map.insert(
        String::from("/app.js"),
        StaticWebAsset {
            content_type: String::from("application/javascript; charset=utf-8"),
            body: bundle.app_js.as_bytes().to_vec(),
        },
    );
    map.insert(
        String::from("/manifest.webmanifest"),
        StaticWebAsset {
            content_type: String::from("application/manifest+json; charset=utf-8"),
            body: bundle.manifest_json.as_bytes().to_vec(),
        },
    );
    map.insert(
        String::from("/sw.js"),
        StaticWebAsset {
            content_type: String::from("application/javascript; charset=utf-8"),
            body: bundle.sw_js.as_bytes().to_vec(),
        },
    );
    map.insert(
        String::from("/icon.svg"),
        StaticWebAsset {
            content_type: String::from("image/svg+xml"),
            body: bundle.icon_svg.as_bytes().to_vec(),
        },
    );
    map
}

/// Loads or initializes the persistent 32-byte `0600` HMAC pairing secret on the Linux host.
pub fn load_or_create_auth_secret() -> Result<[u8; 32], String> {
    let base = env::var("XDG_STATE_HOME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            env::var("HOME")
                .ok()
                .map(|h| PathBuf::from(h).join(".local/state"))
        })
        .unwrap_or_else(env::temp_dir);
    let dir = base.join("hexcore");
    fs::create_dir_all(&dir)
        .map_err(|e| format!("failed to create state dir {}: {e}", dir.display()))?;
    let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
    let key_path = dir.join("daemon_hmac.key");
    if let Ok(bytes) = fs::read(&key_path)
        && bytes.len() == 32
    {
        let mut out = [0u8; 32];
        out.copy_from_slice(&bytes);
        return Ok(out);
    }
    // Kernel CSPRNG entropy: a clock/pid-derived key is guessable and would let an
    // attacker forge session tokens.
    let secret = hexcore_surface_http::auth::os_random::<32>()
        .map_err(|e| format!("failed to read /dev/urandom for daemon key: {e}"))?;
    // Create `0600` atomically so the key is never briefly world-readable.
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&key_path)
        .map_err(|e| format!("failed to create {}: {e}", key_path.display()))?;
    std::io::Write::write_all(&mut file, &secret)
        .map_err(|e| format!("failed to write {}: {e}", key_path.display()))?;
    Ok(secret)
}

/// Runs the resident single-brain daemon (`UnixListener` `0600` + `TcpListener` HTTP/SSE + PWA).
#[allow(clippy::too_many_arguments)]
pub fn run_resident_daemon<M>(
    bind_addr: &str,
    socket_override: Option<&str>,
    require_loopback_auth: bool,
    model_label: &str,
    provider_label: &str,
    posture_label: &str,
    session_cfg: &SessionConfig,
    spent_nusd: &AtomicU64,
    telemetry: &dyn TelemetryPort,
    model_port: &mut M,
) -> Result<(), String>
where
    M: hexcore_ports::model::DynDeliberativePort + Send,
{
    let work_item_id = WorkItemId(1);
    let channel = SurfaceChannel::new(work_item_id, 32, 512);
    let sock_path = socket_override
        .map(PathBuf::from)
        .unwrap_or_else(default_daemon_socket_path);
    let secret = load_or_create_auth_secret()?;
    let auth = Arc::new(PairingAuth::new(secret, require_loopback_auth));

    let seam_dir = Arc::new(SeamDirectory::new());
    mount_default_ui_seams(&seam_dir);

    let ui_cfg = UiConfig {
        work_item_id: work_item_id.0,
        connection_label: String::from("Connected · Local"),
        provider_label: provider_label.to_owned(),
        model_label: model_label.to_owned(),
        posture_label: posture_label.to_owned(),
        ..UiConfig::default()
    };
    let snap_chan = channel.clone();
    let render_seams = Arc::clone(&seam_dir);
    let render_index_html = Arc::new(move || {
        let mut store = UiWorkspaceStore::new(ui_cfg.clone());
        let mut stream = snap_chan.clone();
        if let Ok(snap) = hexcore_ports::surface::EventStreamPort::snapshot(&stream, work_item_id) {
            store.apply_snapshot(snap);
        }
        store.poll_events(&mut stream, 128);
        render_workspace_html(&store, Some(&render_seams))
    });

    let mut handle = SurfaceDaemonHandle::start(
        SurfaceDaemonConfig {
            unix_socket_path: Some(sock_path),
            tcp_bind_addr: Some(bind_addr.to_owned()),
            auth: Arc::clone(&auth),
            static_assets: build_http_asset_map(),
            render_index_html,
        },
        channel.clone(),
    )?;

    if let Some(ref sock) = handle.endpoints().unix_socket {
        println!("HexCore daemon UDS (0600): {}", sock.display());
    }
    if let Some(tcp) = handle.endpoints().tcp_addr {
        println!("HexCore Desktop & Android PWA: http://{tcp}/");
        println!("Run `hexcore pair` to mint a one-time LAN pairing code for mobile devices.");
    }

    let mut router = ModelRouter::new(model_port);
    InteractiveSurfaceDriver::run_loop(&channel, &mut router, session_cfg, spent_nusd, telemetry);
    handle.shutdown();
    Ok(())
}

/// Connects to the local `0600` daemon socket and prints a one-time pairing code & URL (`hexcore pair`).
pub fn dispatch_pair(socket_override: Option<&str>, url_hint: Option<&str>) -> Result<(), String> {
    let sock = socket_override
        .map(PathBuf::from)
        .unwrap_or_else(default_daemon_socket_path);
    let client = UnixSurfaceClient::new(&sock);
    let code = client.request_pair_code()?;
    let base = url_hint.unwrap_or("http://<host-lan-ip>:7420");
    let pair_url = format!("{}/pair?code={code}", base.trim_end_matches('/'));
    println!("HexCore Mobile / Remote Pairing (valid for 5 minutes, single-use):");
    println!("  Pairing Code : {code}");
    println!("  Pairing URL  : {pair_url}");
    Ok(())
}

/// Attaches the 3-column `v0.2` Ratatui TUI directly to a running resident daemon (`hexcore attach`).
pub fn dispatch_attach_tui(socket_override: Option<&str>, model_label: &str) -> Result<(), String> {
    let sock = socket_override
        .map(PathBuf::from)
        .unwrap_or_else(default_daemon_socket_path);
    let mut sub = UnixSurfaceClient::new(&sock);
    if !sub.is_reachable() {
        return Err(format!(
            "no running HexCore daemon found at {} (start one with `hexcore daemon`)",
            sock.display()
        ));
    }
    let mut evt = sub.clone();
    let cfg = TuiConfig {
        work_item_id: 1,
        provider_label: String::from("daemon"),
        model_label: model_label.to_owned(),
        posture_label: String::from("attached"),
        show_reasoning: true,
    };
    run_tui(cfg, &mut sub, &mut evt).map_err(|e| format!("attached TUI error: {e}"))
}

/// Formats the XDG `.desktop` launcher specification for Linux desktop environments (`O(1)`).
#[must_use]
pub fn format_xdg_desktop_entry(exec_bin: &Path, icon_path: &Path, url: &str) -> String {
    format!(
        "[Desktop Entry]\n\
         Type=Application\n\
         Version=1.0\n\
         Name=HexCore\n\
         Comment=HexCore Agentic Intelligence Workspace\n\
         Exec=\"{}\" desktop --url \"{}\"\n\
         Icon={}\n\
         Terminal=false\n\
         Categories=Development;Utility;\n\
         StartupWMClass=HexCore\n",
        exec_bin.display(),
        url,
        icon_path.display()
    )
}

/// Installs the XDG `.desktop` entry + icon (when `install_xdg` is true) and opens an app-mode Linux window.
pub fn dispatch_desktop(
    install_xdg: bool,
    url: &str,
    data_home_override: Option<&Path>,
    dry_run: bool,
) -> Result<PathBuf, String> {
    let data_home = match data_home_override {
        Some(p) => p.to_path_buf(),
        None => env::var("XDG_DATA_HOME")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                env::var("HOME")
                    .ok()
                    .map(|h| PathBuf::from(h).join(".local/share"))
            })
            .unwrap_or_else(env::temp_dir),
    };
    let apps_dir = data_home.join("applications");
    let icons_dir = data_home.join("icons/hicolor/scalable/apps");
    let desktop_file = apps_dir.join("hexcore.desktop");
    let icon_file = icons_dir.join("hexcore.svg");

    if install_xdg {
        fs::create_dir_all(&apps_dir)
            .map_err(|e| format!("failed to create {}: {e}", apps_dir.display()))?;
        fs::create_dir_all(&icons_dir)
            .map_err(|e| format!("failed to create {}: {e}", icons_dir.display()))?;
        fs::write(&icon_file, HEXCORE_ICON_SVG)
            .map_err(|e| format!("failed to write {}: {e}", icon_file.display()))?;
        let exe = env::current_exe().unwrap_or_else(|_| PathBuf::from("hexcore"));
        let entry = format_xdg_desktop_entry(&exe, &icon_file, url);
        fs::write(&desktop_file, entry)
            .map_err(|e| format!("failed to write {}: {e}", desktop_file.display()))?;
        println!("Installed Linux desktop entry: {}", desktop_file.display());
    }

    if !dry_run {
        let app_arg = format!("--app={url}");
        let launched = ["chromium", "chromium-browser", "google-chrome"]
            .into_iter()
            .any(|bin| {
                Command::new(bin)
                    .args([&app_arg, "--class=HexCore"])
                    .spawn()
                    .is_ok()
            })
            || Command::new("xdg-open").arg(url).spawn().is_ok();
        if !launched {
            println!("HexCore workspace ready at {url} (open in any Linux or Android browser).");
        }
    }

    Ok(desktop_file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn installs_xdg_desktop_entry_and_builds_complete_web_asset_bundle() {
        let tmp = env::temp_dir().join(format!("hexcore-xdg-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let desktop_path =
            dispatch_desktop(true, "http://127.0.0.1:7420", Some(&tmp), true).expect("install xdg");
        let text = fs::read_to_string(&desktop_path).expect("read .desktop");
        assert!(text.contains("Name=HexCore"));
        assert!(text.contains("StartupWMClass=HexCore"));
        assert!(
            tmp.join("icons/hicolor/scalable/apps/hexcore.svg")
                .is_file()
        );

        let assets = build_http_asset_map();
        for required in [
            "/tokens.css",
            "/app.css",
            "/app.js",
            "/manifest.webmanifest",
            "/sw.js",
            "/icon.svg",
        ] {
            assert!(assets.contains_key(required), "missing {required}");
        }
        let _ = fs::remove_dir_all(&tmp);
    }
}
