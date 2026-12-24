//! Hardened local sidecar launcher for the VaaniFlow Python FastAPI + Worker process.

use crate::watchdog::ProcessGuard;
use serde::Serialize;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SidecarConfig {
    pub api_base: String,
    pub api_key: String,
    pub port: u16,
    pub status: String,
    pub offline_mode: bool,
    pub launch_mode: String,
}

pub struct SidecarState {
    pub config: SidecarConfig,
    guard: Option<ProcessGuard>,
}

impl SidecarState {
    pub fn placeholder(status: &str) -> Self {
        Self {
            config: SidecarConfig {
                api_base: String::new(),
                api_key: String::new(),
                port: 0,
                status: status.to_string(),
                offline_mode: true,
                launch_mode: "unstarted".to_string(),
            },
            guard: None,
        }
    }

    pub fn shutdown(&mut self) {
        if let Some(mut guard) = self.guard.take() {
            guard.terminate();
        }
        self.config.status = "stopped".to_string();
    }
}

/// Allocate an ephemeral unused TCP port bound strictly to 127.0.0.1.
pub fn pick_free_loopback_port() -> std::io::Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

/// Generate a 256-bit hex session API token using the OS CSPRNG.
pub fn generate_session_token() -> Result<String, String> {
    let mut bytes = [0u8; 32];
    getrandom::getrandom(&mut bytes).map_err(|e| format!("OS CSPRNG failure: {e}"))?;
    let mut out = String::with_capacity(64);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    Ok(out)
}

/// Locate a prebuilt PyInstaller/frozen sidecar binary beside the desktop executable, if present.
pub fn find_bundled_sidecar() -> Option<PathBuf> {
    let exe_dir = std::env::current_exe().ok()?.parent()?.to_path_buf();
    let candidates = if cfg!(windows) {
        vec![
            exe_dir.join("vaaniflow-sidecar.exe"),
            exe_dir.join("binaries").join("vaaniflow-sidecar.exe"),
        ]
    } else {
        vec![
            exe_dir.join("vaaniflow-sidecar"),
            exe_dir.join("binaries").join("vaaniflow-sidecar"),
        ]
    };
    candidates.into_iter().find(|p| p.is_file())
}

/// Spawn the VaaniFlow sidecar on loopback with an ephemeral API key and parent-PID watchdog.
pub fn start_sidecar(data_dir: &Path, output_dir: &Path) -> Result<SidecarState, String> {
    let port = pick_free_loopback_port().map_err(|e| format!("Failed to pick loopback port: {e}"))?;
    let api_key = generate_session_token()?;
    let parent_pid = std::process::id();
    let offline_mode = std::env::var("VAANIFLOW_OFFLINE_MODE")
        .map(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(true);

    std::fs::create_dir_all(data_dir).map_err(|e| format!("create data_dir failed: {e}"))?;
    std::fs::create_dir_all(output_dir).map_err(|e| format!("create output_dir failed: {e}"))?;

    let (mut cmd, launch_mode) = if let Some(bin) = find_bundled_sidecar() {
        (Command::new(bin), "bundled_binary".to_string())
    } else {
        let python = std::env::var("VAANIFLOW_PYTHON").unwrap_or_else(|_| {
            if cfg!(windows) {
                "python".to_string()
            } else {
                "python3".to_string()
            }
        });
        let mut c = Command::new(python);
        c.args(["-m", "vaaniflow.sidecar"]);
        (c, "python_module".to_string())
    };

    cmd.args([
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "--parent-pid",
        &parent_pid.to_string(),
    ])
    .env("VAANIFLOW_API_KEY", &api_key)
    .env("DATA_DIR", data_dir)
    .env("OUTPUT_DIR", output_dir)
    .env(
        "DATABASE_URL",
        format!(
            "sqlite+aiosqlite:///{}",
            data_dir.join("vaaniflow.db").to_string_lossy().replace('\\', "/")
        ),
    )
    .env("OFFLINE_MODE", if offline_mode { "true" } else { "false" })
    .env("STRICT_PRIVACY_MODE", "true")
    .env("ALLOW_UNAUTHENTICATED_CONSUMER_FALLBACK", "false")
    .env("PYTHONDONTWRITEBYTECODE", "1")
    .stdout(Stdio::null())
    .stderr(Stdio::inherit());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    let child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn VaaniFlow sidecar ({launch_mode}): {e}"))?;
    let mut guard = ProcessGuard::new(child);

    let ready = wait_for_health(port, Duration::from_secs(20), &mut guard);
    if !ready && !guard.is_running() {
        return Err(format!(
            "VaaniFlow sidecar ({launch_mode}) exited before passing /health/ on 127.0.0.1:{port}"
        ));
    }
    let status = if ready { "ready" } else { "starting" };

    Ok(SidecarState {
        config: SidecarConfig {
            api_base: format!("http://127.0.0.1:{port}"),
            api_key,
            port,
            status: status.to_string(),
            offline_mode,
            launch_mode,
        },
        guard: Some(guard),
    })
}

/// Poll `GET http://127.0.0.1:{port}/health/` over raw std::net until HTTP 200 or timeout.
pub fn wait_for_health(port: u16, timeout: Duration, guard: &mut ProcessGuard) -> bool {
    let deadline = Instant::now() + timeout;
    let addr = format!("127.0.0.1:{port}");
    while Instant::now() < deadline {
        if !guard.is_running() {
            return false;
        }
        if let Ok(mut stream) = TcpStream::connect_timeout(
            &addr.parse().expect("valid loopback addr"),
            Duration::from_millis(300),
        ) {
            let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
            let req = format!(
                "GET /health/ HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
            );
            if stream.write_all(req.as_bytes()).is_ok() {
                let mut buf = [0u8; 256];
                if let Ok(n) = stream.read(&mut buf) {
                    let resp = String::from_utf8_lossy(&buf[..n]);
                    if resp.starts_with("HTTP/1.1 200") || resp.starts_with("HTTP/1.0 200") {
                        return true;
                    }
                }
            }
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_token_is_64_hex_chars_and_unique() {
        let a = generate_session_token().expect("token a");
        let b = generate_session_token().expect("token b");
        assert_eq!(a.len(), 64);
        assert_eq!(b.len(), 64);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(a, b);
    }

    #[test]
    fn picks_nonzero_loopback_port() {
        let port = pick_free_loopback_port().expect("free port");
        assert!(port > 0);
    }

    #[test]
    fn wait_for_health_returns_false_when_child_exits_early() {
        #[cfg(windows)]
        let mut cmd = {
            let mut c = Command::new("cmd");
            c.args(["/C", "exit 1"]);
            c
        };
        #[cfg(not(windows))]
        let mut cmd = {
            let mut c = Command::new("false");
            c
        };
        let child = cmd.spawn().expect("spawn failing child");
        let mut guard = ProcessGuard::new(child);
        let port = pick_free_loopback_port().expect("free port");
        assert!(!wait_for_health(port, Duration::from_secs(3), &mut guard));
    }
}
