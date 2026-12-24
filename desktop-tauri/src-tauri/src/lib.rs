pub mod sidecar;
pub mod watchdog;

use sidecar::{SidecarConfig, SidecarState};
use std::sync::Mutex;
use tauri::{Manager, RunEvent};

struct ManagedSidecar(Mutex<SidecarState>);

#[tauri::command]
fn get_sidecar_config(state: tauri::State<'_, ManagedSidecar>) -> SidecarConfig {
    let guard = state.0.lock().expect("sidecar state lock");
    guard.config.clone()
}

pub fn run() {
    let app = tauri::Builder::default()
        .manage(ManagedSidecar(Mutex::new(SidecarState::placeholder("initializing"))))
        .invoke_handler(tauri::generate_handler![get_sidecar_config])
        .setup(|app| {
            let app_data = app
                .path()
                .app_data_dir()
                .unwrap_or_else(|_| std::env::temp_dir().join("vaaniflow"));
            let data_dir = app_data.join("data");
            let output_dir = app_data.join("outputs");

            let state = match sidecar::start_sidecar(&data_dir, &output_dir) {
                Ok(s) => s,
                Err(err) => {
                    eprintln!("[vaaniflow-desktop] sidecar startup error: {err}");
                    SidecarState::placeholder(&format!("error: {err}"))
                }
            };
            let managed = app.state::<ManagedSidecar>();
            *managed.0.lock().expect("sidecar state lock") = state;
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building VaaniFlow desktop application");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::Exit | RunEvent::ExitRequested { .. }) {
            let managed = app_handle.state::<ManagedSidecar>();
            if let Ok(mut guard) = managed.0.lock() {
                guard.shutdown();
            };
        }
    });
}
