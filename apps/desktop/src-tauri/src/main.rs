#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod downloads;

use std::{
    env,
    fs::OpenOptions,
    io::{Read, Seek, SeekFrom, Write},
    net::TcpStream,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use getrandom::fill;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tauri::{
    ipc::CapabilityBuilder,
    menu::{Menu, MenuItem},
    tray::TrayIconBuilder,
    webview::NewWindowResponse,
    Emitter, Manager, RunEvent, WebviewUrl, WebviewWindowBuilder, WindowEvent,
};
use tauri_plugin_dialog::DialogExt;
use tauri_plugin_opener::OpenerExt;
use url::Url;

struct GuiServer(Mutex<Option<Child>>);

fn stop_gui_child(app: &tauri::AppHandle) {
    let state = app.state::<GuiServer>();
    let mut slot = state
        .0
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(mut child) = slot.take() {
        let _ = child.kill();
        let _ = child.wait();
    }
}

struct GuiStartupGuard {
    app: tauri::AppHandle,
    armed: bool,
}

impl GuiStartupGuard {
    fn new(app: &tauri::AppHandle) -> Self {
        Self {
            app: app.clone(),
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for GuiStartupGuard {
    fn drop(&mut self) {
        if self.armed {
            stop_gui_child(&self.app);
        }
    }
}
#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct DesktopSettings {
    orchestrator_url: String,
    operator_token: String,
    runtime_dir: String,
    workspace_root: String,
    #[serde(default)]
    mode: Option<ConnectionMode>,
    #[serde(default = "default_orchestrator_port")]
    orchestrator_port: u16,
    #[serde(default = "default_inference_port")]
    inference_port: u16,
}
fn default_orchestrator_port() -> u16 {
    8110
}
fn default_inference_port() -> u16 {
    8111
}
impl Default for DesktopSettings {
    fn default() -> Self {
        Self {
            orchestrator_url: String::new(),
            operator_token: String::new(),
            runtime_dir: String::new(),
            workspace_root: String::new(),
            mode: None,
            orchestrator_port: default_orchestrator_port(),
            inference_port: default_inference_port(),
        }
    }
}
#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum ConnectionMode {
    Local,
    Remote,
}

struct Settings(Mutex<DesktopSettings>);
struct RuntimeOperations(Mutex<()>);
#[derive(Default, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct PersistedSettings {
    orchestrator_url: String,
    runtime_dir: String,
    workspace_root: String,
    #[serde(default)]
    mode: Option<ConnectionMode>,
    #[serde(default = "default_orchestrator_port")]
    orchestrator_port: u16,
    #[serde(default = "default_inference_port")]
    inference_port: u16,
}
#[derive(Deserialize, Serialize, Clone)]
struct SetupEvent {
    time: u64,
    level: String,
    message: String,
}

fn setup_log(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    Ok(app
        .path()
        .app_log_dir()
        .map_err(|error| error.to_string())?
        .join("launcher.jsonl"))
}

fn log_setup(app: &tauri::AppHandle, level: &str, message: impl Into<String>) {
    let event = SetupEvent {
        time: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64,
        level: level.into(),
        message: message.into(),
    };
    if let Ok(path) = setup_log(app) {
        let write_event = || -> Result<(), Box<dyn std::error::Error>> {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let mut line = serde_json::to_vec(&event)?;
            line.push(b'\n');
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)?
                .write_all(&line)?;
            Ok(())
        };
        if let Err(error) = write_event() {
            eprintln!("Could not write Oracle Builder launcher log: {error}");
        }
    }
    let _ = app.emit_to("settings", "oracle-setup-event", event);
}

fn read_log_tail(path: &Path, limit: u64) -> std::io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let offset = file.metadata()?.len().saturating_sub(limit);
    file.seek(SeekFrom::Start(offset))?;
    let mut bytes = Vec::new();
    file.take(limit).read_to_end(&mut bytes)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn runtime_log_dir(settings: &DesktopSettings) -> PathBuf {
    Path::new(&settings.runtime_dir).join("logs")
}

#[tauri::command]
fn desktop_setup_events(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
) -> Result<Vec<SetupEvent>, String> {
    require_settings(&window)?;
    match read_log_tail(&setup_log(&app)?, 32 * 1024) {
        Ok(tail) => {
            let mut events: Vec<_> = tail
                .lines()
                .rev()
                .filter_map(|line| serde_json::from_str(line).ok())
                .take(60)
                .collect();
            events.reverse();
            Ok(events)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(error) => Err(error.to_string()),
    }
}

#[tauri::command]
fn desktop_open_logs(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    runtime: bool,
) -> Result<(), String> {
    require_settings(&window)?;
    let directory = if runtime {
        let settings = current_settings(&app)?;
        if settings.runtime_dir.is_empty() {
            return Err("Choose a folder and start local setup to create runtime logs.".into());
        }
        let directory = runtime_log_dir(&settings);
        if !directory.is_dir() {
            return Err(
                "The runtime has not written logs yet. You can open the launcher logs now.".into(),
            );
        }
        directory
    } else {
        let directory = app
            .path()
            .app_log_dir()
            .map_err(|error| error.to_string())?;
        std::fs::create_dir_all(&directory).map_err(|error| error.to_string())?;
        directory
    };
    app.opener()
        .open_path(directory.to_string_lossy().into_owned(), None::<&str>)
        .map_err(|error| error.to_string())
}

fn settings_file(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    Ok(app
        .path()
        .app_config_dir()
        .map_err(|e| e.to_string())?
        .join("desktop-settings.json"))
}
fn load_settings(app: &tauri::AppHandle) -> DesktopSettings {
    let Ok(path) = settings_file(app) else {
        return DesktopSettings::default();
    };
    let Ok(bytes) = std::fs::read(path) else {
        return DesktopSettings::default();
    };
    match serde_json::from_slice::<PersistedSettings>(&bytes) {
        Ok(saved) => DesktopSettings {
            orchestrator_url: saved.orchestrator_url,
            runtime_dir: saved.runtime_dir,
            workspace_root: saved.workspace_root,
            mode: saved.mode,
            orchestrator_port: saved.orchestrator_port,
            inference_port: saved.inference_port,
            operator_token: String::new(),
        },
        Err(_) => DesktopSettings::default(),
    }
}
fn persist_settings(app: &tauri::AppHandle, settings: &DesktopSettings) -> Result<(), String> {
    let path = settings_file(app)?;
    let parent = path.parent().ok_or("desktop settings has no parent")?;
    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let saved = PersistedSettings {
        orchestrator_url: settings.orchestrator_url.clone(),
        runtime_dir: settings.runtime_dir.clone(),
        workspace_root: settings.workspace_root.clone(),
        mode: settings.mode.clone(),
        orchestrator_port: settings.orchestrator_port,
        inference_port: settings.inference_port,
    };
    atomic_settings(
        &path,
        &serde_json::to_vec(&saved).map_err(|e| e.to_string())?,
    )
}

fn atomic_settings(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = path.parent().ok_or("desktop settings has no parent")?;
    let mut temporary = tempfile::NamedTempFile::new_in(parent).map_err(|e| e.to_string())?;
    temporary.write_all(bytes).map_err(|e| e.to_string())?;
    temporary.as_file().sync_all().map_err(|e| e.to_string())?;
    temporary.persist(path).map_err(|e| e.to_string())?;
    Ok(())
}

fn random_token() -> Result<String, String> {
    let mut bytes = [0u8; 32];
    fill(&mut bytes).map_err(|e| e.to_string())?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}
fn available_port() -> Result<u16, String> {
    std::net::TcpListener::bind("127.0.0.1:0")
        .map_err(|e| e.to_string())?
        .local_addr()
        .map(|a| a.port())
        .map_err(|e| e.to_string())
}
fn resources(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    app.path()
        .resource_dir()
        .map_err(|e| format!("could not locate packaged resources: {e}"))
}
fn webgui_dir(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    if let Ok(value) = env::var("ORACLE_DESKTOP_WEBGUI_DIR") {
        let p = PathBuf::from(value);
        if p.join("build/index.js").is_file() {
            return Ok(p);
        };
        return Err("ORACLE_DESKTOP_WEBGUI_DIR lacks build/index.js".into());
    }
    if cfg!(debug_assertions) {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../webgui");
        if p.join("build/index.js").is_file() {
            return Ok(p);
        }
    }
    let p = resources(app)?.join("webgui");
    if p.join("build/index.js").is_file() {
        Ok(p)
    } else {
        Err("The packaged GUI bundle is missing. Reinstall this desktop package.".into())
    }
}
fn bundled_python(app: &tauri::AppHandle) -> Result<String, String> {
    if let Ok(value) = env::var("ORACLE_DESKTOP_PYTHON") {
        if Path::new(&value).is_file() {
            return Ok(value);
        }
        return Err("ORACLE_DESKTOP_PYTHON must be an existing executable".into());
    }
    if cfg!(debug_assertions) {
        return Ok("python3".into());
    }
    let r = resources(app)?;
    for p in [
        r.join("resources/python-runtime/bin/python"),
        r.join("resources/python-runtime/python.exe"),
    ] {
        if p.is_file() {
            return Ok(p.to_string_lossy().into_owned());
        }
    }
    Err("The packaged Python runtime is missing. Reinstall a complete desktop package.".into())
}
fn node(app: &tauri::AppHandle) -> Result<String, String> {
    if let Ok(v) = env::var("ORACLE_DESKTOP_NODE") {
        if Path::new(&v).is_file() {
            return Ok(v);
        }
        return Err("ORACLE_DESKTOP_NODE must be an existing executable".into());
    }
    if cfg!(debug_assertions) {
        return Ok("node".into());
    };
    let r = resources(app)?;
    for p in [r.join("resources/node"), r.join("resources/node.exe")] {
        if p.is_file() {
            return Ok(p.to_string_lossy().into_owned());
        }
    }
    Err("The packaged Node runtime is missing. Reinstall this desktop package.".into())
}
fn web_url(value: &str) -> Result<Url, String> {
    let url = Url::parse(value.trim()).map_err(|_| {
        "Enter a complete Oracle Builder address, such as https://oracle.example.com."
    })?;
    if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
        return Err("Enter an Oracle Builder address that starts with https:// or http://.".into());
    }
    if !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(
            "Enter the server address without credentials, a query string, or a fragment.".into(),
        );
    }
    Ok(url)
}
fn validated_remote_url(value: &str) -> Result<String, String> {
    Ok(web_url(value)?.as_str().trim_end_matches('/').to_owned())
}
fn local_credentials(
    app: &tauri::AppHandle,
    s: &DesktopSettings,
) -> Result<(String, Option<String>), String> {
    if s.runtime_dir.trim().is_empty() {
        return Err(
            "Choose Remote connection or configure a local runtime in Desktop Settings.".into(),
        );
    }
    let python = bundled_python(app)?;
    let mut command = Command::new(python);
    command
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTHONNOUSERSITE", "1")
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .env_remove("VIRTUAL_ENV")
        .args([
            "-m",
            "oracle_builder.desktop.runtime",
            "credentials",
            "--runtime-dir",
            &s.runtime_dir,
        ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    let out = command
        .output()
        .map_err(|e| format!("could not read local credentials: {e}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    };
    let v: Value = serde_json::from_slice(&out.stdout).map_err(|e| e.to_string())?;
    Ok((
        v["orchestrator_url"]
            .as_str()
            .ok_or("local runtime returned no URL")?
            .to_owned(),
        v["operator_token"].as_str().map(str::to_owned),
    ))
}
fn ready(host: &str, port: u16, token: &str) -> bool {
    let Ok(address) = format!("127.0.0.1:{port}").parse() else {
        return false;
    };
    let Ok(mut s) = TcpStream::connect_timeout(&address, Duration::from_millis(250)) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(Duration::from_millis(500)));
    let _ = s.set_write_timeout(Some(Duration::from_millis(500)));
    if s.write_all(format!("GET /desktop-ready HTTP/1.1\r\nHost: {host}:{port}\r\nx-oracle-desktop-session: {token}\r\nConnection: close\r\n\r\n").as_bytes()).is_err(){return false};
    let mut r = String::new();
    s.read_to_string(&mut r).is_ok() && r.starts_with("HTTP/1.1 200")
}

fn start_gui(app: &tauri::AppHandle, url: String, operator: Option<String>) -> Result<(), String> {
    if app.get_webview_window("main").is_some() {
        return Ok(());
    };
    let boot = random_token()?;
    let session = random_token()?;
    let host = format!("oracle-{}.localhost", &boot[..24]);
    let port = available_port()?;
    let origin = format!("http://{host}:{port}");
    let epoch = random_token()?;
    let dir = webgui_dir(app)?;
    let mut c = Command::new(node(app)?);
    let log_path = app
        .path()
        .app_log_dir()
        .map_err(|e| e.to_string())?
        .join("workspace.log");
    if let Some(parent) = log_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map_err(|e| e.to_string())?;
    let error_log = log.try_clone().map_err(|e| e.to_string())?;
    c.arg("desktop-entry.mjs")
        .current_dir(dir)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(error_log))
        .env("HOST", &host)
        .env("PORT", port.to_string())
        .env("ORIGIN", &origin)
        .env("ORCHESTRATOR_URL", url)
        .env("ORACLE_DESKTOP_BOOTSTRAP_TOKEN", &boot)
        .env("ORACLE_DESKTOP_SESSION_TOKEN", &session);
    c.env("ORACLE_DESKTOP_PARENT_PID", std::process::id().to_string());
    c.env("BODY_SIZE_LIMIT", "Infinity")
        .env("NODE_ENV", "production")
        .env_remove("NODE_OPTIONS")
        .env_remove("NODE_PATH")
        .env_remove("ORCHESTRATOR_OPERATOR_TOKEN");
    if let Some(t) = operator {
        c.env("ORCHESTRATOR_OPERATOR_TOKEN", t);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    // A previous failed launch must never be overwritten: dropping Child does
    // not terminate or reap the process on every supported platform.
    stop_gui_child(app);
    let child = c
        .spawn()
        .map_err(|e| format!("could not start GUI sidecar: {e}"))?;
    app.state::<GuiServer>()
        .0
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .replace(child);
    // Tauri 2.13 currently panics internally when a runtime capability names
    // an unknown manifest. Keep process ownership unwind-safe as well as
    // handling ordinary Result errors below.
    let mut startup_guard = GuiStartupGuard::new(app);
    let until = Instant::now() + Duration::from_secs(15);
    while Instant::now() < until {
        if let Some(status) = app
            .state::<GuiServer>()
            .0
            .lock()
            .map_err(|_| "GUI process lock poisoned")?
            .as_mut()
            .and_then(|child| child.try_wait().ok().flatten())
        {
            return Err(format!(
                "The local GUI sidecar exited early ({status}). See {}",
                log_path.display()
            ));
        }
        if ready(&host, port, &boot) {
            let u = format!("http://{host}:{port}/desktop-bootstrap?token={boot}")
                .parse()
                .map_err(|_| "invalid local GUI URL")?;
            let capability = CapabilityBuilder::new(format!("oracle-download-{}", &epoch[..24]))
                .remote(origin.clone())
                .local(false)
                .window("main")
                .permission("allow-download-begin")
                .permission("allow-download-write")
                .permission("allow-download-finish")
                .permission("allow-download-abort");
            if let Err(error) = app.add_capability(capability) {
                stop_gui_child(app);
                return Err(format!(
                    "Could not authorize the private workspace: {error}"
                ));
            }
            if let Err(error) = app
                .state::<downloads::DownloadManager>()
                .activate(origin.clone(), epoch.clone())
            {
                stop_gui_child(app);
                return Err(error);
            }
            let navigation_origin = host.clone();
            let result = WebviewWindowBuilder::new(app, "main", WebviewUrl::External(u))
                .title("Oracle Builder")
                .inner_size(1440., 940.)
                .min_inner_size(960., 650.)
                .on_navigation(move |url| {
                    url.scheme() == "http"
                        && url.host_str() == Some(navigation_origin.as_str())
                        && url.port_or_known_default() == Some(port)
                })
                .on_new_window(|_, _| NewWindowResponse::Deny)
                .build();
            if let Err(error) = result {
                app.state::<downloads::DownloadManager>()
                    .deactivate_epoch(&epoch);
                stop_gui_child(app);
                return Err(error.to_string());
            }
            startup_guard.disarm();
            return Ok(());
        };
        thread::sleep(Duration::from_millis(100))
    }
    stop_gui_child(app);
    Err("The local GUI sidecar did not become ready. Check Desktop Settings or reinstall the package.".into())
}
fn runtime_command(
    app: &tauri::AppHandle,
    s: &DesktopSettings,
    action: &str,
) -> Result<Value, String> {
    if s.runtime_dir.trim().is_empty() {
        return Err("Runtime directory is required".into());
    };
    let py = bundled_python(app)?;
    let cache = PathBuf::from(&s.runtime_dir).join("cache");
    let mut args = vec![
        "-m".into(),
        "oracle_builder.desktop.runtime".into(),
        action.into(),
        "--runtime-dir".into(),
        s.runtime_dir.clone(),
    ];
    if action == "configure" {
        if s.workspace_root.trim().is_empty() {
            return Err("Workspace directory is required".into());
        };
        args.extend([
            "--workspace-root".into(),
            s.workspace_root.clone(),
            "--python".into(),
            py.clone(),
            "--orchestrator-port".into(),
            s.orchestrator_port.to_string(),
            "--inference-port".into(),
            s.inference_port.to_string(),
        ])
    };
    if action == "start" {
        args.extend([
            "--auto-ports".into(),
            "--timeout-seconds".into(),
            "100".into(),
        ]);
    }
    let mut command = Command::new(py);
    command
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTHONNOUSERSITE", "1")
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .env_remove("VIRTUAL_ENV")
        .env("MPLCONFIGDIR", cache.join("matplotlib"))
        .env("KERAS_HOME", cache.join("keras"))
        .env("XDG_CACHE_HOME", cache.join("xdg"))
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    let mut child = command.spawn().map_err(|e| e.to_string())?;
    let timeout = if action == "start" { 115 } else { 45 };
    let deadline = Instant::now() + Duration::from_secs(timeout);
    while child.try_wait().map_err(|e| e.to_string())?.is_none() {
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("Local {action} timed out after {timeout} seconds. Open the runtime logs for details."));
        }
        thread::sleep(Duration::from_millis(50));
    }
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    // Status returns JSON for stopped (3) and degraded (4) runtimes as well.
    let reported_status = action == "status" && matches!(out.status.code(), Some(3 | 4));
    if !out.status.success() && !reported_status {
        let stderr = String::from_utf8_lossy(&out.stderr[..out.stderr.len().min(16 * 1024)]);
        let detail = stderr
            .lines()
            .rev()
            .find(|line| !line.trim().is_empty())
            .map(str::trim);
        return Err(detail
            .unwrap_or("The local runtime command failed. Open the runtime logs for details.")
            .to_owned());
    };
    serde_json::from_slice(&out.stdout).map_err(|e| e.to_string())
}
fn require_settings(window: &tauri::WebviewWindow) -> Result<(), String> {
    if window.label() == "settings" {
        Ok(())
    } else {
        Err("desktop controls are available only from Desktop Settings".into())
    }
}
#[tauri::command]
fn desktop_settings(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
) -> Result<DesktopSettings, String> {
    require_settings(&window)?;
    Ok(app
        .state::<Settings>()
        .0
        .lock()
        .map_err(|_| "settings lock poisoned")?
        .clone())
}
#[tauri::command]
async fn desktop_choose_folder(
    window: tauri::WebviewWindow,
    initial: Option<String>,
) -> Result<Option<String>, String> {
    require_settings(&window)?;
    let mut dialog = window
        .dialog()
        .file()
        .set_parent(&window)
        .set_title("Choose an Oracle Builder workspace folder");
    if let Some(path) = initial.filter(|path| Path::new(path).is_dir()) {
        dialog = dialog.set_directory(path);
    }
    let selected = tauri::async_runtime::spawn_blocking(move || dialog.blocking_pick_folder())
        .await
        .map_err(|error| error.to_string())?;
    selected
        .map(|path| {
            path.into_path()
                .map_err(|error| error.to_string())?
                .into_os_string()
                .into_string()
                .map_err(|_| "Choose a folder with a valid Unicode name.".into())
        })
        .transpose()
}

#[tauri::command]
fn desktop_open_browser(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    address: String,
) -> Result<(), String> {
    require_settings(&window)?;
    app.opener()
        .open_url(web_url(&address)?.as_str(), None::<&str>)
        .map_err(|error| error.to_string())
}

fn current_settings(app: &tauri::AppHandle) -> Result<DesktopSettings, String> {
    Ok(app
        .state::<Settings>()
        .0
        .lock()
        .map_err(|_| "settings lock poisoned")?
        .clone())
}

fn save_settings(app: &tauri::AppHandle, settings: DesktopSettings) -> Result<(), String> {
    persist_settings(app, &settings)?;
    *app.state::<Settings>()
        .0
        .lock()
        .map_err(|_| "settings lock poisoned")? = settings;
    Ok(())
}

fn local_paths(settings: &mut DesktopSettings, folder: &Path) -> Result<(), String> {
    if !folder.is_absolute() || !folder.is_dir() {
        return Err("Choose an existing workspace folder.".into());
    }
    // Keep the configured runtime for installations created with two folders.
    if !settings.runtime_dir.is_empty()
        && (Path::new(&settings.workspace_root) == folder
            || std::fs::canonicalize(&settings.workspace_root).is_ok_and(|previous| {
                std::fs::canonicalize(folder).is_ok_and(|selected| selected == previous)
            }))
    {
        return Ok(());
    }
    settings.workspace_root = folder
        .to_str()
        .ok_or("Choose a folder with a valid Unicode name.")?
        .into();
    settings.runtime_dir = folder
        .join(".oracle-runtime")
        .to_str()
        .ok_or("Invalid runtime path.")?
        .into();
    Ok(())
}

fn configured(settings: &DesktopSettings) -> Result<bool, String> {
    if settings.runtime_dir.is_empty() {
        return Ok(false);
    }
    Path::new(&settings.runtime_dir)
        .join("desktop-runtime.json")
        .try_exists()
        .map_err(|error| error.to_string())
}

fn running_oracle_on(port: u16) -> bool {
    let address = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let timeout = Duration::from_millis(300);
    let Ok(mut socket) = TcpStream::connect_timeout(&address, timeout) else {
        return false;
    };
    let _ = socket.set_read_timeout(Some(timeout));
    let _ = socket.set_write_timeout(Some(timeout));
    if socket
        .write_all(
            format!(
                "GET /health/ready HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
            )
            .as_bytes(),
        )
        .is_err()
    {
        return false;
    }
    let mut response = String::new();
    if socket.take(8192).read_to_string(&mut response).is_err() {
        return false;
    }
    let Some((header, body)) = response.split_once("\r\n\r\n") else {
        return false;
    };
    if !header.starts_with("HTTP/1.0 200") && !header.starts_with("HTTP/1.1 200") {
        return false;
    }
    serde_json::from_str::<Value>(body).is_ok_and(|value| {
        value["database"] == "ready"
            && value["worker_pools"].is_object()
            && value["computer_name"].is_string()
    })
}

fn runtime_ports(status: &Value) -> (Option<u16>, Option<u16>) {
    let orchestrator = status["orchestrator_url"]
        .as_str()
        .and_then(|address| Url::parse(address).ok())
        .and_then(|url| url.port());
    let inference = status["inference_port"]
        .as_u64()
        .and_then(|port| u16::try_from(port).ok());
    (orchestrator, inference)
}

#[tauri::command]
async fn desktop_stop_runtime(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
) -> Result<(), String> {
    require_settings(&window)?;
    tauri::async_runtime::spawn_blocking(move || {
        let operations = app.state::<RuntimeOperations>();
        let _operation = operations
            .0
            .lock()
            .map_err(|_| "runtime operation lock poisoned")?;
        log_setup(
            &app,
            "info",
            "Checking active work before stopping local services.",
        );
        match runtime_command(&app, &current_settings(&app)?, "stop") {
            Ok(_) => {
                log_setup(&app, "success", "Local services stopped.");
                Ok(())
            }
            Err(error) => {
                log_setup(&app, "error", &error);
                Err(error)
            }
        }
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Deserialize)]
#[serde(
    tag = "mode",
    rename_all = "lowercase",
    rename_all_fields = "camelCase"
)]
enum LaunchSettings {
    Local {
        folder: String,
        orchestrator_port: u16,
        inference_port: u16,
    },
    Remote {
        address: String,
        operator_token: String,
    },
}

#[derive(Deserialize, Serialize)]
struct RemoteConnection {
    address: String,
    message: String,
}

fn probe_remote(
    app: &tauri::AppHandle,
    address: &str,
    token: &str,
) -> Result<RemoteConnection, String> {
    log_setup(
        app,
        "info",
        format!("Looking for the Oracle API at {address}."),
    );
    let mut command = Command::new(node(app)?);
    command
        .args([
            "--input-type=module",
            "-e",
            include_str!("remote-check.mjs"),
        ])
        .env("ORCHESTRATOR_URL", address)
        .env("ORCHESTRATOR_OPERATOR_TOKEN", token)
        .env_remove("NODE_OPTIONS")
        .env_remove("NODE_PATH");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let result = command
        .output()
        .map_err(|error| format!("Could not check the Oracle server: {error}"))?;
    let message = String::from_utf8_lossy(&result.stdout).trim().to_owned();
    if message.is_empty() {
        return Err("Could not check the Oracle server. Verify the address and try again.".into());
    }
    if !result.status.success() {
        log_setup(app, "error", &message);
        return Err(message);
    }
    let connection: RemoteConnection = serde_json::from_str(&message)
        .map_err(|_| "The connection check returned an invalid response.")?;
    log_setup(
        app,
        "success",
        format!("Oracle API found at {}.", connection.address),
    );
    Ok(connection)
}

#[tauri::command]
async fn desktop_check_remote(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    address: String,
    operator_token: String,
) -> Result<RemoteConnection, String> {
    require_settings(&window)?;
    let address = validated_remote_url(&address)?;
    tauri::async_runtime::spawn_blocking(move || {
        probe_remote(&app, &address, operator_token.trim())
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn desktop_open_main(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    launch: LaunchSettings,
    reconnect: bool,
) -> Result<Option<String>, String> {
    require_settings(&window)?;
    tauri::async_runtime::spawn_blocking(move || {
        let operations = app.state::<RuntimeOperations>();
        let _operation = operations
            .0
            .lock()
            .map_err(|_| "runtime operation lock poisoned")?;
        if app.get_webview_window("main").is_some() && !reconnect {
            return Ok(None);
        }

        let mut settings = current_settings(&app)?;
        let (address, token, message) = match launch {
            LaunchSettings::Local {
                folder,
                orchestrator_port,
                inference_port,
            } => {
                if orchestrator_port < 1024
                    || inference_port < 1024
                    || orchestrator_port == inference_port
                {
                    return Err(
                        "Choose distinct local service ports between 1024 and 65535.".into(),
                    );
                }
                let previous = settings.clone();
                local_paths(&mut settings, Path::new(&folder))?;
                if settings.runtime_dir != previous.runtime_dir
                    && configured(&previous)?
                    && runtime_command(&app, &previous, "status")?["state"] != "stopped"
                {
                    return Err(
                        "Stop the saved local runtime before switching workspace folders.".into(),
                    );
                }
                settings.mode = Some(ConnectionMode::Local);
                let existing = configured(&settings)?;
                let own_port = if existing {
                    runtime_ports(&runtime_command(&app, &settings, "status")?).0
                } else {
                    None
                };
                let preferred = if existing { settings.orchestrator_port } else { orchestrator_port };
                for port in [default_orchestrator_port(), preferred].into_iter().collect::<std::collections::BTreeSet<_>>() {
                    if Some(port) != own_port && running_oracle_on(port) {
                        log_setup(&app, "warning", format!("Another Oracle Builder server appears to be running on port {port}. This workspace will use separate ports."));
                    }
                }
                if !existing {
                    settings.orchestrator_port = orchestrator_port;
                    settings.inference_port = inference_port;
                    log_setup(&app, "info", "Creating the local runtime in your workspace.");
                    if let Err(error) = runtime_command(&app, &settings, "configure") {
                        log_setup(&app, "error", &error);
                        return Err(error);
                    }
                }
                save_settings(&app, settings.clone())?;
                log_setup(&app, "info", "Checking local ports and waiting for the orchestrator and inference services.");
                let status = match runtime_command(&app, &settings, "start") {
                    Ok(status) => status,
                    Err(error) => {
                        log_setup(&app, "error", &error);
                        return Err(error);
                    }
                };
                if let (Some(control), Some(inference)) = runtime_ports(&status) {
                    if (control, inference) != (settings.orchestrator_port, settings.inference_port) {
                        log_setup(&app, "warning", "Local service ports changed because a preferred port was unavailable.");
                    }
                    log_setup(&app, "success", format!("Local services ready. Orchestrator port {control}, inference port {inference}."));
                    settings.orchestrator_port = control;
                    settings.inference_port = inference;
                    save_settings(&app, settings.clone())?;
                }
                let (address, token) = local_credentials(&app, &settings)?;
                (address, token, "Opened your local Oracle Builder workspace.".into())
            }
            LaunchSettings::Remote {
                address,
                operator_token,
            } => {
                let address = validated_remote_url(&address)?;
                let token = operator_token.trim().to_owned();
                let connection = probe_remote(&app, &address, &token)?;
                settings.mode = Some(ConnectionMode::Remote);
                settings.orchestrator_url = address;
                settings.operator_token = token.clone();
                save_settings(&app, settings)?;
                (connection.address, (!token.is_empty()).then_some(token), connection.message)
            }
        };

        app.state::<downloads::DownloadManager>().deactivate();
        if let Some(window) = app.get_webview_window("main") {
            window.destroy().map_err(|e| e.to_string())?;
        }
        stop_gui_child(&app);
        log_setup(&app, "info", "Opening the Oracle Builder workspace.");
        if let Err(error) = start_gui(&app, address, token) {
            log_setup(&app, "error", &error);
            return Err(error);
        }
        log_setup(&app, "success", &message);
        Ok(Some(message))
    })
    .await
    .map_err(|e| e.to_string())?
}
fn settings_window(app: &tauri::AppHandle) -> tauri::Result<()> {
    if let Some(w) = app.get_webview_window("settings") {
        w.show()?;
        w.set_focus()?;
        return Ok(());
    };
    WebviewWindowBuilder::new(
        app,
        "settings",
        WebviewUrl::App("oracle-desktop-settings.html".into()),
    )
    .title("Oracle Builder Desktop Settings")
    .inner_size(780., 780.)
    .min_inner_size(560., 560.)
    .build()?;
    Ok(())
}
fn app_context() -> tauri::Context<tauri::Wry> {
    tauri::generate_context!()
}

fn main() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            let warning =
                "Oracle Builder is already open. The existing desktop instance is still running.";
            log_setup(app, "warning", warning);
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.show();
                let _ = window.set_focus();
                window
                    .dialog()
                    .message(warning)
                    .title("Oracle Builder")
                    .kind(tauri_plugin_dialog::MessageDialogKind::Warning)
                    .show(|_| {});
            } else {
                let _ = settings_window(app);
            }
        }))
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .manage(GuiServer(Mutex::new(None)))
        .manage(downloads::DownloadManager::default())
        .manage(Settings(Mutex::new(DesktopSettings::default())))
        .manage(RuntimeOperations(Mutex::new(())))
        .invoke_handler(tauri::generate_handler![
            desktop_settings,
            desktop_choose_folder,
            desktop_open_browser,
            desktop_check_remote,
            desktop_setup_events,
            desktop_open_logs,
            desktop_stop_runtime,
            desktop_open_main,
            downloads::download_begin,
            downloads::download_write,
            downloads::download_finish,
            downloads::download_abort
        ])
        .setup(|app| {
            *app.state::<Settings>()
                .0
                .lock()
                .map_err(|_| "settings lock poisoned")? = load_settings(app.handle());
            let show = MenuItem::with_id(app, "show", "Show Oracle Builder", true, None::<&str>)?;
            let settings =
                MenuItem::with_id(app, "settings", "Desktop Settings", true, None::<&str>)?;
            let quit = MenuItem::with_id(app, "quit", "Quit Oracle Builder", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show, &settings, &quit])?;
            let mut tray = TrayIconBuilder::with_id("oracle-builder")
                .menu(&menu)
                .on_menu_event(|handle, event| match event.id.as_ref() {
                    "show" => {
                        if let Some(w) = handle.get_webview_window("main") {
                            let _ = w.show();
                            let _ = w.set_focus();
                        } else {
                            let _ = settings_window(handle);
                        }
                    }
                    "settings" => {
                        let _ = settings_window(handle);
                    }
                    "quit" => handle.exit(0),
                    _ => {}
                });
            if let Some(i) = app.default_window_icon() {
                tray = tray.icon(i.clone());
            }
            tray.build(app)?;
            let deployment = env::var("ORACLE_DESKTOP_ORCHESTRATOR_URL")
                .ok()
                .map(|address| {
                    validated_remote_url(&address).and_then(|address| {
                        start_gui(
                            app.handle(),
                            address,
                            env::var("ORACLE_DESKTOP_OPERATOR_TOKEN").ok(),
                        )
                    })
                });
            if !matches!(deployment, Some(Ok(()))) {
                settings_window(app.handle())?;
            }
            Ok(())
        })
        .on_window_event(|w, e| {
            if let WindowEvent::CloseRequested { api, .. } = e {
                if w.label() == "main" {
                    api.prevent_close();
                    let _ = w.hide();
                }
            }
        })
        .build(app_context())
        .expect("Oracle Builder desktop initialization failed");
    app.run(|h, e| {
        if matches!(e, RunEvent::ExitRequested { .. } | RunEvent::Exit) {
            h.state::<downloads::DownloadManager>().deactivate();
            if let Ok(mut g) = h.state::<GuiServer>().0.lock() {
                if let Some(mut c) = g.take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    const APP_PERMISSIONS: &[(&str, &str)] = &[
        ("allow-desktop-settings", "desktop_settings"),
        ("allow-desktop-choose-folder", "desktop_choose_folder"),
        ("allow-desktop-open-browser", "desktop_open_browser"),
        ("allow-desktop-check-remote", "desktop_check_remote"),
        ("allow-desktop-setup-events", "desktop_setup_events"),
        ("allow-desktop-open-logs", "desktop_open_logs"),
        ("allow-desktop-stop-runtime", "desktop_stop_runtime"),
        ("allow-desktop-open-main", "desktop_open_main"),
        ("allow-download-begin", "download_begin"),
        ("allow-download-write", "download_write"),
        ("allow-download-finish", "download_finish"),
        ("allow-download-abort", "download_abort"),
    ];

    #[test]
    fn generated_context_resolves_private_download_capability() {
        let mut context = app_context();
        let capability = CapabilityBuilder::new("test-oracle-download")
            .remote("http://oracle-test.localhost:40124".to_string())
            .local(false)
            .window("main")
            .permission("allow-download-begin")
            .permission("allow-download-write")
            .permission("allow-download-finish")
            .permission("allow-download-abort");
        context
            .runtime_authority_mut()
            .add_capability(capability)
            .expect("compiled app ACL must resolve runtime download permissions");
    }

    #[test]
    fn generated_app_manifest_and_settings_capability_are_bounded() {
        let manifests: Value =
            serde_json::from_str(include_str!("../gen/schemas/acl-manifests.json")).unwrap();
        let app = &manifests["__app-acl__"];
        assert!(app["default_permission"].is_null());
        let permissions = app["permissions"].as_object().unwrap();
        assert_eq!(permissions.len(), APP_PERMISSIONS.len());
        for (permission, command) in APP_PERMISSIONS {
            assert_eq!(
                permissions[*permission]["commands"]["allow"],
                serde_json::json!([command])
            );
        }

        let settings: Value =
            serde_json::from_str(include_str!("../capabilities/default.json")).unwrap();
        assert_eq!(settings["windows"], serde_json::json!(["settings"]));
        assert_eq!(
            settings["permissions"],
            serde_json::json!([
                "core:default",
                "allow-desktop-settings",
                "allow-desktop-choose-folder",
                "allow-desktop-open-browser",
                "allow-desktop-check-remote",
                "allow-desktop-setup-events",
                "allow-desktop-open-logs",
                "allow-desktop-stop-runtime",
                "allow-desktop-open-main"
            ])
        );
    }

    #[test]
    fn endpoint_validation_accepts_http_and_https() {
        for endpoint in [
            "https://oracle.example",
            "http://oracle.example:8110",
            "http://127.0.0.1:8110",
            "http://[::1]:8110",
        ] {
            assert!(validated_remote_url(endpoint).is_ok(), "{endpoint}");
        }
        for endpoint in [
            "file:///etc/passwd",
            "ftp://oracle.example",
            "https://user:secret@oracle.example",
            "http://oracle.example/?token=secret",
            "http://oracle.example/#section",
        ] {
            assert!(validated_remote_url(endpoint).is_err(), "{endpoint}");
        }
    }

    #[test]
    fn desktop_preserves_remote_http_api_prefix() {
        let address = "http://100.64.0.22/oracle-builder/api/";
        assert_eq!(
            validated_remote_url(address).unwrap(),
            "http://100.64.0.22/oracle-builder/api"
        );
        assert_eq!(web_url(address).unwrap().as_str(), address);
    }

    #[test]
    fn one_folder_supplies_local_paths_and_preserves_legacy_runtime() {
        let workspace = tempfile::tempdir().unwrap();
        let mut settings = DesktopSettings::default();
        local_paths(&mut settings, workspace.path()).unwrap();
        assert_eq!(Path::new(&settings.workspace_root), workspace.path());
        assert_eq!(
            Path::new(&settings.runtime_dir),
            workspace.path().join(".oracle-runtime")
        );

        let legacy_runtime = tempfile::tempdir().unwrap();
        settings.runtime_dir = legacy_runtime.path().to_str().unwrap().into();
        local_paths(&mut settings, workspace.path()).unwrap();
        assert_eq!(Path::new(&settings.runtime_dir), legacy_runtime.path());
        assert!(!configured(&settings).unwrap());
        std::fs::write(legacy_runtime.path().join("desktop-runtime.json"), "{}").unwrap();
        assert!(configured(&settings).unwrap());
    }

    #[test]
    fn saved_settings_can_be_replaced_atomically() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("settings.json");
        atomic_settings(&path, br#"{"orchestratorUrl":"https://first.example"}"#).unwrap();
        atomic_settings(&path, br#"{"orchestratorUrl":"https://second.example"}"#).unwrap();
        assert_eq!(
            std::fs::read_to_string(path).unwrap(),
            r#"{"orchestratorUrl":"https://second.example"}"#
        );
    }

    #[test]
    fn readiness_sends_the_exact_host_and_port() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let host = "oracle-private.localhost";
        let server = thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let mut request = [0u8; 1024];
            let length = socket.read(&mut request).unwrap();
            let request = String::from_utf8_lossy(&request[..length]);
            assert!(request.contains(&format!("\r\nHost: {host}:{port}\r\n")));
            assert!(request.contains("x-oracle-desktop-session: private-test"));
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .unwrap();
        });
        assert!(ready(host, port, "private-test"));
        server.join().unwrap();
    }
}
