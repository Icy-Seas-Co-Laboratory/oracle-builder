#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod downloads;

use std::{
    env,
    fs::OpenOptions,
    io::{Read, Write},
    net::TcpStream,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};

use getrandom::fill;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::net::IpAddr;
use tauri::{
    ipc::CapabilityBuilder,
    menu::{Menu, MenuItem},
    tray::TrayIconBuilder,
    webview::NewWindowResponse,
    Manager, RunEvent, WebviewUrl, WebviewWindowBuilder, WindowEvent,
};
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
            orchestrator_port: default_orchestrator_port(),
            inference_port: default_inference_port(),
        }
    }
}
struct Settings(Mutex<DesktopSettings>);
struct RuntimeOperations(Mutex<()>);
#[derive(Default, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct PersistedSettings {
    orchestrator_url: String,
    runtime_dir: String,
    workspace_root: String,
    #[serde(default = "default_orchestrator_port")]
    orchestrator_port: u16,
    #[serde(default = "default_inference_port")]
    inference_port: u16,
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
fn validated_remote_url(value: &str) -> Result<String, String> {
    let url = Url::parse(value).map_err(|_| "Remote orchestrator URL is invalid")?;
    if !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || (url.path() != "" && url.path() != "/")
    {
        return Err(
            "Remote orchestrator URL must not contain credentials, path, query, or fragment".into(),
        );
    }
    let host = url
        .host_str()
        .ok_or("Remote orchestrator URL needs a host")?;
    let local = host.eq_ignore_ascii_case("localhost")
        || host
            .trim_start_matches('[')
            .trim_end_matches(']')
            .parse::<IpAddr>()
            .is_ok_and(|address| address.is_loopback());
    if url.scheme() != "https" && !(url.scheme() == "http" && local) {
        return Err("Remote orchestrator must use HTTPS; HTTP is allowed only for literal loopback or localhost".into());
    }
    Ok(url.to_string().trim_end_matches('/').to_owned())
}
fn credentials(app: &tauri::AppHandle) -> Result<(String, Option<String>), String> {
    if let Ok(url) = env::var("ORACLE_DESKTOP_ORCHESTRATOR_URL") {
        return Ok((
            validated_remote_url(&url)?,
            env::var("ORACLE_DESKTOP_OPERATOR_TOKEN").ok(),
        ));
    }
    let s = app
        .state::<Settings>()
        .0
        .lock()
        .map_err(|_| "settings lock poisoned")?
        .clone();
    if !s.orchestrator_url.trim().is_empty() {
        let token = (!s.operator_token.is_empty()).then_some(s.operator_token);
        return Ok((validated_remote_url(&s.orchestrator_url)?, token));
    }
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

fn start_gui(app: &tauri::AppHandle) -> Result<(), String> {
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
    let (url, operator) = credentials(app)?;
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
        .env_remove("NODE_PATH");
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
fn runtime_command(app: &tauri::AppHandle, action: &str) -> Result<Value, String> {
    let operations = app.state::<RuntimeOperations>();
    let _operation = operations
        .0
        .lock()
        .map_err(|_| "runtime operation lock poisoned")?;
    let s = app
        .state::<Settings>()
        .0
        .lock()
        .map_err(|_| "settings lock poisoned")?
        .clone();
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
        s.runtime_dir,
    ];
    if action == "configure" {
        if s.workspace_root.trim().is_empty() {
            return Err("Workspace directory is required".into());
        };
        args.extend([
            "--workspace-root".into(),
            s.workspace_root,
            "--python".into(),
            py.clone(),
            "--orchestrator-port".into(),
            s.orchestrator_port.to_string(),
            "--inference-port".into(),
            s.inference_port.to_string(),
        ])
    };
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
    let deadline = Instant::now() + Duration::from_secs(45);
    while child.try_wait().map_err(|e| e.to_string())?.is_none() {
        if Instant::now() >= deadline {
            let _ = child.kill();
            return Err("desktop runtime command timed out after 45 seconds".into());
        }
        thread::sleep(Duration::from_millis(50));
    }
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(
            String::from_utf8_lossy(&out.stderr[..out.stderr.len().min(16 * 1024)])
                .trim()
                .to_string(),
        );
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
fn desktop_save_settings(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    settings: DesktopSettings,
) -> Result<(), String> {
    require_settings(&window)?;
    if !settings.orchestrator_url.trim().is_empty() {
        validated_remote_url(&settings.orchestrator_url)?;
    }
    if settings.orchestrator_port < 1024
        || settings.inference_port < 1024
        || settings.orchestrator_port == settings.inference_port
    {
        return Err("Choose distinct local service ports between 1024 and 65535.".into());
    }
    persist_settings(&app, &settings)?;
    *app.state::<Settings>()
        .0
        .lock()
        .map_err(|_| "settings lock poisoned")? = settings;
    Ok(())
}
#[tauri::command]
async fn desktop_configure_runtime(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
) -> Result<Value, String> {
    require_settings(&window)?;
    tauri::async_runtime::spawn_blocking(move || runtime_command(&app, "configure"))
        .await
        .map_err(|e| e.to_string())?
}
#[tauri::command]
async fn desktop_start_runtime(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
) -> Result<Value, String> {
    require_settings(&window)?;
    tauri::async_runtime::spawn_blocking(move || runtime_command(&app, "start"))
        .await
        .map_err(|e| e.to_string())?
}
#[tauri::command]
async fn desktop_stop_runtime(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
) -> Result<Value, String> {
    require_settings(&window)?;
    tauri::async_runtime::spawn_blocking(move || runtime_command(&app, "stop"))
        .await
        .map_err(|e| e.to_string())?
}
#[tauri::command]
async fn desktop_open_main(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    reconnect: Option<bool>,
) -> Result<bool, String> {
    require_settings(&window)?;
    tauri::async_runtime::spawn_blocking(move || {
        let operations = app.state::<RuntimeOperations>();
        let _operation = operations
            .0
            .lock()
            .map_err(|_| "runtime operation lock poisoned")?;
        if app.get_webview_window("main").is_some() && !reconnect.unwrap_or(false) {
            return Ok(false);
        }
        app.state::<downloads::DownloadManager>().deactivate();
        if let Some(window) = app.get_webview_window("main") {
            window.destroy().map_err(|e| e.to_string())?;
        }
        if let Some(mut child) = app
            .state::<GuiServer>()
            .0
            .lock()
            .map_err(|_| "GUI process lock poisoned")?
            .take()
        {
            let _ = child.kill();
            let _ = child.wait();
        }
        start_gui(&app)?;
        Ok(true)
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
    .inner_size(680., 650.)
    .min_inner_size(560., 500.)
    .build()?;
    Ok(())
}
fn app_context() -> tauri::Context<tauri::Wry> {
    tauri::generate_context!()
}

fn main() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.show();
                let _ = window.set_focus();
            } else if let Some(window) = app.get_webview_window("settings") {
                let _ = window.show();
                let _ = window.set_focus();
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
            desktop_save_settings,
            desktop_configure_runtime,
            desktop_start_runtime,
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
            if env::var("ORACLE_DESKTOP_ORCHESTRATOR_URL").is_ok() {
                let _ = start_gui(app.handle());
            } else {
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
        ("allow-desktop-save-settings", "desktop_save_settings"),
        (
            "allow-desktop-configure-runtime",
            "desktop_configure_runtime",
        ),
        ("allow-desktop-start-runtime", "desktop_start_runtime"),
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
                "allow-desktop-save-settings",
                "allow-desktop-configure-runtime",
                "allow-desktop-start-runtime",
                "allow-desktop-stop-runtime",
                "allow-desktop-open-main"
            ])
        );
    }

    #[test]
    fn endpoint_validation_requires_https_or_literal_loopback() {
        for endpoint in [
            "https://oracle.example",
            "http://127.0.0.1:8110",
            "http://[::1]:8110",
        ] {
            assert!(validated_remote_url(endpoint).is_ok(), "{endpoint}");
        }
        for endpoint in [
            "http://127.0.0.1.evil.example",
            "http://oracle.example",
            "https://user:secret@oracle.example",
            "https://oracle.example/?token=secret",
        ] {
            assert!(validated_remote_url(endpoint).is_err(), "{endpoint}");
        }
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
