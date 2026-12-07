use std::{
    collections::HashMap,
    io::Write,
    path::{Component, Path, PathBuf},
    sync::{Mutex, MutexGuard},
    time::{Duration, Instant},
};

use tauri::{
    http::HeaderMap,
    ipc::{InvokeBody, Request},
    AppHandle, Manager, WebviewWindow,
};
use tauri_plugin_dialog::DialogExt;

pub const MAX_CHUNK_BYTES: usize = 1024 * 1024;
pub const MAX_DOWNLOAD_BYTES: u64 = 8 * 1024 * 1024 * 1024 * 1024;
pub const MAX_ACTIVE_DOWNLOADS: usize = 4;
const IDLE_TIMEOUT: Duration = Duration::from_secs(15 * 60);
const DOWNLOAD_ID_HEADER: &str = "x-pelagia-download-id";
const DOWNLOAD_SEQUENCE_HEADER: &str = "x-pelagia-download-sequence";

#[derive(Clone, Debug, Eq, PartialEq)]
struct Owner {
    label: String,
    origin: String,
    epoch: String,
}

#[derive(Clone, Copy)]
struct Limits {
    chunk_bytes: usize,
    download_bytes: u64,
    active_downloads: usize,
    idle_timeout: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            chunk_bytes: MAX_CHUNK_BYTES,
            download_bytes: MAX_DOWNLOAD_BYTES,
            active_downloads: MAX_ACTIVE_DOWNLOADS,
            idle_timeout: IDLE_TIMEOUT,
        }
    }
}

struct Session {
    origin: String,
    epoch: String,
}

struct Transfer {
    owner: Owner,
    destination: PathBuf,
    temporary: tempfile::NamedTempFile,
    expected_bytes: Option<u64>,
    bytes_written: u64,
    next_sequence: u64,
    last_activity: Instant,
}

struct PendingPicker {
    owner: Owner,
}

#[derive(Default)]
struct Registry {
    session: Option<Session>,
    transfers: HashMap<String, Transfer>,
    pending_pickers: HashMap<String, PendingPicker>,
}

pub struct DownloadManager {
    inner: Mutex<Registry>,
    limits: Limits,
}

impl Default for DownloadManager {
    fn default() -> Self {
        Self {
            inner: Mutex::new(Registry::default()),
            limits: Limits::default(),
        }
    }
}

impl DownloadManager {
    pub fn activate(&self, origin: String, epoch: String) -> Result<(), String> {
        let mut registry = self.lock()?;
        registry.transfers.clear();
        registry.pending_pickers.clear();
        registry.session = Some(Session { origin, epoch });
        Ok(())
    }

    pub fn deactivate(&self) {
        if let Ok(mut registry) = self.inner.lock() {
            registry.session = None;
            registry.transfers.clear();
            registry.pending_pickers.clear();
        }
    }

    pub fn deactivate_epoch(&self, epoch: &str) {
        if let Ok(mut registry) = self.inner.lock() {
            if registry
                .session
                .as_ref()
                .is_some_and(|session| session.epoch == epoch)
            {
                registry.session = None;
                registry.transfers.clear();
                registry.pending_pickers.clear();
            }
        }
    }

    fn owner(&self, label: &str, origin: &str) -> Result<Owner, String> {
        let mut registry = self.lock()?;
        self.reap_idle(&mut registry);
        let session = registry
            .session
            .as_ref()
            .ok_or("The scientific Oracle Builder workspace is not active.")?;
        if label != "main" || origin != session.origin {
            return Err(
                "Download commands are restricted to the active scientific Oracle Builder workspace.".into(),
            );
        }
        Ok(Owner {
            label: label.to_string(),
            origin: origin.to_string(),
            epoch: session.epoch.clone(),
        })
    }

    fn reserve_picker(&self, owner: &Owner) -> Result<String, String> {
        let mut registry = self.lock()?;
        self.reap_idle(&mut registry);
        self.ensure_current(&registry, owner)?;
        let global = registry.transfers.len() + registry.pending_pickers.len();
        let owned = registry
            .transfers
            .values()
            .filter(|transfer| transfer.owner == *owner)
            .count()
            + registry
                .pending_pickers
                .values()
                .filter(|picker| picker.owner == *owner)
                .count();
        if global >= self.limits.active_downloads || owned >= self.limits.active_downloads {
            return Err(format!(
                "At most {} downloads can be active at once.",
                self.limits.active_downloads
            ));
        }
        for _ in 0..4 {
            let permit = random_id()?;
            if registry.pending_pickers.contains_key(&permit)
                || registry.transfers.contains_key(&permit)
            {
                continue;
            }
            registry.pending_pickers.insert(
                permit.clone(),
                PendingPicker {
                    owner: owner.clone(),
                },
            );
            return Ok(permit);
        }
        Err("Could not allocate a unique download reservation.".into())
    }

    fn release_picker(&self, owner: &Owner, permit: &str) {
        if let Ok(mut registry) = self.inner.lock() {
            if registry
                .pending_pickers
                .get(permit)
                .is_some_and(|picker| picker.owner == *owner)
            {
                registry.pending_pickers.remove(permit);
            }
        }
    }

    fn begin(
        &self,
        owner: &Owner,
        permit: &str,
        destination: PathBuf,
        expected_bytes: Option<u64>,
    ) -> Result<String, String> {
        let mut registry = self.lock()?;
        self.reap_idle(&mut registry);
        self.ensure_current(&registry, owner)?;
        let picker = registry
            .pending_pickers
            .remove(permit)
            .ok_or("The save request is unavailable or belongs to an older workspace.")?;
        if picker.owner != *owner {
            return Err("The save request belongs to another workspace session.".into());
        }
        self.validate_expected(expected_bytes)?;
        if !destination.is_absolute() {
            return Err("The save dialog did not return an absolute path.".into());
        }
        let parent = destination
            .parent()
            .filter(|path| path.is_dir())
            .ok_or("The selected destination directory is unavailable.")?;
        let temporary = tempfile::Builder::new()
            .prefix(".pelagia-download-")
            .tempfile_in(parent)
            .map_err(|error| format!("Could not create the temporary download: {error}"))?;
        for _ in 0..4 {
            let id = random_id()?;
            if registry.transfers.contains_key(&id) {
                continue;
            }
            registry.transfers.insert(
                id.clone(),
                Transfer {
                    owner: owner.clone(),
                    destination,
                    temporary,
                    expected_bytes,
                    bytes_written: 0,
                    next_sequence: 0,
                    last_activity: Instant::now(),
                },
            );
            return Ok(id);
        }
        Err("Could not allocate a unique download identifier.".into())
    }

    fn write(&self, owner: &Owner, id: &str, sequence: u64, bytes: &[u8]) -> Result<u64, String> {
        if bytes.is_empty() || bytes.len() > self.limits.chunk_bytes {
            return Err(format!(
                "Download chunks must contain 1 to {} bytes.",
                self.limits.chunk_bytes
            ));
        }
        let mut registry = self.lock()?;
        self.reap_idle(&mut registry);
        self.ensure_current(&registry, owner)?;
        let transfer = registry
            .transfers
            .get_mut(id)
            .ok_or("The download is unavailable or has expired.")?;
        ensure_transfer_owner(transfer, owner)?;
        if sequence != transfer.next_sequence {
            return Err(format!(
                "Download chunk sequence {sequence} was rejected; expected {}.",
                transfer.next_sequence
            ));
        }
        let next_size = transfer
            .bytes_written
            .checked_add(bytes.len() as u64)
            .ok_or("The download size overflowed.")?;
        if next_size > self.limits.download_bytes {
            return Err(format!(
                "Downloads are limited to {} bytes.",
                self.limits.download_bytes
            ));
        }
        if transfer
            .expected_bytes
            .is_some_and(|expected| next_size > expected)
        {
            return Err("The download exceeded its declared size.".into());
        }
        transfer
            .temporary
            .write_all(bytes)
            .map_err(|error| format!("Could not write the download: {error}"))?;
        transfer.bytes_written = next_size;
        transfer.next_sequence += 1;
        transfer.last_activity = Instant::now();
        Ok(next_size)
    }

    fn finish(&self, owner: &Owner, id: &str, expected_bytes: Option<u64>) -> Result<(), String> {
        let mut registry = self.lock()?;
        self.reap_idle(&mut registry);
        self.ensure_current(&registry, owner)?;
        // Removing first closes the transfer to new writes. Any failure below
        // drops the temporary file without changing the selected destination.
        let mut transfer = registry
            .transfers
            .remove(id)
            .ok_or("The download is unavailable or has expired.")?;
        ensure_transfer_owner(&transfer, owner)?;
        self.validate_expected(expected_bytes)?;
        if let (Some(begin), Some(finish)) = (transfer.expected_bytes, expected_bytes) {
            if begin != finish {
                return Err(
                    "The completed download size does not match its initial declaration.".into(),
                );
            }
        }
        let expected = expected_bytes.or(transfer.expected_bytes);
        if expected.is_some_and(|value| value != transfer.bytes_written) {
            return Err(format!(
                "The download is incomplete: wrote {} bytes but expected {}.",
                transfer.bytes_written,
                expected.unwrap_or_default()
            ));
        }
        transfer
            .temporary
            .flush()
            .map_err(|error| format!("Could not flush the download: {error}"))?;
        transfer
            .temporary
            .as_file()
            .sync_all()
            .map_err(|error| format!("Could not synchronize the download: {error}"))?;
        transfer
            .temporary
            .persist(&transfer.destination)
            .map_err(|error| format!("Could not save the completed download: {}", error.error))?;
        Ok(())
    }

    fn abort(&self, owner: &Owner, id: &str) -> Result<(), String> {
        let mut registry = self.lock()?;
        self.reap_idle(&mut registry);
        self.ensure_current(&registry, owner)?;
        if let Some(transfer) = registry.transfers.get(id) {
            ensure_transfer_owner(transfer, owner)?;
        }
        // Idempotent cleanup makes a frontend finally block safe after a write
        // error or expiry, while authorization is still enforced above.
        registry.transfers.remove(id);
        Ok(())
    }

    fn validate_expected(&self, expected: Option<u64>) -> Result<(), String> {
        if expected.is_some_and(|value| value > self.limits.download_bytes) {
            return Err(format!(
                "Downloads are limited to {} bytes.",
                self.limits.download_bytes
            ));
        }
        Ok(())
    }

    fn ensure_current(&self, registry: &Registry, owner: &Owner) -> Result<(), String> {
        let session = registry
            .session
            .as_ref()
            .ok_or("The scientific Oracle Builder workspace is not active.")?;
        if owner.label != "main" || owner.origin != session.origin || owner.epoch != session.epoch {
            return Err(
                "The scientific Oracle Builder workspace changed during the download.".into(),
            );
        }
        Ok(())
    }

    fn reap_idle(&self, registry: &mut Registry) {
        let now = Instant::now();
        registry.transfers.retain(|_, transfer| {
            now.saturating_duration_since(transfer.last_activity) <= self.limits.idle_timeout
        });
    }

    fn lock(&self) -> Result<MutexGuard<'_, Registry>, String> {
        self.inner
            .lock()
            .map_err(|_| "Download state is unavailable.".to_string())
    }

    #[cfg(test)]
    fn test_with_limits(chunk_bytes: usize, download_bytes: u64) -> Self {
        Self {
            inner: Mutex::new(Registry::default()),
            limits: Limits {
                chunk_bytes,
                download_bytes,
                ..Limits::default()
            },
        }
    }
}

fn ensure_transfer_owner(transfer: &Transfer, owner: &Owner) -> Result<(), String> {
    if transfer.owner != *owner {
        return Err("The download belongs to another workspace session.".into());
    }
    Ok(())
}

fn random_id() -> Result<String, String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|error| error.to_string())?;
    Ok(bytes.iter().map(|byte| format!("{byte:02x}")).collect())
}

fn validate_suggested_name(value: &str) -> Result<(), String> {
    if value.is_empty()
        || value.len() > 240
        || value == "."
        || value == ".."
        || value.contains(['/', '\\'])
        || value.chars().any(char::is_control)
        || !matches!(
            Path::new(value).components().next(),
            Some(Component::Normal(_))
        )
        || Path::new(value).components().count() != 1
    {
        return Err("The suggested download name must be one plain filename.".into());
    }
    Ok(())
}

fn window_origin(window: &WebviewWindow) -> Result<String, String> {
    Ok(window
        .url()
        .map_err(|error| error.to_string())?
        .origin()
        .ascii_serialization())
}

fn invoking_owner(window: &WebviewWindow, manager: &DownloadManager) -> Result<Owner, String> {
    manager.owner(window.label(), &window_origin(window)?)
}

fn parse_write_request(request: &Request<'_>) -> Result<(String, u64, Vec<u8>), String> {
    parse_write_parts(request.body(), request.headers())
}

fn parse_write_parts(
    body: &InvokeBody,
    headers: &HeaderMap,
) -> Result<(String, u64, Vec<u8>), String> {
    let bytes = match body {
        InvokeBody::Raw(bytes) => bytes,
        InvokeBody::Json(_) => return Err("download_write requires a raw Uint8Array body.".into()),
    };
    if bytes.is_empty() || bytes.len() > MAX_CHUNK_BYTES {
        return Err(format!(
            "Download chunks must contain 1 to {MAX_CHUNK_BYTES} bytes."
        ));
    }
    let id = headers
        .get(DOWNLOAD_ID_HEADER)
        .ok_or("The download ID header is required.")?
        .to_str()
        .map_err(|_| "The download ID header is invalid.")?;
    if id.len() != 64 || !id.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err("The download ID header is invalid.".into());
    }
    let sequence = headers
        .get(DOWNLOAD_SEQUENCE_HEADER)
        .ok_or("The download sequence header is required.")?
        .to_str()
        .map_err(|_| "The download sequence header is invalid.")?
        .parse::<u64>()
        .map_err(|_| "The download sequence header is invalid.")?;
    Ok((id.to_string(), sequence, bytes.clone()))
}

#[tauri::command]
pub async fn download_begin(
    app: AppHandle,
    window: WebviewWindow,
    suggested_name: String,
    expected_bytes: Option<u64>,
) -> Result<Option<String>, String> {
    validate_suggested_name(&suggested_name)?;
    let owner = invoking_owner(&window, app.state::<DownloadManager>().inner())?;
    app.state::<DownloadManager>()
        .validate_expected(expected_bytes)?;
    let permit = app.state::<DownloadManager>().reserve_picker(&owner)?;
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    window
        .dialog()
        .file()
        .set_parent(&window)
        .set_file_name(suggested_name)
        .save_file(move |selected| {
            let _ = sender.send(selected);
        });
    let selected = match tauri::async_runtime::spawn_blocking(move || receiver.recv()).await {
        Ok(Ok(selected)) => selected,
        Ok(Err(_)) => {
            app.state::<DownloadManager>()
                .release_picker(&owner, &permit);
            return Err("The save dialog closed unexpectedly.".into());
        }
        Err(error) => {
            app.state::<DownloadManager>()
                .release_picker(&owner, &permit);
            return Err(error.to_string());
        }
    };
    let Some(selected) = selected else {
        app.state::<DownloadManager>()
            .release_picker(&owner, &permit);
        return Ok(None);
    };
    let destination = match selected.into_path() {
        Ok(path) => path,
        Err(error) => {
            app.state::<DownloadManager>()
                .release_picker(&owner, &permit);
            return Err(format!("The save dialog returned an invalid path: {error}"));
        }
    };
    let application = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        application
            .state::<DownloadManager>()
            .begin(&owner, &permit, destination, expected_bytes)
            .map(Some)
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
pub async fn download_write(
    app: AppHandle,
    window: WebviewWindow,
    request: Request<'_>,
) -> Result<u64, String> {
    let owner = invoking_owner(&window, app.state::<DownloadManager>().inner())?;
    let (id, sequence, bytes) = parse_write_request(&request)?;
    tauri::async_runtime::spawn_blocking(move || {
        app.state::<DownloadManager>()
            .write(&owner, &id, sequence, &bytes)
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
pub async fn download_finish(
    app: AppHandle,
    window: WebviewWindow,
    id: String,
    expected_bytes: Option<u64>,
) -> Result<(), String> {
    let owner = invoking_owner(&window, app.state::<DownloadManager>().inner())?;
    tauri::async_runtime::spawn_blocking(move || {
        app.state::<DownloadManager>()
            .finish(&owner, &id, expected_bytes)
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
pub async fn download_abort(
    app: AppHandle,
    window: WebviewWindow,
    id: String,
) -> Result<(), String> {
    let owner = invoking_owner(&window, app.state::<DownloadManager>().inner())?;
    tauri::async_runtime::spawn_blocking(move || app.state::<DownloadManager>().abort(&owner, &id))
        .await
        .map_err(|error| error.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn active(manager: &DownloadManager) -> Owner {
        manager
            .activate("http://pelagia-a.localhost:4000".into(), "epoch-a".into())
            .unwrap();
        manager
            .owner("main", "http://pelagia-a.localhost:4000")
            .unwrap()
    }

    fn begin(
        manager: &DownloadManager,
        owner: &Owner,
        destination: PathBuf,
        expected_bytes: Option<u64>,
    ) -> Result<String, String> {
        manager.validate_expected(expected_bytes)?;
        let permit = manager.reserve_picker(owner)?;
        manager.begin(owner, &permit, destination, expected_bytes)
    }

    fn entries(path: &Path) -> Vec<PathBuf> {
        fs::read_dir(path)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect()
    }

    #[test]
    fn cancel_never_changes_the_selected_file_and_removes_the_temporary() {
        let root = tempfile::tempdir().unwrap();
        let destination = root.path().join("artifact.zip");
        fs::write(&destination, b"original").unwrap();
        let manager = DownloadManager::default();
        let owner = active(&manager);
        let id = begin(&manager, &owner, destination.clone(), None).unwrap();
        manager.write(&owner, &id, 0, b"replacement").unwrap();
        assert_eq!(fs::read(&destination).unwrap(), b"original");
        manager.abort(&owner, &id).unwrap();
        assert_eq!(fs::read(&destination).unwrap(), b"original");
        assert_eq!(entries(root.path()), vec![destination]);
    }

    #[test]
    fn failed_finish_preserves_original_and_cleans_temporary() {
        let root = tempfile::tempdir().unwrap();
        let destination = root.path().join("artifact.zip");
        fs::write(&destination, b"original").unwrap();
        let manager = DownloadManager::default();
        let owner = active(&manager);
        let id = begin(&manager, &owner, destination.clone(), Some(4)).unwrap();
        manager.write(&owner, &id, 0, b"new").unwrap();
        assert!(manager.finish(&owner, &id, Some(4)).is_err());
        assert_eq!(fs::read(&destination).unwrap(), b"original");
        assert_eq!(entries(root.path()), vec![destination]);
    }

    #[test]
    fn completed_download_replaces_only_after_all_bytes_are_synced() {
        let root = tempfile::tempdir().unwrap();
        let destination = root.path().join("artifact.zip");
        fs::write(&destination, b"original").unwrap();
        let manager = DownloadManager::default();
        let owner = active(&manager);
        let id = begin(&manager, &owner, destination.clone(), None).unwrap();
        assert_eq!(manager.write(&owner, &id, 0, b"new ").unwrap(), 4);
        assert_eq!(manager.write(&owner, &id, 1, b"data").unwrap(), 8);
        assert_eq!(fs::read(&destination).unwrap(), b"original");
        manager.finish(&owner, &id, Some(8)).unwrap();
        assert_eq!(fs::read(&destination).unwrap(), b"new data");
        assert_eq!(entries(root.path()), vec![destination]);
    }

    #[test]
    fn origin_epoch_sequence_and_limits_are_enforced_without_writes() {
        let root = tempfile::tempdir().unwrap();
        let destination = root.path().join("artifact.zip");
        let manager = DownloadManager::test_with_limits(4, 5);
        let owner = active(&manager);
        assert!(manager.owner("settings", &owner.origin).is_err());
        assert!(manager
            .owner("main", "http://other.localhost:4000")
            .is_err());
        let id = begin(&manager, &owner, destination.clone(), None).unwrap();
        assert!(manager.write(&owner, &id, 1, b"a").is_err());
        assert!(manager.write(&owner, &id, 0, b"12345").is_err());
        assert_eq!(manager.write(&owner, &id, 0, b"1234").unwrap(), 4);
        assert!(manager.write(&owner, &id, 1, b"56").is_err());
        manager
            .activate("http://pelagia-b.localhost:4001".into(), "epoch-b".into())
            .unwrap();
        assert!(manager.write(&owner, &id, 1, b"5").is_err());
        assert!(!destination.exists());
        assert!(entries(root.path()).is_empty());
    }

    #[test]
    fn reconnect_drops_every_old_epoch_temporary() {
        let root = tempfile::tempdir().unwrap();
        let destination = root.path().join("artifact.zip");
        let manager = DownloadManager::default();
        let owner = active(&manager);
        let id = begin(&manager, &owner, destination.clone(), None).unwrap();
        manager.write(&owner, &id, 0, b"partial").unwrap();
        assert_eq!(entries(root.path()).len(), 1);
        manager
            .activate("http://pelagia-b.localhost:4001".into(), "epoch-b".into())
            .unwrap();
        assert!(entries(root.path()).is_empty());
        assert!(!destination.exists());
    }

    #[test]
    fn idle_transfer_is_reaped_without_publishing_a_target() {
        let root = tempfile::tempdir().unwrap();
        let destination = root.path().join("artifact.zip");
        let manager = DownloadManager::default();
        let owner = active(&manager);
        let id = begin(&manager, &owner, destination.clone(), None).unwrap();
        manager.write(&owner, &id, 0, b"partial").unwrap();
        {
            let mut registry = manager.inner.lock().unwrap();
            registry.transfers.get_mut(&id).unwrap().last_activity -=
                manager.limits.idle_timeout + Duration::from_secs(1);
        }
        assert!(manager.write(&owner, &id, 1, b"late").is_err());
        assert!(entries(root.path()).is_empty());
        assert!(!destination.exists());
    }

    #[test]
    fn active_and_declared_size_ceilings_create_no_extra_files() {
        let root = tempfile::tempdir().unwrap();
        let manager = DownloadManager::default();
        let owner = active(&manager);
        let mut ids = Vec::new();
        for index in 0..MAX_ACTIVE_DOWNLOADS {
            ids.push(
                begin(
                    &manager,
                    &owner,
                    root.path().join(format!("artifact-{index}.zip")),
                    None,
                )
                .unwrap(),
            );
        }
        assert!(begin(&manager, &owner, root.path().join("too-many.zip"), None).is_err());
        assert!(begin(
            &manager,
            &owner,
            root.path().join("too-large.zip"),
            Some(MAX_DOWNLOAD_BYTES + 1)
        )
        .is_err());
        assert_eq!(entries(root.path()).len(), MAX_ACTIVE_DOWNLOADS);
        for id in ids {
            manager.abort(&owner, &id).unwrap();
        }
        assert!(entries(root.path()).is_empty());
    }

    #[test]
    fn pending_pickers_consume_slots_and_are_cleared_by_cancel_or_reconnect() {
        let root = tempfile::tempdir().unwrap();
        let manager = DownloadManager::default();
        let owner = active(&manager);
        let permits: Vec<_> = (0..MAX_ACTIVE_DOWNLOADS)
            .map(|_| manager.reserve_picker(&owner).unwrap())
            .collect();
        assert!(manager.reserve_picker(&owner).is_err());
        manager.release_picker(&owner, &permits[0]);
        let replacement = manager.reserve_picker(&owner).unwrap();
        manager
            .activate("http://oracle-b.localhost:4001".into(), "epoch-b".into())
            .unwrap();
        assert!(manager
            .begin(&owner, &replacement, root.path().join("stale.zip"), None)
            .is_err());
        assert!(entries(root.path()).is_empty());
    }

    #[test]
    fn suggestions_are_filenames_not_paths() {
        for valid in ["artifact.zip", "training data.sqlite", "évidence.png"] {
            assert!(validate_suggested_name(valid).is_ok(), "{valid}");
        }
        for invalid in [
            "",
            ".",
            "..",
            "../secret",
            "dir/file",
            "dir\\file",
            "bad\nname",
        ] {
            assert!(validate_suggested_name(invalid).is_err(), "{invalid:?}");
        }
    }

    #[test]
    fn raw_write_protocol_rejects_json_bad_headers_and_large_chunks() {
        let id = "a".repeat(64);
        let mut headers = HeaderMap::new();
        headers.insert(DOWNLOAD_ID_HEADER, id.parse().unwrap());
        headers.insert(DOWNLOAD_SEQUENCE_HEADER, "0".parse().unwrap());
        let raw = InvokeBody::Raw(vec![1, 2, 3]);
        assert_eq!(
            parse_write_parts(&raw, &headers).unwrap(),
            (id, 0, vec![1, 2, 3])
        );
        assert!(parse_write_parts(&InvokeBody::Json(serde_json::json!({})), &headers).is_err());
        headers.insert(DOWNLOAD_SEQUENCE_HEADER, "-1".parse().unwrap());
        assert!(parse_write_parts(&raw, &headers).is_err());
        headers.insert(DOWNLOAD_SEQUENCE_HEADER, "0".parse().unwrap());
        assert!(
            parse_write_parts(&InvokeBody::Raw(vec![0; MAX_CHUNK_BYTES + 1]), &headers).is_err()
        );
        headers.remove(DOWNLOAD_ID_HEADER);
        assert!(parse_write_parts(&raw, &headers).is_err());
    }
}
