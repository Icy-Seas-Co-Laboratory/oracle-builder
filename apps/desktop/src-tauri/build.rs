fn main() {
    println!("cargo:rerun-if-changed=permissions/desktop.toml");
    let attributes = tauri_build::Attributes::new().app_manifest(
        tauri_build::AppManifest::new().permissions_path_pattern("./permissions/desktop.toml"),
    );
    tauri_build::try_build(attributes).expect("failed to build Oracle Builder Tauri context");
}
