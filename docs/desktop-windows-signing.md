# Windows desktop signing

Oracle Builder has a separate manual Windows signing
workflow: `.github/workflows/sign-desktop-windows.yml`. It is not part of pull
request or beta-build CI. The job runs only when manually dispatched from the
repository default branch and uses the protected `desktop-release` environment.
It does not publish a GitHub Release.

## Prerequisites

Create the `desktop-release` environment, restrict it to the repository default
branch, and configure these protected environment secrets and variables.
Reviewer rules are optional and should follow the repository owner’s
organization policy.

| Type | Name | Purpose |
| --- | --- | --- |
| Secret | `ESIGNER_USERNAME` | SSL.com eSigner account username |
| Secret | `ESIGNER_PASSWORD` | SSL.com eSigner account password |
| Secret | `ESIGNER_TOTP_SECRET` | eSigner automation TOTP secret, not a one-time code |
| Variable | `ESIGNER_MODE` | Exactly `PROD`; sandbox signing is not a distribution path |
| Variable | `ESIGNER_CKA_ZIP_SHA256` | SHA-256 from SSL.com’s pinned v1.0.6 CKA release archive |
| Variable | `WINDOWS_SIGNING_PUBLISHER` | Expected non-newline subject fragment for the release certificate |

The pinned CKA archive URL is an SSL.com-published GitHub release asset. GitHub
does not supply an independently authenticated checksum for that asset, so the
operator must obtain the SHA-256 out of band from SSL.com support or a signed
provider communication before placing it in the protected environment. The
workflow verifies that pinned value before extraction; it does not treat an
arbitrary repository variable as provider authentication.

The workflow installs eSigner CKA on the temporary runner, loads the certificate
into the **CurrentUser** certificate store, and passes its thumbprint to Tauri
and SignTool. Private key material remains hardware/cloud-backed; it is never
exported, copied into the repository, written to an artifact, or printed.
Before any job references the environment, a read-only preflight uses the
workflow token’s `Actions: read` permission to require that `desktop-release`
already exists and has exactly one custom deployment branch policy naming the
default branch.
This prevents a missing environment from being implicitly created by a signing
job reference.
Missing credentials, an invalid mode, archive-digest mismatch, an unexpected
certificate count, missing SignTool, or a failed signature check stop the
release job. There is no unsigned fallback in this workflow.

## What is signed and verified

Before bundling, the workflow inventories private runtime child `.exe` files.
An already-valid vendor signature is preserved unchanged only after SignTool
`/pa /all` verification. An unsigned child EXE is copied away from a hardlink
before signing, so an in-place mutation cannot alter a uv-managed cache. Invalid
or tampered signatures fail closed.

The complete frontend, resource validation, `beforeBuildCommand`, and Rust
application build run first with `tauri build --no-bundle`, before the eSigner
session is loaded. While the HSM is loaded, the workflow only signs the staged
child executables, applies the signing configuration, and invokes Tauri’s
bundle-only command for NSIS. The pinned Tauri 2.13.0 `bundle` command consumes
the already-built application and does not rerun `beforeBuildCommand`; this
application does not define a `beforeBundleCommand`.

Tauri receives the certificate thumbprint, SHA-256 digest selection, SSL.com
RFC 3161 timestamp URL, and `tsp=true` before it builds. This signs the main
application executable and the NSIS embedded uninstaller while the installer is
created; they are not post-signed after an unsigned copy has been embedded.
After build, SignTool verifies the main EXE and installer against the exact
selected certificate thumbprint, expected publisher, and RFC 3161 timestamp.
It records SHA-256 digests, signer/timestamp metadata, effective `PROD` mode,
source SHA, and an inventory hash in non-secret proof JSON. eSigner is unloaded
and its temporary session/master-key directory is removed before the installer
or application is executed. Release verification consumes the pre-sign proof
and requires every staged child path, hash, and own-signature/vendor-signature
classification to remain unchanged. Before the installer is ever executed, its
current hash and exact release-certificate signature must match that bound
release proof. A separate installed-inventory pass compares the installed main
and runtime EXEs against staged hashes and their recorded signature classes. It
records the embedded signed uninstaller’s hash/signature before cleanup; an
uninstaller that has not passed that verification is never executed. Only a
fully successful job uploads the signed installer. Failure artifacts contain
proof and smoke diagnostics, never a candidate installer.

The release claim is normal Authenticode coverage for the main application,
NSIS installer, and bundled child EXEs. It does **not** claim that every DLL is
individually signed or that Smart App Control’s all-DLL qualification has been
met. SmartScreen reputation is accumulated externally and cannot be bypassed
by CI.

## Operator checklist

1. Confirm the SSL.com certificate is issued, validated, and enrolled with
   eSigner CKA; copy SSL.com’s v1.0.6 archive SHA-256 into the protected
   environment variable.
2. Configure protected environment secrets rather than repository-level
   secrets, restrict deployment to the default branch, and add reviewer rules
   only when required by organization policy.
3. Dispatch the signing workflow from the default branch and approve the
   environment gate. GitHub’s concurrency lock is repository-scoped; coordinate
   manually with Oracle Builder because the shared HSM cannot be locked across
   repositories.
4. Inspect the signed installer, proof JSON, and installed-app smoke log.
5. Perform the separate human Windows clean-machine acceptance before any
   public distribution.
