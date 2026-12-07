# Oracle Builder desktop beta operator guide

The Oracle Builder desktop beta is a Tauri shell around the production SvelteKit
GUI. It supports a remote orchestrator or an explicitly configured, private
local runtime. The installed application needs no system Python or source checkout. Use Desktop Settings for normal connection setup; explicitly configured deployment environment overrides remain available.

On first launch the app opens **Desktop Settings**. For local work, select **On this computer**, use **Choose folder**, and select **Start and open**. The selected folder is the workspace. New installations keep runtime state in its `.oracle-runtime` subfolder. Existing installations continue using their saved runtime folder. Use **Stop saved runtime** before switching to another local workspace. If a preferred port is occupied, setup picks an available port. The launcher warns if it finds another Oracle Builder server on a port it checks.

**Setup events** shows the steps and outcome. **Open launcher logs** opens the folder containing the persistent launcher event log and workspace sidecar log. **Open runtime logs** opens the chosen runtime’s supervisor, orchestrator, and inference logs.

For a remote connection, select **Remote server** and enter the Oracle API address. The tray menu reopens Desktop Settings. The app remembers the most recent connection mode, remote address, and local workspace. The remote operator token stays in memory for the current session.

## Local runtime

Stage the private Python runtime during packaging with
`scripts/build_desktop_python_runtime.py`; use its resulting portable `bin/python`
in the commands below. The target workspace and runtime directories must be
absolute, user-owned paths outside an application install directory. Set up creates a new configuration; it refuses an existing configuration so running services cannot be retargeted. Use Start to attach to a configured runtime. Expand Local service ports when another installation already uses ports 8110/8111.

```bash
/absolute/staged-runtime/bin/python -m oracle_builder.desktop.runtime configure \
  --runtime-dir /absolute/oracle-runtime \
  --workspace-root /absolute/oracle-workspace \
  --python /absolute/staged-runtime/bin/python
/absolute/staged-runtime/bin/python -m oracle_builder.desktop.runtime start \
  --runtime-dir /absolute/oracle-runtime
```

Fresh runtime startup provisions one desktop-owned local worker deployment in a
**stopped** state. Start it from Operations only when work is ready. `status` reports the supervised inference and orchestrator processes;
`credentials` supplies the local desktop shell only; and `stop` uses the
supervisor's authenticated loopback control channel. Do not edit the generated
state or secret files, and do not move a configured runtime while it is active.

```bash
/absolute/staged-runtime/bin/python -m oracle_builder.desktop.runtime status --runtime-dir /absolute/oracle-runtime
/absolute/staged-runtime/bin/python -m oracle_builder.desktop.runtime stop --runtime-dir /absolute/oracle-runtime
```

For persistence across login/reboot, install the matching least-privilege
template in `deploy/desktop/` only after configuration succeeds. Replace every
placeholder with the absolute staged Python, workspace, and runtime paths.
On macOS, install/copy the app outside Documents or other protected development folders before testing. The standalone copy outside the source checkout rendered and connected successfully; protected-folder access from the development checkout still needs signed-app acceptance.

The current Apple Silicon CPU bundle declares macOS 14.0 as its minimum: its
bundled SciPy libraries carry that Mach-O load requirement (Node requires 13.5).
The minimum-version clean-host run remains unverified. CI uses the supported
`macos-15` runner instead of retired `macos-14`.

Closing the app window hides it to the system tray; use the tray's **Quit**
command to close the GUI. A service-managed runtime intentionally continues
after the GUI exits.

Normal runtime stop refuses while worker leases, publication work, or inference
activity are active or cannot be verified. Pause/yield or finish that work first; this protects
scientific execution rather than terminating it during shutdown.

Before an ordinary stop begins its drain, the runtime closes one transactional,
global admission fence in SQLite. This prevents new worker leases and inference
work from arriving during the drain. If stop is refused because work is still
busy, the runtime restores admission before returning control to the operator.
The additive singleton schema has a rollback-compatible migration path for
existing local SQLite state.

## Remote mode

Enter the HTTP or HTTPS web or API address with its path prefix. The launcher checks the supplied address and tries the same path with `/api` if needed. A web interface URL can be opened separately with **Open web interface**. Use **Check connection** to check the address and access before opening. The app also checks the remote API before reconnecting the workspace. Servers with the desktop access endpoint report whether the supplied token grants operator access.

Use **Get an application token** for instructions. Ask the server administrator for the raw Oracle Builder operator token, or retrieve it from the deployment secret store if you administer the server. A server that allows anonymous reads can be opened without a token. The token is required for operator actions on token-protected servers. HTTP sends the token without TLS.

For managed deployment, set `ORACLE_DESKTOP_ORCHESTRATOR_URL` and supply `ORACLE_DESKTOP_OPERATOR_TOKEN` through the platform's deployment secret mechanism when needed. Remote mode never launches a local
Python service or worker. The primary desktop window has only four scoped native
download commands, restricted to its current private origin and session. Its
network traffic is mediated by the local Node proxy.

## Packaging and security boundary

The first beta uses one combined installer, including the private Python/ML
runtime in remote and local modes. Remote mode leaves those services stopped;
a smaller remote-only installer remains future work.

Build on each target operating system with its native Rust/Tauri prerequisites,
Node 24, Python and uv 0.13.13 or newer. The private-runtime builder defaults to
the managed portable CPython 3.12.16 security release; older uv catalogs that do
not contain this build fail rather than falling back to 3.12.10. Release CI pins
uv 0.13.13, and the managed runtime does not replace the system Python. After
`npm ci --prefix webgui` and `npm ci --prefix apps/desktop`:

```bash
python scripts/prepare_desktop_node.py --target darwin-arm64 --destination apps/desktop/resources
python scripts/build_desktop_python_runtime.py --destination apps/desktop/resources/python-runtime --accelerator cpu
python scripts/test_packaged_desktop_runtime.py --python apps/desktop/resources/python-runtime/bin/python
npm run build --prefix apps/desktop
```

Use `linux-x64` or `win-x64` as the Node target on those hosts; Windows uses
`apps/desktop/resources/python-runtime/python.exe` for the smoke test. Staging
refuses to replace an installed runtime. Build in a fresh workspace for another
assembly. Release resource preflight verifies that Node runs and Python imports
Oracle from inside the private prefix. Its explicit development bypass is not
accepted in CI.

### Signed macOS beta

Outside the Mac App Store, use a valid **Developer ID Application** identity.
Build without Tauri's generic signing pass, then use the Oracle signer so the
private Node, CPython, TensorFlow, NumPy, and other native leaves are signed
explicitly before the outer app. The identity can be its exact keychain name or
SHA-1 fingerprint; `APPLE_SIGNING_IDENTITY` is used when `--identity` is
omitted. Never put an exported certificate, its password, or a notarization key
in the repository.

```bash
npm run build --prefix apps/desktop -- --no-sign
export APPLE_SIGNING_IDENTITY="Developer ID Application: …"
mkdir -p dist/desktop-signed/macos
python scripts/sign_macos_desktop.py \
  --app "apps/desktop/src-tauri/target/release/bundle/macos/Oracle Builder.app" \
  --dmg-output "dist/desktop-signed/macos/Oracle Builder_0.4.0_aarch64.dmg"
```

The signer does not use `codesign --deep`. It discovers and signs every Mach-O
leaf with hardened runtime and a secure timestamp, grants only
`com.apple.security.cs.allow-jit` to the Node and Python process executables,
then signs and verifies the app. The Tauri host and native libraries have no
entitlements. In particular, release artifacts must not contain
`get-task-allow`, disabled library validation or executable-page protection,
DYLD-environment access, or unsigned-executable-memory permission. The command
then rebuilds the read-only DMG from that verified app and signs the DMG. Do not
run Tauri bundling again afterward: it would replace the app or DMG that was
actually verified. The signed output must stay outside Tauri's generated
`bundle/dmg` and `bundle/share` support trees; the example `dist/` directory is
the release staging boundary.

The shared helper also recognizes Pelagia Server's different bundle identifier
and can apply its dedicated, manifest-gated LLVM compatibility plist. That path
does not apply to Oracle Builder: its runtime manifest declares neither Numba
nor llvmlite, so Oracle's Node and Python hosts retain the exact `allow-jit`-only
policy described above.

Before notarization, run the packaged-runtime smoke against the signed app and
launch a fresh private runtime. Re-run the signer with `--verify-only`; this is
also the check that runtime imports did not write bytecode into the sealed app.
The smoke redirects Keras, Matplotlib, and other caches outside the bundle.

```bash
python scripts/test_packaged_desktop_runtime.py \
  --python "apps/desktop/src-tauri/target/release/bundle/macos/Oracle Builder.app/Contents/Resources/resources/python-runtime/bin/python"
python scripts/sign_macos_desktop.py \
  --app "apps/desktop/src-tauri/target/release/bundle/macos/Oracle Builder.app" \
  --verify-only
```

Begin notarization only after app signing and runtime acceptance checks.
Use an App Store Connect API key or an Apple-ID app-specific password through a
CI secret store, or a local `notarytool` keychain profile. The command archives
and submits the signed app first, reviews its accepted notary log, and staples
and assesses the app. Only then does it build and sign the DMG from that exact
stapled app. It submits and staples the DMG without rebuilding it, mounts it,
and requires offline ticket validation and Gatekeeper acceptance for both the
embedded app and the outer DMG. A pre-notarization `spctl` result of
`Unnotarized Developer ID` is expected; any invalid-signature or rejected-code
result is not. See Apple's
[notarization requirements](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution),
[nested-code signing guidance](https://developer.apple.com/documentation/xcode/creating-distribution-signed-code-for-the-mac/),
and [JIT entitlement reference](https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.security.cs.allow-jit),
plus [Tauri's macOS signing guide](https://v2.tauri.app/distribute/sign/macos/).

The signing command performs that submission only when `--notarize` is
explicit. Use either `--notary-keychain-profile PROFILE`, or all three API-key
arguments: `--notary-api-key-path`, `--notary-api-key-id`, and
`--notary-api-issuer`. The equivalent environment variables are
`APPLE_NOTARY_KEYCHAIN_PROFILE`, or Tauri's `APPLE_API_KEY_PATH`,
`APPLE_API_KEY`, and `APPLE_API_ISSUER`. The two authentication methods are
mutually exclusive. The private `.p8` contents are never command output or a
repository input. After Apple reports `Accepted`, the command staples and
validates both artifacts and writes a sibling `.dmg.notary.json` record with
the two submission IDs, accepted logs, CDHash, and pre/post-staple hashes. It
contains no authentication material.

Release CI stages an official, checksum-verified Node executable and its license
files with `scripts/prepare_desktop_node.py`, then bundles the production GUI,
Node, and isolated portable Python runtime as Tauri resources. The GUI proxy is loopback
only on a random `*.localhost` host. Each launch creates separate bootstrap and
session secrets; the one-use bootstrap URL sets a host-only, HTTP-only,
`SameSite=Strict` cookie, and requests without that cookie are rejected. Native
readiness polling requires the bootstrap secret in a header. This prevents an
unauthenticated local process from using the proxy's operator token.

Archive links for artifacts, datasets, and inference results keep ordinary
browser behavior outside the desktop app. In the desktop workspace, the native
save dialog opens before any archive request. If it is cancelled, no archive is
requested. Otherwise the browser streams bounded raw chunks to an opaque,
private native transfer. The selected path never enters JavaScript; a temporary
file is synchronized and atomically persisted only after the full transfer is
verified. The transfer dialog reports bytes transferred and can cancel until
the final commit begins. It deliberately grants the scientific WebView only
these four narrowly scoped commands, not filesystem or runtime-control access.
Figure previews stay in the application; native figure-file download is not
currently offered.

## Current beta evidence and limits

The beta dependency snapshot includes the compatible security updates for
`@sveltejs/adapter-node` 5.5.8, `@sveltejs/kit` 2.70.4, `devalue` 5.9.3,
`vite` 7.3.7, and `source-map-js` 1.2.2. These address the adapter proxy crash
(GHSA-rqw3-x7hx-mm3p), the applicable SvelteKit fixes, the devalue advisories,
the Vite development-server advisories, and the indexed source-map denial of
service without crossing a major-version boundary. Remaining SvelteKit audit
alerts require version 3 and apply to features this application does not enable:
enhanced forms, affected prerendered responses, experimental remote functions,
and server-side route resolution. SvelteKit 2 also constrains `cookie` to the
0.6 series; the reported cookie issue requires attacker-controlled cookie names
or attributes, while this desktop gateway uses a fixed name, path, and no Domain
attribute.

Implemented and exercised locally:

- Svelte type checking and production build pass.
- The sidecar rejects an unbootstrapped request, accepts one bootstrap, accepts
  the issued cookie, and rejects reuse of the bootstrap secret.
- A standalone native app outside the checkout configured a fresh SQLite runtime on custom ports, started both bundled services, connected its workspace, started a local worker through Operations, received the registered idle heartbeat, and confirmed Stop through the HTML dialog. Desired and actual deployment state became stopped. Native runtime shutdown also completed through its authenticated control endpoint. No real scientific workload was used.
- The staged wheel imports from the private portable runtime rather than the source checkout.
- The staged wheel contains 42 maintained model-definition templates. Source
  checkouts continue to use `configs/` as the authoritative copy; installed
  wheels fall back to byte-identical package resources. The packaged smoke
  creates a temporary orchestrator and exercises the schema, template catalog,
  and supported model setup endpoints outside the checkout.
- Native Rust endpoint/readiness/atomic-preference/download tests passed (15 tests), including compiled permission-manifest resolution, raw-body/header validation, owner/origin/epoch checks, cancellation, temporary-file cleanup, atomic replacement, idle expiry, and byte limits.
- Packaged Python lifecycle tests passed outside the checkout (37 tests), including concurrent locks, birth-verified adoption, partial-stop recovery, protected secrets, create-only configuration and serialized fresh SQLite initialization.
- The bundled CPU TensorFlow 2.18.1/Keras runtime trained a tiny model and produced finite predictions; loss fell from 5.294918 to 0.017579. This does not qualify a complete scientific training/publication workflow or any GPU.
- Focused runtime/admission/security tests passed (76 tests); focused packaged-assets/orchestration tests passed (109 tests).
- Two final production gateway checks passed using staged Node copied outside the checkout, including large streamed upload and response behavior, bootstrap/session/origin checks, credential/hop-header stripping, redirect refusal, and occupied-IPv6-port refusal.
- The current 1.7 GiB macOS app and 419 MiB DMG have Developer ID Application
  signatures, hardened runtime, and secure timestamps. All 412 Mach-O leaves
  share the release Team ID. Only the Node and three Python process hosts have
  `allow-jit`; all other entitlements are empty. Signed Node, the 39 packaged
  runtime tests, CPU TensorFlow training, a fresh private-service start/stop,
  and native host launch passed. Strict verification still passed afterward.
  The macOS assembly excludes only joblib's unused legacy `test/data` archive
  fixtures and records that exclusion in the runtime manifest. Apple accepted
  the app and DMG submissions with zero log issues. Both tickets validate;
  local Gatekeeper reports `Notarized Developer ID` for the source app, DMG,
  and mounted payload. The mounted app CDHash is
  `fa4c09bb68a7490ba0312aa882f0a14cd9934c2a` and matches the accepted app.
  The final stapled DMG SHA-256 is
  `172b453d8970d1dfbdb998e54701b62aac86ad5ce2216cb97fb47a9cbd55bf0c`.
  App submission `9973cc74-3410-47f3-a014-8842f7bf02cf` and DMG submission
  `4c7f84b4-2478-4335-a053-2a1991477704` are retained in the evidence record.
  Clean-host Gatekeeper acceptance remains outstanding.
- The current packaged native Save protocol passed chooser cancellation and a successful save to a path containing spaces and Unicode. The saved archive was 2,113,692 bytes with 30 entries, including the sealed manifest; its 2 MiB payload matched the source checksum, and the workspace stayed responsive. Nine frontend adapter regressions pass. Acceptance fixed SvelteKit click-listener ordering and permitted the required binary IPC sources in the authenticated private gateway's HTTP CSP; the staged gateway regression failed before the CSP fix and passed afterward.
- Training-catalog selection now updates revision identity and download/training targets together. A compiled-Svelte DOM regression and the packaged macOS WebView verified selection of a second family. Its frozen PNG SQLite was saved through the native dialog, selected and uploaded by Pelagia Client, and reimported by Pelagia Server with 0 new / 3 reused ROIs. The saved and received 618,496 bytes matched the frozen source SHA-256 `9372f2fd655a346472815f25938d18922fdbeeb4b53424bced6d52285e98ccba`.
- A throttled loopback fixture verified native cancellation after 64 KiB had
  arrived: Cancel returned to model details and left neither a completed file
  nor a temporary partial file. The proxy and isolated runtime were then stopped;
  existing operator services were preserved.

The final full-suite run recorded 1314 passed, 5 failed, and 2 skipped. Three
reported failures pass individually and are reproducibly test-environment or
test-order dependent: a PCA test observes TensorFlow already imported by prior
model tests; one floating-point probability sum differs from one by
1.1920929e-7 at the default assertion boundary; and an allow-list test's full
suite temporary directory is under the repository's default workspace root.
The remaining two reproducible failures are worker-provider expectation tests.
Both fail identically at original baseline `76163d493695` and desktop review
`e7088352ccf3`: reconciliation recovers a desired-running worker instead of
leaving it unknown, and the Docker test inspects the preflight command rather
than the later run command. The implicated implementation and tests are unchanged
by the desktop patch. These results remain validation limits, not waived failures.

Not yet release-qualified: a signed Windows installer, packaged launch on
Windows and Linux, Linux desktop/tray variants, fresh-host macOS acceptance,
CPU/Metal/CUDA model execution, full WebView visual/accessibility verification,
and service restart/recovery under real scientific workloads. In particular,
the figure-preview interaction has not been exercised with a real artifact
figure in a packaged WebView. Windows and Linux builds/launches, Windows
signing, and a full scientific training/publication workflow remain open.
Windows local GPU training remains WSL2-only until separately qualified.

## Automatic GitHub release bundles

Publishing a release triggers `.github/workflows/desktop.yml` for Windows,
macOS and Linux. It builds the immutable tagged commit, checks its Python
version against the tag and stamps the installer version accordingly. The
existing native, gateway, packaged-Python and Windows installed-app checks
remain in the matrix. macOS uses the current ARM64/Metal profile; Windows and
Linux use x86_64/CPU profiles. This does not qualify scientific or GPU behavior
on untested hosts.

After all three builds and the protected macOS signing job pass, a separate
publisher verifies the source commit,
run/release identity, accelerator profiles, three canonical manifests and all
installer hashes. It attaches six installers, the manifests and
`SHA256SUMS.txt`. Windows/Linux asset names end in `-unsigned.EXT`;
macOS DMGs end in `-signed-notarized.dmg` and retain their notarization evidence.
Existing assets are never overwritten. The upload directory contains only canonical verified files.

Windows/Linux automatic bundles remain unsigned. macOS releases use a separate
`macos-release` environment: a temporary keychain imports the Developer ID
identity, then the existing helper signs nested code, notarizes/staples the app,
builds the final DMG, notarizes/staples it and verifies Gatekeeper and the mounted
payload. Signed runtime checks and seal verification run before upload. The
publisher requires the verified notarization evidence; there is no unsigned
macOS release fallback. Protected Windows signing and Linux attestation remain
separate procedures.
Source archives appear immediately, while bundles arrive only after successful
builds. GitHub macOS ARM runner capacity can delay jobs. Retry failed jobs after
checking the diagnostics; an interrupted upload may require inspection of
partially uploaded unsigned assets before retrying publication.

To backfill a published tag, dispatch from the default branch:

```bash
gh workflow run desktop.yml --ref main -f release_tag=v0.4.0
```

An empty `release_tag` builds CI artifacts without release publication. A
backfill uses source from the tag and release tooling from the workflow commit.
Tags must match the package version and belong to default-branch history. A
tag push alone does not build release assets. Releases created using another
workflow's default `GITHUB_TOKEN` require an explicit dispatch because their
release event does not start another workflow. See
[GitHub release event rules](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#release)
and [token triggering rules](https://docs.github.com/en/actions/concepts/security/github_token#when-github_token-triggers-workflow-runs).

The v0.4.0 preparation passed 134 focused desktop/release/signing tests (one
Windows-only skip), GUI type checking/build, 10 JavaScript tests, one catalog
browser test and workflow linting. Hosted build completion is tracked separately
from this local validation.

### Apple credentials for automatic macOS releases

The `macos-release` GitHub environment accepts release tags (`v*`) and the
default branch for manual backfills. Only the signing job uses this environment;
build jobs do not receive Apple credentials. Configure these same names used
by Courier:

- `APPLE_CERTIFICATE`: base64-encoded Developer ID Application PKCS#12 identity,
  including its private key.
- `APPLE_CERTIFICATE_PASSWORD`: that PKCS#12 password.
- `APPLE_API_PRIVATE_KEY`: base64-encoded App Store Connect `.p8` key.
- `APPLE_API_KEY`: the API key ID.
- `APPLE_API_ISSUER`: the API issuer ID.

The environment has been configured using the existing local signing identity
and notarization material. No secret values belong in the repository or logs.
The signing job removes the temporary keychain, certificate and API-key files
on success or failure. A missing credential or failed Apple verification blocks
publication. Existing published tags use the manual backfill above to run the
updated workflow without moving the tag.

The signing integration passed 137 focused desktop/release/signing tests with
one Windows-only skip, plus workflow linting. Signing and notarization outcomes
are established by the hosted job and its evidence, not by local policy tests.
