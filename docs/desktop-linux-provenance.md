# Linux desktop provenance

Oracle Builder Linux installers can be rebuilt and given a keyless GitHub
artifact provenance statement by manually dispatching
`.github/workflows/sign-desktop-linux.yml` from the repository default branch.
The workflow is intentionally not a pull-request, push, release, or tagging
workflow. Until a successful dispatch exists, locally produced Linux packages
and ordinary desktop-build artifacts are **unsigned and unattested**.

The job rebuilds the checked-out default-branch source, runs the normal Linux
web, gateway, runtime, and native checks, and builds the frozen CPU private
runtime. It produces one `.deb`, `.AppImage`, and `.rpm`, plus a `SHA256SUMS`
manifest, `source-run.json`, and generated `attestation.json` Sigstore bundle.
The identity record retains the repository,
source digest/ref, workflow path, run ID, run attempt, and runner OS. GitHub
attests the exact Tauri installer files, rather than the evidence archive.

GitHub's `actions/attest` creates SLSA build provenance with a short-lived
Sigstore certificate. It does not use a project signing key, create a release,
publish packages, or add a tag. The default-branch gate and OIDC/attestation
permissions are scoped to this one manual job.

This procedure supplies signed build provenance. It does not create an APT/RPM
repository signature or an embedded AppImage GPG signature.

## Verify a downloaded installer

Obtain the installer and its `SHA256SUMS` from the workflow artifact, check the
manifest locally, then replace the placeholders with the repository and the
`source_digest` recorded in `source-run.json`. Confirm that commit against the
reviewed source before trusting downloaded metadata:

```bash
sha256sum --check SHA256SUMS
gh attestation verify Oracle\ Builder_*.AppImage \
  --repo Icy-Seas-Co-Laboratory/oracle-builder \
  --signer-workflow Icy-Seas-Co-Laboratory/oracle-builder/.github/workflows/sign-desktop-linux.yml \
  --source-digest <full-commit-sha> \
  --deny-self-hosted-runners
```

Run the same command for the matching `.deb` or `.rpm`. `gh attestation verify`
uses `--deny-self-hosted-runners`; there is no `--deny-self-hosted` option.
Do not treat a successful hash check alone as a provenance verification.

To verify using the retained bundle, add `--bundle attestation.json` to the
same command. Fully offline verification also requires trusted-root material;
follow [GitHub's offline verification procedure](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/verify-attestations-offline).
The online form also confirms the repository currently associated with the
requested name.
