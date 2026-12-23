# Registry submission — ONB community cartridge bundle

Thank you for contributing an ONB bundle! Please complete every checklist item.
Submissions that do not pass the hard gates are closed until fixed.

## Bundle identity
- Bundle ID:
- Repository (Hugging Face repo ID) and pinned 40-char revision:
- Host model + family (ungated Apache-2.0 / MIT preferred):
- License (must be on the allowlist: Apache-2.0, MIT, BSD-2-Clause, BSD-3-Clause):
- Authors / maintainers:
- Signed manifest public key hex + key id:

## Hard gates (paste report paths / hashes)
- [ ] `onb init-bundle` scaffold used (`cartridge.yaml` schema `onb.cartridge.v1`, `abi_version: 1.0`)
- [ ] `onb permissions-sign` Ed25519 signature valid and verified by `PermissionGate`
- [ ] Minimal capability permissions (no `shell`/`network`/`fs_write` broader than needed)
- [ ] All files match SHA-256 `checksums`
- [ ] Split files are strictly disjoint (train / cal / eval / shared anchor corpus / frozen red-team suite)
- [ ] Semantic sensor beats Regex-Only Control (`onb forge` hard gate, `cal_max > 0`)
- [ ] `SECURITY_OVERRIDE` fails closed with `0` artifacts/actuation
- [ ] `IDLE_PASSTHROUGH` idle PPL drift `0.000000%` and `max_loss_diff == 0.0`
- [ ] Local `pytest -v` passes on CPU
- [ ] `onb replay --fail-on-regression` regression check (if updating thresholds/policy)

## Registry index entry
Add one entry under `bundles` in `registry/index.json` with:
`bundle_id`, `name`, `hf_repo_id`, `revision`, `revision_tag`, `host_model`,
`license`, `schema`, `manifest_path`, `manifest_sha256`, `public_key`,
`permissions`, `capability_tags`, `status: "community"`, `source: "external"`,
`verified: true` — and update `counts` honestly.

## Validation
- [ ] `python scripts/validate_registry_index.py registry/index.json` passes
- [ ] No unlicensed third-party fixtures copied into the repository
