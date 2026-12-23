# Development signing key

`dev_ed25519.pem` / `dev_ed25519.pub` are a development-only Ed25519 keypair used
to sign the checked-in `cartridge.yaml` manifest and to make `build_bundle.py`
reproducible. The public key is embedded in `cartridge.yaml`; verification is
always fail-closed against the embedded key and optional trusted/revoked key
sets. Generate and trust a separate production key before registry publication.
