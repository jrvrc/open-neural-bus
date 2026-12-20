# Third-Party Notices and License Compatibility

The `open-neural-bus` repository and the generated capability router bundle are
licensed under **Apache-2.0**. All direct runtime dependencies are permissive
and compatible with an Apache-2.0 distribution:

| Component | License (installed metadata / upstream) | Notes |
|---|---|---|
| `open-neural-bus` code + generated bundle artifacts | Apache-2.0 | This repository and generated cartridge artifacts |
| `Qwen/Qwen2.5-1.5B-Instruct` | Apache-2.0 | Base host model; not redistributed inside the bundle |
| `torch` 2.15.0 | BSD-3-Clause + bundled permissive components | CPU/GPU runtime |
| `transformers` 5.25.1 | Apache-2.0 | Host model loading |
| `numpy` 2.5.5 | BSD-3-Clause + bundled permissive components | Numerical arrays |
| `PyYAML` | MIT | Forge spec serialization |
| `huggingface_hub` 2.5.0 | Apache-2.0 | Bundle download/publish and HF collection sync tooling |
| `sqlite3` / SQLite | PSF / public domain | Live bundle registry database |

## Notes

- The router bundle does **not** redistribute any sibling bundle weights or
  Hugging Face model files. It stores sibling `bundle_id` / `hf_repo_id` /
  `install_cmd` metadata in the live SQLite registry and emits structured
  recommendations only for rows present in that database.
- The capability router depends only on the base `open-neural-bus` package and
  the frozen `Qwen/Qwen2.5-1.5B-Instruct` host. Optional sibling stacks
  (`build123d`, `mujoco`, etc.) are not imported or bundled here; federation
  checks use namespace constants only.

This is a technical license-compatibility check, not legal advice; consult
counsel before commercial redistribution.
