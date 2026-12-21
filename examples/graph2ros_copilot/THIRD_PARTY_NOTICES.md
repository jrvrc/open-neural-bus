# Third-Party Notices and License Compatibility

The `open-neural-bus` repository and the generated Graph2ROS copilot bundle are
licensed under **Apache-2.0**. All direct runtime dependencies are permissive
and compatible with an Apache-2.0 distribution:

| Component | License (installed metadata / upstream) | Notes |
|---|---|---|
| `open-neural-bus` code + generated bundle artifacts | Apache-2.0 | This repository and generated cartridge artifacts |
| `Qwen/Qwen2.5-1.5B-Instruct` | Apache-2.0 | Base host model; not redistributed inside the bundle |
| `graph2ros` | Upstream package license (see PyPI metadata) | External CLI/library used deterministically for ROS 2 graph validation, artifact generation, diff, and URDF import |
| Graphviz (`dot`) CLI | EPL-2.0 / Graphviz upstream license | External system binary used to render DOT layouts; not bundled |
| `torch` | BSD-3-Clause + bundled permissive components | CPU/GPU runtime |
| `transformers` | Apache-2.0 | Host model loading |
| `numpy` | BSD-3-Clause + bundled permissive components | Numerical arrays |
| `PyYAML` | MIT | Catalog and forge spec serialization |
| `huggingface_hub` | Apache-2.0 | Bundle download/publish tooling |
| `sqlite3` / SQLite | PSF / public domain | Live policy database |

## Notes

- The Graph2ROS bundle does **not** redistribute sibling bundle weights or
  Hugging Face model files. Writer module IDs are isolated under
  `org.onb.graph2ros.*` and mount on the same frozen host profile as the CAD,
  DevOps-tools, robotics, and capability-router bundles.
- No ROS 2 installation is required to validate or generate the ROS 2 artifacts:
  `graph2ros` emits and validates the deterministic graph and artifact files, and
  the external Graphviz `dot` CLI renders layouts.
- The bundle ships a live SQLite policy database (`policy/policy.db`) rather
  than baked-in validation rules; policy and catalog overrides are read at
  runtime.

This is a technical license-compatibility check, not legal advice; consult
counsel before commercial redistribution.
