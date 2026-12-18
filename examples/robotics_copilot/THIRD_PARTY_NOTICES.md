# Third-Party Notices and License Compatibility

The `open-neural-bus` repository and the generated robotics copilot bundle are
licensed under **Apache-2.0**. All direct runtime dependencies are permissive
and compatible with an Apache-2.0 distribution:

| Component | License (installed metadata / upstream) | Notes |
|---|---|---|
| `open-neural-bus` code + generated bundle artifacts | Apache-2.0 | This repository and generated cartridge artifacts |
| `Qwen/Qwen2.5-1.5B-Instruct` | Apache-2.0 | Base host model; not redistributed inside the bundle |
| `mujoco` 4.2.0 | Apache-2.0 | Physics engine |
| `mujoco-menagerie` 2026.12.0 (package) | Apache-2.0 | Package code; individual model assets have their own licenses below |
| `universal_robots_ur5e` model | BSD-3-Clause | Copyright 2018 ROS Industrial Consortium |
| `robotiq_2f85` model | BSD-2-Clause | Copyright (c) 2013, ROS-Industrial |
| `mink` 1.4.0 | Apache-2.0 | Differential IK |
| `ruckig` 0.19.4 (Python package metadata) | MIT | Jerk-limited trajectory generation |
| `torch` 2.15.0 | BSD-3-Clause + bundled permissive components | CPU/GPU runtime |
| `transformers` 5.25.1 | Apache-2.0 | Host model loading |
| `numpy` 2.5.5 | BSD-3-Clause + bundled permissive components | Numerical arrays |
| `pydantic` 2.14.4 | MIT | Schema/data validation |
| `Pillow` 13.0.0 | MIT-CMU (HPND) | Image rendering |
| `imageio` 2.38.2 | BSD-2-Clause | Video/image IO |
| `huggingface_hub` 2.5.0 | Apache-2.0 | Bundle download/publish tooling |
| `sqlite3` / SQLite | PSF / public domain | Live rules database |

## MuJoCo Menagerie model asset attribution

`sim/scene.py` loads the `universal_robots_ur5e` and `robotiq_2f85` models from
the installed `mujoco-menagerie` package at runtime. The generated bundle does
not vendor those MJCF/mesh files; it only records scene metadata and references
the dependency. If you redistribute those model files (or a modified copy of
the menagerie assets), retain the following notices:

- **UR5e (BSD-3-Clause):** Copyright 2018 ROS Industrial Consortium.
  Redistribution and use in source and binary forms, with or without
  modification, are permitted provided that the copyright notice, conditions,
  and disclaimer are retained; neither the name of the copyright holder nor
  the names of its contributors may be used to endorse or promote products
  derived from this software without specific prior written permission.
- **Robotiq 2F-85 (BSD-2-Clause):** Copyright (c) 2013, ROS-Industrial.
  Redistribution and use in source and binary forms, with or without
  modification, are permitted provided that the copyright notice, conditions,
  and disclaimer are retained.

Full license texts are included with the installed models at
`mujoco_menagerie/models/universal_robots_ur5e/LICENSE` and
`mujoco_menagerie/models/robotiq_2f85/LICENSE`.

This is a technical license-compatibility check, not legal advice; consult
counsel before commercial redistribution.
