"""3D robotic-arm scene: UR5e + Robotiq 2F-85 shelf workstation.

The scene is assembled with :class:`mujoco.MjSpec` from the pinned
``mujoco_menagerie`` models, then extended with a table (top surface at
``z = 0``), three graspable objects at varying heights, a raised pedestal, an
elevated target bin / shelf platform, one physical obstacle pillar, and three
named cameras (``front_iso``, ``side_xz``, ``wrist``).

The robot base is at the world origin.  All lengths are metres and all angles
are radians unless a name says otherwise.
"""

from __future__ import annotations

import math
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

HOME_Q = np.array([math.pi, -1.57, 1.57, -1.57, -1.57, 0.0], dtype=float)
# At HOME_Q the gripper points straight down with this rotation matrix.
DOWNWARD_ROTATION = np.diag([1.0, -1.0, -1.0])

GRIPPER_JOINT_NAMES = (
    "gripper_right_driver_joint",
    "gripper_right_coupler_joint",
    "gripper_right_spring_link_joint",
    "gripper_right_follower_joint",
    "gripper_left_driver_joint",
    "gripper_left_coupler_joint",
    "gripper_left_spring_link_joint",
    "gripper_left_follower_joint",
)
ARM_JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

# Geometry mirrors the seeded SQLite scene_objects / scene_anchors rows.
OBJECT_SPECS: dict[str, dict[str, Any]] = {
    "blue_cube": {
        "shape": "box",
        "pos": [0.42, -0.18, 0.025],
        "half": [0.025, 0.025, 0.025],
        "mass": 0.05,
        "rgba": [0.10, 0.25, 0.90, 1.0],
    },
    "red_cylinder": {
        "shape": "cylinder",
        "pos": [0.46, 0.10, 0.131],
        "radius": 0.022,
        "half_height": 0.03,
        "mass": 0.08,
        "rgba": [0.90, 0.12, 0.10, 1.0],
    },
    "green_block": {
        "shape": "box",
        "pos": [0.26, 0.16, 0.020],
        "half": [0.025, 0.018, 0.020],
        "mass": 0.05,
        "rgba": [0.12, 0.72, 0.22, 1.0],
    },
}

CAMERA_NAMES = ("front_iso", "side_xz", "wrist")
TARGET_BIN = {
    "center": [0.50, 0.30, 0.12],
    # Sized so multiple sequentially placed/thrown objects can occupy separate
    # collision-free slots instead of stacking on the first object.
    "half": [0.13, 0.13, 0.01],
    "wall_height": 0.015,
}

# Small static cubes already inside the bin, resting on its shelf/platform top
# (z = 0.13 + 0.011 = 0.141).  Kept near the corners so objects land in the
# open center/slot area of the bin among the others.
BIN_OTHER_CUBES: tuple[tuple[str, tuple[float, float, float], tuple[float, ...]], ...] = (
    ("bin_cube_amber", (0.390, 0.190, 0.141), (0.95, 0.62, 0.10, 1.0)),
    ("bin_cube_cyan", (0.610, 0.190, 0.141), (0.10, 0.72, 0.78, 1.0)),
    ("bin_cube_violet", (0.390, 0.410, 0.141), (0.55, 0.30, 0.86, 1.0)),
    ("bin_cube_coral", (0.610, 0.410, 0.141), (0.92, 0.36, 0.48, 1.0)),
)


class SceneBuildError(RuntimeError):
    pass


# Compact, readable debug overlays: never let 100+ N grasp forces draw
# viewport-sized arrows across the scene.
VIS_FORCE_SCALE = 0.002
VIS_FORCE_WIDTH = 0.025
VIS_CONTACT_WIDTH = 0.025
VIS_CONTACT_HEIGHT = 0.012

# Conservative length of the gripper/fingers hanging below the pinch site.
GRIPPER_HANG_BELOW_PINCH_M = 0.05

# Clamp the Robotiq tendon actuator so grasp contacts stay gentle even if the
# fingers are driven against a held object.
GRIPPER_ACTUATOR_FORCE_LIMIT = 0.35


def _configure_model_defaults(model: mujoco.MjModel) -> mujoco.MjModel:
    """Apply compact overlay scaling and a gentle gripper force clamp."""
    model.vis.map.force = float(VIS_FORCE_SCALE)
    model.vis.scale.forcewidth = float(VIS_FORCE_WIDTH)
    model.vis.scale.contactwidth = float(VIS_CONTACT_WIDTH)
    model.vis.scale.contactheight = float(VIS_CONTACT_HEIGHT)
    aid = int(mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper_fingers_actuator"
    ))
    if aid >= 0:
        limit = float(GRIPPER_ACTUATOR_FORCE_LIMIT)
        model.actuator_forcerange[aid] = [-limit, limit]
    return model


def _menagerie_model_dir(name: str) -> Path:
    """Return the local menagerie model directory, downloading if needed."""
    try:
        import mujoco_menagerie as mm
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise SceneBuildError(
            "mujoco-menagerie is required; install the robotics extra"
        ) from exc
    robot = mm.get(name)
    return Path(robot.path())


def _build_spec(include_objects: bool = True) -> mujoco.MjSpec:
    arm_xml = _menagerie_model_dir("universal_robots_ur5e") / "ur5e.xml"
    gripper_xml = _menagerie_model_dir("robotiq_2f85") / "2f85.xml"
    if not arm_xml.is_file() or not gripper_xml.is_file():
        raise SceneBuildError("mujoco_menagerie assets are missing")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = mujoco.MjSpec.from_file(str(arm_xml))
        gripper = mujoco.MjSpec.from_file(str(gripper_xml))
        spec.attach(gripper, prefix="gripper_", site="attachment_site")

    # Physics options: stable implicit integration for a 0.5-1 kHz control loop.
    try:
        spec.option.timestep = 0.002
        spec.option.integrator = int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
    except Exception:
        pass

    wb = spec.worldbody
    # Lighting for headless OSMesa/EGL renders.
    try:
        wb.add_light(
            name="key_light",
            pos=[0.5, -0.6, 1.8],
            dir=[0.0, 0.35, -1.0],
            type=int(mujoco.mjtLightType.mjLIGHT_DIRECTIONAL),
            diffuse=[0.95, 0.95, 0.95],
            specular=[0.2, 0.2, 0.2],
        )
        wb.add_light(
            name="fill_light",
            pos=[0.3, 0.7, 1.4],
            dir=[0.0, -0.5, -1.0],
            type=int(mujoco.mjtLightType.mjLIGHT_DIRECTIONAL),
            diffuse=[0.45, 0.45, 0.45],
        )
    except Exception:
        pass

    # Static table with its top surface exactly at z = 0.
    wb.add_geom(
        name="table",
        type=int(mujoco.mjtGeom.mjGEOM_BOX),
        pos=[0.51, 0.0, -0.02],
        size=[0.42, 0.45, 0.02],
        rgba=[0.62, 0.55, 0.44, 1.0],
    )
    # Floor below the table for grounding/camera context.
    wb.add_geom(
        name="floor",
        type=int(mujoco.mjtGeom.mjGEOM_BOX),
        pos=[0.45, 0.0, -0.055],
        size=[1.2, 1.2, 0.015],
        rgba=[0.22, 0.24, 0.27, 1.0],
    )
    # Physical obstacle pillar (there is a matching SQLite keep-out AABB).
    wb.add_geom(
        name="obstacle_pillar",
        type=int(mujoco.mjtGeom.mjGEOM_BOX),
        pos=[0.32, -0.04, 0.11],
        size=[0.025, 0.035, 0.11],
        rgba=[0.30, 0.30, 0.34, 1.0],
    )
    # Raised pedestal: top at z = 0.10 (> 0.08).
    wb.add_geom(
        name="pedestal",
        type=int(mujoco.mjtGeom.mjGEOM_BOX),
        pos=[0.46, 0.10, 0.05],
        size=[0.05, 0.05, 0.05],
        rgba=[0.52, 0.50, 0.46, 1.0],
    )
    # Elevated shelf platform at z = 0.12 with four shallow target-bin walls.
    bin_center = TARGET_BIN["center"]
    bin_half = TARGET_BIN["half"]
    wb.add_geom(
        name="shelf_platform",
        type=int(mujoco.mjtGeom.mjGEOM_BOX),
        pos=bin_center,
        size=bin_half,
        rgba=[0.50, 0.48, 0.42, 1.0],
    )
    cx, cy, cz = bin_center
    wx, wy = bin_half[0], bin_half[1]
    wall_half = TARGET_BIN["wall_height"]
    wall_top_z = cz + bin_half[2] + wall_half
    walls = (
        ("target_bin_wall_0", [cx, cy - wy, wall_top_z], [wx, 0.006, wall_half]),
        ("target_bin_wall_1", [cx, cy + wy, wall_top_z], [wx, 0.006, wall_half]),
        ("target_bin_wall_2", [cx - wx, cy, wall_top_z], [0.006, wy, wall_half]),
        ("target_bin_wall_3", [cx + wx, cy, wall_top_z], [0.006, wy, wall_half]),
    )
    for name, pos, size in walls:
        wb.add_geom(
            name=name,
            type=int(mujoco.mjtGeom.mjGEOM_BOX),
            pos=pos,
            size=size,
            rgba=[0.22, 0.50, 0.26, 1.0],
        )
    # Other small cubes already resting inside the target bin.  They are static
    # scene dressing (no free joints), so the robot can throw a picked cube into
    # the bin with the others without changing the arm/object DoF layout.
    for name, pos, rgba in BIN_OTHER_CUBES:
        wb.add_geom(
            name=name,
            type=int(mujoco.mjtGeom.mjGEOM_BOX),
            pos=list(pos),
            size=[0.011, 0.011, 0.011],
            rgba=list(rgba),
        )
    # A named target site on the shelf surface.
    wb.add_site(
        name="target_bin",
        pos=[cx, cy, cz + bin_half[2] + 0.001],
        size=[0.006, 0.006, 0.006],
        rgba=[0.1, 0.9, 0.2, 1.0],
    )

    if include_objects:
        for name, spec_obj in OBJECT_SPECS.items():
            body = wb.add_body(name=name, pos=spec_obj["pos"])
            body.add_freejoint(name=f"{name}_free")
            if spec_obj["shape"] == "box":
                body.add_geom(
                    name=f"{name}_geom",
                    type=int(mujoco.mjtGeom.mjGEOM_BOX),
                    size=list(spec_obj["half"]),
                    rgba=list(spec_obj["rgba"]),
                    mass=float(spec_obj["mass"]),
                    friction=[0.95, 0.02, 0.001],
                )
            else:
                body.add_geom(
                    name=f"{name}_geom",
                    type=int(mujoco.mjtGeom.mjGEOM_CYLINDER),
                    size=[
                        float(spec_obj["radius"]),
                        float(spec_obj["half_height"]),
                    ],
                    rgba=list(spec_obj["rgba"]),
                    mass=float(spec_obj["mass"]),
                    friction=[0.95, 0.02, 0.001],
                )

    # Named cameras: two static workstation views plus a wrist-mounted view.
    wb.add_camera(
        name="front_iso",
        pos=[1.12, -1.02, 0.94],
        xyaxes=[0.72, 0.69, 0.0, -0.35, 0.36, 0.86],
    )
    wb.add_camera(
        name="side_xz",
        pos=[1.22, 0.0, 0.55],
        xyaxes=[0.0, 1.0, 0.0, -0.52, 0.0, 0.85],
    )
    # Wrist camera attached to the gripper base body looking toward the fingers.
    try:
        body = spec.body("gripper_base")
        body.add_camera(
            name="wrist",
            pos=[0.0, 0.0, 0.025],
            xyaxes=[1.0, 0.0, 0.0, 0.0, -1.0, 0.0],
        )
    except Exception:
        # Fallback fixed camera keeps the runtime usable if a menagerie version
        # changes the attached body naming.
        wb.add_camera(
            name="wrist",
            pos=[0.60, 0.30, 0.42],
            xyaxes=[0.7, -0.7, 0.0, -0.25, -0.25, 0.935],
        )
    return spec


@lru_cache(maxsize=4)
def _compiled_model(include_objects: bool, robot_only: bool) -> mujoco.MjModel:
    if robot_only:
        # Robot-only model is used when an IK solver explicitly wants no free
        # object DoFs; its first 14 q positions match the full scene.
        arm_xml = _menagerie_model_dir("universal_robots_ur5e") / "ur5e.xml"
        gripper_xml = _menagerie_model_dir("robotiq_2f85") / "2f85.xml"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            spec = mujoco.MjSpec.from_file(str(arm_xml))
            gripper = mujoco.MjSpec.from_file(str(gripper_xml))
            spec.attach(gripper, prefix="gripper_", site="attachment_site")
            spec.option.timestep = 0.002
            model = spec.compile()
        return _configure_model_defaults(model)
    spec = _build_spec(include_objects=include_objects)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = spec.compile()
    return _configure_model_defaults(model)


def build_scene_model(*, include_objects: bool = True) -> mujoco.MjModel:
    """Return a fresh copy of the compiled full workstation model."""
    model = _compiled_model(bool(include_objects), False)
    return model


def build_robot_model() -> mujoco.MjModel:
    """Return a robot-only model sharing the arm/gripper qpos layout."""
    model = _compiled_model(False, True)
    return model


def build_scene_spec(*, include_objects: bool = True) -> mujoco.MjSpec:
    """Return the MjSpec workstation specification before compilation."""
    return _build_spec(include_objects=include_objects)


def _id_or_none(model: mujoco.MjModel, obj: mujoco.mjtObj, name: str) -> int:
    idx = int(mujoco.mj_name2id(model, obj, name))
    return idx if idx >= 0 else -1


# Common aliases.
build_model = build_scene_model
make_scene = build_scene_model


def model_summary(model: mujoco.MjModel) -> dict[str, Any]:
    def names(obj: mujoco.mjtObj) -> list[str]:
        out = []
        count = {
            mujoco.mjtObj.mjOBJ_BODY: model.nbody,
            mujoco.mjtObj.mjOBJ_SITE: model.nsite,
            mujoco.mjtObj.mjOBJ_CAMERA: model.ncam,
            mujoco.mjtObj.mjOBJ_JOINT: model.njnt,
            mujoco.mjtObj.mjOBJ_ACTUATOR: model.nu,
            mujoco.mjtObj.mjOBJ_GEOM: model.ngeom,
        }[obj]
        for i in range(count):
            n = mujoco.mj_id2name(model, obj, i)
            if n is not None:
                out.append(n)
        return out

    poses: dict[str, list[float]] = {}
    for name in ("base", "wrist_3_link"):
        bid = _id_or_none(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            poses[name] = [float(v) for v in model.body_pos[bid]]
    return {
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "nbody": int(model.nbody),
        "njnt": int(model.njnt),
        "ngeom": int(model.ngeom),
        "nsite": int(model.nsite),
        "ncam": int(model.ncam),
        "bodies": names(mujoco.mjtObj.mjOBJ_BODY),
        "sites": names(mujoco.mjtObj.mjOBJ_SITE),
        "cameras": names(mujoco.mjtObj.mjOBJ_CAMERA),
        "poses": poses,
        "cameras_named": {
            name: _id_or_none(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            for name in CAMERA_NAMES
            if _id_or_none(model, mujoco.mjtObj.mjOBJ_CAMERA, name) >= 0
        },
        "objects": {
            name: _id_or_none(model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in (*OBJECT_SPECS, "shelf_platform", "target_bin")
            if _id_or_none(model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0
        },
    }
