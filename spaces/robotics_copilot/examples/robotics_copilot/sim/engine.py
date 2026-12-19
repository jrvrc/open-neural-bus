"""Headless MuJoCo engine, 3D state extraction, and ``[ROBOT_STATE]`` block."""

from __future__ import annotations

import json
import math
import os
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import mujoco
import numpy as np

from .scene import (
    ARM_JOINT_NAMES,
    CAMERA_NAMES,
    DOWNWARD_ROTATION,
    GRIPPER_JOINT_NAMES,
    HOME_Q,
    OBJECT_SPECS,
    TARGET_BIN,
    build_scene_model,
)
from ..db import robotics_db as rdb

ROBOT_JOINT_NAMES = ARM_JOINT_NAMES
GRIPPER_CTRL_RANGE = 255.0
GRIPPER_MAX_DRIVER_RAD = 0.8
GRASP_PRELOAD_M = 0.0003

# Measured jaw-gap (metres) vs actuator driver angle (radians) for the 2F-85.
# Used to close the fingers to the grasped object's width instead of driving
# them through a kinematically held object.
_GRIPPER_GAP_CURVE: tuple[tuple[float, float], ...] = (
    (0.0, 0.0851),
    (0.097, 0.0762),
    (0.190, 0.0668),
    (0.284, 0.0568),
    (0.347, 0.0500),
    (0.378, 0.0465),
    (0.440, 0.0394),
    (0.628, 0.0174),
    (0.800, 0.0),
)


# ---------------------------------------------------------------------------
# Rotation helpers (world-frame quaternion is MuJoCo's w, x, y, z order)
# ---------------------------------------------------------------------------


def quat_to_rotation_matrix(quat_wxyz: Sequence[float]) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=float).reshape(-1)
    if q.shape != (4,) or not np.all(np.isfinite(q)):
        raise ValueError("quaternion must be a finite 4-vector [w, x, y, z]")
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        raise ValueError("quaternion has zero norm")
    w, x, y, z = q / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=float)


def rotation_matrix_to_quat(R: Any) -> np.ndarray:
    m = np.asarray(R, dtype=float)
    if m.shape == (3, 3):
        q = np.zeros(4, dtype=float)
        mujoco.mju_mat2Quat(q, m.reshape(-1))
        if q[0] < 0:
            q = -q
        return q
    if m.shape == (9,):
        q = np.zeros(4, dtype=float)
        mujoco.mju_mat2Quat(q, m)
        if q[0] < 0:
            q = -q
        return q
    raise ValueError("rotation matrix must have shape (3, 3) or 9-vector")


def rpy_deg_to_rotation_matrix(
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
) -> np.ndarray:
    """Convert extrinsic XYZ roll/pitch/yaw (degrees) to a 3x3 rotation."""
    roll, pitch, yaw = np.radians([roll_deg, pitch_deg, yaw_deg])
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=float)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=float)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=float)
    return rz @ ry @ rx


def rotation_matrix_to_rpy_deg(R: Any) -> np.ndarray:
    m = np.asarray(R, dtype=float).reshape(3, 3)
    pitch = math.asin(max(-1.0, min(1.0, -float(m[2, 0]))))
    roll = math.atan2(float(m[2, 1]), float(m[2, 2]))
    yaw = math.atan2(float(m[1, 0]), float(m[0, 0]))
    return np.degrees([roll, pitch, yaw])


def quat_to_rpy_deg(quat_wxyz: Sequence[float]) -> np.ndarray:
    return rotation_matrix_to_rpy_deg(quat_to_rotation_matrix(quat_wxyz))


def rotation_angle_deg(R_a: Any, R_b: Any) -> float:
    """Geodesic orientation error between two rotation matrices."""
    a = np.asarray(R_a, dtype=float).reshape(3, 3)
    b = np.asarray(R_b, dtype=float).reshape(3, 3)
    cos_angle = (float(np.trace(a.T @ b)) - 1.0) / 2.0
    cos_angle = max(-1.0, min(1.0, cos_angle))
    return float(math.degrees(math.acos(cos_angle)))


def roll_pitch_yaw_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Radians variant of :func:`rpy_deg_to_rotation_matrix`."""
    return rpy_deg_to_rotation_matrix(
        math.degrees(roll), math.degrees(pitch), math.degrees(yaw)
    )


def _round_list(values: Iterable[float], digits: int = 4) -> list[float]:
    return [round(float(v), digits) for v in values]


class RoboticsEngine:
    """Stateful MuJoCo simulator for the robotics copilot.

    The engine owns a full scene model/data pair and reads live SQLite safety
    rules/keep-out boxes on demand.  It never recomputes IK or trajectory math
    itself; those are delegated to ``sim.ik_planner`` and ``sim.trajectory``.
    """

    def __init__(
        self,
        conn: Optional[sqlite3.Connection] = None,
        db_path: str | Path = ":memory:",
        *,
        model: Optional[mujoco.MjModel] = None,
        reset: bool = True,
    ) -> None:
        self._owns_conn = conn is None
        self.conn = conn if conn is not None else rdb.init_db(db_path)
        self.model = model if model is not None else build_scene_model()
        self.data = mujoco.MjData(self.model)
        self.home_q = np.asarray(HOME_Q, dtype=float).copy()
        self.arm_target_q = self.home_q.copy()
        self._gripper_open_target = 100.0
        self._gripper_override_ctrl: Optional[float] = None
        self.held_object: Optional[str] = None
        self._held_offset_local: Optional[np.ndarray] = None
        self._held_quat_offset: Optional[np.ndarray] = None
        self._renderer: Optional[Any] = None
        self._renderer_size: Optional[tuple[int, int]] = None
        self._last_render_size: Optional[tuple[int, int]] = None
        self.render_width = 320
        self.render_height = 240

        self.pinch_site_id = self._require_id(
            mujoco.mjtObj.mjOBJ_SITE, "gripper_pinch"
        )
        self.arm_joint_ids = [
            self._require_id(mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in ARM_JOINT_NAMES
        ]
        self.arm_qpos_adr = np.array(
            [self.model.jnt_qposadr[j] for j in self.arm_joint_ids], dtype=int
        )
        self.arm_dof_adr = np.array(
            [self.model.jnt_dofadr[j] for j in self.arm_joint_ids], dtype=int
        )
        self.gripper_joint_ids = [
            self._require_id(mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in GRIPPER_JOINT_NAMES
        ]
        self.gripper_qpos_adr = np.array(
            [self.model.jnt_qposadr[j] for j in self.gripper_joint_ids], dtype=int
        )
        self.driver_qpos_adr = np.array([
            self.model.jnt_qposadr[
                self._require_id(
                    mujoco.mjtObj.mjOBJ_JOINT, "gripper_right_driver_joint"
                )
            ],
            self.model.jnt_qposadr[
                self._require_id(
                    mujoco.mjtObj.mjOBJ_JOINT, "gripper_left_driver_joint"
                )
            ],
        ], dtype=int)
        self.object_free_qpos: dict[str, int] = {}
        self.object_free_dof: dict[str, int] = {}
        for name in OBJECT_SPECS:
            jid = int(mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free"
            ))
            if jid >= 0:
                self.object_free_qpos[name] = int(self.model.jnt_qposadr[jid])
                self.object_free_dof[name] = int(self.model.jnt_dofadr[jid])
        self.robot_body_ids = self._collect_robot_body_ids()
        if reset:
            self.reset()

    def _require_id(self, obj: mujoco.mjtObj, name: str) -> int:
        idx = int(mujoco.mj_name2id(self.model, obj, name))
        if idx < 0:
            raise RuntimeError(f"model is missing {obj.name} {name!r}")
        return idx

    def _collect_robot_body_ids(self) -> set[int]:
        ids: set[int] = set()
        for i in range(1, min(self.model.nbody, 22)):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
            if name and name not in OBJECT_SPECS:
                ids.add(i)
        return ids

    def close(self) -> None:
        self._close_renderer()
        if self._owns_conn:
            self.conn.close()

    def _close_renderer(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
        self._renderer = None
        self._renderer_size = None

    # ------------------------------------------------------------- RGB-D APIs
    def _camera_id(self, camera_name: str) -> int:
        cam_id = int(mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_CAMERA, str(camera_name)
        ))
        if cam_id < 0:
            valid = [
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_CAMERA, i)
                for i in range(self.model.ncam)
            ]
            raise ValueError(
                f"unknown camera {camera_name!r}; available cameras: {valid}"
            )
        return cam_id

    def _get_renderer(self, width: int, height: int) -> Any:
        size = (int(width), int(height))
        if self._renderer is not None and self._renderer_size == size:
            return self._renderer
        self._close_renderer()
        try:
            renderer = mujoco.Renderer(self.model, height=size[1], width=size[0])
        except Exception as exc:
            gl = os.environ.get("MUJOCO_GL", "<default>")
            raise RuntimeError(
                f"MuJoCo Renderer could not be created (MUJOCO_GL={gl}): {exc}"
            ) from exc
        self._renderer = renderer
        self._renderer_size = size
        return renderer

    def get_rgbd(
        self,
        camera_name: str = "front_iso",
        *,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Render an aligned RGB frame and metric depth map for ``camera_name``.

        Returns ``(rgb, depth_m)`` where ``rgb`` has shape ``(H, W, 3)`` uint8 and
        ``depth_m`` has shape ``(H, W)`` float32 in metres.  Depth is obtained via
        ``renderer.enable_depth_rendering()`` followed by ``renderer.render()``
        (MuJoCo 4.2 returns the metric depth array directly; older builds that
        expose a tuple are handled defensively).
        """
        cam_id = self._camera_id(camera_name)
        w = int(width if width is not None else self.render_width)
        h = int(height if height is not None else self.render_height)
        if w <= 0 or h <= 0:
            raise ValueError("render width and height must be positive")
        renderer = self._get_renderer(w, h)
        # Keep camera extrinsics and kinematics in sync with the current qpos.
        mujoco.mj_forward(self.model, self.data)
        renderer.update_scene(self.data, camera=cam_id)
        rgb = np.asarray(renderer.render(), dtype=np.uint8).copy()
        if rgb.shape != (h, w, 3):
            rgb = rgb.reshape(h, w, 3)
        try:
            renderer.enable_depth_rendering()
            renderer.update_scene(self.data, camera=cam_id)
            raw_depth = renderer.render()
            # MuJoCo >=4.2 returns the (H, W) float32 depth map directly; older
            # bindings that return a tuple/sequence are handled defensively by
            # selecting the first (H, W) array.
            if isinstance(raw_depth, tuple):
                depth = None
                for item in raw_depth:
                    arr = np.asarray(item)
                    if arr.shape == (h, w):
                        depth = arr.astype(np.float32)
                        break
                if depth is None:
                    raise RuntimeError("depth rendering returned no (H, W) buffer")
            else:
                depth = np.asarray(raw_depth, dtype=np.float32).reshape(h, w).copy()
        finally:
            try:
                renderer.disable_depth_rendering()
            except Exception:
                pass
        depth[~np.isfinite(depth)] = 0.0
        self._last_render_size = (w, h)
        self.render_width = w
        self.render_height = h
        return rgb, depth.astype(np.float32)

    def pixel_to_world_3d(
        self,
        u: float,
        v: float,
        depth_m: float,
        camera_name: str = "front_iso",
        *,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> np.ndarray:
        """Back-project pixel ``(u, v)`` + metric depth into world ``[x, y, z]``.

        Uses the camera's vertical FOV from ``model.cam_fovy`` and current
        extrinsics from ``data.cam_xpos``/``data.cam_xmat``.  MuJoCo camera
        space looks along ``-Z`` with ``+X`` right and ``+Y`` up.  Pixel
        coordinates follow the top-left image convention of :meth:`get_rgbd`.
        """
        cam_id = self._camera_id(camera_name)
        if self._last_render_size is not None and width is None and height is None:
            w, h = self._last_render_size
        else:
            w = int(width if width is not None else self.render_width)
            h = int(height if height is not None else self.render_height)
        if w <= 0 or h <= 0:
            raise ValueError("render width and height must be positive")
        u_f, v_f, d = float(u), float(v), float(depth_m)
        if not all(math.isfinite(x) for x in (u_f, v_f, d)):
            raise ValueError("pixel coordinates and depth must be finite")
        if d <= 0.0:
            raise ValueError("depth_m must be positive")
        if u_f < 0.0 or u_f > w - 1.0 or v_f < 0.0 or v_f > h - 1.0:
            raise ValueError(
                f"pixel ({u_f}, {v_f}) outside image bounds {w}x{h}"
            )
        fovy_deg = float(self.model.cam_fovy[cam_id])
        if not math.isfinite(fovy_deg) or fovy_deg <= 0.0:
            raise ValueError(f"camera {camera_name!r} has invalid fovy {fovy_deg}")
        focal = (0.5 * h) / math.tan(math.radians(fovy_deg) * 0.5)
        cx = 0.5 * (w - 1)
        cy = 0.5 * (h - 1)
        # Camera-space ray looking down -Z; +X right, +Y up.
        x_cam = (u_f - cx) / focal * d
        y_cam = (cy - v_f) / focal * d
        z_cam = -d
        # Camera intrinsics/extrinsics are synced on demand.
        mujoco.mj_forward(self.model, self.data)
        pos = np.asarray(self.data.cam_xpos[cam_id], dtype=float)
        rot = np.asarray(self.data.cam_xmat[cam_id], dtype=float).reshape(3, 3)
        world = pos + rot @ np.array([x_cam, y_cam, z_cam], dtype=float)
        return world.astype(float)

    # ------------------------------------------------------------------ reset
    def reset(
        self,
        *,
        gripper_open_pct: float = 100.0,
        reset_objects: bool = True,
        q: Optional[Sequence[float]] = None,
    ) -> dict[str, Any]:
        """Reset arm, gripper, and objects to the deterministic home scene."""
        mujoco.mj_resetData(self.model, self.data)
        q = self.home_q if q is None else np.asarray(q, dtype=float).reshape(-1)
        if q.shape[0] != 6 or not np.all(np.isfinite(q)):
            raise ValueError("q must be a finite 6-joint vector")
        self.data.qpos[self.arm_qpos_adr] = q
        self.data.qpos[self.gripper_qpos_adr] = 0.0
        self.arm_target_q = q.copy()
        self._gripper_open_target = float(max(0.0, min(100.0, gripper_open_pct)))
        self._gripper_override_ctrl = None
        self.held_object = None
        self._held_offset_local = None
        self._held_quat_offset = None
        if reset_objects:
            for name, spec in OBJECT_SPECS.items():
                adr = self.object_free_qpos.get(name)
                if adr is None:
                    continue
                pos = np.asarray(spec["pos"], dtype=float)
                self.data.qpos[adr:adr + 3] = pos
                self.data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[:] = 0.0
        self.data.qacc[:] = 0.0
        self.data.qfrc_applied[:] = 0.0
        self.data.ctrl[:6] = self.arm_target_q
        self.data.ctrl[6] = GRIPPER_CTRL_RANGE * (
            1.0 - self._gripper_open_target / 100.0
        )
        mujoco.mj_forward(self.model, self.data)
        return self.get_state()

    # --------------------------------------------------------------- controls
    def command_arm(self, q: Sequence[float]) -> None:
        q_arr = np.asarray(q, dtype=float).reshape(-1)
        if q_arr.shape[0] < 6 or not np.all(np.isfinite(q_arr[:6])):
            raise ValueError("arm command requires 6 finite joint values")
        self.arm_target_q = q_arr[:6].copy()
        self.data.ctrl[:6] = self.arm_target_q

    def set_gripper_open_pct(self, open_pct: float) -> float:
        pct = float(max(0.0, min(100.0, float(open_pct))))
        self._gripper_open_target = pct
        self._gripper_override_ctrl = GRIPPER_CTRL_RANGE * (1.0 - pct / 100.0)
        self.data.ctrl[6] = self._gripper_override_ctrl
        return pct

    def set_gripper_closed(self) -> None:
        self.set_gripper_open_pct(0.0)

    def set_gripper_open(self) -> None:
        self.set_gripper_open_pct(100.0)

    def grasp_open_pct_for_object(self, name: str) -> float:
        """Return the gripper open percentage that closes gently onto ``name``.

        The Robotiq 2F-85 jaws close along the gripper site's local Y axis.
        Matching the commanded gap to the object's width keeps the pads just
        touching its faces instead of crushing a kinematically held object.
        """
        if name not in OBJECT_SPECS or name not in self.object_free_qpos:
            raise rdb.RoboticsValidationError(
                rdb.UNKNOWN_OBJECT, f"not a graspable object: {name!r}"
            )
        spec = OBJECT_SPECS[name]
        obj = self.object_pose(name)
        rot = quat_to_rotation_matrix(obj["quaternion_wxyz"])
        close_axis = self.ee_rotation()[:, 1]
        if spec["shape"] == "box":
            half = np.asarray(spec["half"], dtype=float)
            width = 2.0 * float(sum(
                abs(float(close_axis @ rot[:, i])) * float(half[i])
                for i in range(3)
            ))
        else:
            comp = abs(float(close_axis @ rot[:, 2]))
            radius = float(spec["radius"])
            half_h = float(spec["half_height"])
            width = 2.0 * (
                radius * math.sqrt(max(0.0, 1.0 - comp * comp))
                + half_h * comp
            )
        target_gap = max(0.006, float(width) - GRASP_PRELOAD_M)
        gaps = np.asarray([p[1] for p in _GRIPPER_GAP_CURVE][::-1], dtype=float)
        angles = np.asarray([p[0] for p in _GRIPPER_GAP_CURVE][::-1], dtype=float)
        angle = float(np.interp(target_gap, gaps, angles))
        pct = 100.0 * (1.0 - angle / GRIPPER_MAX_DRIVER_RAD)
        return float(max(0.0, min(100.0, pct)))

    def step(self, n: int = 1, *, gravity_compensation: bool = True) -> None:
        """Advance MuJoCo by ``n`` simulation steps with arm gravity support."""
        for _ in range(int(n)):
            if gravity_compensation:
                # The UR5e menagerie position actuators have finite stiffness.
                # Feeding qfrc_bias into qfrc_applied removes gravity droop and
                # makes commanded IK poses verifiable to sub-mm accuracy.
                self.data.qfrc_applied[:] = 0.0
                self.data.qfrc_applied[:6] = self.data.qfrc_bias[:6]
            self.data.ctrl[:6] = self.arm_target_q
            if self._gripper_override_ctrl is not None:
                self.data.ctrl[6] = self._gripper_override_ctrl
            mujoco.mj_step(self.model, self.data)
            if self.held_object is not None:
                self._apply_carried_pose()
        mujoco.mj_forward(self.model, self.data)

    def settle(self, steps: int = 120, *, gravity_compensation: bool = True) -> None:
        self.step(int(steps), gravity_compensation=gravity_compensation)

    # ----------------------------------------------------------- state getters
    @property
    def joint_positions(self) -> np.ndarray:
        return self.data.qpos[self.arm_qpos_adr].astype(float).copy()

    @property
    def joint_velocities(self) -> np.ndarray:
        return self.data.qvel[self.arm_dof_adr].astype(float).copy()

    def gripper_open_pct(self) -> float:
        driver_angles = self.data.qpos[self.driver_qpos_adr]
        mean_angle = float(np.mean(driver_angles))
        pct = 100.0 * (1.0 - mean_angle / GRIPPER_MAX_DRIVER_RAD)
        return float(max(0.0, min(100.0, pct)))

    def ee_position(self) -> np.ndarray:
        return self.data.site_xpos[self.pinch_site_id].astype(float).copy()

    def ee_rotation(self) -> np.ndarray:
        return self.data.site_xmat[self.pinch_site_id].reshape(3, 3).astype(float).copy()

    def ee_pose(self) -> dict[str, Any]:
        pos = self.ee_position()
        rot = self.ee_rotation()
        quat = rotation_matrix_to_quat(rot)
        rpy = rotation_matrix_to_rpy_deg(rot)
        return {
            "site": "gripper_pinch",
            "position_m": [float(v) for v in pos],
            "orientation_matrix": [[float(v) for v in row] for row in rot],
            "orientation_quat_wxyz": [float(v) for v in quat],
            "orientation_rpy_deg": [float(v) for v in rpy],
        }

    def object_pose(self, name: str) -> dict[str, Any]:
        if name not in self.object_free_qpos:
            raise rdb.RoboticsValidationError(
                rdb.UNKNOWN_OBJECT, f"not a movable scene object: {name!r}"
            )
        adr = self.object_free_qpos[name]
        pos = self.data.qpos[adr:adr + 3].astype(float).copy()
        quat = self.data.qpos[adr + 3:adr + 7].astype(float).copy()
        rot = quat_to_rotation_matrix(quat)
        spec = OBJECT_SPECS[name]
        if spec["shape"] == "box":
            half = list(map(float, spec["half"]))
            half_height = float(spec["half"][2])
        else:
            half = [float(spec["half_height"])] * 3
            half_height = float(spec["half_height"])
        return {
            "name": name,
            "centroid_m": [float(v) for v in pos],
            "position_m": [float(v) for v in pos],
            "quaternion_wxyz": [float(v) for v in quat],
            "orientation_matrix": [[float(v) for v in row] for row in rot],
            "height_m": float(pos[2]),
            "bottom_height_m": float(pos[2] - half_height),
            "half_extents_m": half,
            "half_height_m": half_height,
            "shape": str(spec["shape"]),
            "movable": True,
        }

    def get_state(self, *, conn: Optional[sqlite3.Connection] = None) -> dict[str, Any]:
        conn_use = conn if conn is not None else self.conn
        q = self.joint_positions
        dq = self.joint_velocities
        ee = self.ee_pose()
        objects = {
            name: self.object_pose(name)
            for name in sorted(self.object_free_qpos)
        }
        keepouts = [
            box.to_dict()
            for box in rdb.load_keepout_boxes(conn_use, active_only=True)
        ]
        state = {
            "joint_names": list(ARM_JOINT_NAMES),
            "joint_positions_rad": [float(v) for v in q],
            "joint_positions": [float(v) for v in q],
            "joint_velocities_rad_s": [float(v) for v in dq],
            "joint_velocities": [float(v) for v in dq],
            "gripper_open_pct": self.gripper_open_pct(),
            "ee": ee,
            "ee_position_m": ee["position_m"],
            "ee_orientation_matrix": ee["orientation_matrix"],
            "ee_orientation_quat_wxyz": ee["orientation_quat_wxyz"],
            "ee_orientation_rpy_deg": ee["orientation_rpy_deg"],
            "objects": objects,
            "keepout_boxes": keepouts,
            "safety_rules": rdb.load_safety_rules(conn_use),
            "held_object": self.held_object,
            "contacts": int(self.data.ncon),
        }
        return state

    def format_state_block(
        self,
        state: Optional[Mapping[str, Any]] = None,
        *,
        conn: Optional[sqlite3.Connection] = None,
        digits: int = 4,
    ) -> str:
        """Render a compact, deterministic ``[ROBOT_STATE]`` prompt block."""
        s = dict(state) if state is not None else self.get_state(conn=conn)
        ee = s.get("ee", {})
        objects_compact: dict[str, dict[str, Any]] = {}
        for name in sorted(s.get("objects", {})):
            obj = s["objects"][name]
            pos = obj.get("centroid_m") or obj.get("position_m")
            objects_compact[name] = {
                "pos_m": _round_list(pos, digits),
                "height_m": round(float(obj.get("height_m", pos[2])), digits),
                "half_height_m": round(float(obj.get("half_height_m", 0.0)), digits),
            }
        keepout_compact = []
        for box in sorted(
            s.get("keepout_boxes", []), key=lambda b: str(b.get("box_id", ""))
        ):
            keepout_compact.append({
                "box_id": str(box.get("box_id")),
                "bounds_m": _round_list([
                    box.get("x_min"), box.get("x_max"),
                    box.get("y_min"), box.get("y_max"),
                    box.get("z_min"), box.get("z_max"),
                ], digits),
            })
        ee_block = {
            "pos_m": _round_list(ee.get("position_m", s.get("ee_position_m", [])), digits),
            "quat_wxyz": _round_list(
                ee.get("orientation_quat_wxyz", s.get("ee_orientation_quat_wxyz", [])),
                digits,
            ),
            "rpy_deg": _round_list(
                ee.get("orientation_rpy_deg", s.get("ee_orientation_rpy_deg", [])), 2
            ),
        }
        lines = [
            "[ROBOT_STATE]",
            "joints_rad=" + json.dumps(
                _round_list(s.get("joint_positions_rad", []), digits),
                separators=(",", ":"),
            ),
            "joint_vel_rad_s=" + json.dumps(
                _round_list(s.get("joint_velocities_rad_s", []), digits),
                separators=(",", ":"),
            ),
            "ee=" + json.dumps(ee_block, sort_keys=True, separators=(",", ":")),
            f"gripper_open_pct={float(s.get('gripper_open_pct', 0.0)):.1f}",
            "objects=" + json.dumps(
                objects_compact, sort_keys=True, separators=(",", ":")
            ),
            "keepout_boxes=" + json.dumps(
                keepout_compact, sort_keys=True, separators=(",", ":")
            ),
            "[/ROBOT_STATE]",
        ]
        return "\n".join(lines)

    # ---------------------------------------------------- object manipulation
    def set_object_pose(
        self,
        name: str,
        position: Sequence[float],
        quat_wxyz: Optional[Sequence[float]] = None,
    ) -> None:
        if name not in self.object_free_qpos:
            raise rdb.RoboticsValidationError(
                rdb.UNKNOWN_OBJECT, f"unknown movable object: {name!r}"
            )
        pos = np.asarray(position, dtype=float).reshape(-1)
        if pos.shape != (3,) or not np.all(np.isfinite(pos)):
            raise ValueError("object position must be a finite 3-vector")
        adr = self.object_free_qpos[name]
        self.data.qpos[adr:adr + 3] = pos
        if quat_wxyz is not None:
            quat = np.asarray(quat_wxyz, dtype=float).reshape(4)
            quat = quat / np.linalg.norm(quat)
            self.data.qpos[adr + 3:adr + 7] = quat
        dof = self.object_free_dof[name]
        self.data.qvel[dof:dof + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def attach_object(self, name: str) -> None:
        """Attach a nearby object rigidly to the gripper pinch frame."""
        if name not in self.object_free_qpos:
            raise rdb.RoboticsValidationError(
                rdb.UNKNOWN_OBJECT, f"unknown movable object: {name!r}"
            )
        obj = self.object_pose(name)
        pinch = self.ee_position()
        rot = self.ee_rotation()
        obj_pos = np.asarray(obj["centroid_m"], dtype=float)
        self._held_offset_local = rot.T @ (obj_pos - pinch)
        q_obj = np.asarray(obj["quaternion_wxyz"], dtype=float)
        q_ee = rotation_matrix_to_quat(rot)
        # Relative orientation: ee^{-1} * obj
        q_ee_inv = np.array([q_ee[0], -q_ee[1], -q_ee[2], -q_ee[3]])
        self._held_quat_offset = _quat_mul(q_ee_inv, q_obj)
        self.held_object = name

    def release_object(self) -> Optional[str]:
        name = self.held_object
        self.held_object = None
        self._held_offset_local = None
        self._held_quat_offset = None
        return name

    def set_object_velocity(
        self,
        name: str,
        linear_velocity_m_s: Sequence[float],
        angular_velocity_rad_s: Optional[Sequence[float]] = None,
    ) -> None:
        """Set a free object's world-frame linear/angular velocity.

        Used when the gripper releases a held object as a throw/toss so the
        free joint carries the release velocity into the MuJoCo rollout.
        """
        if name not in self.object_free_dof:
            raise rdb.RoboticsValidationError(
                rdb.UNKNOWN_OBJECT, f"unknown movable object: {name!r}"
            )
        lin = np.asarray(linear_velocity_m_s, dtype=float).reshape(-1)
        if lin.shape != (3,) or not np.all(np.isfinite(lin)):
            raise ValueError("linear_velocity_m_s must be a finite 3-vector")
        ang = (
            np.zeros(3, dtype=float)
            if angular_velocity_rad_s is None
            else np.asarray(angular_velocity_rad_s, dtype=float).reshape(-1)
        )
        if ang.shape != (3,) or not np.all(np.isfinite(ang)):
            raise ValueError("angular_velocity_rad_s must be a finite 3-vector")
        dof = self.object_free_dof[name]
        self.data.qvel[dof:dof + 3] = lin
        self.data.qvel[dof + 3:dof + 6] = ang

    def _apply_carried_pose(self) -> None:
        if self.held_object is None or self._held_offset_local is None:
            return
        name = self.held_object
        adr = self.object_free_qpos[name]
        pinch = self.ee_position()
        rot = self.ee_rotation()
        pos = pinch + rot @ self._held_offset_local
        q_ee = rotation_matrix_to_quat(rot)
        quat = _quat_mul(q_ee, self._held_quat_offset)
        self.data.qpos[adr:adr + 3] = pos
        self.data.qpos[adr + 3:adr + 7] = quat
        dof = self.object_free_dof[name]
        self.data.qvel[dof:dof + 6] = 0.0

    # ------------------------------------------------------------- collisions
    def contact_pairs(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i in range(int(self.data.ncon)):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            b1, b2 = int(self.model.geom_bodyid[g1]), int(self.model.geom_bodyid[g2])
            out.append({
                "geom1": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g1)
                or f"geom{g1}",
                "geom2": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g2)
                or f"geom{g2}",
                "body1": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b1)
                or "world",
                "body2": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b2)
                or "world",
                "dist": float(c.dist),
            })
        return out

    def contact_forces(self) -> list[dict[str, Any]]:
        """Return active contacts with solver force magnitudes (newtons)."""
        out: list[dict[str, Any]] = []
        for i in range(int(self.data.ncon)):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            force = np.zeros(6, dtype=float)
            mujoco.mj_contactForce(self.model, self.data, i, force)
            out.append({
                "geom1": mujoco.mj_id2name(
                    self.model, mujoco.mjtObj.mjOBJ_GEOM, g1
                ) or f"geom{g1}",
                "geom2": mujoco.mj_id2name(
                    self.model, mujoco.mjtObj.mjOBJ_GEOM, g2
                ) or f"geom{g2}",
                "dist": float(c.dist),
                "force_n": float(np.linalg.norm(force[:3])),
            })
        return out

    def unwanted_contacts(self) -> list[dict[str, Any]]:
        """Return contacts that represent a dangerous or unintended collision.

        Benign contacts intentionally excluded:
          * graspable objects resting on the table at their initial pose,
          * gripper pads/silicone touching a graspable object (intentional grasp),
          * a placed object resting on the shelf platform / target bin floor.
        Everything touching the physical obstacle, robot hitting static scene
        structures, or an object hitting the obstacle/walls is reported.
        """
        static_hazards = {
            "obstacle_pillar",
            "floor",
        }
        robot_bodies = {
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i) or ""
            for i in range(self.model.nbody)
        }
        robot_body_names = {
            n for n in robot_bodies if n and "gripper" not in n and n not in OBJECT_SPECS
            and n not in {"world"}
        }
        grasp_bodies = {
            "gripper_right_pad", "gripper_left_pad",
            "gripper_right_silicone_pad", "gripper_left_silicone_pad",
            "gripper_right_follower", "gripper_left_follower",
        }
        movable = set(self.object_free_qpos)
        bad: list[dict[str, Any]] = []
        for c in self.contact_pairs():
            g1, g2 = c["geom1"], c["geom2"]
            b1, b2 = c["body1"], c["body2"]
            names = {g1, g2}
            bodies = {b1, b2}
            # Object/robot contact with the hard obstacle pillar is always bad.
            if "obstacle_pillar" in names:
                bad.append(c)
                continue
            # Robot links hitting table/floor/pedestal/shelf/walls are bad.
            robot_side = bool(bodies & robot_body_names)
            if robot_side:
                # Reject arm/base contacts against table, floor, pedestal,
                # shelf platform, pedestal or target walls.
                hazards = {
                    "table", "floor", "pedestal", "shelf_platform",
                    "target_bin_wall_0", "target_bin_wall_1",
                    "target_bin_wall_2", "target_bin_wall_3",
                }
                if names & hazards:
                    bad.append(c)
                    continue
                # Robot touching a movable object is only allowed with pads.
                if bodies & movable:
                    other = (bodies & movable).pop()
                    touching = bodies - {other}
                    if not (touching & grasp_bodies):
                        bad.append(c)
                        continue
            # Movable object hitting obstacle/walls (shelf/table rest is okay).
            if bodies & movable:
                if names & {"target_bin_wall_0", "target_bin_wall_1",
                            "target_bin_wall_2", "target_bin_wall_3"}:
                    bad.append(c)
                    continue
                if names & static_hazards:
                    bad.append(c)
                    continue
                if "pedestal" in names and "red_cylinder" not in bodies:
                    bad.append(c)
                    continue
        # Deduplicate by geom pair.
        seen: set[tuple[str, str]] = set()
        unique: list[dict[str, Any]] = []
        for c in bad:
            key = tuple(sorted((c["geom1"], c["geom2"])))
            if key not in seen:
                seen.add(key)
                unique.append(c)
        return unique

    def min_distance_to_keepouts(self, points: Sequence[Sequence[float]]) -> float:
        boxes = rdb.load_keepout_boxes(self.conn, active_only=True)
        if not boxes:
            return float("inf")
        arr = np.asarray(points, dtype=float).reshape(-1, 3)
        best = float("inf")
        for box in boxes:
            lo = np.array([box.x_min, box.y_min, box.z_min])
            hi = np.array([box.x_max, box.y_max, box.z_max])
            outside = np.maximum(np.maximum(lo - arr, 0.0), arr - hi)
            dist = np.linalg.norm(outside, axis=1)
            inside = np.all((arr >= lo) & (arr <= hi), axis=1)
            dist[inside] = 0.0
            best = min(best, float(dist.min()))
        return best


def _quat_mul(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    w1, x1, y1, z1 = [float(v) for v in a]
    w2, x2, y2, z2 = [float(v) for v in b]
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


# Aliases for callers that use a shorter name.
RobotEngine = RoboticsEngine
SimEngine = RoboticsEngine
