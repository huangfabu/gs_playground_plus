"""Headless Franka Panda + Robotiq 2F-85 physical simulation & 3DGS rendering environment.

Shared by data collection (`collect_from_replay.py`, `auto_collect.py`) and
closed-loop policy evaluation (`eval_closed_loop.py`) to ensure identical physics,
camera intrinsics/extrinsics, and success criteria.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
_cur_path = os.environ.get("PATH", "")
for _bin_dir in ("/usr/local/cuda-12.8/bin", "/usr/local/cuda/bin", str(ROOT / ".venv/bin")):
    if Path(_bin_dir).exists() and _bin_dir not in _cur_path.split(os.pathsep):
        _cur_path = _bin_dir + os.pathsep + _cur_path
os.environ["PATH"] = _cur_path
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".runtime-cache"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime-cache/matplotlib"))
os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(ROOT / ".runtime-cache/torch_extensions"))
os.environ.setdefault("MAX_JOBS", "4")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")

sys.path.insert(0, str(ROOT / "demo/navigation"))
sys.path.insert(0, str(ROOT / "demo/live_demo"))

import numpy as np
from scipy.spatial.transform import Rotation
import motrixsim as mx
from motrixsim import SceneData, step as mstep
from robot_locomotion import load_config, resolve_demo_path

DEMO_LIVE_DIR = ROOT / "demo/live_demo"
ASSETS_DIR = DEMO_LIVE_DIR / "assets"
ROBOT_DIR = ASSETS_DIR / "models/robots/manipulation/franka_emika_panda_robotiq"
TASK_DIR = ASSETS_DIR / "models/tasks/table30/_04_hang_toothbrush_cup"
MODEL_XML = ROBOT_DIR / "xmls/table30_04_hang_toothbrush_cup.xml"
SCENE_Z_OFFSET = 0.85
LINK0_POS = np.array([0.0, 0.0, 0.85], dtype=np.float32)
BASE_POS = np.array([0.0, 0.0, 0.924244], dtype=np.float32)


def _find_root_body(world, name: str):
    for body in world.hierarchy.bodies:
        if getattr(body.link, "name", None) == name:
            return body
    return None


def _apply_scene_overrides(world) -> None:
    """Lightweight equivalent of demo/live_demo/replay.apply_scene_overrides without importing torch/open3d."""
    if _find_root_body(world, "base") is None:
        base_xml = """<mujoco model="demo_base">
  <worldbody>
    <body name="base" pos="-0.07 0 0.924">
      <body name="controller_box" pos="0 0 0">
        <geom name="controller_box_col" type="box" size="0.11 0.2 0.265" pos="-0.325 0 -0.38" contype="0" conaffinity="0"/>
      </body>
      <body name="pedestal_feet" pos="0 0 0">
        <geom name="pedestal_feet_col" type="box" size="0.385 0.35 0.155" pos="-0.1225 0 -0.758" contype="0" conaffinity="0"/>
      </body>
      <body name="torso" pos="0 0 0">
        <geom name="torso_col" type="cylinder" size="0.05 0.05" pos="0 0 -0.05" contype="0" conaffinity="0"/>
      </body>
      <body name="pedestal" pos="0 0 0">
        <geom name="pedestal_col" type="cylinder" size="0.1 0.308" pos="-0.02 0 -0.29" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""
        world.attach(mx.msd.from_str(base_xml))

    if _find_root_body(world, "table_legs") is None:
        task_table_geom = next((g for g in world.hierarchy.geoms if getattr(g, "name", None) == "table"), None)
        if task_table_geom is not None:
            pos = np.asarray(task_table_geom.position, dtype=np.float32)
            quat_xyzw = np.asarray(task_table_geom.orientation, dtype=np.float32)
            quat_wxyz = quat_xyzw[[3, 0, 1, 2]]
            table_xml = f"""<mujoco model="demo_table_legs">
  <worldbody>
    <body name="table_legs" pos="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}" quat="{quat_wxyz[0]:.8f} {quat_wxyz[1]:.8f} {quat_wxyz[2]:.8f} {quat_wxyz[3]:.8f}">
      <geom name="table_leg_xp_yp" type="box" size="0.025 0.025 0.45" pos="0.295 0.49 -0.45" contype="1" conaffinity="1" rgba="0.45 0.45 0.45 1"/>
      <geom name="table_leg_xp_ym" type="box" size="0.025 0.025 0.45" pos="0.295 -0.49 -0.45" contype="1" conaffinity="1" rgba="0.45 0.45 0.45 1"/>
      <geom name="table_leg_xm_yp" type="box" size="0.025 0.025 0.45" pos="-0.295 0.49 -0.45" contype="1" conaffinity="1" rgba="0.45 0.45 0.45 1"/>
      <geom name="table_leg_xm_ym" type="box" size="0.025 0.025 0.45" pos="-0.295 -0.49 -0.45" contype="1" conaffinity="1" rgba="0.45 0.45 0.45 1"/>
    </body>
  </worldbody>
</mujoco>"""
            world.attach(mx.msd.from_str(table_xml))

    def _add_z(xyz):
        out = np.asarray(xyz, dtype=np.float32).copy()
        out[2] += SCENE_Z_OFFSET
        return out

    base_body = _find_root_body(world, "base")
    if base_body is not None:
        base_body.link.local_translation = BASE_POS.copy()
    link0_body = _find_root_body(world, "link0")
    if link0_body is None:
        raise RuntimeError("Could not find root body 'link0' in demo scene")
    link0_body.link.local_translation = LINK0_POS.copy()

    for cam in world.hierarchy.cameras:
        cam.position = _add_z(cam.position)
    for light in world.hierarchy.lights:
        light.position = _add_z(light.position)
    for geom in world.hierarchy.geoms:
        if getattr(geom, "name", None) != "floor":
            geom.position = _add_z(geom.position)
    keep_names = {"base", "link0", "toothbrush_cup"}
    for body in world.hierarchy.bodies:
        if getattr(body.link, "name", None) in keep_names:
            continue
        body.link.local_translation = _add_z(body.link.local_translation)


def _task_gaussians() -> dict[str, str]:
    return {
        "link1": (ROBOT_DIR / "3dgs/franka/link1.ply").as_posix(),
        "link2": (ROBOT_DIR / "3dgs/franka/link2.ply").as_posix(),
        "link3": (ROBOT_DIR / "3dgs/franka/link3.ply").as_posix(),
        "link4": (ROBOT_DIR / "3dgs/franka/link4.ply").as_posix(),
        "link5": (ROBOT_DIR / "3dgs/franka/link5.ply").as_posix(),
        "link6": (ROBOT_DIR / "3dgs/franka/link6.ply").as_posix(),
        "link7": (ROBOT_DIR / "3dgs/franka/link7.ply").as_posix(),
        "robotiq_base": (ROBOT_DIR / "3dgs/robotiq/robotiq_base.ply").as_posix(),
        "left_driver": (ROBOT_DIR / "3dgs/robotiq/left_driver.ply").as_posix(),
        "left_coupler": (ROBOT_DIR / "3dgs/robotiq/left_coupler.ply").as_posix(),
        "left_spring_link": (ROBOT_DIR / "3dgs/robotiq/left_spring_link.ply").as_posix(),
        "left_follower": (ROBOT_DIR / "3dgs/robotiq/left_follower.ply").as_posix(),
        "right_driver": (ROBOT_DIR / "3dgs/robotiq/right_driver.ply").as_posix(),
        "right_coupler": (ROBOT_DIR / "3dgs/robotiq/right_coupler.ply").as_posix(),
        "right_spring_link": (ROBOT_DIR / "3dgs/robotiq/right_spring_link.ply").as_posix(),
        "right_follower": (ROBOT_DIR / "3dgs/robotiq/right_follower.ply").as_posix(),
        "toothbrush_cup": (TASK_DIR / "3dgs/toothbrush_cup.ply").as_posix(),
        "rack": (TASK_DIR / "3dgs/rack.ply").as_posix(),
    }


def load_normalized_replay(npz_path: Path) -> np.ndarray:
    pack = np.load(npz_path.as_posix())
    qpos = pack["dof_pos"].astype(np.float32).copy()
    qpos[..., 15] += SCENE_Z_OFFSET
    quat = qpos[..., 16:20]
    qpos[..., 16:20] = quat / np.maximum(np.linalg.norm(quat, axis=-1, keepdims=True), 1e-8)
    return qpos


JOINT_LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=np.float64)
JOINT_HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], dtype=np.float64)
GRIPPER_MIN = 0.0
GRIPPER_MAX = 0.82
GRIPPER_GRASP_TARGET = 0.78
GRIPPER_COMPLIANCE_MARGIN = 0.065
EE_MIN_Z = 1.01

# Table & H1 hook geometry in world frame (after SCENE_Z_OFFSET = 0.85)
TABLE_TOP_Z = 0.0442 + 0.01 + SCENE_Z_OFFSET  # 0.9042 m
CUP_REST_Z = 0.0865 + SCENE_Z_OFFSET           # 0.9365 m
H1_CUP_TARGET_XYZ = np.array([0.495, 0.172, 0.328 + SCENE_Z_OFFSET], dtype=np.float64)

DEFAULT_PROMPT = "Hang the orange toothbrush cup on the cup holder"

# Default home pose from table30_04_hang_toothbrush_cup.xml keyframe "home" (cup Z shifted by +0.85)
DEFAULT_HOME_Q = np.array(
    [0.00065, -0.78035, 0.00017, -2.75423, 0.00298, 1.95948, -0.00758],
    dtype=np.float64,
)
# Typical cup resting quaternion (xyzw in MotrixSim dof_pos[16:20], matching replay_data_16)
DEFAULT_CUP_QUAT_XYZW = np.array([0.002, -0.004, -0.834, 0.552], dtype=np.float64)
DEFAULT_CUP_QUAT_XYZW /= np.linalg.norm(DEFAULT_CUP_QUAT_XYZW)


def _site_world_pose(model, data, site_name: str) -> np.ndarray | None:
    if hasattr(model, "get_site"):
        try:
            site = model.get_site(site_name)
            return np.asarray(site.get_pose(data), dtype=np.float64)
        except Exception:
            pass
    return None


class ArmSimEnv:
    """Headless MotrixSim + 3DGS environment for Franka hang-toothbrush-cup."""

    def __init__(
        self,
        config_name: str = "configs/go2_lab_b0.json",
        render_width: int = 320,
        render_height: int = 240,
        control_hz: float = 25.0,
        enable_render: bool = True,
    ):
        self.config_name = config_name
        self.config = load_config(config_name)
        self.width = int(render_width)
        self.height = int(render_height)
        self.control_hz = float(control_hz)
        self.control_dt = 1.0 / self.control_hz
        self.enable_render = bool(enable_render)

        # Build high-precision contact XMLs identically to tools/arm_sim_engine.py
        xml_dir = MODEL_XML.parent
        pid = os.getpid()
        tmp_robot_xml = xml_dir / f"_runtime_panda_robotiq_{pid}.xml"
        tmp_task_xml = xml_dir / f"_runtime_hang_cup_{pid}.xml"
        try:
            robot_xml_text = (xml_dir / "panda_robotiq.xml").read_text(encoding="utf-8")
            robot_xml_text = robot_xml_text.replace(
                '<default class="collision">\n        <geom group="3" type="mesh" contype="0" conaffinity="0"/>',
                '<default class="collision">\n        <geom group="3" type="mesh" contype="0" conaffinity="1"/>',
                1,
            )
            robot_xml_text = robot_xml_text.replace(
                '<default class="collision">\r\n        <geom group="3" type="mesh" contype="0" conaffinity="0"/>',
                '<default class="collision">\r\n        <geom group="3" type="mesh" contype="0" conaffinity="1"/>',
                1,
            )
            tmp_robot_xml.write_text(robot_xml_text, encoding="utf-8")

            task_xml_text = MODEL_XML.read_text(encoding="utf-8")
            task_xml_text = task_xml_text.replace(
                'file="panda_robotiq.xml"',
                f'file="{tmp_robot_xml.name}"',
                1,
            )
            task_xml_text = task_xml_text.replace('timestep="0.005"', 'timestep="0.002"')
            task_xml_text = task_xml_text.replace('ls_iterations="8"', 'ls_iterations="40"')
            task_xml_text = task_xml_text.replace(
                'data="16" name="max_contact_points"',
                'data="128" name="max_contact_points"',
            )
            tmp_task_xml.write_text(task_xml_text, encoding="utf-8")
            world = mx.msd.from_file(str(tmp_task_xml))
        finally:
            tmp_task_xml.unlink(missing_ok=True)
            tmp_robot_xml.unlink(missing_ok=True)

        _apply_scene_overrides(world)

        # Attach reconstructed 3DGS room collision scene
        room = ET.parse(resolve_demo_path(self.config["scene"])).getroot()
        floor_geom = room.find(".//geom[@name='floor']")
        if floor_geom is not None:
            floor_geom.set("name", "reconstructed_floor")

        wide = np.array(
            self.config.get("system_camera_pose", [-1.15, 0.40, 1.98, 0.0, 0.0, 0.0, 1.0]),
            dtype=np.float64,
        )
        dense_path = ROOT / "reconstruction_video_only/dense_support.npz"
        offset = None
        if dense_path.exists():
            try:
                from scene_workstation import choose_position

                dense = np.load(dense_path)["points"]
                offset, _ = choose_position(dense, room, wide)
            except Exception:
                offset = None
        if offset is None:
            sp = self.config.get("spawn_position", [0.15, -0.15, 0.445])
            offset = np.array([float(sp[0]), float(sp[1]), 0.0], dtype=np.float64)

        for element in (
            room.find(".//body[@name='scene']"),
            room.find(".//geom[@name='reconstructed_floor']"),
        ):
            if element is not None:
                pos = np.fromstring(element.get("pos", "0 0 0"), sep=" ") - offset
                element.set("pos", " ".join(map(str, pos)))

        world.attach(mx.msd.from_str(ET.tostring(room, encoding="unicode")))

        out_cache = ROOT / "validation/arm_scene"
        out_cache.mkdir(parents=True, exist_ok=True)
        support_ply = out_cache / "workstation.ply"
        if self.enable_render and not support_ply.exists():
            from scene_workstation import extract_station

            extract_station(ROBOT_DIR, world, str(support_ply))

        self.model = world.build()
        self.data = SceneData(self.model)
        self.ik_data = SceneData(self.model)

        self.phys_dt = float(self.model.options.timestep)
        self.phys_substeps = max(1, round(self.control_dt / self.phys_dt))

        self.front_cam = self.model.cameras["front"]
        self.wrist_cam = self.model.cameras["hand_cam"]
        self.ee_link = self.model.get_link("robotiq_base")
        self.cup_link = self.model.get_link("toothbrush_cup")
        self.rack_link = self.model.get_link("rack")
        self.overview_pose = self._compute_orbit_pose(
            target=np.array([0.42, 0.14, 1.08], dtype=np.float64),
            azim=0.75,
            elev=0.42,
            radius=1.18,
        )

        self.gs = None
        if self.enable_render:
            from gaussian_renderer import GSRendererMotrixSim

            assets = _task_gaussians()
            arm_cache_ready = all((out_cache / f"link{i}.ply").exists() for i in range(8))
            if arm_cache_ready:
                for i in range(8):
                    assets[f"link{i}"] = str(out_cache / f"link{i}.ply")
            else:
                from scene_workstation import arm_surfaces

                assets.update(arm_surfaces(ROBOT_DIR, out_cache))
            assets["background"] = str(support_ply)
            scene_gs_map = self.config.get("scene_gaussians", {})
            if "scene" in scene_gs_map:
                assets["scene"] = str(resolve_demo_path(scene_gs_map["scene"]))
            self.gs = GSRendererMotrixSim(assets, self.model)

        # Internal controller state (tracks smooth slew & compliant gripper)
        self.cmd_q = DEFAULT_HOME_Q.copy()
        self.gripper_cmd = 0.0
        self.step_count = 0
        self.sim_time = 0.0

    @staticmethod
    def _compute_orbit_pose(target: np.ndarray, azim: float, elev: float, radius: float) -> np.ndarray:
        eye = target + np.array(
            [
                radius * np.cos(elev) * np.cos(azim),
                radius * np.cos(elev) * np.sin(azim),
                radius * np.sin(elev),
            ],
            dtype=np.float64,
        )
        forward = target - eye
        forward /= max(np.linalg.norm(forward), 1e-8)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        rn = np.linalg.norm(right)
        right = right / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0])
        up = np.cross(right, forward)
        quat = Rotation.from_matrix(np.column_stack([right, up, -forward])).as_quat()
        return np.r_[eye, quat].astype(np.float32)

    def reset(
        self,
        cup_xy: tuple[float, float] | None = None,
        cup_quat_xyzw: np.ndarray | None = None,
        home_dof: np.ndarray | None = None,
        settle_s: float = 0.16,
    ) -> dict:
        """Reset arm and cup to initial state and settle physics cleanly."""
        self.data.reset(self.model)
        if home_dof is not None:
            init_dof = np.asarray(home_dof, dtype=np.float32).copy()
        else:
            init_dof = np.zeros(self.model.num_dof_pos, dtype=np.float32)
            init_dof[:7] = DEFAULT_HOME_Q.astype(np.float32)
            init_dof[7:13] = 0.0
            cx, cy = (0.45, 0.00) if cup_xy is None else (float(cup_xy[0]), float(cup_xy[1]))
            init_dof[13:16] = np.array([cx, cy, CUP_REST_Z], dtype=np.float32)
            q_cup = DEFAULT_CUP_QUAT_XYZW if cup_quat_xyzw is None else np.asarray(cup_quat_xyzw, dtype=np.float64)
            q_cup = q_cup / max(np.linalg.norm(q_cup), 1e-8)
            init_dof[16:20] = q_cup.astype(np.float32)

        if cup_xy is not None and home_dof is not None:
            init_dof[13] = float(cup_xy[0])
            init_dof[14] = float(cup_xy[1])
            init_dof[15] = float(CUP_REST_Z)
        if cup_quat_xyzw is not None and home_dof is not None:
            q_cup = np.asarray(cup_quat_xyzw, dtype=np.float64)
            q_cup = q_cup / max(np.linalg.norm(q_cup), 1e-8)
            init_dof[16:20] = q_cup.astype(np.float32)

        self.data.set_dof_pos(init_dof, self.model)
        self.cmd_q = np.clip(init_dof[:7].astype(np.float64), JOINT_LO, JOINT_HI)
        self.gripper_cmd = float(np.clip(init_dof[7], GRIPPER_MIN, GRIPPER_MAX))
        self.data.actuator_ctrls = np.r_[self.cmd_q, self.gripper_cmd].astype(np.float32)
        self.model.forward_kinematic(self.data)

        settle_steps = max(0, round(float(settle_s) / self.phys_dt))
        for _ in range(settle_steps):
            self.data.actuator_ctrls = np.r_[self.cmd_q, self.gripper_cmd].astype(np.float32)
            mstep(self.model, self.data)

        self.step_count = 0
        self.sim_time = 0.0
        return self.get_robot_state()

    def step(
        self,
        action_8d: np.ndarray,
        slew_rate_q: float = 2.6,
        slew_rate_grip: float = 1.8,
        compliant_gripper: bool = True,
        substeps: int | None = None,
    ) -> dict:
        """Advance real MotrixSim physics by one control step (default 25 Hz = 20 x 0.002s)."""
        act = np.asarray(action_8d, dtype=np.float64)
        if act.shape != (8,):
            raise ValueError(f"Expected 8D action [q0..q6, gripper], got {act.shape}")
        target_q = np.clip(act[:7], JOINT_LO, JOINT_HI)
        desired_grip = float(np.clip(act[7], GRIPPER_MIN, GRIPPER_MAX))

        n_sub = self.phys_substeps if substeps is None else int(substeps)
        max_dq = float(slew_rate_q) * self.phys_dt if slew_rate_q > 0 else 1e9
        max_dg = float(slew_rate_grip) * self.phys_dt if slew_rate_grip > 0 else 1e9

        for _ in range(n_sub):
            diff_q = target_q - self.cmd_q
            self.cmd_q = self.cmd_q + np.clip(diff_q, -max_dq, max_dq)

            if compliant_gripper:
                actual_grip = float(self.data.dof_pos[7])
                if desired_grip > self.gripper_cmd:
                    compliant_cap = min(desired_grip, actual_grip + GRIPPER_COMPLIANCE_MARGIN)
                    step_target = min(self.gripper_cmd + max_dg, compliant_cap)
                    self.gripper_cmd = max(self.gripper_cmd, step_target)
                else:
                    self.gripper_cmd = max(desired_grip, self.gripper_cmd - max_dg * 1.4)
            else:
                dg = desired_grip - self.gripper_cmd
                self.gripper_cmd = float(np.clip(self.gripper_cmd + np.clip(dg, -max_dg, max_dg), GRIPPER_MIN, GRIPPER_MAX))

            self.data.actuator_ctrls = np.r_[self.cmd_q, self.gripper_cmd].astype(np.float32)
            mstep(self.model, self.data)

        self.step_count += 1
        self.sim_time += n_sub * self.phys_dt
        return self.get_robot_state()

    def solve_ik_step(
        self,
        target_xyz: np.ndarray,
        target_yaw: float | None = None,
        current_q: np.ndarray | None = None,
        max_step_xyz: float = 0.008,
        max_step_yaw: float = 0.06,
        floor_guard: bool = True,
    ) -> np.ndarray:
        """Compute next 7-DOF joint target moving robotiq_base toward target_xyz (and optional yaw)."""
        q_cur = self.cmd_q.copy() if current_q is None else np.asarray(current_q, dtype=np.float64).copy()
        eps = 1e-3
        base_dof = np.asarray(self.data.dof_pos, dtype=np.float64).copy()
        base_dof[:7] = q_cur
        self.ik_data.set_dof_pos(base_dof.astype(np.float32), self.model)
        self.model.forward_kinematic(self.ik_data)

        pose0 = np.asarray(self.ee_link.get_pose(self.ik_data), dtype=np.float64)
        p0 = pose0[:3]
        err_xyz = np.asarray(target_xyz, dtype=np.float64) - p0
        norm_xyz = float(np.linalg.norm(err_xyz))
        if norm_xyz > max_step_xyz:
            delta_xyz = err_xyz * (max_step_xyz / norm_xyz)
        else:
            delta_xyz = err_xyz

        if floor_guard and p0[2] + delta_xyz[2] < EE_MIN_Z:
            delta_xyz = delta_xyz.copy()
            delta_xyz[2] = max(0.0, EE_MIN_Z - p0[2])

        rot0 = Rotation.from_quat(pose0[3:7]).as_matrix()
        if target_yaw is not None:
            r_des = Rotation.from_euler("xyz", [np.pi, 0.0, float(target_yaw)]).as_matrix()
            rot_err_vec = Rotation.from_matrix(r_des @ rot0.T).as_rotvec()
            # Cap angular step to stay smooth
            rot_norm = float(np.linalg.norm(rot_err_vec))
            if rot_norm > max_step_yaw:
                rot_err_vec = rot_err_vec * (max_step_yaw / rot_norm)
            orient_err = rot_err_vec * 0.65
        else:
            z_cur = rot0[:, 2]
            z_des = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            orient_err = np.cross(z_cur, z_des) * 0.35

        J = np.zeros((6, 7), dtype=np.float64)
        for j in range(7):
            d_pert = base_dof.copy()
            d_pert[j] += eps
            self.ik_data.set_dof_pos(d_pert.astype(np.float32), self.model)
            self.model.forward_kinematic(self.ik_data)
            pose_j = np.asarray(self.ee_link.get_pose(self.ik_data), dtype=np.float64)
            J[:3, j] = (pose_j[:3] - p0) / eps
            rot_j = Rotation.from_quat(pose_j[3:7]).as_matrix()
            drot = rot_j @ rot0.T
            J[3:, j] = Rotation.from_matrix(drot).as_rotvec() / eps

        task_vec = np.r_[delta_xyz, orient_err]
        lam = 0.06
        dq = J.T @ np.linalg.solve(J @ J.T + (lam ** 2) * np.eye(6), task_vec)
        dq = np.clip(dq, -0.08, 0.08)
        return np.clip(q_cur + dq, JOINT_LO, JOINT_HI)

    @staticmethod
    def _to_u8(tensor) -> np.ndarray:
        arr = tensor.detach().cpu().numpy()
        if arr.dtype != np.uint8:
            arr = (arr.clip(0.0, 1.0) * 255.0).astype(np.uint8)
        return arr

    def get_observation(self, include_overview: bool = False) -> dict[str, np.ndarray]:
        """Render synchronized 3DGS front + wrist (and optional overview) RGB images."""
        if self.gs is None:
            raise RuntimeError("Rendering disabled (enable_render=False).")
        self.gs.update_gaussians(self.data)
        front_pose = self.front_cam.get_pose(self.data)
        wrist_pose = self.wrist_cam.get_pose(self.data)
        front_fovy = float(self.front_cam.fovy)
        wrist_fovy = float(self.wrist_cam.fovy)

        if include_overview:
            poses = np.array([front_pose, wrist_pose, self.overview_pose], dtype=np.float32)
            fovys = np.array([front_fovy, wrist_fovy, 58.0], dtype=np.float32)
        else:
            poses = np.array([front_pose, wrist_pose], dtype=np.float32)
            fovys = np.array([front_fovy, wrist_fovy], dtype=np.float32)

        rotations = Rotation.from_quat(poses[:, 3:]).as_matrix().reshape(len(poses), 9)
        rgbs, _ = self.gs.render_batch(poses[:, :3], rotations, self.height, self.width, fovys)
        out = {
            "front": self._to_u8(rgbs[0]),
            "wrist": self._to_u8(rgbs[1]),
        }
        if include_overview:
            out["overview"] = self._to_u8(rgbs[2])
        return out

    def get_robot_state(self) -> dict:
        dof = np.asarray(self.data.dof_pos, dtype=np.float64)
        ee_pose = np.asarray(self.ee_link.get_pose(self.data), dtype=np.float64)
        return {
            "qpos": dof[:7].copy(),
            "gripper": float(dof[7]),
            "ee_pose": ee_pose,
            "dof_pos": dof.copy(),
        }

    def get_cup_pose(self) -> np.ndarray:
        return np.asarray(self.cup_link.get_pose(self.data), dtype=np.float64)

    def get_cup_velocity(self) -> np.ndarray:
        vel = np.asarray(self.data.dof_vel, dtype=np.float64)
        if len(vel) >= 19:
            return vel[13:19].copy()
        return np.zeros(6, dtype=np.float64)

    def get_hook_pose(self) -> np.ndarray:
        site_pose = _site_world_pose(self.model, self.data, "rack_hook_site")
        if site_pose is not None:
            return site_pose
        rack_pose = np.asarray(self.rack_link.get_pose(self.data), dtype=np.float64)
        out = rack_pose.copy()
        out[:3] = H1_CUP_TARGET_XYZ
        return out

    def get_grasp_site_pose(self) -> np.ndarray:
        site_pose = _site_world_pose(self.model, self.data, "bottle_grasp_site")
        if site_pose is not None:
            return site_pose
        return self.get_cup_pose()

    def check_success(
        self,
        require_released: bool = True,
        extra_settle_s: float = 0.0,
    ) -> tuple[bool, dict]:
        """Verify cup is truly hung on H1 hook, released by gripper, and physically stable."""
        if extra_settle_s > 0:
            n_sub = max(1, round(float(extra_settle_s) / self.phys_dt))
            for _ in range(n_sub):
                self.data.actuator_ctrls = np.r_[self.cmd_q, self.gripper_cmd].astype(np.float32)
                mstep(self.model, self.data)

        cup_pose = self.get_cup_pose()
        cup_xyz = cup_pose[:3]
        cup_vel = self.get_cup_velocity()
        cup_lin_speed = float(np.linalg.norm(cup_vel[:3]))
        grip_actual = float(self.data.dof_pos[7])
        ee_xyz = np.asarray(self.ee_link.get_pose(self.data)[:3], dtype=np.float64)

        dist_xy_h1 = float(np.linalg.norm(cup_xyz[:2] - H1_CUP_TARGET_XYZ[:2]))
        height_above_table = float(cup_xyz[2] - TABLE_TOP_Z)
        dist_ee_cup = float(np.linalg.norm(ee_xyz - cup_xyz))

        reason = "ok"
        if not np.isfinite(cup_xyz).all():
            reason = "nan_state"
        elif require_released and grip_actual > 0.25:
            reason = "gripper_not_released"
        elif height_above_table < 0.20:
            reason = "cup_dropped_below_hook"
        elif dist_xy_h1 > 0.060:
            reason = "cup_off_h1_hook"
        elif require_released and dist_ee_cup < 0.09:
            reason = "ee_still_holding_cup"
        elif abs(float(cup_vel[2])) > 0.08 or cup_lin_speed > 0.22:
            reason = "cup_still_moving"

        info = {
            "success": reason == "ok",
            "reason": reason,
            "cup_xyz": cup_xyz.tolist(),
            "height_above_table_m": round(height_above_table, 4),
            "dist_xy_h1_m": round(dist_xy_h1, 4),
            "cup_lin_speed_mps": round(cup_lin_speed, 4),
            "gripper_actual": round(grip_actual, 4),
            "dist_ee_cup_m": round(dist_ee_cup, 4),
        }
        return reason == "ok", info
