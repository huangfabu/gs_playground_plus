"""Interactive Franka Panda + Robotiq 3DGS manipulation engine inside the reconstructed lab.

Supports:
  1. Real-time Cartesian end-effector teleoperation (Damped Least-Squares IK + MotrixSim physics)
  2. Force-limited compliant gripper closing & table-height floor guard to reduce mesh penetration
  3. Direct 7-DOF joint + gripper slider control
  4. 16-episode pre-recorded cup-hanging trajectory replay (ep #0..#15)
  5. Live closed-loop ACT visuomotor policy takeover with V1 / V4 (and custom ckpt) switching
  6. 3 synchronized 3DGS camera views (Task front, Wrist hand_cam, Laboratory overview)
"""
from __future__ import annotations

import gc
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demo/navigation"))
sys.path.insert(0, str(ROOT / "demo/live_demo"))

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from motrixsim import SceneData, step as mstep
from gaussian_renderer import GSRendererMotrixSim
from robot_locomotion import load_config, resolve_demo_path
import replay
from scene_workstation import arm_surfaces, choose_position, extract_station


JOINT_LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=np.float64)
JOINT_HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], dtype=np.float64)
GRIPPER_MIN = 0.0
GRIPPER_MAX = 0.82
GRIPPER_GRASP_TARGET = 0.78  # matches expert trajectories (~0.782) without over-crushing
GRIPPER_COMPLIANCE_MARGIN = 0.065  # stop advancing clamp once fingers firmly press cup wall
EE_MIN_Z = 1.01  # keep Robotiq finger tips cleanly above tabletop (~0.85m)

# Constants aligned identically with policy_arm/env.py & policy_arm/auto_collect.py
SCENE_Z_OFFSET = 0.85
TABLE_TOP_Z = 0.0442 + 0.01 + SCENE_Z_OFFSET  # 0.9042 m
CUP_REST_Z = 0.0865 + SCENE_Z_OFFSET           # 0.9365 m
H1_CUP_TARGET_XYZ = np.array([0.495, 0.172, 0.328 + SCENE_Z_OFFSET], dtype=np.float64)
DEFAULT_HOME_Q = np.array(
    [0.00065, -0.78035, 0.00017, -2.75423, 0.00298, 1.95948, -0.00758],
    dtype=np.float64,
)
FIXED_CUP_QUAT_XYZW = Rotation.from_euler("z", -90.0, degrees=True).as_quat()
CUP_X_RANGE = (0.35, 0.50)
CUP_Y_RANGE = (-0.12, 0.04)
DEFAULT_ACT_CUP_XY = (0.425, -0.040)

# Physics & inference settings matching policy_arm/eval_closed_loop.py
POLICY_IMG_W = 320
POLICY_IMG_H = 240
POLICY_SLEW_Q = 3.5
POLICY_SLEW_GRIP = 2.5
POLICY_MAX_STEPS = 320
POLICY_EARLY_OK_STREAK = 15

DEFAULT_POLICY_SPECS = [
    ("v4", "V4 优胜版 (87.5% SR)", "checkpoints/arm_lab_b0_v4/best.pt"),
    ("v1", "V1 基线版 (50.0% SR)", "checkpoints/arm_lab_b0/best.pt"),
    ("v3", "V3 精度破壁版 (50.0% SR)", "checkpoints/arm_lab_b0_v3/best.pt"),
    ("v2", "V2 诊断版 (45.0% SR)", "checkpoints/arm_lab_b0_v2/best.pt"),
]

FAIL_REASON_ZH = {
    "ok": "挂杯成功",
    "grasp_missed": "未抓起杯子",
    "dropped_in_transit": "运送途中掉落",
    "hook_miss_or_drop": "挂偏/钩尖滑落",
    "gripper_not_released": "未松开夹爪",
    "ee_still_holding_cup": "末端未撤离",
    "cup_still_moving": "杯子未静止",
    "nan_state": "物理状态异常",
    "timeout": "超时未完成",
}


class ArmSimEngine:
    def __init__(self, args):
        self.args = args
        self.mode = "arm"
        self.config_name = args.config
        self.config = load_config(args.config)

        # Build temporary high-precision contact XMLs in MODEL_XML.parent so relative
        # <include> and mesh paths resolve properly, without modifying upstream XMLs on disk:
        #   1) timestep=0.002s, ls_iterations=40, max_contact_points=128 (stops cup-rack tunneling)
        #   2) class="collision" conaffinity="1" (contype="0") so arm links collide with cup/rack
        #      without self-colliding with each other.
        xml_dir = replay.MODEL_XML.parent
        tmp_robot_xml = xml_dir / "_runtime_panda_robotiq.xml"
        tmp_task_xml = xml_dir / "_runtime_hang_cup.xml"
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

            task_xml_text = replay.MODEL_XML.read_text(encoding="utf-8")
            task_xml_text = task_xml_text.replace('file="panda_robotiq.xml"', 'file="_runtime_panda_robotiq.xml"', 1)
            task_xml_text = task_xml_text.replace('timestep="0.005"', 'timestep="0.002"')
            task_xml_text = task_xml_text.replace('ls_iterations="8"', 'ls_iterations="40"')
            task_xml_text = task_xml_text.replace(
                'data="16" name="max_contact_points"',
                'data="128" name="max_contact_points"',
            )
            tmp_task_xml.write_text(task_xml_text, encoding="utf-8")
            world = replay.mx.msd.from_file(str(tmp_task_xml))
        finally:
            tmp_task_xml.unlink(missing_ok=True)
            tmp_robot_xml.unlink(missing_ok=True)
        replay.apply_scene_overrides(world)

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
                dense = np.load(dense_path)["points"]
                offset, _ = choose_position(dense, room, wide)
            except Exception:
                offset = None
        if offset is None:
            sp = self.config.get("spawn_position", [0.15, -0.15, 0.445])
            offset = np.array([float(sp[0]), float(sp[1]), 0.0], dtype=np.float64)

        for element in (room.find(".//body[@name='scene']"), room.find(".//geom[@name='reconstructed_floor']")):
            if element is not None:
                pos = np.fromstring(element.get("pos", "0 0 0"), sep=" ") - offset
                element.set("pos", " ".join(map(str, pos)))

        # Orbital LAB OVERVIEW camera centered on the desk & wooden cup rack
        self.default_orbit = dict(
            target=np.array([0.42, 0.14, 1.08], dtype=np.float64),
            azim=0.75,   # ~43 deg: clear angled view of cup, arm, and rack hooks
            elev=0.42,   # ~24 deg
            radius=1.18,
        )
        self.orbit_target = self.default_orbit["target"].copy()
        self.orbit_azim = float(self.default_orbit["azim"])
        self.orbit_elev = float(self.default_orbit["elev"])
        self.orbit_radius = float(self.default_orbit["radius"])
        self.lab_camera = SimpleNamespace(pose=self._compute_orbit_pose())

        world.attach(replay.mx.msd.from_str(ET.tostring(room, encoding="unicode")))
        out_cache = ROOT / "validation/arm_scene"
        out_cache.mkdir(parents=True, exist_ok=True)
        support_ply = out_cache / "workstation.ply"
        if not support_ply.exists():
            extract_station(replay.ROBOT_DIR, world, str(support_ply))

        self.model = world.build()
        self.data = SceneData(self.model)
        self.ik_data = SceneData(self.model)

        assets = replay.task_gaussians()
        arm_cache_ready = all((out_cache / f"link{i}.ply").exists() for i in range(8))
        if arm_cache_ready:
            for i in range(8):
                assets[f"link{i}"] = str(out_cache / f"link{i}.ply")
        else:
            assets.update(arm_surfaces(replay.ROBOT_DIR, out_cache))
        assets["background"] = str(support_ply)
        scene_gs_map = self.config.get("scene_gaussians", {})
        if "scene" in scene_gs_map:
            assets["scene"] = str(resolve_demo_path(scene_gs_map["scene"]))

        print(f"Loading Arm 3DGS assets ({len(assets)} parts, dt={self.model.options.timestep:.4f}s)...", flush=True)
        self.gs = GSRendererMotrixSim(assets, self.model)
        print("Arm 3DGS renderer ready.", flush=True)

        self.front_cam = self.model.cameras["front"]
        self.wrist_cam = self.model.cameras["hand_cam"]
        self.ee_link = self.model.get_link("robotiq_base")
        self.cup_link = self.model.get_link("toothbrush_cup")

        rw, rh = self.config.get("render_size", [960, 540])
        self.width = args.width or int(rw)
        self.height = args.height or int(rh)

        # Index all 16 pre-recorded replay npz files individually (no XY offset shift!)
        self.replay_dir = replay.DEMO_DIR / "replay_data_16"
        self.replay_files = sorted((self.replay_dir / "replay").glob("ep_*.npz"))
        self.num_episodes = len(self.replay_files)
        self.episode_idx = 0
        self.traj = None
        self.traj_fps = 30
        self.home_dof = None
        self._load_episode_unlocked(0)

        self.lock = threading.Lock()
        self.keys: set[str] = set()
        self.view_mode = "dual"  # dual | lab | wrist
        self.replay_playing = False
        self.replay_frame = 0
        self.target_q = self.home_dof[:7].copy().astype(np.float64)
        self.cmd_q = self.target_q.copy()
        self.gripper = 0.0
        self.gripper_cmd = 0.0
        self.latest_jpeg = None
        self.frame_event = threading.Condition()
        self.fps = 0.0
        self.message = "机械臂就绪（WASD/QE 移动末端，F 抓放，或一键启动 ACT 策略）"
        self.running = True

        # ACT closed-loop policy state & V1/V4 catalog
        self.policy_mode = str(getattr(args, "policy_mode", "chunk") or "chunk")
        self.policy_replan_steps = int(getattr(args, "replan_steps", 8) or 8)
        self.policy_ensemble_k = float(getattr(args, "ensemble_k", 0.01) or 0.01)
        self.policy_catalog: list[dict] = self._discover_policies(getattr(args, "policy_ckpt", None))
        self.active_policy_id: str | None = self.policy_catalog[0]["id"] if self.policy_catalog else None
        self.policy_runner = None
        self.policy_running = False
        self.policy_state = "idle"  # idle | running | success | failed
        self.policy_step = 0
        self.policy_ok_streak = 0
        self.policy_max_cup_h = 0.0
        self.policy_min_dist_h1 = 999.0
        self.policy_last_result = ""
        self.policy_history: list[dict] = []
        self.policy_rng = np.random.default_rng()
        self.current_cup_xy: tuple[float, float] = DEFAULT_ACT_CUP_XY
        self.act_pose_ready = False

        if self.active_policy_id is not None:
            try:
                self._load_policy_unlocked(self.active_policy_id)
                self._reset_for_act_unlocked(self.current_cup_xy)
            except Exception as exc:
                self.policy_runner = None
                self.message = f"ACT 权重加载失败：{exc}"
                self._reset_arm_unlocked()
        else:
            self._reset_arm_unlocked()

    def _discover_policies(self, cli_ckpt: str | None) -> list[dict]:
        """Discover available ACT checkpoints (V4, V1, V3, V2 + optional CLI checkpoint)."""
        catalog: list[dict] = []
        seen_paths: set[Path] = set()

        def _add(pid: str, label: str, path: Path, front: bool = False):
            resolved = path.resolve()
            if not resolved.exists() or resolved in seen_paths:
                return
            seen_paths.add(resolved)
            try:
                rel = resolved.relative_to(ROOT.resolve()).as_posix()
            except ValueError:
                rel = str(resolved)
            entry = {"id": pid, "label": label, "path": str(resolved), "rel_path": rel}
            if front:
                catalog.insert(0, entry)
            else:
                catalog.append(entry)

        cli_resolved: Path | None = None
        if cli_ckpt:
            p = Path(cli_ckpt)
            if not p.is_absolute():
                p = ROOT / p
            if p.exists():
                cli_resolved = p.resolve()

        for pid, label, rel_path in DEFAULT_POLICY_SPECS:
            p = ROOT / rel_path
            if p.exists():
                is_cli = cli_resolved is not None and p.resolve() == cli_resolved
                _add(pid, label, p, front=is_cli)

        if cli_resolved is not None and cli_resolved not in seen_paths:
            _add("custom", f"自定义 ({cli_resolved.parent.name})", cli_resolved, front=True)

        # Also pick up any extra checkpoints/arm_*/best.pt not already listed
        ckpt_root = ROOT / "checkpoints"
        if ckpt_root.exists():
            for best_pt in sorted(ckpt_root.glob("arm_*/best.pt")):
                if best_pt.resolve() not in seen_paths:
                    name = best_pt.parent.name
                    _add(name, f"ACT ({name})", best_pt, front=False)

        return catalog

    def _get_policy_meta(self, pid: str | None) -> dict | None:
        if pid is None:
            return None
        for item in self.policy_catalog:
            if item["id"] == pid:
                return item
        return None

    def _load_policy_unlocked(self, pid: str):
        meta = self._get_policy_meta(pid)
        if meta is None:
            raise ValueError(f"Unknown policy id: {pid}")
        from policy_arm.runner import ACTPolicyRunner

        # Release previous policy weights cleanly before loading new version (6GB VRAM friendly)
        self.policy_running = False
        self.policy_runner = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        replan = self.policy_replan_steps
        # V2 was evaluated with chunk-32 in baseline records; keep default chunk-8 for V1/V3/V4
        if pid == "v2" and self.policy_mode == "chunk" and replan == 8:
            replan = 32

        print(f"Loading ACT policy [{meta['label']}] from {meta['rel_path']} (mode={self.policy_mode}, replan={replan})...", flush=True)
        self.policy_runner = ACTPolicyRunner(
            ckpt_path=meta["path"],
            mode=self.policy_mode,
            replan_steps=replan,
            ensemble_k=self.policy_ensemble_k,
        )
        self.active_policy_id = pid
        self.policy_state = "idle"
        self.policy_step = 0
        self.policy_ok_streak = 0
        self.policy_last_result = ""
        self.message = f"已加载策略：{meta['label']}"
        print(f"ACT policy ready: {meta['label']}", flush=True)

    def _reset_arm_unlocked(self):
        self.data.reset(self.model)
        self.data.set_dof_pos(self.home_dof, self.model)
        self.target_q = self.home_dof[:7].copy().astype(np.float64)
        self.cmd_q = self.target_q.copy()
        self.gripper = 0.0
        self.gripper_cmd = 0.0
        self.replay_playing = False
        self.replay_frame = 0
        self.policy_running = False
        self.policy_state = "idle"
        self.policy_step = 0
        self.policy_ok_streak = 0
        self.act_pose_ready = False
        self.data.actuator_ctrls = np.r_[self.cmd_q, self.gripper_cmd].astype(np.float32)
        self.model.forward_kinematic(self.data)
        settle_steps = max(25, round(0.15 / self.model.options.timestep))
        for _ in range(settle_steps):
            self.data.actuator_ctrls = np.r_[self.cmd_q, self.gripper_cmd].astype(np.float32)
            mstep(self.model, self.data)

    def _reset_for_act_unlocked(self, cup_xy: tuple[float, float]):
        """Reset arm & cup identically to policy_arm/env.py for faithful ACT evaluation."""
        self.data.reset(self.model)
        init_dof = np.zeros(self.model.num_dof_pos, dtype=np.float32)
        init_dof[:7] = DEFAULT_HOME_Q.astype(np.float32)
        init_dof[7:13] = 0.0
        cx, cy = float(cup_xy[0]), float(cup_xy[1])
        init_dof[13:16] = np.array([cx, cy, CUP_REST_Z], dtype=np.float32)
        init_dof[16:20] = FIXED_CUP_QUAT_XYZW.astype(np.float32)

        self.data.set_dof_pos(init_dof, self.model)
        self.target_q = np.clip(DEFAULT_HOME_Q.copy(), JOINT_LO, JOINT_HI)
        self.cmd_q = self.target_q.copy()
        self.gripper = 0.0
        self.gripper_cmd = 0.0
        self.replay_playing = False
        self.replay_frame = 0
        self.policy_running = False
        self.policy_state = "idle"
        self.policy_step = 0
        self.policy_ok_streak = 0
        self.policy_max_cup_h = 0.0
        self.policy_min_dist_h1 = 999.0
        self.policy_last_result = ""
        self.current_cup_xy = (cx, cy)
        self.act_pose_ready = True
        if self.policy_runner is not None:
            self.policy_runner.reset()

        self.data.actuator_ctrls = np.r_[self.cmd_q, self.gripper_cmd].astype(np.float32)
        self.model.forward_kinematic(self.data)
        settle_steps = max(25, round(0.18 / self.model.options.timestep))
        for _ in range(settle_steps):
            self.data.actuator_ctrls = np.r_[self.cmd_q, self.gripper_cmd].astype(np.float32)
            mstep(self.model, self.data)

    def _check_hang_success_unlocked(self, require_released: bool = True) -> tuple[bool, dict]:
        """Check H1 hang stability identically to policy_arm/env.py."""
        cup_xyz = np.asarray(self.cup_link.get_pose(self.data)[:3], dtype=np.float64)
        vel = np.asarray(self.data.dof_vel, dtype=np.float64)
        cup_vel = vel[13:19].copy() if len(vel) >= 19 else np.zeros(6, dtype=np.float64)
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

        return reason == "ok", {
            "reason": reason,
            "height_above_table_m": round(height_above_table, 4),
            "dist_xy_h1_m": round(dist_xy_h1, 4),
            "cup_lin_speed_mps": round(cup_lin_speed, 4),
            "gripper_actual": round(grip_actual, 4),
        }

    def _classify_failure(self, raw_reason: str, hit_max_steps: bool) -> str:
        if raw_reason == "ok":
            return "ok"
        if raw_reason in {"gripper_not_released", "ee_still_holding_cup", "cup_still_moving", "nan_state"}:
            return raw_reason
        if self.policy_max_cup_h < 0.08:
            return "grasp_missed"
        if self.policy_min_dist_h1 > 0.08:
            return "dropped_in_transit"
        if raw_reason in {"cup_dropped_below_hook", "cup_off_h1_hook"}:
            return "hook_miss_or_drop"
        return "timeout" if hit_max_steps else raw_reason

    def _record_policy_run_unlocked(self, success: bool, category: str):
        meta = self._get_policy_meta(self.active_policy_id)
        policy_short = meta["id"].upper() if meta else "ACT"
        label = meta["label"] if meta else "ACT"
        reason_zh = FAIL_REASON_ZH.get(category, category)
        entry = {
            "policy_id": policy_short,
            "policy_label": label,
            "cup_xy": [round(self.current_cup_xy[0], 3), round(self.current_cup_xy[1], 3)],
            "success": bool(success),
            "reason_zh": reason_zh,
            "steps": int(self.policy_step),
            "duration_s": round(self.policy_step / 25.0, 1),
        }
        self.policy_history.insert(0, entry)
        if len(self.policy_history) > 8:
            self.policy_history = self.policy_history[:8]

    def _sample_random_cup_xy(self) -> tuple[float, float]:
        cx = float(self.policy_rng.uniform(CUP_X_RANGE[0], CUP_X_RANGE[1]))
        cy = float(self.policy_rng.uniform(CUP_Y_RANGE[0], CUP_Y_RANGE[1]))
        return (cx, cy)

    def _stop_policy_for_manual_unlocked(self, msg: str):
        self.policy_running = False
        self.policy_state = "idle"
        self.act_pose_ready = False
        self.target_q = np.clip(self.data.dof_pos[:7].astype(np.float64), JOINT_LO, JOINT_HI)
        self.cmd_q = self.target_q.copy()
        self.gripper = float(np.clip(self.data.dof_pos[7], GRIPPER_MIN, GRIPPER_MAX))
        self.gripper_cmd = self.gripper
        self.message = msg

    def _load_episode_unlocked(self, ep_idx: int):
        ep_idx = int(np.clip(ep_idx, 0, max(0, self.num_episodes - 1)))
        self.episode_idx = ep_idx
        ep = replay.load_replay_npz(self.replay_files[ep_idx])
        self.traj = replay.normalize_full_qpos(ep[:, None, :], "0,0")
        self.traj_fps = 30
        self.home_dof = self.traj[0, 0].copy()
        self.replay_frame = 0

    def handle_action(self, action: str, payload: dict | None = None):
        payload = payload or {}
        with self.lock:
            if action == "reset_arm":
                self._reset_arm_unlocked()
                self.message = f"机械臂与漱口杯已重置（轨迹 #{self.episode_idx}）"
            elif action == "reset_camera":
                self.orbit_target = self.default_orbit["target"].copy()
                self.orbit_azim = float(self.default_orbit["azim"])
                self.orbit_elev = float(self.default_orbit["elev"])
                self.orbit_radius = float(self.default_orbit["radius"])
                self.lab_camera.pose = self._compute_orbit_pose()
                self.message = "全景相机已复位"
            elif action == "mode_dual":
                self.view_mode = "dual"
                self.message = "三视角同屏"
            elif action == "mode_lab":
                self.view_mode = "lab"
                self.message = "实验室全景视角"
            elif action == "mode_wrist":
                self.view_mode = "wrist"
                self.message = "腕部手眼视角"
            elif action == "toggle_gripper":
                self.replay_playing = False
                if self.policy_running:
                    self._stop_policy_for_manual_unlocked("已暂停 ACT，切换为人工控制夹爪")
                self.gripper = GRIPPER_GRASP_TARGET if self.gripper < 0.4 else GRIPPER_MIN
                self.message = "夹爪闭合（柔顺抓取）" if self.gripper > 0.4 else "夹爪张开（释放）"
            elif action == "toggle_replay":
                if self.policy_running:
                    self.policy_running = False
                    self.policy_state = "idle"
                self.replay_playing = not self.replay_playing
                if self.replay_playing:
                    self.act_pose_ready = False
                    self.message = f"自动演示：挂漱口杯轨迹 #{self.episode_idx}"
                else:
                    self.target_q = np.clip(self.data.dof_pos[:7].astype(np.float64), JOINT_LO, JOINT_HI)
                    self.cmd_q = self.target_q.copy()
                    self.gripper = float(np.clip(self.data.dof_pos[7], GRIPPER_MIN, GRIPPER_MAX))
                    self.gripper_cmd = self.gripper
                    self.message = "已暂停演示，切换为实时物理操控"
            elif action == "select_episode":
                ep = int(payload.get("episode", 0))
                was_playing = self.replay_playing
                self._load_episode_unlocked(ep)
                self._reset_arm_unlocked()
                self.replay_playing = was_playing
                self.message = f"已切换至轨迹 #{self.episode_idx}"
            elif action == "select_policy":
                pid = str(payload.get("policy_id", ""))
                if pid and pid != self.active_policy_id:
                    try:
                        self._load_policy_unlocked(pid)
                    except Exception as exc:
                        self.message = f"策略切换失败：{exc}"
            elif action == "random_cup_reset":
                xy = self._sample_random_cup_xy()
                self._reset_for_act_unlocked(xy)
                self.message = f"已随机刷新杯位 ({xy[0]:.3f}, {xy[1]:+.3f})"
            elif action == "same_cup_reset":
                self._reset_for_act_unlocked(self.current_cup_xy)
                xy = self.current_cup_xy
                self.message = f"已同杯位重置 ({xy[0]:.3f}, {xy[1]:+.3f})，可直接对比不同策略"
            elif action == "toggle_policy":
                if self.policy_running:
                    self._stop_policy_for_manual_unlocked("已暂停 ACT 策略，可随时手动接管")
                else:
                    if not self.policy_catalog:
                        self.message = "未找到 ACT 权重文件（checkpoints/arm_lab_b0_v4/best.pt）"
                        return
                    if self.policy_runner is None and self.active_policy_id is not None:
                        try:
                            self._load_policy_unlocked(self.active_policy_id)
                        except Exception as exc:
                            self.message = f"ACT 权重加载失败：{exc}"
                            return
                    self.replay_playing = False
                    # Auto-reset to current cup XY if finished, not on ACT pose, or cup moved
                    if (not self.act_pose_ready) or self.policy_state in ("success", "failed"):
                        self._reset_for_act_unlocked(self.current_cup_xy)
                    else:
                        self.policy_runner.reset()
                        self.policy_step = 0
                        self.policy_ok_streak = 0
                        self.policy_max_cup_h = 0.0
                        self.policy_min_dist_h1 = 999.0
                        self.policy_last_result = ""
                    self.policy_running = True
                    self.policy_state = "running"
                    self.act_pose_ready = False
                    meta = self._get_policy_meta(self.active_policy_id)
                    label = meta["label"] if meta else "ACT"
                    xy = self.current_cup_xy
                    self.message = f"🤖 {label} 接管中 · 杯位({xy[0]:.2f}, {xy[1]:+.2f})"
            elif action == "clear_policy_history":
                self.policy_history.clear()
                self.message = "已清空对比记录"

    def set_joints(self, joints: list[float] | None = None, gripper: float | None = None):
        with self.lock:
            self.replay_playing = False
            self.act_pose_ready = False
            if self.policy_running:
                self._stop_policy_for_manual_unlocked("已暂停 ACT，切换为关节滑块控制")
            if joints is not None and len(joints) == 7:
                self.target_q = np.clip(np.asarray(joints, dtype=np.float64), JOINT_LO, JOINT_HI)
            if gripper is not None:
                self.gripper = float(np.clip(gripper, GRIPPER_MIN, GRIPPER_MAX))

    def _step_cartesian_ik(self, delta_xyz: np.ndarray, delta_yaw: float):
        """6-DOF damped least squares IK with tabletop floor guard and downward orientation."""
        eps = 1e-3
        base_dof = self.data.dof_pos.copy()
        base_dof[:7] = self.target_q
        self.ik_data.set_dof_pos(base_dof, self.model)
        self.model.forward_kinematic(self.ik_data)

        pose0 = self.ee_link.get_pose(self.ik_data)
        p0 = pose0[:3].astype(np.float64)

        # Prevent jamming the gripper fingers downward through the tabletop / cup
        if p0[2] + delta_xyz[2] < EE_MIN_Z:
            delta_xyz = delta_xyz.copy()
            delta_xyz[2] = max(0.0, EE_MIN_Z - p0[2])

        rot0 = Rotation.from_quat(pose0[3:7]).as_matrix()
        z_cur = rot0[:, 2]
        z_des = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        orient_err = np.cross(z_cur, z_des) * 0.25

        J = np.zeros((6, 7), dtype=np.float64)
        for j in range(7):
            d_pert = base_dof.copy()
            d_pert[j] += eps
            self.ik_data.set_dof_pos(d_pert, self.model)
            self.model.forward_kinematic(self.ik_data)
            pose_j = self.ee_link.get_pose(self.ik_data)
            J[:3, j] = (pose_j[:3] - p0) / eps
            rot_j = Rotation.from_quat(pose_j[3:7]).as_matrix()
            drot = rot_j @ rot0.T
            J[3:, j] = Rotation.from_matrix(drot).as_rotvec() / eps

        task_vec = np.r_[delta_xyz, orient_err]
        lam = 0.08
        dq = J.T @ np.linalg.solve(J @ J.T + (lam ** 2) * np.eye(6), task_vec)
        dq = np.clip(dq, -0.06, 0.06)
        self.target_q = np.clip(self.target_q + dq, JOINT_LO, JOINT_HI)
        if abs(delta_yaw) > 1e-6:
            self.target_q[6] = float(np.clip(self.target_q[6] + delta_yaw, JOINT_LO[6], JOINT_HI[6]))

    def _compute_orbit_pose(self) -> np.ndarray:
        r = float(np.clip(self.orbit_radius, 0.35, 3.0))
        el = float(np.clip(self.orbit_elev, -0.08, 1.28))
        az = float(self.orbit_azim)
        eye = self.orbit_target + np.array([
            r * np.cos(el) * np.cos(az),
            r * np.cos(el) * np.sin(az),
            r * np.sin(el),
        ], dtype=np.float64)
        forward = self.orbit_target - eye
        forward /= max(np.linalg.norm(forward), 1e-8)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        rn = np.linalg.norm(right)
        right = right / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0])
        up = np.cross(right, forward)
        quat = Rotation.from_matrix(np.column_stack([right, up, -forward])).as_quat()
        return np.r_[eye, quat].astype(np.float32)

    def _update_lab_camera(self, keys: set[str], dt: float):
        def axis(pos_k, neg_k):
            return float(pos_k in keys) - float(neg_k in keys)

        # J / L (or [ / ]): orbit left / right around the desk & cup rack
        d_azim = (axis("KeyL", "KeyJ") + axis("BracketRight", "BracketLeft")) * 1.45 * dt
        # I / K: zoom in / out
        d_rad = axis("KeyK", "KeyI") * 0.90 * dt
        # U / O (or T / G): raise / lower camera elevation
        d_elev = (axis("KeyU", "KeyO") + axis("KeyT", "KeyG")) * 1.05 * dt
        if not (d_azim or d_rad or d_elev):
            return
        self.orbit_azim += d_azim
        self.orbit_radius = float(np.clip(self.orbit_radius + d_rad, 0.35, 3.0))
        self.orbit_elev = float(np.clip(self.orbit_elev + d_elev, -0.08, 1.28))
        self.lab_camera.pose = self._compute_orbit_pose()

    def _to_u8(self, tensor) -> np.ndarray:
        arr = tensor.detach().cpu().numpy()
        if arr.dtype != np.uint8:
            arr = (arr.clip(0.0, 1.0) * 255.0).astype(np.uint8)
        return arr

    def loop(self):
        target_fps = 25.0
        frame_dt = 1.0 / target_fps
        phys_dt = float(self.model.options.timestep)
        phys_substeps = max(1, round(frame_dt / phys_dt))
        max_dq_sub = 2.2 * phys_dt       # smooth joint slew to avoid punching through thin cup
        max_dgrip_sub = 1.6 * phys_dt    # ~0.48s smooth gripper closing
        pol_dq_sub = POLICY_SLEW_Q * phys_dt
        pol_dgrip_sub = POLICY_SLEW_GRIP * phys_dt
        last_t = time.perf_counter()

        while self.running:
            t0 = time.perf_counter()
            dt = min(t0 - last_t, 0.08)
            last_t = t0

            # Stage 1: Snapshot controls & decide whether to run an ACT policy inference step
            policy_step_ctx = None
            with self.lock:
                keys = set(self.keys)
                mode = self.view_mode
                self._update_lab_camera(keys, dt)

                dx = (float("KeyW" in keys or "ArrowUp" in keys) - float("KeyS" in keys or "ArrowDown" in keys)) * 0.22 * dt
                dy = (float("KeyA" in keys or "ArrowLeft" in keys) - float("KeyD" in keys or "ArrowRight" in keys)) * 0.22 * dt
                dz = (float("KeyQ" in keys) - float("KeyE" in keys)) * 0.22 * dt
                dyaw = (float("KeyZ" in keys) - float("KeyX" in keys)) * 1.3 * dt

                if abs(dx) > 1e-6 or abs(dy) > 1e-6 or abs(dz) > 1e-6 or abs(dyaw) > 1e-6:
                    if self.replay_playing:
                        self.replay_playing = False
                        self.target_q = np.clip(self.data.dof_pos[:7].astype(np.float64), JOINT_LO, JOINT_HI)
                        self.cmd_q = self.target_q.copy()
                        self.gripper = float(np.clip(self.data.dof_pos[7], GRIPPER_MIN, GRIPPER_MAX))
                        self.gripper_cmd = self.gripper
                        self.message = "实时末端物理操控中"
                    if self.policy_running:
                        self._stop_policy_for_manual_unlocked("已暂停 ACT 策略，切换为实时末端操控")
                    self.act_pose_ready = False
                    self._step_cartesian_ik(np.array([dx, dy, dz], dtype=np.float64), dyaw)

                if self.policy_running and self.policy_runner is not None:
                    self.gs.update_gaussians(self.data)
                    policy_step_ctx = (
                        self.policy_runner,
                        self.front_cam.get_pose(self.data),
                        self.wrist_cam.get_pose(self.data),
                        float(self.front_cam.fovy),
                        float(self.wrist_cam.fovy),
                        np.asarray(self.data.dof_pos[:7], dtype=np.float64).copy(),
                        float(self.data.dof_pos[7]),
                        np.asarray(self.ee_link.get_pose(self.data), dtype=np.float64).copy(),
                    )

            # Stage 2: If policy active, render exact 320x240 dual-view & run ACT inference outside lock
            policy_action = None
            if policy_step_ctx is not None:
                runner, pf_pose, pw_pose, pf_fovy, pw_fovy, qpos_cur, grip_cur, ee_cur = policy_step_ctx
                p_poses = np.array([pf_pose, pw_pose], dtype=np.float32)
                p_fovys = np.array([pf_fovy, pw_fovy], dtype=np.float32)
                p_rots = Rotation.from_quat(p_poses[:, 3:]).as_matrix().reshape(2, 9)
                p_rgbs, _ = self.gs.render_batch(p_poses[:, :3], p_rots, POLICY_IMG_H, POLICY_IMG_W, p_fovys)
                front_320 = self._to_u8(p_rgbs[0])
                wrist_320 = self._to_u8(p_rgbs[1])
                policy_action = runner.act(front_320, wrist_320, qpos_cur, grip_cur, ee_pose=ee_cur)

            # Stage 3: Step physics (policy / replay / manual) and capture display camera poses
            with self.lock:
                mode = self.view_mode
                if self.policy_running and policy_action is not None and self.policy_runner is policy_step_ctx[0]:
                    act_q = np.clip(policy_action[:7], JOINT_LO, JOINT_HI)
                    act_g = float(np.clip(policy_action[7], GRIPPER_MIN, GRIPPER_MAX))
                    self.target_q = act_q.copy()
                    self.gripper = act_g

                    for _ in range(phys_substeps):
                        diff_q = act_q - self.cmd_q
                        self.cmd_q = self.cmd_q + np.clip(diff_q, -pol_dq_sub, pol_dq_sub)
                        dg = act_g - self.gripper_cmd
                        self.gripper_cmd = float(
                            np.clip(self.gripper_cmd + np.clip(dg, -pol_dgrip_sub, pol_dgrip_sub), GRIPPER_MIN, GRIPPER_MAX)
                        )
                        self.data.actuator_ctrls = np.r_[self.cmd_q, self.gripper_cmd].astype(np.float32)
                        mstep(self.model, self.data)

                    self.policy_step += 1
                    cup_xyz = np.asarray(self.cup_link.get_pose(self.data)[:3], dtype=np.float64)
                    cup_h = float(cup_xyz[2] - TABLE_TOP_Z)
                    dist_h1 = float(np.linalg.norm(cup_xyz[:2] - H1_CUP_TARGET_XYZ[:2]))
                    self.policy_max_cup_h = max(self.policy_max_cup_h, cup_h)
                    self.policy_min_dist_h1 = min(self.policy_min_dist_h1, dist_h1)

                    if self.policy_step >= 80:
                        step_ok, _ = self._check_hang_success_unlocked(require_released=True)
                        if step_ok:
                            self.policy_ok_streak += 1
                        else:
                            self.policy_ok_streak = 0

                        if self.policy_ok_streak >= POLICY_EARLY_OK_STREAK:
                            self.policy_running = False
                            self.policy_state = "success"
                            self.policy_last_result = f"SUCCESS ({self.policy_step} steps / {self.policy_step / 25.0:.1f}s)"
                            meta = self._get_policy_meta(self.active_policy_id)
                            label = meta["label"] if meta else "ACT"
                            self.message = f"✅ {label} 挂杯成功！（{self.policy_step} 步 / {self.policy_step / 25.0:.1f}s）"
                            self._record_policy_run_unlocked(True, "ok")

                    if self.policy_running and self.policy_step >= POLICY_MAX_STEPS:
                        ok_end, info_end = self._check_hang_success_unlocked(require_released=True)
                        cat = self._classify_failure(info_end["reason"], hit_max_steps=True)
                        self.policy_running = False
                        self.policy_state = "success" if ok_end else "failed"
                        reason_zh = FAIL_REASON_ZH.get(cat, cat)
                        meta = self._get_policy_meta(self.active_policy_id)
                        label = meta["label"] if meta else "ACT"
                        if ok_end:
                            self.policy_last_result = f"SUCCESS ({self.policy_step} steps)"
                            self.message = f"✅ {label} 挂杯成功！（{self.policy_step} 步）"
                        else:
                            self.policy_last_result = f"FAIL: {cat}"
                            self.message = f"❌ {label} 未挂稳：{reason_zh}（{self.policy_step} 步）"
                        self._record_policy_run_unlocked(ok_end, cat)
                elif self.replay_playing:
                    pos_frame = self.traj[self.replay_frame, 0]
                    self.data.set_dof_pos(pos_frame, self.model)
                    self.model.forward_kinematic(self.data)
                    self.target_q = np.clip(pos_frame[:7].astype(np.float64), JOINT_LO, JOINT_HI)
                    self.cmd_q = self.target_q.copy()
                    self.gripper = float(np.clip(pos_frame[7], GRIPPER_MIN, GRIPPER_MAX))
                    self.gripper_cmd = self.gripper
                    self.replay_frame = (self.replay_frame + 1) % len(self.traj)
                else:
                    for _ in range(phys_substeps):
                        # Smoothly slew arm joint commands
                        diff_q = self.target_q - self.cmd_q
                        self.cmd_q = self.cmd_q + np.clip(diff_q, -max_dq_sub, max_dq_sub)

                        # Smooth, force-limited compliant gripper closing to prevent cup penetration
                        actual_grip = float(self.data.dof_pos[7])
                        desired_grip = self.gripper
                        if desired_grip > self.gripper_cmd:
                            # Closing: cap command slightly ahead of actual finger pos once contact resists
                            compliant_cap = min(desired_grip, actual_grip + GRIPPER_COMPLIANCE_MARGIN)
                            step_target = min(self.gripper_cmd + max_dgrip_sub, compliant_cap)
                            self.gripper_cmd = max(self.gripper_cmd, step_target)
                        else:
                            # Opening: release smoothly
                            self.gripper_cmd = max(desired_grip, self.gripper_cmd - max_dgrip_sub * 1.4)

                        self.data.actuator_ctrls = np.r_[self.cmd_q, self.gripper_cmd].astype(np.float32)
                        mstep(self.model, self.data)

                self.gs.update_gaussians(self.data)
                front_pose = self.front_cam.get_pose(self.data)
                wrist_pose = self.wrist_cam.get_pose(self.data)
                lab_pose = self.lab_camera.pose.copy()
                front_fovy = float(self.front_cam.fovy)
                wrist_fovy = float(self.wrist_cam.fovy)
                hud_state = self.policy_state
                hud_step = self.policy_step
                hud_meta = self._get_policy_meta(self.active_policy_id)
                hud_pid = hud_meta["id"].upper() if hud_meta else "ACT"
                hud_res = self.policy_last_result

            if mode == "dual":
                poses = np.array([front_pose, wrist_pose, lab_pose], dtype=np.float32)
                fovys = np.array([front_fovy, wrist_fovy, 58.0], dtype=np.float32)
            elif mode == "lab":
                poses = np.array([lab_pose, wrist_pose], dtype=np.float32)
                fovys = np.array([58.0, wrist_fovy], dtype=np.float32)
            else:
                poses = np.array([wrist_pose, front_pose], dtype=np.float32)
                fovys = np.array([wrist_fovy, front_fovy], dtype=np.float32)

            rotations = Rotation.from_quat(poses[:, 3:]).as_matrix().reshape(len(poses), 9)
            rgbs, _ = self.gs.render_batch(poses[:, :3], rotations, self.height, self.width, fovys)

            if mode == "dual":
                main_rgb = self._to_u8(rgbs[0]).copy()
                wrist_rgb = self._to_u8(rgbs[1])
                lab_rgb = self._to_u8(rgbs[2])
                h, w = main_rgb.shape[:2]
                iw, ih = max(1, int(w * 0.34)), max(1, int(h * 0.34))
                x = w - iw
                for y, img, label in [(0, wrist_rgb, "WRIST CAMERA"), (h - ih, lab_rgb, "LAB OVERVIEW")]:
                    panel = main_rgb[y : y + ih, x:]
                    panel[:] = cv2.resize(img, (iw, ih))
                    cv2.rectangle(panel, (0, 0), (iw - 1, ih - 1), (240, 240, 240), 2)
                    cv2.putText(panel, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3)
                    cv2.putText(panel, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
                frame_rgb = main_rgb
            elif mode == "lab":
                frame_rgb = self._to_u8(rgbs[0]).copy()
                wrist_rgb = self._to_u8(rgbs[1])
                h, w = frame_rgb.shape[:2]
                iw, ih = max(1, int(w * 0.30)), max(1, int(h * 0.30))
                panel = frame_rgb[0:ih, w - iw :]
                panel[:] = cv2.resize(wrist_rgb, (iw, ih))
                cv2.rectangle(panel, (0, 0), (iw - 1, ih - 1), (240, 240, 240), 2)
                cv2.putText(panel, "WRIST CAMERA", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
                cv2.putText(panel, "WRIST CAMERA", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            else:
                frame_rgb = self._to_u8(rgbs[0]).copy()

            # Subtle top-left HUD badge when ACT policy is running or just completed
            if hud_state in ("running", "success", "failed"):
                if hud_state == "running":
                    badge_text = f"ACT {hud_pid} | AUTO {hud_step:03d}/{POLICY_MAX_STEPS}"
                    badge_col = (56, 189, 248)
                elif hud_state == "success":
                    badge_text = f"ACT {hud_pid} | {hud_res}"
                    badge_col = (74, 222, 128)
                else:
                    badge_text = f"ACT {hud_pid} | {hud_res}"
                    badge_col = (248, 113, 113)
                (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
                x0, y0, x1, y1 = 10, 10, min(frame_rgb.shape[1] - 10, 26 + tw), 38
                roi = frame_rgb[y0:y1, x0:x1]
                roi[:] = (roi.astype(np.float32) * 0.35).astype(np.uint8)
                cv2.rectangle(frame_rgb, (x0, y0), (x1, y1), badge_col, 1)
                cv2.putText(frame_rgb, badge_text, (x0 + 8, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.56, badge_col, 2, cv2.LINE_AA)

            ok, enc = cv2.imencode(".jpg", cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok:
                jpeg_bytes = enc.tobytes()
                with self.frame_event:
                    self.latest_jpeg = jpeg_bytes
                    self.frame_event.notify_all()

            elapsed = time.perf_counter() - t0
            inst_fps = 1.0 / max(elapsed, 1e-4)
            self.fps = inst_fps if self.fps == 0 else (0.85 * self.fps + 0.15 * inst_fps)
            sleep_s = frame_dt - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)

    def status(self) -> dict:
        with self.lock:
            ee_pos = self.ee_link.get_pose(self.data)[:3].tolist()
            cup_pos = self.cup_link.get_pose(self.data)[:3].tolist()
            q = self.target_q.tolist()
            grip = float(self.gripper)
            grip_actual = float(self.data.dof_pos[7])
            msg = self.message
            playing = bool(self.replay_playing)
            ep = int(self.episode_idx)
            p_running = bool(self.policy_running)
            p_state = str(self.policy_state)
            p_step = int(self.policy_step)
            p_active = self.active_policy_id
            p_catalog = [
                {"id": c["id"], "label": c["label"], "rel_path": c["rel_path"]}
                for c in self.policy_catalog
            ]
            p_infer_ms = float(self.policy_runner.mean_infer_ms) if self.policy_runner is not None else 0.0
            p_cup_xy = [round(self.current_cup_xy[0], 3), round(self.current_cup_xy[1], 3)]
            p_history = list(self.policy_history)
        return {
            "mode": "arm",
            "scene": f"{Path(self.config_name).stem} + Franka",
            "fps": float(self.fps),
            "pos": ee_pos,
            "cup_pos": cup_pos,
            "cmd": [grip, float(playing), float(ep)],
            "joints": q,
            "gripper": grip,
            "gripper_actual": grip_actual,
            "replay_playing": playing,
            "episode": ep,
            "num_episodes": self.num_episodes,
            "message": msg,
            "save_data": False,
            "policy_running": p_running,
            "policy_state": p_state,
            "policy_step": p_step,
            "policy_max_steps": POLICY_MAX_STEPS,
            "policy_active_id": p_active,
            "policies": p_catalog,
            "policy_infer_ms": round(p_infer_ms, 1),
            "cup_xy": p_cup_xy,
            "policy_history": p_history,
        }

    def cleanup(self):
        self.running = False
        with self.lock:
            self.policy_running = False
            self.policy_runner = None
