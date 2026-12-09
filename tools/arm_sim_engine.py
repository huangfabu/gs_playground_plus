"""Interactive Franka Panda + Robotiq 3DGS manipulation engine inside the reconstructed lab.

Supports:
  1. Real-time Cartesian end-effector teleoperation (Damped Least-Squares IK + MotrixSim physics)
  2. Force-limited compliant gripper closing & table-height floor guard to reduce mesh penetration
  3. Direct 7-DOF joint + gripper slider control
  4. 16-episode pre-recorded cup-hanging trajectory replay (ep #0..#15)
  5. 3 synchronized 3DGS camera views (Task front, Wrist hand_cam, Laboratory overview)
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo/navigation"))
sys.path.insert(0, str(ROOT / "demo/live_demo"))

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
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
        self.message = "机械臂就绪（WASD/QE 移动末端，F 抓放）"
        self.running = True

        self._reset_arm_unlocked()

    def _reset_arm_unlocked(self):
        self.data.reset(self.model)
        self.data.set_dof_pos(self.home_dof, self.model)
        self.target_q = self.home_dof[:7].copy().astype(np.float64)
        self.cmd_q = self.target_q.copy()
        self.gripper = 0.0
        self.gripper_cmd = 0.0
        self.replay_playing = False
        self.replay_frame = 0
        self.data.actuator_ctrls = np.r_[self.cmd_q, self.gripper_cmd].astype(np.float32)
        self.model.forward_kinematic(self.data)
        settle_steps = max(25, round(0.15 / self.model.options.timestep))
        for _ in range(settle_steps):
            self.data.actuator_ctrls = np.r_[self.cmd_q, self.gripper_cmd].astype(np.float32)
            mstep(self.model, self.data)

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
                self.gripper = GRIPPER_GRASP_TARGET if self.gripper < 0.4 else GRIPPER_MIN
                self.message = "夹爪闭合（柔顺抓取）" if self.gripper > 0.4 else "夹爪张开（释放）"
            elif action == "toggle_replay":
                self.replay_playing = not self.replay_playing
                if self.replay_playing:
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

    def set_joints(self, joints: list[float] | None = None, gripper: float | None = None):
        with self.lock:
            self.replay_playing = False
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
        last_t = time.perf_counter()

        while self.running:
            t0 = time.perf_counter()
            dt = min(t0 - last_t, 0.08)
            last_t = t0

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
                    self._step_cartesian_ik(np.array([dx, dy, dz], dtype=np.float64), dyaw)

                if self.replay_playing:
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
                frame_rgb = self._to_u8(rgbs[0])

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
        }

    def cleanup(self):
        self.running = False
