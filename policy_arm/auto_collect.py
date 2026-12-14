"""Privileged closed-loop scripted expert for automated Franka cup-hanging data collection.

Uses simulator-internal cup & H1 hook poses during collection to execute a 7-stage
finite state machine under real MotrixSim physics (`mstep`), while recording purely
visual observations (`front` + `hand_cam` 3DGS RGB) and robot state/actions for
end-to-end visuomotor policy training.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from policy_arm.env import (
    ArmSimEnv,
    DEFAULT_PROMPT,
    GRIPPER_GRASP_TARGET,
    SCENE_Z_OFFSET,
)
from policy_arm.recorder import EpisodeRecorder, validate_dataset_dir


# Fixed cup initial orientation (cup_yaw = -90 deg -> grasp_site faces -Y cleanly, matching H1 entry)
FIXED_CUP_YAW_DEG = -90.0
FIXED_CUP_QUAT_XYZW = Rotation.from_euler("z", FIXED_CUP_YAW_DEG, degrees=True).as_quat()

# Safe randomized cup initial XY range on the tabletop (inside XML 'range' and verified reachable)
CUP_X_RANGE = (0.35, 0.50)
CUP_Y_RANGE = (-0.12, 0.04)

# Calibrated grasp & H1 hook geometry (derived from verified replay episodes ep 01 / 08 / 13)
GRASP_Z_OFFSET = 0.166  # robotiq_base height above bottle_grasp_site during grasp
PRE_GRASP_CLEARANCE = 0.12
LIFT_EE_Z = 1.383
PRE_HANG_EE_XYZ = np.array([0.458, 0.111, 1.383], dtype=np.float64)
AT_HOOK_CUP_XYZ = np.array([0.474, 0.177, 1.212], dtype=np.float64)
AT_HOOK_EE_NOMINAL = np.array([0.459, 0.163, 1.383], dtype=np.float64)
RETREAT_EE_XYZ = np.array([0.337, 0.091, 1.338], dtype=np.float64)
HANG_YAW_RAD = np.deg2rad(89.5)


def wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


class HangCupExpert:
    """7-stage closed-loop state machine using privileged cup/hook poses."""

    def __init__(self, env: ArmSimEnv, pre_hang_jitter_m: float = 0.0, crisp_release: bool = False):
        self.env = env
        self.pre_hang_jitter_m = float(pre_hang_jitter_m)
        self.crisp_release = bool(crisp_release)
        self.phase = "pre_grasp"
        self.phase_steps = 0
        self.grasp_yaw = np.deg2rad(90.0)
        self.grasp_xy = np.zeros(2, dtype=np.float64)
        self.grasp_z = 1.105
        self.ee_minus_cup = np.array([-0.014, -0.024, 0.170], dtype=np.float64)
        self.pre_hang_ee = PRE_HANG_EE_XYZ.copy()
        self.at_hook_ee = AT_HOOK_EE_NOMINAL.copy()

    def reset(self, rng: np.random.Generator | None = None) -> None:
        self.phase = "pre_grasp"
        self.phase_steps = 0
        gs = self.env.get_grasp_site_pose()
        cup = self.env.get_cup_pose()
        cup_yaw = float(Rotation.from_quat(cup[3:]).as_euler("xyz")[2])
        self.grasp_yaw = wrap_angle(cup_yaw + np.pi)
        self.grasp_xy = gs[:2].copy()
        self.grasp_z = float(gs[2]) + GRASP_Z_OFFSET
        self.pre_hang_ee = PRE_HANG_EE_XYZ.copy()
        if self.pre_hang_jitter_m > 0.0 and rng is not None:
            j = self.pre_hang_jitter_m
            delta = np.array(
                [rng.uniform(-j, j), rng.uniform(-j, j), rng.uniform(-0.6 * j, 0.6 * j)],
                dtype=np.float64,
            )
            self.pre_hang_ee = PRE_HANG_EE_XYZ + delta
        self.at_hook_ee = AT_HOOK_EE_NOMINAL.copy()

    def _ee_dist_and_yaw_err(self, target_xyz: np.ndarray, target_yaw: float) -> tuple[float, float]:
        ee = self.env.get_robot_state()["ee_pose"]
        dist = float(np.linalg.norm(ee[:3] - target_xyz))
        cur_yaw = float(Rotation.from_quat(ee[3:]).as_euler("xyz")[2])
        yaw_err = abs(wrap_angle(target_yaw - cur_yaw))
        return dist, yaw_err

    def next_action(self) -> tuple[np.ndarray, str, bool]:
        """Return (action_8d, phase_name, done)."""
        self.phase_steps += 1
        phase = self.phase

        if phase == "pre_grasp":
            # Re-read grasp site live while cup is stationary on table
            gs = self.env.get_grasp_site_pose()
            self.grasp_xy = gs[:2].copy()
            self.grasp_z = float(gs[2]) + GRASP_Z_OFFSET
            target_xyz = np.array([self.grasp_xy[0], self.grasp_xy[1], self.grasp_z + PRE_GRASP_CLEARANCE])
            q_next = self.env.solve_ik_step(target_xyz, target_yaw=self.grasp_yaw, max_step_xyz=0.010, max_step_yaw=0.08)
            dist, yaw_err = self._ee_dist_and_yaw_err(target_xyz, self.grasp_yaw)
            if (dist < 0.008 and yaw_err < 0.04) or self.phase_steps >= 65:
                self.phase = "descend"
                self.phase_steps = 0
            return np.r_[q_next, 0.0], phase, False

        if phase == "descend":
            target_xyz = np.array([self.grasp_xy[0], self.grasp_xy[1], self.grasp_z])
            q_next = self.env.solve_ik_step(target_xyz, target_yaw=self.grasp_yaw, max_step_xyz=0.006, max_step_yaw=0.05)
            dist, _ = self._ee_dist_and_yaw_err(target_xyz, self.grasp_yaw)
            if dist < 0.006 or self.phase_steps >= 45:
                self.phase = "grasp"
                self.phase_steps = 0
            return np.r_[q_next, 0.0], phase, False

        if phase == "grasp":
            target_xyz = np.array([self.grasp_xy[0], self.grasp_xy[1], self.grasp_z])
            q_next = self.env.solve_ik_step(target_xyz, target_yaw=self.grasp_yaw, max_step_xyz=0.003, max_step_yaw=0.03)
            if self.phase_steps >= 18:
                self.phase = "lift"
                self.phase_steps = 0
            return np.r_[q_next, 0.80], phase, False

        if phase == "lift":
            target_xyz = np.array([self.grasp_xy[0], self.grasp_xy[1], LIFT_EE_Z])
            q_next = self.env.solve_ik_step(target_xyz, target_yaw=self.grasp_yaw, max_step_xyz=0.008, max_step_yaw=0.05)
            dist, _ = self._ee_dist_and_yaw_err(target_xyz, self.grasp_yaw)
            if dist < 0.010 or self.phase_steps >= 60:
                self.phase = "pre_hang"
                self.phase_steps = 0
            return np.r_[q_next, 0.80], phase, False

        if phase == "pre_hang":
            target_xyz = self.pre_hang_ee.copy()
            q_next = self.env.solve_ik_step(target_xyz, target_yaw=HANG_YAW_RAD, max_step_xyz=0.008, max_step_yaw=0.06)
            dist, yaw_err = self._ee_dist_and_yaw_err(target_xyz, HANG_YAW_RAD)
            if (dist < 0.008 and yaw_err < 0.04) or self.phase_steps >= 75:
                # Measure live grasped cup offset right before sliding onto H1 peg!
                ee_now = self.env.get_robot_state()["ee_pose"][:3]
                cup_now = self.env.get_cup_pose()[:3]
                self.ee_minus_cup = ee_now - cup_now
                # In crisp_release mode, add +8mm deeper Y insertion to avoid peg-tip slipping (100% non-drop sweet spot)
                depth_boost = np.array([0.0, 0.008, 0.0], dtype=np.float64) if self.crisp_release else np.zeros(3)
                target_cup = AT_HOOK_CUP_XYZ + depth_boost
                nominal_ee = AT_HOOK_EE_NOMINAL + depth_boost
                # Compute closed-loop compensated EE target so cup hits target_cup cleanly
                comp_ee = target_cup + self.ee_minus_cup
                # Clamp compensation within ±2.5cm of nominal to stay collision-safe
                comp_ee = np.clip(comp_ee, nominal_ee - 0.025, nominal_ee + 0.025)
                self.at_hook_ee = comp_ee
                self.phase = "insert_hook"
                self.phase_steps = 0
            return np.r_[q_next, 0.80], phase, False

        if phase == "insert_hook":
            target_xyz = self.at_hook_ee.copy()
            q_next = self.env.solve_ik_step(target_xyz, target_yaw=HANG_YAW_RAD, max_step_xyz=0.0045, max_step_yaw=0.03)
            dist, _ = self._ee_dist_and_yaw_err(target_xyz, HANG_YAW_RAD)
            done_dist = 0.012 if self.crisp_release else 0.006
            max_insert_steps = 22 if self.crisp_release else 45
            if dist < done_dist or self.phase_steps >= max_insert_steps:
                self.phase = "release"
                self.phase_steps = 0
            return np.r_[q_next, 0.80], phase, False

        if phase == "release":
            target_xyz = self.at_hook_ee.copy()
            q_next = self.env.solve_ik_step(target_xyz, target_yaw=HANG_YAW_RAD, max_step_xyz=0.002, max_step_yaw=0.02)
            rel_steps = 12 if self.crisp_release else 16
            if self.phase_steps >= rel_steps:
                self.phase = "retreat"
                self.phase_steps = 0
            return np.r_[q_next, 0.0], phase, False

        # phase == "retreat"
        target_xyz = RETREAT_EE_XYZ.copy()
        q_next = self.env.solve_ik_step(target_xyz, target_yaw=HANG_YAW_RAD, max_step_xyz=0.008, max_step_yaw=0.05)
        dist, _ = self._ee_dist_and_yaw_err(target_xyz, HANG_YAW_RAD)
        done = (dist < 0.015 and self.phase_steps >= 10) or self.phase_steps >= 45
        return np.r_[q_next, 0.0], "retreat", done


def sample_cup_xy(rng: np.random.Generator) -> tuple[float, float]:
    """Sample cup XY inside safe reachable tabletop zone, clear of rack at (0.50, 0.234)."""
    for _ in range(100):
        x = float(rng.uniform(*CUP_X_RANGE))
        y = float(rng.uniform(*CUP_Y_RANGE))
        if np.hypot(x - 0.50, y - 0.234) > 0.16:
            return x, y
    return 0.42, -0.04


def collect_one_episode(
    env: ArmSimEnv,
    expert: HangCupExpert,
    cup_xy: tuple[float, float],
    record: bool,
    max_steps: int = 420,
    rng: np.random.Generator | None = None,
) -> tuple[bool, dict, EpisodeRecorder | None]:
    env.reset(cup_xy=cup_xy, cup_quat_xyzw=FIXED_CUP_QUAT_XYZW, settle_s=0.18)
    expert.reset(rng=rng)
    cup_init = env.get_cup_pose().tolist()
    recorder = EpisodeRecorder(fps=env.control_hz) if record else None

    for step_i in range(max_steps):
        action, phase, done = expert.next_action()
        state = env.get_robot_state()
        cup_pose = env.get_cup_pose()

        if recorder is not None:
            obs = env.get_observation(include_overview=False)
            recorder.add_step(
                step=step_i,
                timestamp=env.sim_time,
                front_rgb=obs["front"],
                wrist_rgb=obs["wrist"],
                qpos=state["qpos"],
                gripper=state["gripper"],
                ee_pose=state["ee_pose"],
                action=action,
                cup_pose=cup_pose,
                prompt=DEFAULT_PROMPT,
                phase=phase,
                is_success=False,
            )

        env.step(action, slew_rate_q=3.5, slew_rate_grip=2.5, compliant_gripper=False)
        if done:
            break

    ok, info = env.check_success(require_released=True, extra_settle_s=0.90)
    if recorder is not None and ok and len(recorder.rows) > 0:
        recorder.rows[-1]["is_success"] = True

    info["cup_init_xy"] = [round(cup_xy[0], 4), round(cup_xy[1], 4)]
    info["cup_init_xyz"] = [round(v, 4) for v in cup_init[:3]]
    info["num_steps"] = len(recorder) if recorder is not None else (step_i + 1)
    info["final_phase"] = expert.phase
    return ok, info, recorder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/go2_lab_b0.json")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "data/arm_datasets/lab_b0")
    parser.add_argument("--target_episodes", type=int, default=50)
    parser.add_argument("--max_attempts", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--control_hz", type=float, default=25.0)
    parser.add_argument("--physics_only", action="store_true", help="Test expert success rate without 3DGS rendering")
    parser.add_argument("--start_index", type=int, default=0, help="Starting episode index when appending")
    parser.add_argument(
        "--pre_hang_jitter_m",
        type=float,
        default=0.0,
        help="Random XYZ jitter (m) at pre_hang to collect corrective hook-insertion demos",
    )
    parser.add_argument(
        "--crisp_release",
        action="store_true",
        help="Avoid long idle stalling in insert_hook before releasing gripper",
    )
    args = parser.parse_args()

    t0 = time.time()
    env = ArmSimEnv(
        config_name=args.config,
        render_width=args.width,
        render_height=args.height,
        control_hz=args.control_hz,
        enable_render=not args.physics_only,
    )
    expert = HangCupExpert(
        env,
        pre_hang_jitter_m=args.pre_hang_jitter_m,
        crisp_release=args.crisp_release,
    )
    print(
        f"Env initialized in {time.time() - t0:.1f}s (render={not args.physics_only}, "
        f"hz={args.control_hz}, pre_hang_jitter_m={args.pre_hang_jitter_m})",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    success_logs = []
    failure_logs = []
    saved_idx = args.start_index

    for attempt in range(1, args.max_attempts + 1):
        if len(success_logs) >= args.target_episodes:
            break
        cup_xy = sample_cup_xy(rng)
        ep_t0 = time.time()
        ok, info, rec = collect_one_episode(env, expert, cup_xy, record=not args.physics_only, rng=rng)
        info["attempt"] = attempt
        info["elapsed_s"] = round(time.time() - ep_t0, 2)

        if ok:
            if not args.physics_only and rec is not None:
                meta = rec.save(args.out_dir, saved_idx)
                info["episode_id"] = meta["episode_id"]
                saved_idx += 1
            success_logs.append(info)
            tag = f"PASS ({len(success_logs)}/{args.target_episodes})"
        else:
            failure_logs.append(info)
            tag = f"FAIL ({info['reason']})"

        print(
            f"[try {attempt:02d}] {tag} | init_xy={info['cup_init_xy']} -> cup_end={np.round(info['cup_xyz'], 3)} "
            f"| h={info['height_above_table_m']:.3f}m | d_h1={info['dist_xy_h1_m']:.3f}m "
            f"| steps={info['num_steps']} | {info['elapsed_s']}s",
            flush=True,
        )

    total_tries = len(success_logs) + len(failure_logs)
    sr = (100.0 * len(success_logs) / max(1, total_tries))
    print(f"\nCOLLECTION DONE: {len(success_logs)}/{total_tries} succeeded ({sr:.1f}%).", flush=True)

    meta_dir = args.out_dir if not args.physics_only else (ROOT / "validation/arm_auto_collect_test")
    meta_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "config": args.config,
        "target_hook_id": "H1",
        "control_hz": args.control_hz,
        "resolution": [args.width, args.height],
        "cup_x_range": list(CUP_X_RANGE),
        "cup_y_range": list(CUP_Y_RANGE),
        "cup_yaw_deg": FIXED_CUP_YAW_DEG,
        "attempts": total_tries,
        "succeeded": len(success_logs),
        "failed": len(failure_logs),
        "success_rate_pct": round(sr, 2),
        "successes": success_logs,
        "failures": failure_logs,
    }
    meta_name = f"dataset_meta_batch_{args.start_index:05d}.json" if args.start_index > 0 else "dataset_meta.json"
    summary["pre_hang_jitter_m"] = float(args.pre_hang_jitter_m)
    summary["seed"] = int(args.seed)
    summary["start_index"] = int(args.start_index)
    (meta_dir / meta_name).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if not args.physics_only and len(success_logs) > 0:
        val = validate_dataset_dir(args.out_dir)
        print("DATASET_VALIDATION:", json.dumps(val, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
