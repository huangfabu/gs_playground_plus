"""Physically verify the 16 upstream replay trajectories under real MotrixSim physics,
and optionally render synchronized front + wrist 3DGS videos for passing episodes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from policy_arm.env import ArmSimEnv, DEFAULT_PROMPT, GRIPPER_GRASP_TARGET, load_normalized_replay
from policy_arm.recorder import EpisodeRecorder, validate_dataset_dir


def load_replay_episode(replay_dir: Path, ep_idx: int) -> tuple[np.ndarray, np.ndarray]:
    npz_path = replay_dir / "replay" / f"ep_{ep_idx:05d}.npz"
    jsonl_path = replay_dir / f"episode_{ep_idx:05d}.jsonl"
    dof_traj = load_normalized_replay(npz_path)  # (T, 20)

    grip_cmds = dof_traj[:, 7].astype(np.float64).copy()
    if jsonl_path.exists():
        with jsonl_path.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if len(rows) == len(dof_traj):
            grip_cmds = np.array(
                [0.80 if float(r["gripper"][0]) > 0.4 else 0.0 for r in rows],
                dtype=np.float64,
            )
    return dof_traj, grip_cmds


def infer_phase(t: int, T: int, grip_cmd: float, ee_z: float) -> str:
    if grip_cmd < 0.2 and t < T // 2:
        return "approach"
    if grip_cmd >= 0.4 and ee_z < 1.22:
        return "grasp"
    if grip_cmd >= 0.4:
        return "transport_hang"
    return "release_retreat"


def run_one_episode(
    env: ArmSimEnv,
    replay_dir: Path,
    ep_idx: int,
    record: bool,
    stride: int = 1,
) -> tuple[bool, dict, EpisodeRecorder | None]:
    dof_traj, grip_cmds = load_replay_episode(replay_dir, ep_idx)
    T = len(dof_traj)
    env.reset(home_dof=dof_traj[0], settle_s=0.12)
    cup_init = env.get_cup_pose().tolist()

    recorder = EpisodeRecorder(fps=env.control_hz) if record else None

    # Drive real physics step-by-step using target joint angles + gripper command from the next waypoint
    step_indices = list(range(0, T - 1, max(1, int(stride))))
    if step_indices[-1] != T - 1:
        step_indices.append(T - 1)

    for step_i, t in enumerate(step_indices):
        nxt = min(T - 1, t + max(1, int(stride)))
        action = np.r_[dof_traj[nxt, :7].astype(np.float64), grip_cmds[nxt]]
        state = env.get_robot_state()
        cup_pose = env.get_cup_pose()
        phase = infer_phase(t, T, float(action[7]), float(state["ee_pose"][2]))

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

        # Smooth grip force with direct joint PD tracking
        env.step(
            action,
            slew_rate_q=0.0,
            slew_rate_grip=2.5,
            compliant_gripper=False,
        )

    # Extra 0.4s real physics settle after trajectory ends to verify cup truly stays hung
    ok, info = env.check_success(require_released=True, extra_settle_s=0.40)
    if recorder is not None and ok and len(recorder.rows) > 0:
        recorder.rows[-1]["is_success"] = True

    info["replay_idx"] = ep_idx
    info["cup_init_xyz"] = [round(v, 4) for v in cup_init[:3]]
    info["num_recorded_steps"] = len(recorder) if recorder is not None else len(step_indices)
    return ok, info, recorder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/go2_lab_b0.json")
    parser.add_argument("--replay_dir", type=Path, default=ROOT / "demo/live_demo/replay_data_16")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "data/arm_datasets/lab_b0")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--control_hz", type=float, default=30.0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--verify_only", action="store_true", help="Physics check only (no 3DGS rendering or video saving)")
    parser.add_argument("--episodes", type=int, nargs="*", default=None, help="Specific episode indices to test (default all 16)")
    args = parser.parse_args()

    t0 = time.time()
    env = ArmSimEnv(
        config_name=args.config,
        render_width=args.width,
        render_height=args.height,
        control_hz=args.control_hz,
        enable_render=not args.verify_only,
    )
    print(f"Env initialized in {time.time() - t0:.1f}s (render={not args.verify_only}, hz={args.control_hz})", flush=True)

    npz_files = sorted((args.replay_dir / "replay").glob("ep_*.npz"))
    indices = args.episodes if args.episodes is not None else list(range(len(npz_files)))

    results = []
    saved_count = 0
    for ep_idx in indices:
        ep_t0 = time.time()
        ok, info, rec = run_one_episode(
            env,
            args.replay_dir,
            ep_idx,
            record=not args.verify_only,
            stride=args.stride,
        )
        info["elapsed_s"] = round(time.time() - ep_t0, 2)
        if ok and not args.verify_only and rec is not None:
            meta = rec.save(args.out_dir, saved_count)
            info["saved_as"] = meta["episode_id"]
            saved_count += 1
        results.append(info)
        status = "PASS" if ok else f"FAIL ({info['reason']})"
        print(
            f"[ep {ep_idx:02d}] {status} | cup_end={np.round(info['cup_xyz'], 3)} "
            f"| h_table={info['height_above_table_m']:.3f}m | dist_h1={info['dist_xy_h1_m']:.3f}m "
            f"| v={info['cup_lin_speed_mps']:.3f} | {info['elapsed_s']}s",
            flush=True,
        )

    n_pass = sum(1 for r in results if r["success"])
    print(f"\nSUMMARY: {n_pass}/{len(results)} passed real physics verification.", flush=True)

    report_dir = args.out_dir if not args.verify_only else (ROOT / "validation/arm_replay_verify")
    report_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "config": args.config,
        "control_hz": args.control_hz,
        "verify_only": args.verify_only,
        "total": len(results),
        "passed": n_pass,
        "results": results,
    }
    (report_dir / "replay_verify_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if not args.verify_only and saved_count > 0:
        val = validate_dataset_dir(args.out_dir)
        print("DATASET_CHECK:", json.dumps(val, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
