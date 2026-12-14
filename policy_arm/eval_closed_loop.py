"""Headless closed-loop evaluation for Franka ACT policy with 3-view video recording."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from policy_arm.auto_collect import FIXED_CUP_QUAT_XYZW, sample_cup_xy
from policy_arm.env import ArmSimEnv, H1_CUP_TARGET_XYZ, TABLE_TOP_Z
from policy_arm.runner import ACTPolicyRunner


def make_trio_frame(
    overview_rgb: np.ndarray,
    front_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    hud_left: str,
    hud_right: str = "",
    status_color: tuple[int, int, int] = (235, 245, 255),
) -> np.ndarray:
    """Compose horizontal [overview | front | wrist] RGB frame (960x240) with clean HUD."""
    trio = np.concatenate([overview_rgb, front_rgb, wrist_rgb], axis=1).copy()
    h, w = trio.shape[:2]

    # Top dark translucent bar
    bar_h = 26
    trio[:bar_h] = (trio[:bar_h].astype(np.float32) * 0.35).astype(np.uint8)

    # View labels near bottom-left of each panel
    panel_w = w // 3
    for i, label in enumerate(("Overview", "Front", "Wrist (hand_cam)")):
        x0 = i * panel_w + 8
        cv2.putText(
            trio, label, (x0, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2, cv2.LINE_AA
        )
        cv2.putText(
            trio, label, (x0, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA
        )

    cv2.putText(
        trio, hud_left, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA
    )
    if hud_right:
        (tw, _), _ = cv2.getTextSize(hud_right, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
        cv2.putText(
            trio,
            hud_right,
            (w - tw - 12, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            status_color,
            2,
            cv2.LINE_AA,
        )
    return trio


def write_rgb_video(path: Path, frames_rgb: list[np.ndarray], fps: float = 25.0) -> None:
    if not frames_rgb:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_rgb[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {path}")
    try:
        for rgb in frames_rgb:
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def classify_failure(
    raw_reason: str,
    max_cup_height: float,
    min_dist_xy_h1: float,
    hit_max_steps: bool,
) -> str:
    if raw_reason == "ok":
        return "ok"
    if raw_reason in {"gripper_not_released", "ee_still_holding_cup", "cup_still_moving"}:
        return raw_reason
    if max_cup_height < 0.08:
        return "grasp_missed"
    if min_dist_xy_h1 > 0.08:
        return "dropped_in_transit"
    if raw_reason in {"cup_dropped_below_hook", "cup_off_h1_hook"}:
        return "hook_miss_or_drop"
    return "timeout" if hit_max_steps else raw_reason


def run_eval_episode(
    env: ArmSimEnv,
    runner: ACTPolicyRunner,
    cup_xy: tuple[float, float],
    ep_idx: int,
    total_eps: int,
    max_steps: int = 320,
    record_video: bool = True,
    early_ok_streak: int = 15,
) -> tuple[bool, dict, list[np.ndarray]]:
    env.reset(cup_xy=cup_xy, cup_quat_xyzw=FIXED_CUP_QUAT_XYZW, settle_s=0.18)
    runner.reset()

    cup_init = env.get_cup_pose().tolist()
    frames: list[np.ndarray] = []
    ok_streak = 0
    max_cup_h = 0.0
    min_dist_h1 = 999.0
    max_grip = 0.0
    mode_tag = (
        f"AdaptChunk-{runner.replan_steps}"
        if runner.mode == "adaptive_chunk"
        else (
            f"Hybrid-k{runner.ensemble_k}"
            if runner.mode == "hybrid"
            else ("TE" if runner.mode == "temporal_ensemble" else f"Chunk-{runner.replan_steps}")
        )
    )

    t0 = time.time()
    executed_steps = 0
    hit_max_steps = True

    for step_i in range(max_steps):
        obs = env.get_observation(include_overview=record_video)
        state = env.get_robot_state()
        cup_xyz = env.get_cup_pose()[:3]
        cup_h = float(cup_xyz[2] - TABLE_TOP_Z)
        dist_h1 = float(np.linalg.norm(cup_xyz[:2] - H1_CUP_TARGET_XYZ[:2]))
        max_cup_h = max(max_cup_h, cup_h)
        min_dist_h1 = min(min_dist_h1, dist_h1)
        max_grip = max(max_grip, float(state["gripper"]))

        action = runner.act(
            obs["front"], obs["wrist"], state["qpos"], state["gripper"], ee_pose=state["ee_pose"]
        )
        env.step(action, slew_rate_q=3.5, slew_rate_grip=2.5, compliant_gripper=False)
        executed_steps = step_i + 1

        if record_video:
            hud_l = (
                f"Ep {ep_idx:02d}/{total_eps:02d} | Step {executed_steps:03d}/{max_steps} | "
                f"{mode_tag} | CupH={cup_h:+.2f}m | dH1={dist_h1:.2f}m | Grip={state['gripper']:.2f}"
            )
            frames.append(make_trio_frame(obs["overview"], obs["front"], obs["wrist"], hud_l))

        # Check early completion after arm has had time to hang & release
        if executed_steps >= 80:
            step_ok, _ = env.check_success(require_released=True, extra_settle_s=0.0)
            if step_ok:
                ok_streak += 1
                if ok_streak >= early_ok_streak:
                    hit_max_steps = False
                    break
            else:
                ok_streak = 0

    # Authoritative final stability check with 0.90s extra real physics settle
    ok, info = env.check_success(require_released=True, extra_settle_s=0.90)
    category = classify_failure(info["reason"], max_cup_h, min_dist_h1, hit_max_steps)

    if record_video:
        final_obs = env.get_observation(include_overview=True)
        banner = "SUCCESS" if ok else f"FAIL: {category}"
        color = (74, 222, 128) if ok else (248, 113, 113)
        hud_l = (
            f"Ep {ep_idx:02d}/{total_eps:02d} | Final ({executed_steps} steps, "
            f"{executed_steps / env.control_hz:.1f}s) | {mode_tag}"
        )
        end_frame = make_trio_frame(
            final_obs["overview"], final_obs["front"], final_obs["wrist"], hud_l, banner, color
        )
        for _ in range(18):
            frames.append(end_frame)

    record = {
        "episode": ep_idx,
        "success": bool(ok),
        "category": category,
        "raw_reason": info["reason"],
        "steps": executed_steps,
        "sim_duration_s": round(executed_steps / env.control_hz, 2),
        "wall_time_s": round(time.time() - t0, 2),
        "cup_init_xy": [round(cup_xy[0], 4), round(cup_xy[1], 4)],
        "cup_init_xyz": [round(v, 4) for v in cup_init[:3]],
        "max_cup_height_m": round(max_cup_h, 4),
        "min_dist_xy_h1_m": round(min_dist_h1, 4),
        "max_gripper_actual": round(max_grip, 4),
        "final_cup_xyz": [round(v, 4) for v in info["cup_xyz"]],
        "final_height_above_table_m": info["height_above_table_m"],
        "final_dist_xy_h1_m": info["dist_xy_h1_m"],
        "final_cup_lin_speed_mps": info["cup_lin_speed_mps"],
        "final_gripper_actual": info["gripper_actual"],
    }
    return ok, record, frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop evaluation for Franka ACT policy")
    parser.add_argument("--config", type=str, default="configs/go2_lab_b0.json")
    parser.add_argument("--ckpt", type=str, default="checkpoints/arm_lab_b0/best.pt")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--out_dir", type=str, default="eval_results/arm_lab_b0")
    parser.add_argument(
        "--mode",
        choices=["chunk", "adaptive_chunk", "temporal_ensemble", "hybrid"],
        default="chunk",
    )
    parser.add_argument("--replan_steps", type=int, default=8)
    parser.add_argument("--ensemble_k", type=float, default=0.01)
    parser.add_argument("--gripper_binarize", action="store_true")
    parser.add_argument("--max_steps", type=int, default=320)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--control_hz", type=float, default=25.0)
    parser.add_argument("--max_videos", type=int, default=8, help="Max individual episode videos to save")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    videos_dir = out_dir / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    videos_dir.mkdir(parents=True, exist_ok=True)

    t_init = time.time()
    env = ArmSimEnv(
        config_name=args.config,
        render_width=args.width,
        render_height=args.height,
        control_hz=args.control_hz,
        enable_render=True,
    )
    runner = ACTPolicyRunner(
        ckpt_path=args.ckpt,
        mode=args.mode,
        replan_steps=args.replan_steps,
        ensemble_k=args.ensemble_k,
        gripper_binarize=args.gripper_binarize,
    )
    print(
        f"[eval_init] config={args.config} ckpt={args.ckpt} mode={args.mode} "
        f"(replan={args.replan_steps}, k={args.ensemble_k}) episodes={args.episodes} "
        f"seed={args.seed} init={time.time() - t_init:.1f}s",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    records: list[dict] = []
    reel_frames: list[np.ndarray] = []
    saved_videos = 0
    reel_success_count = 0
    reel_fail_count = 0

    t_eval_start = time.time()
    for ep_idx in range(1, args.episodes + 1):
        cup_xy = sample_cup_xy(rng)
        record_this = (saved_videos < args.max_videos) or (reel_success_count < 3) or (reel_fail_count < 2)
        ok, rec, frames = run_eval_episode(
            env=env,
            runner=runner,
            cup_xy=cup_xy,
            ep_idx=ep_idx,
            total_eps=args.episodes,
            max_steps=args.max_steps,
            record_video=record_this,
        )
        records.append(rec)

        if record_this and frames:
            tag = "ok" if ok else f"fail_{rec['category']}"
            if saved_videos < args.max_videos:
                vp = videos_dir / f"eval_{ep_idx:02d}_{tag}.mp4"
                write_rgb_video(vp, frames, fps=args.control_hz)
                rec["video"] = f"videos/{vp.name}"
                saved_videos += 1
            if ok and reel_success_count < 3:
                reel_frames.extend(frames)
                reel_success_count += 1
            elif (not ok) and reel_fail_count < 2:
                reel_frames.extend(frames)
                reel_fail_count += 1

        n_ok_so_far = sum(1 for r in records if r["success"])
        print(
            f"[ep {ep_idx:02d}/{args.episodes:02d}] {'SUCCESS' if ok else 'FAIL   '} "
            f"| cat={rec['category']:<20s} | init=({cup_xy[0]:.3f},{cup_xy[1]:+.3f}) "
            f"| steps={rec['steps']:3d} ({rec['sim_duration_s']:4.1f}s) "
            f"| maxH={rec['max_cup_height_m']:.2f}m minH1={rec['min_dist_xy_h1_m']:.2f}m "
            f"| SR={n_ok_so_far}/{ep_idx} ({100.0 * n_ok_so_far / ep_idx:.1f}%) "
            f"| wall={rec['wall_time_s']:.1f}s",
            flush=True,
        )

    if reel_frames:
        write_rgb_video(out_dir / "demo_closed_loop.mp4", reel_frames, fps=args.control_hz)

    n_ok = sum(1 for r in records if r["success"])
    succ_steps = [r["steps"] for r in records if r["success"]]
    succ_durs = [r["sim_duration_s"] for r in records if r["success"]]
    all_steps = [r["steps"] for r in records]
    cat_counts = dict(Counter(r["category"] for r in records))

    summary = {
        "config": args.config,
        "ckpt": str(args.ckpt),
        "mode": args.mode,
        "replan_steps": int(args.replan_steps),
        "ensemble_k": float(args.ensemble_k),
        "seed": int(args.seed),
        "control_hz": float(args.control_hz),
        "max_steps": int(args.max_steps),
        "num_episodes": len(records),
        "num_success": n_ok,
        "success_rate_pct": round(100.0 * n_ok / max(1, len(records)), 2),
        "mean_steps_all": round(float(np.mean(all_steps)), 2),
        "mean_steps_success": round(float(np.mean(succ_steps)), 2) if succ_steps else None,
        "mean_sim_duration_s_success": round(float(np.mean(succ_durs)), 2) if succ_durs else None,
        "mean_infer_ms": round(runner.mean_infer_ms, 2),
        "total_eval_wall_s": round(time.time() - t_eval_start, 2),
        "category_breakdown": cat_counts,
        "demo_video": "demo_closed_loop.mp4" if reel_frames else None,
        "episodes": records,
    }
    (out_dir / "eval_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"EVAL_COMPLETE | SR={n_ok}/{len(records)} ({summary['success_rate_pct']:.1f}%) "
        f"| mean_steps_ok={summary['mean_steps_success']} | mean_infer={summary['mean_infer_ms']:.2f}ms "
        f"| breakdown={cat_counts} | out_dir={out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
