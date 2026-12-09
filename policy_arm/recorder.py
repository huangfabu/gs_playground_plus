"""Episode recorder and dataset validator for policy_arm visuomotor datasets."""
from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np


class EpisodeRecorder:
    """Buffers one episode in RAM and writes aligned JSONL + front/wrist MP4 on commit."""

    def __init__(self, fps: float = 25.0):
        self.fps = float(fps)
        self.rows: list[dict] = []
        self.front_frames: list[np.ndarray] = []
        self.wrist_frames: list[np.ndarray] = []

    def add_step(
        self,
        *,
        step: int,
        timestamp: float,
        front_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        qpos: np.ndarray,
        gripper: float,
        ee_pose: np.ndarray,
        action: np.ndarray,
        cup_pose: np.ndarray,
        prompt: str,
        phase: str,
        is_success: bool,
        target_hook_id: str = "H1",
    ) -> None:
        idx = len(self.rows)
        self.front_frames.append(np.asarray(front_rgb, dtype=np.uint8).copy())
        self.wrist_frames.append(np.asarray(wrist_rgb, dtype=np.uint8).copy())
        self.rows.append(
            {
                "step": int(step),
                "timestamp": round(float(timestamp), 4),
                "front_image_index": idx,
                "wrist_image_index": idx,
                "qpos": [float(x) for x in qpos],
                "gripper": float(gripper),
                "ee_pose": [float(x) for x in ee_pose],
                "action": [float(x) for x in action],
                "ctrl": [float(x) for x in action],  # alias for compatibility
                "cup_pose": [float(x) for x in cup_pose],
                "target_hook_id": str(target_hook_id),
                "phase": str(phase),
                "is_success": bool(is_success),
                "prompt": str(prompt),
            }
        )

    def __len__(self) -> int:
        return len(self.rows)

    @staticmethod
    def _write_mp4(path: Path, frames_rgb: list[np.ndarray], fps: float) -> None:
        if not frames_rgb:
            raise ValueError(f"No frames to write to {path}")
        h, w = frames_rgb[0].shape[:2]
        path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(path), fourcc, float(fps), (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter for {path}")
        try:
            for rgb in frames_rgb:
                writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()

    def save(self, out_dir: Path, episode_idx: int) -> dict:
        out_dir = Path(out_dir)
        videos_dir = out_dir / "videos"
        out_dir.mkdir(parents=True, exist_ok=True)
        videos_dir.mkdir(parents=True, exist_ok=True)

        ep_name = f"episode_{episode_idx:05d}"
        jsonl_path = out_dir / f"{ep_name}.jsonl"
        front_path = videos_dir / f"{ep_name}_front.mp4"
        wrist_path = videos_dir / f"{ep_name}_wrist.mp4"

        self._write_mp4(front_path, self.front_frames, self.fps)
        self._write_mp4(wrist_path, self.wrist_frames, self.fps)

        with jsonl_path.open("w", encoding="utf-8") as f:
            for row in self.rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        h, w = self.front_frames[0].shape[:2]
        return {
            "episode_id": ep_name,
            "num_steps": len(self.rows),
            "resolution": [w, h],
            "fps": self.fps,
            "jsonl": jsonl_path.name,
            "front_video": f"videos/{front_path.name}",
            "wrist_video": f"videos/{wrist_path.name}",
        }


def validate_dataset_dir(data_dir: Path) -> dict:
    """Verify strict 1-to-1 frame/step alignment, finite values, and readable videos."""
    data_dir = Path(data_dir)
    jsonls = sorted(data_dir.glob("episode_*.jsonl"))
    errors: list[str] = []
    ep_summaries = []
    total_steps = 0

    for jp in jsonls:
        stem = jp.stem
        front_p = data_dir / "videos" / f"{stem}_front.mp4"
        wrist_p = data_dir / "videos" / f"{stem}_wrist.mp4"
        if not front_p.exists() or not wrist_p.exists():
            errors.append(f"{stem}: missing video(s)")
            continue
        with jp.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        n_rows = len(rows)

        cap_f = cv2.VideoCapture(str(front_p))
        cap_w = cv2.VideoCapture(str(wrist_p))
        n_f = int(cap_f.get(cv2.CAP_PROP_FRAME_COUNT))
        n_w = int(cap_w.get(cv2.CAP_PROP_FRAME_COUNT))
        cap_f.release()
        cap_w.release()

        if n_rows == 0 or n_rows != n_f or n_rows != n_w:
            errors.append(f"{stem}: mismatch rows={n_rows}, front={n_f}, wrist={n_w}")
            continue

        arr_q = np.array([r["qpos"] for r in rows], dtype=np.float64)
        arr_a = np.array([r["action"] for r in rows], dtype=np.float64)
        if not (np.isfinite(arr_q).all() and np.isfinite(arr_a).all()):
            errors.append(f"{stem}: NaN/Inf in qpos or action")
            continue

        total_steps += n_rows
        ep_summaries.append({"episode": stem, "steps": n_rows, "cup_init": rows[0]["cup_pose"][:3]})

    return {
        "data_dir": str(data_dir),
        "num_episodes": len(ep_summaries),
        "total_steps": total_steps,
        "valid": len(errors) == 0 and len(ep_summaries) > 0,
        "errors": errors,
    }
