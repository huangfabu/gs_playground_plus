"""Online closed-loop ACT policy runner supporting chunking and temporal ensembling."""
from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / ".runtime-cache/torch_hub"))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from policy_arm.env import GRIPPER_MAX, GRIPPER_MIN, JOINT_HI, JOINT_LO
from policy_arm.model import ACTPolicy


class ACTPolicyRunner:
    """Loads a trained ACT checkpoint and produces safe 8-D actions online."""

    def __init__(
        self,
        ckpt_path: Path | str,
        device: str | torch.device | None = None,
        mode: str = "chunk",
        replan_steps: int = 8,
        ensemble_k: float = 0.01,
        use_amp: bool = True,
    ):
        self.ckpt_path = Path(ckpt_path)
        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.ckpt_path}")

        if mode not in {"chunk", "temporal_ensemble"}:
            raise ValueError(f"Unsupported mode {mode!r}; expected 'chunk' or 'temporal_ensemble'")

        self.mode = mode
        self.replan_steps = max(1, int(replan_steps))
        self.ensemble_k = float(ensemble_k)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.use_amp = (self.device.type == "cuda") and bool(use_amp)
        self.amp_dtype = (
            torch.bfloat16
            if (self.use_amp and torch.cuda.is_bf16_supported())
            else torch.float16
        )

        ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
        model_cfg = dict(ckpt["model_config"])
        # Inference loads trained weights directly; skip torchvision pretrained download
        model_cfg["pretrained_backbone"] = False

        self.model = ACTPolicy(**model_cfg).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.model.eval()

        norm_stats = ckpt.get("norm_stats")
        if norm_stats is None:
            stats_path = self.ckpt_path.parent / "norm_stats.json"
            if not stats_path.exists():
                raise FileNotFoundError(f"norm_stats missing in checkpoint and {stats_path}")
            norm_stats = json.loads(stats_path.read_text(encoding="utf-8"))

        self.chunk_size = int(model_cfg["chunk_size"])
        self.state_dim = int(model_cfg["state_dim"])
        self.action_dim = int(model_cfg["action_dim"])
        self.replan_steps = min(self.replan_steps, self.chunk_size)

        self.state_mean = np.asarray(norm_stats["state_mean"], dtype=np.float32)
        self.state_std = np.asarray(norm_stats["state_std"], dtype=np.float32)
        self.action_mean = np.asarray(norm_stats["action_mean"], dtype=np.float32)
        self.action_std = np.asarray(norm_stats["action_std"], dtype=np.float32)

        self._img_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._img_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

        self._step_idx = 0
        self._chunk_queue: deque[np.ndarray] = deque()
        # For temporal ensembling: history of (start_step, predicted_chunk_phys (K, 8))
        self._pred_history: deque[tuple[int, np.ndarray]] = deque()
        self.infer_times_ms: list[float] = []

    def reset(self) -> None:
        self._step_idx = 0
        self._chunk_queue.clear()
        self._pred_history.clear()

    def _preprocess_img(self, rgb_hwc: np.ndarray) -> torch.Tensor:
        arr = np.ascontiguousarray(rgb_hwc, dtype=np.uint8)
        t = torch.from_numpy(arr).to(device=self.device, non_blocking=False)
        t = t.permute(2, 0, 1).unsqueeze(0).to(torch.float32).mul_(1.0 / 255.0)
        return (t - self._img_mean) / self._img_std

    @torch.no_grad()
    def _predict_chunk_phys(
        self,
        front_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        state_8d: np.ndarray,
    ) -> np.ndarray:
        t0 = time.perf_counter()
        front_t = self._preprocess_img(front_rgb)
        wrist_t = self._preprocess_img(wrist_rgb)

        state_norm = (state_8d.astype(np.float32) - self.state_mean) / self.state_std
        state_t = torch.from_numpy(state_norm).unsqueeze(0).to(self.device)

        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            pred_norm = self.model.predict(front_t, wrist_t, state_t)

        pred_np = pred_norm.squeeze(0).to(torch.float32).cpu().numpy()
        pred_phys = pred_np * self.action_std[None, :] + self.action_mean[None, :]
        self.infer_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return pred_phys

    @staticmethod
    def _clamp_action(act_8d: np.ndarray) -> np.ndarray:
        out = np.asarray(act_8d, dtype=np.float64).copy()
        out[:7] = np.clip(out[:7], JOINT_LO, JOINT_HI)
        out[7] = float(np.clip(out[7], GRIPPER_MIN, GRIPPER_MAX))
        return out

    def act(
        self,
        front_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        qpos: np.ndarray,
        gripper: float,
    ) -> np.ndarray:
        """Compute one safe 8-D action [q0..q6, gripper] for the current control step."""
        state_8d = np.r_[np.asarray(qpos, dtype=np.float32).reshape(7), np.float32(gripper)]
        t = self._step_idx

        if self.mode == "chunk":
            if not self._chunk_queue:
                chunk_phys = self._predict_chunk_phys(front_rgb, wrist_rgb, state_8d)
                for i in range(self.replan_steps):
                    self._chunk_queue.append(chunk_phys[i])
            raw_act = self._chunk_queue.popleft()
        else:
            # Temporal Ensembling (Zhao et al., ACT): query every step, blend overlapping predictions
            chunk_phys = self._predict_chunk_phys(front_rgb, wrist_rgb, state_8d)
            self._pred_history.append((t, chunk_phys))
            # Drop expired chunks that no longer cover step t
            while self._pred_history and (self._pred_history[0][0] + self.chunk_size <= t):
                self._pred_history.popleft()

            # Ordered oldest -> newest; weight_i = exp(-k * i)
            preds = []
            for start_t, ch in self._pred_history:
                offset = t - start_t
                if 0 <= offset < len(ch):
                    preds.append(ch[offset])
            preds_arr = np.stack(preds, axis=0)  # (M, 8)
            weights = np.exp(-self.ensemble_k * np.arange(len(preds_arr), dtype=np.float64))
            weights /= weights.sum()
            raw_act = (weights[:, None] * preds_arr).sum(axis=0)

        self._step_idx += 1
        return self._clamp_action(raw_act)

    @property
    def mean_infer_ms(self) -> float:
        return float(np.mean(self.infer_times_ms)) if self.infer_times_ms else 0.0


if __name__ == "__main__":
    ckpt = ROOT / "checkpoints/arm_lab_b0/best.pt"
    for mode in ("chunk", "temporal_ensemble"):
        runner = ACTPolicyRunner(ckpt, mode=mode, replan_steps=8, ensemble_k=0.01)
        runner.reset()
        dummy_f = np.zeros((240, 320, 3), dtype=np.uint8)
        dummy_w = np.zeros((240, 320, 3), dtype=np.uint8)
        dummy_q = np.zeros(7, dtype=np.float64)
        for _ in range(12):
            act = runner.act(dummy_f, dummy_w, dummy_q, 0.02)
            assert act.shape == (8,) and np.isfinite(act).all()
            assert (act[:7] >= JOINT_LO - 1e-9).all() and (act[:7] <= JOINT_HI + 1e-9).all()
            assert GRIPPER_MIN <= act[7] <= GRIPPER_MAX
        print(
            f"RUNNER_TEST_OK | mode={mode} | calls={len(runner.infer_times_ms)} "
            f"| mean_infer_ms={runner.mean_infer_ms:.2f} | sample_act={np.round(act, 3).tolist()}"
        )
