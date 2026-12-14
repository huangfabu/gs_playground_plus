"""Dataset loading, episode-level splitting, and normalization for Franka ACT policy."""
from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
STD_MIN_FLOOR = 1e-2


def discover_episodes(data_dir: Path) -> list[str]:
    """Return sorted episode stems (e.g. ['episode_00000', ...])."""
    data_dir = Path(data_dir)
    eps = sorted(p.stem for p in data_dir.glob("episode_*.jsonl"))
    if not eps:
        raise FileNotFoundError(f"No episode_*.jsonl found under {data_dir}")
    return eps


def split_episodes(
    episode_ids: list[str],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Split complete episodes into train / val with zero overlap."""
    if len(episode_ids) < 2:
        raise ValueError(f"Need at least 2 episodes to split, got {len(episode_ids)}")
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(episode_ids))
    n_val = max(1, int(round(len(episode_ids) * float(val_ratio))))
    n_val = min(n_val, len(episode_ids) - 1)
    val_idx = set(perm[:n_val].tolist())
    train_eps = [ep for i, ep in enumerate(episode_ids) if i not in val_idx]
    val_eps = [ep for i, ep in enumerate(episode_ids) if i in val_idx]
    return train_eps, val_eps


def save_split(
    out_path: Path,
    train_eps: list[str],
    val_eps: list[str],
    seed: int,
    val_ratio: float,
) -> dict:
    payload = {
        "seed": int(seed),
        "val_ratio": float(val_ratio),
        "num_train": len(train_eps),
        "num_val": len(val_eps),
        "train_episodes": list(train_eps),
        "val_episodes": list(val_eps),
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def load_episode_states_actions(
    jsonl_path: Path,
    use_ee_pose: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Read proprioceptive state (8-D qpos+gripper, or 15-D with FK ee_pose) and 8-D action.

    Privileged simulation fields such as `cup_pose` are intentionally ignored.
    """
    states: list[list[float]] = []
    actions: list[list[float]] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            qpos = [float(x) for x in row["qpos"]]
            if len(qpos) != 7:
                raise ValueError(f"{jsonl_path}: expected 7-D qpos, got {len(qpos)}")
            grip = float(row["gripper"])
            act = [float(x) for x in row["action"]]
            if len(act) != 8:
                raise ValueError(f"{jsonl_path}: expected 8-D action, got {len(act)}")
            st = qpos + [grip]
            if use_ee_pose:
                ee = [float(x) for x in row["ee_pose"]]
                if len(ee) != 7:
                    raise ValueError(f"{jsonl_path}: expected 7-D ee_pose, got {len(ee)}")
                st = st + ee
            states.append(st)
            actions.append(act)

    state_arr = np.asarray(states, dtype=np.float32)
    action_arr = np.asarray(actions, dtype=np.float32)
    if len(state_arr) == 0:
        raise ValueError(f"Empty episode file: {jsonl_path}")
    if not (np.isfinite(state_arr).all() and np.isfinite(action_arr).all()):
        raise ValueError(f"Non-finite values in {jsonl_path}")
    return state_arr, action_arr


def decode_video_rgb(video_path: Path) -> np.ndarray:
    """Decode an MP4 file into a contiguous uint8 array of shape (T, H, W, 3) RGB."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"No frames decoded from {video_path}")
    return np.stack(frames, axis=0)


def compute_norm_stats(
    data_dir: Path,
    train_episode_ids: list[str],
    std_floor: float = STD_MIN_FLOOR,
    use_ee_pose: bool = False,
) -> dict[str, list[float]]:
    """Compute Z-score mean/std strictly on training episodes with std lower-bound."""
    data_dir = Path(data_dir)
    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    for ep_id in train_episode_ids:
        s, a = load_episode_states_actions(data_dir / f"{ep_id}.jsonl", use_ee_pose=use_ee_pose)
        all_states.append(s)
        all_actions.append(a)

    cat_s = np.concatenate(all_states, axis=0).astype(np.float64)
    cat_a = np.concatenate(all_actions, axis=0).astype(np.float64)

    s_mean = cat_s.mean(axis=0)
    s_std = np.clip(cat_s.std(axis=0), float(std_floor), None)
    a_mean = cat_a.mean(axis=0)
    a_std = np.clip(cat_a.std(axis=0), float(std_floor), None)

    return {
        "state_mean": s_mean.astype(np.float32).tolist(),
        "state_std": s_std.astype(np.float32).tolist(),
        "action_mean": a_mean.astype(np.float32).tolist(),
        "action_std": a_std.astype(np.float32).tolist(),
        "std_floor": float(std_floor),
        "use_ee_pose": bool(use_ee_pose),
        "num_train_episodes": len(train_episode_ids),
        "num_train_steps": int(len(cat_s)),
    }


def save_norm_stats(out_path: Path, norm_stats: dict) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(norm_stats, indent=2, ensure_ascii=False), encoding="utf-8")


def load_norm_stats(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _apply_mild_color_jitter(img: torch.Tensor) -> torch.Tensor:
    """Fast mild brightness/contrast/saturation jitter on float32 (3, H, W) in [0, 1].

    Horizontal flipping is strictly forbidden for asymmetric manipulation tasks.
    """
    # Brightness in [0.88, 1.12]
    b_factor = 1.0 + (torch.rand(1).item() * 2.0 - 1.0) * 0.12
    img = img * b_factor

    # Contrast in [0.88, 1.12]
    c_factor = 1.0 + (torch.rand(1).item() * 2.0 - 1.0) * 0.12
    mean_val = img.mean(dim=(1, 2), keepdim=True)
    img = (img - mean_val) * c_factor + mean_val

    # Saturation in [0.88, 1.12]
    s_factor = 1.0 + (torch.rand(1).item() * 2.0 - 1.0) * 0.12
    gray = 0.2989 * img[0:1] + 0.5870 * img[1:2] + 0.1140 * img[2:3]
    img = (img - gray) * s_factor + gray

    return img.clamp_(0.0, 1.0)


def preprocess_rgb_uint8(rgb_hwc: np.ndarray, augment: bool = False) -> torch.Tensor:
    """Convert uint8 (H, W, 3) RGB to ImageNet-normalized float32 tensor (3, H, W)."""
    img = torch.from_numpy(np.ascontiguousarray(rgb_hwc)).permute(2, 0, 1).to(torch.float32)
    img.mul_(1.0 / 255.0)
    if augment:
        img = _apply_mild_color_jitter(img)
    return (img - IMAGENET_MEAN) / IMAGENET_STD


def decode_video_jpeg_bytes(video_path: Path, quality: int = 95) -> list[bytes]:
    """Decode MP4 frames into compact in-memory JPEG byte buffers (~18x less RAM than raw uint8)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    enc_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    bufs: list[bytes] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            ok_enc, enc = cv2.imencode(".jpg", bgr, enc_params)
            if not ok_enc:
                raise RuntimeError(f"Failed to JPEG-encode frame from {video_path}")
            bufs.append(enc.tobytes())
    finally:
        cap.release()
    if not bufs:
        raise ValueError(f"No frames decoded from {video_path}")
    return bufs


def _decode_jpeg_to_rgb(jpeg_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("Failed to decode in-memory JPEG frame")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class ArmACTDataset(Dataset):
    """Visuomotor ACT dataset reading aligned JSONL + dual-view MP4 episodes."""

    def __init__(
        self,
        data_dir: Path | str,
        episode_ids: list[str],
        norm_stats: dict,
        chunk_size: int = 32,
        augment: bool = False,
        preload_videos: bool = True,
        max_video_cache: int = 8,
        return_uint8: bool = False,
        use_ee_pose: bool = False,
        jpeg_cache: bool | None = None,
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.episode_ids = list(episode_ids)
        self.chunk_size = int(chunk_size)
        self.augment = bool(augment)
        self.preload_videos = bool(preload_videos)
        self.max_video_cache = max(1, int(max_video_cache))
        self.return_uint8 = bool(return_uint8)
        self.use_ee_pose = bool(use_ee_pose)
        # Automatically use compact in-memory JPEG cache for larger splits (>25 eps) to stay well within WSL RAM
        self.jpeg_cache = (len(self.episode_ids) > 25) if jpeg_cache is None else bool(jpeg_cache)

        self.state_mean = np.asarray(norm_stats["state_mean"], dtype=np.float32)
        self.state_std = np.asarray(norm_stats["state_std"], dtype=np.float32)
        self.action_mean = np.asarray(norm_stats["action_mean"], dtype=np.float32)
        self.action_std = np.asarray(norm_stats["action_std"], dtype=np.float32)

        self.states: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.front_paths: list[Path] = []
        self.wrist_paths: list[Path] = []
        self.indices: list[tuple[int, int]] = []

        self._preloaded_front: list | None = [] if self.preload_videos else None
        self._preloaded_wrist: list | None = [] if self.preload_videos else None
        self._lru_cache: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()

        for ep_i, ep_id in enumerate(self.episode_ids):
            jsonl_p = self.data_dir / f"{ep_id}.jsonl"
            front_p = self.data_dir / "videos" / f"{ep_id}_front.mp4"
            wrist_p = self.data_dir / "videos" / f"{ep_id}_wrist.mp4"
            if not front_p.exists() or not wrist_p.exists():
                raise FileNotFoundError(f"Missing video files for {ep_id} in {self.data_dir / 'videos'}")

            s_arr, a_arr = load_episode_states_actions(jsonl_p, use_ee_pose=self.use_ee_pose)
            T = len(s_arr)
            self.states.append(s_arr)
            self.actions.append(a_arr)
            self.front_paths.append(front_p)
            self.wrist_paths.append(wrist_p)

            if self.preload_videos:
                if self.jpeg_cache:
                    f_vid = decode_video_jpeg_bytes(front_p)
                    w_vid = decode_video_jpeg_bytes(wrist_p)
                else:
                    f_vid = decode_video_rgb(front_p)
                    w_vid = decode_video_rgb(wrist_p)
                if len(f_vid) != T or len(w_vid) != T:
                    raise ValueError(
                        f"{ep_id}: frame mismatch jsonl={T}, front={len(f_vid)}, wrist={len(w_vid)}"
                    )
                self._preloaded_front.append(f_vid)
                self._preloaded_wrist.append(w_vid)

            for t in range(T):
                self.indices.append((ep_i, t))

    def __len__(self) -> int:
        return len(self.indices)

    def _get_episode_videos(self, ep_i: int) -> tuple[np.ndarray, np.ndarray]:
        if self.preload_videos:
            return self._preloaded_front[ep_i], self._preloaded_wrist[ep_i]

        cached = self._lru_cache.get(ep_i)
        if cached is not None:
            self._lru_cache.move_to_end(ep_i)
            return cached

        f_vid = decode_video_rgb(self.front_paths[ep_i])
        w_vid = decode_video_rgb(self.wrist_paths[ep_i])
        T = len(self.states[ep_i])
        if len(f_vid) != T or len(w_vid) != T:
            raise ValueError(
                f"{self.episode_ids[ep_i]}: frame mismatch jsonl={T}, front={len(f_vid)}, wrist={len(w_vid)}"
            )
        self._lru_cache[ep_i] = (f_vid, w_vid)
        while len(self._lru_cache) > self.max_video_cache:
            self._lru_cache.popitem(last=False)
        return f_vid, w_vid

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_i, t = self.indices[idx]
        f_vid, w_vid = self._get_episode_videos(ep_i)
        s_ep = self.states[ep_i]
        a_ep = self.actions[ep_i]
        T = len(s_ep)

        f_frame = _decode_jpeg_to_rgb(f_vid[t]) if (self.preload_videos and self.jpeg_cache) else f_vid[t]
        w_frame = _decode_jpeg_to_rgb(w_vid[t]) if (self.preload_videos and self.jpeg_cache) else w_vid[t]

        if self.return_uint8:
            front_t = torch.from_numpy(f_frame)
            wrist_t = torch.from_numpy(w_frame)
        else:
            front_t = preprocess_rgb_uint8(f_frame, augment=self.augment)
            wrist_t = preprocess_rgb_uint8(w_frame, augment=self.augment)

        state_norm = (s_ep[t] - self.state_mean) / self.state_std

        k = self.chunk_size
        end = min(T, t + k)
        valid_len = end - t
        chunk = np.empty((k, a_ep.shape[1]), dtype=np.float32)
        chunk[:valid_len] = a_ep[t:end]
        is_pad = np.zeros(k, dtype=bool)
        if valid_len < k:
            # Repeat final action to avoid abrupt padding jumps; masked out by is_pad in loss
            chunk[valid_len:] = a_ep[-1]
            is_pad[valid_len:] = True

        chunk_norm = (chunk - self.action_mean) / self.action_std

        return {
            "front_rgb": front_t,
            "wrist_rgb": wrist_t,
            "state": torch.from_numpy(state_norm),
            "action_chunk": torch.from_numpy(chunk_norm),
            "is_pad": torch.from_numpy(is_pad),
        }


if __name__ == "__main__":
    data_root = Path("data/arm_datasets/lab_b0")
    eps = discover_episodes(data_root)
    tr_eps, va_eps = split_episodes(eps, val_ratio=0.2, seed=42)
    assert set(tr_eps).isdisjoint(set(va_eps)), "Train/Val episode overlap detected!"
    stats = compute_norm_stats(data_root, tr_eps)
    assert min(stats["state_std"]) >= STD_MIN_FLOOR - 1e-7
    assert min(stats["action_std"]) >= STD_MIN_FLOOR - 1e-7
    assert stats["num_train_episodes"] == len(tr_eps)

    # Test with on-demand cache first for fast smoke verification
    ds_tr = ArmACTDataset(data_root, tr_eps[:2], stats, chunk_size=32, augment=True, preload_videos=False)
    ds_va = ArmACTDataset(data_root, va_eps[:1], stats, chunk_size=32, augment=False, preload_videos=True)

    sample0 = ds_tr[0]
    sample_end = ds_va[len(ds_va) - 5]

    expected_keys = {"front_rgb", "wrist_rgb", "state", "action_chunk", "is_pad"}
    assert set(sample0.keys()) == expected_keys, f"Unexpected keys: {sample0.keys()}"
    assert "cup_pose" not in sample0

    assert tuple(sample0["front_rgb"].shape) == (3, 240, 320)
    assert tuple(sample0["wrist_rgb"].shape) == (3, 240, 320)
    assert tuple(sample0["state"].shape) == (8,)
    assert tuple(sample0["action_chunk"].shape) == (32, 8)
    assert tuple(sample0["is_pad"].shape) == (32,)
    assert sample0["is_pad"].dtype == torch.bool
    assert not bool(sample0["is_pad"].any()), "Start frame should have no padding"
    assert int(sample_end["is_pad"].sum().item()) == 27, "Tail frame padding count mismatch"

    for k, v in sample0.items():
        if v.dtype.is_floating_point:
            assert torch.isfinite(v).all(), f"Non-finite values in {k}"

    shapes = {k: tuple(v.shape) for k, v in sample0.items()}
    print(
        f"DATASET_UNIT_TEST_OK | total_eps={len(eps)} train={len(tr_eps)} val={len(va_eps)} "
        f"| train_steps={stats['num_train_steps']} | sample_shapes={shapes}"
    )
