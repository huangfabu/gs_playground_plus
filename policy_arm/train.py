"""Training script for Franka dual-view ACT visuomotor policy."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / ".runtime-cache/torch_hub"))
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from policy_arm.dataset import (
    ArmACTDataset,
    compute_norm_stats,
    discover_episodes,
    load_norm_stats,
    save_norm_stats,
    save_split,
    split_episodes,
)
from policy_arm.model import (
    ACTPolicy,
    compute_act_loss,
    load_pretrained_with_resized_state,
)


def _str2bool(v: str) -> bool:
    s = str(v).strip().lower()
    if s in {"1", "true", "t", "yes", "y"}:
        return True
    if s in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got: {v!r}")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def gpu_preprocess_rgb_batch(
    imgs_nhwc_uint8: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    augment: bool = False,
    random_shift_px: int = 0,
) -> torch.Tensor:
    """Vectorized GPU preprocessing: (B, H, W, 3) uint8 -> (B, 3, H, W) normalized float32.

    Applies mild brightness/contrast/saturation jitter and optional random shift crop.
    Horizontal flipping is strictly forbidden.
    """
    x = imgs_nhwc_uint8.permute(0, 3, 1, 2).to(dtype=torch.float32).mul_(1.0 / 255.0)
    if augment:
        b, _, h, w = x.shape
        dev = x.device
        if random_shift_px > 0:
            p = int(random_shift_px)
            x_pad = F.pad(x, (p, p, p, p), mode="replicate")
            dy = torch.randint(0, 2 * p + 1, (b,), device=dev)
            dx = torch.randint(0, 2 * p + 1, (b,), device=dev)
            # Fast batch crop using per-sample offsets
            cropped = [x_pad[i, :, dy[i] : dy[i] + h, dx[i] : dx[i] + w] for i in range(b)]
            x = torch.stack(cropped, dim=0)
        # Brightness in [0.88, 1.12]
        bf = 1.0 + (torch.rand((b, 1, 1, 1), device=dev) * 2.0 - 1.0) * 0.12
        x = x * bf
        # Contrast in [0.88, 1.12]
        cf = 1.0 + (torch.rand((b, 1, 1, 1), device=dev) * 2.0 - 1.0) * 0.12
        mu = x.mean(dim=(2, 3), keepdim=True)
        x = (x - mu) * cf + mu
        # Saturation in [0.88, 1.12]
        sf = 1.0 + (torch.rand((b, 1, 1, 1), device=dev) * 2.0 - 1.0) * 0.12
        gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
        x = (x - gray) * sf + gray
        x.clamp_(0.0, 1.0)
    return (x - mean) / std


def compute_physical_mae(
    pred_norm: torch.Tensor,
    target_norm: torch.Tensor,
    is_pad: torch.Tensor,
    action_std: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (sum_abs_err_per_dim (8,), valid_steps_count) in physical units."""
    valid = (~is_pad.to(torch.bool)).unsqueeze(-1).to(pred_norm.dtype)
    abs_phys = (pred_norm - target_norm).abs() * action_std.view(1, 1, -1) * valid
    err_sum = abs_phys.sum(dim=(0, 1)).to(torch.float64)
    count = valid.sum().to(torch.float64)
    return err_sum, count


def plot_loss_curve(history: list[dict], out_path: Path, title: str) -> None:
    epochs = [h["epoch"] for h in history]
    tr_l1 = [h["train_l1"] for h in history]
    va_l1 = [h["val_l1"] for h in history]
    va_recon = [h["val_recon_l1"] for h in history]
    tr_kl = [h["train_kl"] for h in history]
    va_kl = [h["val_kl"] for h in history]
    va_joint = [h["val_joint_mae_rad"] for h in history]
    va_grip = [h["val_gripper_mae"] for h in history]

    best_ep = min(history, key=lambda x: x["val_l1"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=160)

    # Panel 1: Masked L1 Loss
    ax = axes[0]
    ax.plot(epochs, tr_l1, label="Train L1 (CVAE)", linewidth=1.8, color="#2563eb")
    ax.plot(epochs, va_l1, label="Val L1 (Prior z=0)", linewidth=2.0, color="#dc2626")
    ax.plot(epochs, va_recon, label="Val Recon L1 (CVAE)", linewidth=1.4, linestyle="--", color="#f59e0b")
    ax.scatter(
        [best_ep["epoch"]],
        [best_ep["val_l1"]],
        color="#16a34a",
        s=55,
        zorder=5,
        label=f"Best Val (ep={best_ep['epoch']}, {best_ep['val_l1']:.4f})",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Normalized Masked L1")
    ax.set_title("Action Chunk L1 Loss")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)

    # Panel 2: KL Divergence
    ax = axes[1]
    ax.plot(epochs, tr_kl, label="Train KL", linewidth=1.8, color="#7c3aed")
    ax.plot(epochs, va_kl, label="Val KL", linewidth=1.8, color="#ec4899")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("KL Divergence")
    ax.set_title("CVAE KL Divergence")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)

    # Panel 3: Physical MAE
    ax = axes[2]
    ax.plot(epochs, va_joint, label="Val Joint MAE (rad)", linewidth=2.0, color="#0d9488")
    ax.plot(epochs, va_grip, label="Val Gripper MAE", linewidth=2.0, color="#ea580c")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Physical MAE")
    ax.set_title("Validation Physical Error (Prior z=0)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


@torch.no_grad()
def evaluate(
    model: ACTPolicy,
    loader: DataLoader,
    device: torch.device,
    action_std: torch.Tensor,
    img_mean: torch.Tensor,
    img_std: torch.Tensor,
    kl_weight: float,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float | list[float]]:
    model.eval()
    total_prior_l1 = 0.0
    total_recon_l1 = 0.0
    total_kl = 0.0
    total_loss = 0.0
    n_batches = 0

    err_sum_8 = torch.zeros(8, dtype=torch.float64, device=device)
    valid_steps = torch.zeros((), dtype=torch.float64, device=device)

    for batch in loader:
        front = gpu_preprocess_rgb_batch(
            batch["front_rgb"].to(device, non_blocking=True), img_mean, img_std, augment=False
        )
        wrist = gpu_preprocess_rgb_batch(
            batch["wrist_rgb"].to(device, non_blocking=True), img_mean, img_std, augment=False
        )
        state = batch["state"].to(device, non_blocking=True)
        actions = batch["action_chunk"].to(device, non_blocking=True)
        is_pad = batch["is_pad"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            # 1) Posterior pass (for CVAE reconstruction & KL monitoring)
            pred_recon, mu, logvar = model(front, wrist, state, actions=actions, is_pad=is_pad)
            recon_losses = compute_act_loss(pred_recon, actions, is_pad, mu, logvar, kl_weight=kl_weight)

            # 2) True inference prior pass (z = 0, used for model selection & physical MAE)
            pred_prior = model.predict(front, wrist, state)
            prior_losses = compute_act_loss(pred_prior, actions, is_pad, None, None, kl_weight=0.0)

        total_prior_l1 += float(prior_losses["l1"].item())
        total_recon_l1 += float(recon_losses["l1"].item())
        total_kl += float(recon_losses["kl"].item())
        total_loss += float(recon_losses["total"].item())
        n_batches += 1

        e_sum, v_cnt = compute_physical_mae(pred_prior, actions, is_pad, action_std)
        err_sum_8 += e_sum
        valid_steps += v_cnt

    denom_b = max(1, n_batches)
    mae_per_dim = (err_sum_8 / valid_steps.clamp_min(1.0)).cpu().tolist()
    joint_mae_rad = float(np.mean(mae_per_dim[:7]))
    gripper_mae = float(mae_per_dim[7])

    return {
        "val_l1": total_prior_l1 / denom_b,
        "val_recon_l1": total_recon_l1 / denom_b,
        "val_kl": total_kl / denom_b,
        "val_total": total_loss / denom_b,
        "val_joint_mae_rad": joint_mae_rad,
        "val_gripper_mae": gripper_mae,
        "val_mae_per_dim": [round(x, 6) for x in mae_per_dim],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Franka ACT Policy")
    parser.add_argument("--data_dir", type=str, default="data/arm_datasets/lab_b0")
    parser.add_argument("--out_dir", type=str, default="checkpoints/arm_lab_b0")
    parser.add_argument("--chunk_size", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone_lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--kl_weight", type=float, default=10.0)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--enc_layers", type=int, default=4)
    parser.add_argument("--dec_layers", type=int, default=4)
    parser.add_argument("--cvae_layers", type=int, default=4)
    parser.add_argument("--dim_feedforward", type=int, default=1024)
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=-1)
    parser.add_argument("--preload_videos", type=_str2bool, default=True)
    parser.add_argument("--share_backbone", type=_str2bool, default=True)
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--use_ee_pose", action="store_true", help="Concatenate 7-D FK ee_pose to state (8 -> 15)")
    parser.add_argument("--spatial_stride", type=int, choices=[16, 32], default=32)
    parser.add_argument("--gripper_loss_weight", type=float, default=1.0)
    parser.add_argument("--random_shift_px", type=int, default=0)
    parser.add_argument("--state_noise_std", type=float, default=0.0)
    parser.add_argument("--init_ckpt", type=str, default="")
    parser.add_argument("--resume", type=str, default="")
    args = parser.parse_args()

    set_seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    use_amp = (device.type == "cuda") and (not args.no_amp)
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and (amp_dtype == torch.float16)

    # 1. Episode-level split & training-only normalization stats
    all_eps = discover_episodes(data_dir)
    split_path = out_dir / "split.json"
    stats_path = out_dir / "norm_stats.json"

    if args.resume and split_path.exists() and stats_path.exists():
        split_info = json.loads(split_path.read_text(encoding="utf-8"))
        train_eps = split_info["train_episodes"]
        val_eps = split_info["val_episodes"]
        norm_stats = load_norm_stats(stats_path)
    else:
        train_eps, val_eps = split_episodes(all_eps, val_ratio=args.val_ratio, seed=args.seed)
        save_split(split_path, train_eps, val_eps, seed=args.seed, val_ratio=args.val_ratio)
        norm_stats = compute_norm_stats(data_dir, train_eps, use_ee_pose=args.use_ee_pose)
        save_norm_stats(stats_path, norm_stats)

    assert set(train_eps).isdisjoint(set(val_eps)), "Episode overlap between train and val!"

    model_config = {
        "state_dim": 15 if args.use_ee_pose else 8,
        "action_dim": 8,
        "chunk_size": int(args.chunk_size),
        "d_model": int(args.d_model),
        "nhead": int(args.nhead),
        "enc_layers": int(args.enc_layers),
        "dec_layers": int(args.dec_layers),
        "cvae_layers": int(args.cvae_layers),
        "dim_feedforward": int(args.dim_feedforward),
        "latent_dim": int(args.latent_dim),
        "dropout": float(args.dropout),
        "pretrained_backbone": not bool(args.no_pretrained),
        "share_backbone": bool(args.share_backbone),
        "spatial_stride": int(args.spatial_stride),
    }

    run_config = {
        "data_dir": str(data_dir),
        "out_dir": str(out_dir),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "use_amp": use_amp,
        "amp_dtype": str(amp_dtype),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "backbone_lr": float(args.backbone_lr),
        "weight_decay": float(args.weight_decay),
        "kl_weight": float(args.kl_weight),
        "gripper_loss_weight": float(args.gripper_loss_weight),
        "random_shift_px": int(args.random_shift_px),
        "state_noise_std": float(args.state_noise_std),
        "use_ee_pose": bool(args.use_ee_pose),
        "grad_clip": float(args.grad_clip),
        "val_ratio": float(args.val_ratio),
        "seed": int(args.seed),
        "preload_videos": bool(args.preload_videos),
        "init_ckpt": args.init_ckpt,
        "resume": args.resume,
        "model": model_config,
    }
    (out_dir / "config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"[init] data={data_dir} | train_eps={len(train_eps)} val_eps={len(val_eps)} "
        f"| preload={args.preload_videos} | device={device} ({run_config['gpu_name']}) "
        f"| amp={use_amp} ({amp_dtype})",
        flush=True,
    )

    # 2. Datasets & DataLoaders
    t_load = time.time()
    train_ds = ArmACTDataset(
        data_dir=data_dir,
        episode_ids=train_eps,
        norm_stats=norm_stats,
        chunk_size=args.chunk_size,
        augment=False,
        preload_videos=args.preload_videos,
        return_uint8=True,
        use_ee_pose=args.use_ee_pose,
    )
    val_ds = ArmACTDataset(
        data_dir=data_dir,
        episode_ids=val_eps,
        norm_stats=norm_stats,
        chunk_size=args.chunk_size,
        augment=False,
        preload_videos=args.preload_videos,
        return_uint8=True,
        use_ee_pose=args.use_ee_pose,
    )
    print(
        f"[data] loaded train={len(train_ds)} steps, val={len(val_ds)} steps in {time.time() - t_load:.1f}s",
        flush=True,
    )

    num_workers = args.num_workers if args.num_workers >= 0 else (0 if args.preload_videos else 2)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    # 3. Model, Optimizer, Scheduler
    model = ACTPolicy(**model_config).to(device)
    if args.init_ckpt:
        report = load_pretrained_with_resized_state(model, args.init_ckpt, map_location=device)
        print(
            f"[init_ckpt] loaded {args.init_ckpt} | matched={len(report['matched'])} "
            f"resized={report['resized']} skipped={report['skipped']}",
            flush=True,
        )

    optimizer = torch.optim.AdamW(
        model.get_param_groups(lr=args.lr, backbone_lr=args.backbone_lr, weight_decay=args.weight_decay)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 1
    best_val_l1 = float("inf")
    history: list[dict] = []

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_l1 = float(ckpt.get("best_val_l1", best_val_l1))
        history = list(ckpt.get("history", []))
        print(f"[resume] from {args.resume} -> start_epoch={start_epoch}, best_val_l1={best_val_l1:.5f}", flush=True)

    action_std_t = torch.tensor(norm_stats["action_std"], dtype=torch.float32, device=device)
    img_mean_t = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    img_std_t = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[model] ACTPolicy params={n_params/1e6:.2f}M | steps/epoch={len(train_loader)} "
        f"| total_planned_steps={len(train_loader) * args.epochs}",
        flush=True,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_train_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        t_ep = time.time()
        model.train()
        tr_total = 0.0
        tr_l1 = 0.0
        tr_kl = 0.0
        n_tr = 0

        for batch in train_loader:
            front = gpu_preprocess_rgb_batch(
                batch["front_rgb"].to(device, non_blocking=True),
                img_mean_t,
                img_std_t,
                augment=True,
                random_shift_px=args.random_shift_px,
            )
            wrist = gpu_preprocess_rgb_batch(
                batch["wrist_rgb"].to(device, non_blocking=True),
                img_mean_t,
                img_std_t,
                augment=True,
                random_shift_px=args.random_shift_px,
            )
            state = batch["state"].to(device, non_blocking=True)
            if args.state_noise_std > 0.0:
                state = state + torch.randn_like(state) * float(args.state_noise_std)
            actions = batch["action_chunk"].to(device, non_blocking=True)
            is_pad = batch["is_pad"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pred, mu, logvar = model(front, wrist, state, actions=actions, is_pad=is_pad)
                losses = compute_act_loss(
                    pred,
                    actions,
                    is_pad,
                    mu,
                    logvar,
                    kl_weight=args.kl_weight,
                    gripper_loss_weight=args.gripper_loss_weight,
                )

            if use_scaler:
                scaler.scale(losses["total"]).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

            tr_total += float(losses["total"].item())
            tr_l1 += float(losses["l1"].item())
            tr_kl += float(losses["kl"].item())
            n_tr += 1

        scheduler.step()

        val_res = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            action_std=action_std_t,
            img_mean=img_mean_t,
            img_std=img_std_t,
            kl_weight=args.kl_weight,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )

        ep_time = time.time() - t_ep
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        rec = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[1]["lr"]),
            "backbone_lr": float(optimizer.param_groups[0]["lr"]),
            "train_total": tr_total / max(1, n_tr),
            "train_l1": tr_l1 / max(1, n_tr),
            "train_kl": tr_kl / max(1, n_tr),
            "val_l1": float(val_res["val_l1"]),
            "val_recon_l1": float(val_res["val_recon_l1"]),
            "val_kl": float(val_res["val_kl"]),
            "val_total": float(val_res["val_total"]),
            "val_joint_mae_rad": float(val_res["val_joint_mae_rad"]),
            "val_gripper_mae": float(val_res["val_gripper_mae"]),
            "val_mae_per_dim": val_res["val_mae_per_dim"],
            "epoch_time_s": round(ep_time, 2),
            "peak_vram_gb": round(peak_gb, 3),
        }
        history.append(rec)

        is_best = rec["val_l1"] < best_val_l1
        if is_best:
            best_val_l1 = rec["val_l1"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config,
                    "norm_stats": norm_stats,
                    "use_ee_pose": bool(args.use_ee_pose),
                    "val_l1": rec["val_l1"],
                    "val_joint_mae_rad": rec["val_joint_mae_rad"],
                    "val_gripper_mae": rec["val_gripper_mae"],
                },
                out_dir / "best.pt",
            )

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "model_config": model_config,
                "norm_stats": norm_stats,
                "best_val_l1": best_val_l1,
                "history": history,
            },
            out_dir / "last.pt",
        )

        # Persist metrics every epoch so progress is never lost
        metrics_payload = {
            "best_val_l1": best_val_l1,
            "best_epoch": min(history, key=lambda x: x["val_l1"])["epoch"],
            "total_train_time_s": round(time.time() - t_train_start, 2),
            "history": history,
        }
        (out_dir / "train_metrics.json").write_text(
            json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if epoch % 5 == 0 or epoch == args.epochs:
            plot_loss_curve(
                history,
                out_dir / "loss_curve.png",
                title=f"ACT Policy Training ({data_dir.name}, K={args.chunk_size})",
            )

        marker = " *BEST*" if is_best else ""
        print(
            f"[ep {epoch:03d}/{args.epochs:03d}] "
            f"tr_l1={rec['train_l1']:.4f} tr_kl={rec['train_kl']:.4f} | "
            f"va_l1={rec['val_l1']:.4f} (recon={rec['val_recon_l1']:.4f}) va_kl={rec['val_kl']:.4f} | "
            f"joint_mae={rec['val_joint_mae_rad']:.4f}rad grip_mae={rec['val_gripper_mae']:.4f} | "
            f"{ep_time:.1f}s vram={peak_gb:.2f}GB{marker}",
            flush=True,
        )

    plot_loss_curve(
        history,
        out_dir / "loss_curve.png",
        title=f"ACT Policy Training ({data_dir.name}, K={args.chunk_size})",
    )
    print(
        f"TRAINING_COMPLETE | best_val_l1={best_val_l1:.5f} "
        f"| total_time={time.time() - t_train_start:.1f}s | out_dir={out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
