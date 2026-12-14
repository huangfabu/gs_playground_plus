"""Pure-PyTorch Action Chunking with Transformers (ACT) policy for Franka manipulation."""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / ".runtime-cache/torch_hub"))

import torch
import torch.nn as nn
from torchvision import models


def build_1d_sincos_pos_embed(seq_len: int, d_model: int, device: torch.device) -> torch.Tensor:
    """Standard 1-D sinusoidal positional encoding of shape (1, seq_len, d_model)."""
    pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, d_model, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(seq_len, d_model, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


def build_2d_sincos_pos_embed(h: int, w: int, d_model: int, device: torch.device) -> torch.Tensor:
    """2-D sinusoidal positional encoding for an (h, w) feature grid -> (1, h*w, d_model)."""
    if d_model % 4 != 0:
        raise ValueError(f"d_model must be divisible by 4 for 2-D sin-cos pos embed, got {d_model}")
    half = d_model // 2
    grid_y, grid_x = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    div = torch.exp(
        torch.arange(0, half, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / half)
    )

    gy = grid_y.reshape(-1, 1) * div.unsqueeze(0)
    gx = grid_x.reshape(-1, 1) * div.unsqueeze(0)

    pe_y = torch.zeros(h * w, half, device=device, dtype=torch.float32)
    pe_x = torch.zeros(h * w, half, device=device, dtype=torch.float32)
    pe_y[:, 0::2] = torch.sin(gy)
    pe_y[:, 1::2] = torch.cos(gy)
    pe_x[:, 0::2] = torch.sin(gx)
    pe_x[:, 1::2] = torch.cos(gx)

    return torch.cat([pe_y, pe_x], dim=-1).unsqueeze(0)


class ResNet18SpatialEncoder(nn.Module):
    """Pretrained ResNet18 truncated at layer4 to preserve 2-D spatial geometry.

    spatial_stride=32 -> (B, d_model, 8, 10)  (80 tokens for 240x320)
    spatial_stride=16 -> (B, d_model, 15, 20) (300 tokens for 240x320, dilated layer4)
    """

    def __init__(self, d_model: int = 256, pretrained: bool = True, spatial_stride: int = 32):
        super().__init__()
        if spatial_stride not in {16, 32}:
            raise ValueError(f"Unsupported spatial_stride={spatial_stride}; expected 16 or 32")
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        if spatial_stride == 16:
            # Remove final 2x downsample in layer4 while preserving all pretrained weights & receptive field
            backbone.layer4[0].conv1.stride = (1, 1)
            if backbone.layer4[0].downsample is not None:
                backbone.layer4[0].downsample[0].stride = (1, 1)
            backbone.layer4[0].conv2.dilation = (2, 2)
            backbone.layer4[0].conv2.padding = (2, 2)
            backbone.layer4[1].conv1.dilation = (2, 2)
            backbone.layer4[1].conv1.padding = (2, 2)
            backbone.layer4[1].conv2.dilation = (2, 2)
            backbone.layer4[1].conv2.padding = (2, 2)
        self.stem_and_blocks = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )
        self.proj = nn.Conv2d(512, d_model, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        feat = self.stem_and_blocks(x)  # (B, 512, 8, 10) for 240x320 input
        feat = self.proj(feat)          # (B, d_model, H', W')
        b, c, h, w = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)  # (B, H'*W', d_model)
        return tokens, h, w


class ACTPolicy(nn.Module):
    """Action Chunking with Transformers (CVAE + Dual-View ResNet18 + Transformer Enc-Dec)."""

    def __init__(
        self,
        state_dim: int = 8,
        action_dim: int = 8,
        chunk_size: int = 32,
        d_model: int = 256,
        nhead: int = 8,
        enc_layers: int = 4,
        dec_layers: int = 4,
        cvae_layers: int = 4,
        dim_feedforward: int = 1024,
        latent_dim: int = 32,
        dropout: float = 0.1,
        pretrained_backbone: bool = True,
        share_backbone: bool = True,
        spatial_stride: int = 32,
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.chunk_size = int(chunk_size)
        self.d_model = int(d_model)
        self.latent_dim = int(latent_dim)
        self.share_backbone = bool(share_backbone)
        self.spatial_stride = int(spatial_stride)

        # 1. Visual spatial encoders
        self.front_encoder = ResNet18SpatialEncoder(
            d_model=d_model, pretrained=pretrained_backbone, spatial_stride=self.spatial_stride
        )
        self.wrist_encoder = (
            self.front_encoder
            if self.share_backbone
            else ResNet18SpatialEncoder(
                d_model=d_model, pretrained=pretrained_backbone, spatial_stride=self.spatial_stride
            )
        )
        # Learnable camera view embeddings (0: front, 1: wrist)
        self.camera_embed = nn.Parameter(torch.randn(2, 1, d_model) * 0.02)

        # 2. CVAE Encoder (training only)
        self.cls_embed = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cvae_state_proj = nn.Linear(state_dim, d_model)
        self.cvae_action_proj = nn.Linear(action_dim, d_model)
        cvae_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cvae_encoder = nn.TransformerEncoder(
            cvae_layer, num_layers=cvae_layers, enable_nested_tensor=False
        )
        self.latent_proj = nn.Linear(d_model, latent_dim * 2)

        # 3. Policy Transformer Encoder-Decoder
        self.state_proj = nn.Linear(state_dim, d_model)
        self.latent_to_model = nn.Linear(latent_dim, d_model)
        # Learnable token type embeddings for [state_tok, latent_tok]
        self.extra_pos_embed = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.policy_encoder = nn.TransformerEncoder(
            enc_layer, num_layers=enc_layers, enable_nested_tensor=False
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.policy_decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers)
        self.query_embed = nn.Parameter(torch.randn(1, chunk_size, d_model) * 0.02)
        self.action_head = nn.Linear(d_model, action_dim)

        self._pos2d_cache: dict[tuple[int, int, str], torch.Tensor] = {}

    def _get_pos2d(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        key = (h, w, str(device))
        cached = self._pos2d_cache.get(key)
        if cached is None:
            cached = build_2d_sincos_pos_embed(h, w, self.d_model, device=device)
            self._pos2d_cache[key] = cached
        return cached

    def encode_cvae(
        self,
        state: torch.Tensor,
        actions: torch.Tensor,
        is_pad: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, k, _ = actions.shape
        device = actions.device
        cls_tok = self.cls_embed.expand(b, -1, -1)
        state_tok = self.cvae_state_proj(state).unsqueeze(1)
        action_tok = self.cvae_action_proj(actions)

        seq = torch.cat([cls_tok, state_tok, action_tok], dim=1)  # (B, 2 + K, d)
        pos1d = build_1d_sincos_pos_embed(seq.shape[1], self.d_model, device=device).to(seq.dtype)
        seq = seq + pos1d

        key_pad_mask = None
        if is_pad is not None:
            prefix = torch.zeros((b, 2), dtype=torch.bool, device=device)
            key_pad_mask = torch.cat([prefix, is_pad.to(torch.bool)], dim=1)

        enc_out = self.cvae_encoder(seq, src_key_padding_mask=key_pad_mask)
        latent_params = self.latent_proj(enc_out[:, 0])  # [CLS] token
        mu, logvar = latent_params.chunk(2, dim=-1)
        logvar = logvar.clamp(-10.0, 10.0)
        std = torch.exp(0.5 * logvar)
        z = mu + torch.randn_like(std) * std
        return z, mu, logvar

    def forward(
        self,
        front_rgb: torch.Tensor,
        wrist_rgb: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor | None = None,
        is_pad: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        b = state.shape[0]
        device = state.device

        # 1. Latent z from CVAE (training) or fixed zero prior (inference)
        if actions is not None:
            z, mu, logvar = self.encode_cvae(state, actions, is_pad=is_pad)
        else:
            z = torch.zeros((b, self.latent_dim), dtype=state.dtype, device=device)
            mu, logvar = None, None

        # 2. Dual-view spatial visual tokens
        if self.share_backbone:
            both = torch.cat([front_rgb, wrist_rgb], dim=0)
            both_tok, fh, fw = self.front_encoder(both)
            front_tok, wrist_tok = both_tok.chunk(2, dim=0)
            pos2d = self._get_pos2d(fh, fw, device).to(front_tok.dtype)
            front_tok = front_tok + pos2d + self.camera_embed[0]
            wrist_tok = wrist_tok + pos2d + self.camera_embed[1]
        else:
            front_tok, fh, fw = self.front_encoder(front_rgb)
            wrist_tok, wh, ww = self.wrist_encoder(wrist_rgb)
            front_tok = front_tok + self._get_pos2d(fh, fw, device).to(front_tok.dtype) + self.camera_embed[0]
            wrist_tok = wrist_tok + self._get_pos2d(wh, ww, device).to(wrist_tok.dtype) + self.camera_embed[1]

        # 3. Proprioceptive state + latent tokens
        state_tok = self.state_proj(state).unsqueeze(1) + self.extra_pos_embed[:, 0:1, :]
        latent_tok = self.latent_to_model(z).unsqueeze(1) + self.extra_pos_embed[:, 1:2, :]

        # (B, 80 + 80 + 1 + 1 = 162, d_model)
        enc_in = torch.cat([front_tok, wrist_tok, state_tok, latent_tok], dim=1)
        memory = self.policy_encoder(enc_in)

        # 4. Parallel action-chunk decoding
        queries = self.query_embed.expand(b, -1, -1)
        dec_out = self.policy_decoder(tgt=queries, memory=memory)
        pred_actions = self.action_head(dec_out)  # (B, chunk_size, action_dim)
        return pred_actions, mu, logvar

    @torch.no_grad()
    def predict(
        self,
        front_rgb: torch.Tensor,
        wrist_rgb: torch.Tensor,
        state: torch.Tensor,
    ) -> torch.Tensor:
        """Inference entrypoint with CVAE disabled (z = 0)."""
        pred_actions, _, _ = self.forward(front_rgb, wrist_rgb, state, actions=None, is_pad=None)
        return pred_actions

    def get_param_groups(
        self,
        lr: float = 1e-4,
        backbone_lr: float = 2e-5,
        weight_decay: float = 1e-4,
    ) -> list[dict[str, Any]]:
        """Separate pretrained ResNet18 parameters from Transformer/CVAE parameters."""
        backbone_ids: set[int] = set()
        backbone_params: list[nn.Parameter] = []
        for enc in (self.front_encoder, self.wrist_encoder):
            for p in enc.stem_and_blocks.parameters():
                if p.requires_grad and id(p) not in backbone_ids:
                    backbone_ids.add(id(p))
                    backbone_params.append(p)

        other_params = [p for p in self.parameters() if p.requires_grad and id(p) not in backbone_ids]
        return [
            {"params": backbone_params, "lr": float(backbone_lr), "weight_decay": float(weight_decay)},
            {"params": other_params, "lr": float(lr), "weight_decay": float(weight_decay)},
        ]


def compute_act_loss(
    pred_actions: torch.Tensor,
    target_actions: torch.Tensor,
    is_pad: torch.Tensor,
    mu: torch.Tensor | None,
    logvar: torch.Tensor | None,
    kl_weight: float = 10.0,
    gripper_loss_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute Masked L1 (with optional gripper emphasis) + beta * KL loss."""
    valid = (~is_pad.to(torch.bool)).unsqueeze(-1).to(pred_actions.dtype)  # (B, K, 1)
    dim_weights = torch.ones(pred_actions.shape[-1], dtype=pred_actions.dtype, device=pred_actions.device)
    dim_weights[-1] = float(gripper_loss_weight)
    abs_err = (pred_actions - target_actions).abs() * dim_weights.view(1, 1, -1) * valid
    denom = (valid.sum() * dim_weights.sum()).clamp_min(1.0)
    l1_loss = abs_err.sum() / denom

    if mu is not None and logvar is not None:
        # Compute KL in fp32 to avoid bf16 rounding noise near zero
        mu_f = mu.float()
        logvar_f = logvar.float()
        kl_loss = (-0.5 * (1.0 + logvar_f - mu_f.pow(2) - logvar_f.exp()).sum(dim=-1).mean()).to(pred_actions.dtype)
    else:
        kl_loss = torch.zeros((), dtype=pred_actions.dtype, device=pred_actions.device)

    total_loss = l1_loss + float(kl_weight) * kl_loss
    return {"total": total_loss, "l1": l1_loss, "kl": kl_loss}


def load_pretrained_with_resized_state(
    model: ACTPolicy,
    ckpt_path: Path | str,
    map_location: str | torch.device = "cpu",
) -> dict[str, list[str]]:
    """Load Stage-1 ACT weights into a model whose state_dim may have expanded (e.g. multi-hook)."""
    raw = torch.load(Path(ckpt_path), map_location=map_location, weights_only=False)
    src_sd = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
    dst_sd = model.state_dict()

    matched: list[str] = []
    resized: list[str] = []
    skipped: list[str] = []

    new_sd = {}
    for k, dst_t in dst_sd.items():
        if k not in src_sd:
            skipped.append(k)
            new_sd[k] = dst_t
            continue
        src_t = src_sd[k]
        if src_t.shape == dst_t.shape:
            new_sd[k] = src_t
            matched.append(k)
        elif k in {"state_proj.weight", "cvae_state_proj.weight"} and src_t.ndim == 2 and src_t.shape[0] == dst_t.shape[0]:
            adapted = torch.zeros_like(dst_t)
            copy_cols = min(src_t.shape[1], dst_t.shape[1])
            adapted[:, :copy_cols] = src_t[:, :copy_cols]
            new_sd[k] = adapted
            resized.append(f"{k}: {tuple(src_t.shape)} -> {tuple(dst_t.shape)}")
        else:
            skipped.append(f"{k}: shape mismatch {tuple(src_t.shape)} vs {tuple(dst_t.shape)}")
            new_sd[k] = dst_t

    model.load_state_dict(new_sd, strict=True)
    return {"matched": matched, "resized": resized, "skipped": skipped}


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ACTPolicy(
        state_dim=8,
        action_dim=8,
        chunk_size=32,
        d_model=256,
        nhead=8,
        enc_layers=4,
        dec_layers=4,
        cvae_layers=4,
        dim_feedforward=1024,
        latent_dim=32,
        pretrained_backbone=True,
        share_backbone=True,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    B = 16
    front = torch.randn(B, 3, 240, 320, device=device)
    wrist = torch.randn(B, 3, 240, 320, device=device)
    state = torch.randn(B, 8, device=device)
    actions = torch.randn(B, 32, 8, device=device)
    is_pad = torch.zeros(B, 32, dtype=torch.bool, device=device)
    is_pad[:, -4:] = True

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        pred, mu, logvar = model(front, wrist, state, actions=actions, is_pad=is_pad)
        losses = compute_act_loss(pred, actions, is_pad, mu, logvar, kl_weight=10.0)

    losses["total"].backward()

    assert tuple(pred.shape) == (B, 32, 8)
    assert tuple(mu.shape) == (B, 32)
    assert tuple(logvar.shape) == (B, 32)

    model.eval()
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        pred_inf = model.predict(front[:2], wrist[:2], state[:2])
    assert tuple(pred_inf.shape) == (2, 32, 8)

    # Verify Stage-2 state_dim expansion loader (8 -> 14)
    tmp_ckpt = Path("/tmp/test_act_stage1_smoke.pt")
    torch.save({"model_state_dict": model.state_dict()}, tmp_ckpt)
    model_s2 = ACTPolicy(state_dim=14, action_dim=8, chunk_size=32, pretrained_backbone=False)
    report = load_pretrained_with_resized_state(model_s2, tmp_ckpt)
    tmp_ckpt.unlink(missing_ok=True)
    assert len(report["resized"]) == 2 and len(report["skipped"]) == 0, f"Unexpected report: {report}"

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    print(
        f"MODEL_UNIT_TEST_OK | device={device} params={n_params/1e6:.2f}M "
        f"| amp={amp_dtype} peak_vram_gb={peak_gb:.2f} | resized={report['resized']}"
    )
