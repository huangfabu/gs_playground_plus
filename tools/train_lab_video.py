"""Video laboratory training with official gsplat rasterization/MCMC strategy.

Follows gsplat v1.5.3 examples/simple_trainer.py optimizer/loss conventions.
Uses maintained pycolmap bindings and a bounded Gaussian count for an 8GB GPU.
"""
import argparse
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = str(ROOT / '.venv/bin') + os.pathsep + os.environ['PATH']
os.environ.setdefault('TORCH_EXTENSIONS_DIR', str(ROOT / '.runtime-cache/torch_extensions'))
os.environ.setdefault('MAX_JOBS', '4')
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '8.9')
os.environ.setdefault('XDG_CACHE_HOME', str(ROOT / '.runtime-cache'))
import cv2
import numpy as np
import pycolmap
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
from fused_ssim import fused_ssim
import lpips
from gsplat import rasterization, export_splats
from gsplat.strategy import MCMCStrategy


def load_dataset(dataset, transform_path):
    sparse = dataset / 'sparse'
    if (sparse / '0').exists():
        sparse /= '0'
    rec = pycolmap.Reconstruction(str(sparse))
    frames = sorted([im for im in rec.images.values() if im.has_pose], key=lambda im: im.name)
    xyz = np.array([p.xyz for p in rec.points3D.values()])
    rgb = np.array([p.color for p in rec.points3D.values()]) / 255.
    poses = []
    for im in frames:
        pose = np.eye(4)
        pose[:3] = im.cam_from_world().inverse().matrix()
        poses.append(pose)
    poses = np.array(poses)
    if transform_path.exists():
        transform = np.array(json.loads(transform_path.read_text())['matrix'])
    else:
        # Average camera up direction defines vertical; scale is still SfM units.
        up = -poses[:, :3, 1].mean(0)
        up /= np.linalg.norm(up)
        x = poses[0, :3, 0].copy()
        x -= up * (up @ x)
        x /= np.linalg.norm(x)
        y = np.cross(up, x)
        rotation = np.stack([x, y, up])
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = -rotation @ np.median(poses[:, :3, 3], axis=0)
        transform_path.write_text(json.dumps(dict(matrix=transform.tolist(),
            scale_status='SfM units; physical scale requires calibration'), indent=2))
    scale = np.linalg.norm(transform[:3, 0])
    xyz = xyz @ transform[:3, :3].T + transform[:3, 3]
    poses[:, :3, 3] = poses[:, :3, 3] @ transform[:3, :3].T + transform[:3, 3]
    poses[:, :3, :3] = transform[:3, :3][None] @ poses[:, :3, :3] / scale
    centers = poses[:, :3, 3]
    extent = float(np.quantile(np.linalg.norm(centers - centers.mean(0), axis=1), .95))
    records = []
    for im, pose in zip(frames, poses):
        cam = rec.cameras[im.camera_id]
        pixels = cv2.cvtColor(cv2.imread(str(dataset / 'images' / im.name)), cv2.COLOR_BGR2RGB)
        records.append(dict(name=im.name, pose=pose, K=cam.calibration_matrix(), pixels=pixels))
    return xyz, rgb, records, extent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=30000)
    parser.add_argument('--train-width', type=int, default=1280)
    parser.add_argument('--cap', type=int, default=450000)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--workspace', type=Path, default=ROOT / 'reconstruction')
    parser.add_argument('--eval-width', type=int, default=960)
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--metrics-out', type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS', '6')))
    workspace = args.workspace.resolve()
    out = workspace / 'trained'
    out.mkdir(exist_ok=True, parents=True)
    xyz, rgb, records, extent = load_dataset(workspace / 'dataset', workspace / 'world_transform.json')
    train = [i for i in range(len(records)) if i % 12 != 0]
    test = [i for i in range(len(records)) if i % 12 == 0]
    # Discard poorly constrained distant SfM outliers before initialization.
    lo, hi = np.quantile(xyz, [.001, .999], axis=0)
    valid = ((xyz >= lo) & (xyz <= hi)).all(1)
    xyz, rgb = xyz[valid], rgb[valid]
    dist, _ = cKDTree(xyz).query(xyz, k=4, workers=int(os.getenv('OMP_NUM_THREADS', '6')))
    scale = np.sqrt((dist[:, 1:] ** 2).mean(1)).clip(1e-5)
    if len(xyz) > args.cap:
        indices = np.random.default_rng(42).choice(len(xyz), args.cap, replace=False)
        xyz, rgb, scale = xyz[indices], rgb[indices], scale[indices]
    n = len(xyz)
    state_dict = dict(means=torch.tensor(xyz, dtype=torch.float32),
                      scales=torch.tensor(np.log(scale)[:, None].repeat(3, 1), dtype=torch.float32),
                      quats=torch.rand(n, 4), opacities=torch.full((n,), torch.logit(torch.tensor(.1))),
                      sh0=torch.tensor((rgb[:, None] - .5) / .28209479177387814, dtype=torch.float32),
                      shN=torch.zeros(n, 15, 3))
    checkpoint = torch.load(args.resume, weights_only=False) if args.resume else None
    if checkpoint:
        state_dict = checkpoint['splats']
    splats = torch.nn.ParameterDict({k: torch.nn.Parameter(v.cuda()) for k, v in state_dict.items()})
    lrs = dict(means=1.6e-4 * extent, scales=.005, quats=.001, opacities=.05, sh0=.0025, shN=.0025 / 20)
    optimizers = {k: torch.optim.Adam([{'params': p, 'lr': lrs[k], 'name': k}], eps=1e-15)
                  for k, p in splats.items()}
    if checkpoint:
        for k, opt in optimizers.items():
            opt.load_state_dict(checkpoint['optimizers'][k])
    strategy = MCMCStrategy(cap_max=args.cap, refine_stop_iter=int(args.steps * .8))
    strategy.check_sanity(splats, optimizers)
    state = strategy.initialize_state()
    start_step = checkpoint['step'] if checkpoint else 0
    views = torch.tensor(np.linalg.inv(np.array([r['pose'] for r in records])), dtype=torch.float32, device='cuda')
    cache = {}

    def data(index, max_width):
        key = (index, max_width)
        if key not in cache:
            rec = records[index]
            h, w = rec['pixels'].shape[:2]
            ratio = min(1., max_width / w)
            nw, nh = round(w * ratio), round(h * ratio)
            img = cv2.resize(rec['pixels'], (nw, nh), interpolation=cv2.INTER_AREA)
            K = rec['K'].copy()
            K[0] *= nw / w
            K[1] *= nh / h
            cache[key] = (torch.from_numpy(img).pin_memory(), torch.tensor(K, dtype=torch.float32, device='cuda'))
        img, K = cache[key]
        return img.cuda(non_blocking=True).float()[None] / 255., K[None]

    def render(index, width, degree):
        target, K = data(index, width)
        h, w = target.shape[1:3]
        colors, alpha, info = rasterization(means=splats['means'], quats=splats['quats'],
                scales=splats['scales'].exp(), opacities=splats['opacities'].sigmoid(),
                colors=torch.cat([splats['sh0'], splats['shN']], dim=1),
                viewmats=views[index:index + 1], Ks=K, width=w, height=h,
                sh_degree=degree, packed=True, near_plane=.01, far_plane=1e4)
        return colors, target, info

    lpips_fn = lpips.LPIPS(net='alex').cuda().eval()

    @torch.no_grad()
    def evaluate(step):
        scores, images = [], []
        degree = min(step // 1000, 3)
        for index in test:
            colors, target, _ = render(index, args.eval_width, degree)
            mse = F.mse_loss(colors, target).item()
            ssim = fused_ssim(colors.permute(0, 3, 1, 2), target.permute(0, 3, 1, 2), padding='valid').item()
            pred_nchw = colors.clamp(0, 1).permute(0, 3, 1, 2) * 2.0 - 1.0
            gt_nchw = target.permute(0, 3, 1, 2) * 2.0 - 1.0
            lpips_val = float(lpips_fn(pred_nchw, gt_nchw).item())
            scores.append(dict(
                name=records[index]['name'],
                psnr=float(-10 * np.log10(mse)),
                ssim=ssim,
                lpips=lpips_val,
            ))
            if index in test[::max(1, len(test) // 6)][:6]:
                pair = torch.cat([target[0], colors[0].clamp(0, 1)], dim=1)
                pair = (pair.cpu().numpy() * 255).astype(np.uint8)
                pair = cv2.resize(pair, (960, 270))
                images.append(pair)
        report = dict(step=step, num_gaussians=len(splats['means']),
                      eval_width=args.eval_width,
                      mean_psnr=float(np.mean([x['psnr'] for x in scores])),
                      mean_ssim=float(np.mean([x['ssim'] for x in scores])),
                      mean_lpips=float(np.mean([x['lpips'] for x in scores])),
                      heldout_views=scores, peak_gpu_gb=torch.cuda.max_memory_allocated() / 1024**3)
        metrics_path = args.metrics_out if args.metrics_out else (out / f'metrics_{step}.json')
        metrics_path.parent.mkdir(exist_ok=True, parents=True)
        metrics_path.write_text(json.dumps(report, indent=2))
        if not args.eval_only:
            cv2.imwrite(str(out / f'comparison_{step}.jpg'), cv2.cvtColor(np.concatenate(images), cv2.COLOR_RGB2BGR))
        print('EVAL', json.dumps({k: v for k, v in report.items() if k != 'heldout_views'}), flush=True)

    def save(step):
        torch.save(dict(step=step, splats=splats.state_dict(),
                        optimizers={k: o.state_dict() for k, o in optimizers.items()},
                        args=vars(args)), out / f'checkpoint_{step}.pt')
        export_splats(**{k: splats[k].detach() for k in splats}, format='ply', save_to=str(out / f'point_cloud_{step}.ply'))

    if args.eval_only:
        if not args.resume:
            raise ValueError('--eval-only requires --resume <checkpoint.pt>')
        evaluate(start_step)
        print('EVAL_ONLY_COMPLETE', flush=True)
        return

    (out / 'training_config.json').write_text(json.dumps(dict(steps=args.steps, cap=args.cap,
        train_views=[records[i]['name'] for i in train], heldout_views=[records[i]['name'] for i in test],
        extent=extent, gsplat='1.5.3', method='MCMC', loss='0.8 L1 + 0.2 SSIM + opacity/scale regularization'), indent=2))
    print('TRAIN_START', len(train), 'train', len(test), 'heldout', n, 'points', 'extent', extent, flush=True)
    tic = time.time()
    order = []
    for step in range(start_step, args.steps):
        if not order:
            order = np.random.permutation(train).tolist()
        index = order.pop()
        width = min(args.train_width, 640 if step < 2000 else 960 if step < 12000 else args.train_width)
        degree = min(step // 1000, 3)
        lr = lrs['means'] * (.01 ** (step / args.steps))
        optimizers['means'].param_groups[0]['lr'] = lr
        colors, target, info = render(index, width, degree)
        loss = .8 * F.l1_loss(colors, target) + .2 * (1 - fused_ssim(
            colors.permute(0, 3, 1, 2), target.permute(0, 3, 1, 2), padding='valid'))
        loss = loss + .01 * splats['opacities'].sigmoid().mean() + .01 * splats['scales'].exp().mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite loss at step {step}')
        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        strategy.step_post_backward(splats, optimizers, state, step, info, lr=lr)
        if (step + 1) % 100 == 0:
            print(json.dumps(dict(step=step + 1, loss=float(loss), gaussians=len(splats['means']),
                elapsed_s=round(time.time() - tic, 1), gpu_gb=round(torch.cuda.max_memory_allocated() / 1024**3, 2))), flush=True)
        if (step + 1) in {1000, 7000, 15000, 22000, args.steps}:
            save(step + 1)
            evaluate(step + 1)
    print('TRAIN_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
