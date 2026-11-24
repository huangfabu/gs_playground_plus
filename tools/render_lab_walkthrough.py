"""Render a video of the trained scene from recovered capture camera poses."""
import json
import argparse
import os
from pathlib import Path
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = str(ROOT / '.venv/bin') + os.pathsep + os.environ['PATH']
os.environ.setdefault('TORCH_EXTENSIONS_DIR', str(ROOT / '.runtime-cache/torch_extensions'))
os.environ.setdefault('XDG_CACHE_HOME', str(ROOT / '.runtime-cache'))
os.environ.setdefault('MAX_JOBS', '4')
import pycolmap
from gaussian_renderer import GSRenderer
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, default=ROOT / 'reconstruction')
    parser.add_argument('--asset', type=Path, default=ROOT / 'demo/navigation/lab_video_scene/point_cloud.ply')
    parser.add_argument('--output', type=Path, default=ROOT / 'validation/video_scene')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rec = pycolmap.Reconstruction(str(args.workspace / 'dataset/sparse'))
    alignment = json.loads((args.workspace / 'world_transform.json').read_text())
    transform = np.array(alignment['matrix'])
    scale = np.linalg.norm(transform[:3, 0])
    renderer = GSRenderer({'background': str(args.asset.resolve())})
    width, height = 960, 540
    process = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo',
        '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', '12', '-i', '-',
        '-c:v', 'libx264', '-preset', 'fast', '-crf', '19', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(out / 'walkthrough.mp4')], stdin=subprocess.PIPE)
    try:
        for i, im in enumerate(sorted(rec.images.values(), key=lambda x: x.name)):
            pose = im.cam_from_world().inverse().matrix()
            position = transform[:3, :3] @ pose[:3, 3] + transform[:3, 3]
            rotation = transform[:3, :3] @ pose[:3, :3] / scale @ np.diag([1, -1, -1])
            cam = rec.cameras[im.camera_id]
            fovy = np.degrees(2 * np.arctan(cam.height / (2 * cam.focal_length_y)))
            rgb, depth = renderer.render_batch(position[None], rotation.reshape(1, 9), height, width, np.array([fovy]))
            pixels = (rgb[0].detach().cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
            process.stdin.write(pixels.tobytes())
            if i in [6, 50, 100, 180, 230]:
                Image.fromarray(pixels).save(out / f'capture_view_{i}.png')
            if i % 50 == 0:
                print('VIDEO_FRAME', i, flush=True)
    finally:
        process.stdin.close()
        code = process.wait()
    if code:
        raise RuntimeError(f'ffmpeg failed: {code}')
    print('WALKTHROUGH_OK', out / 'walkthrough.mp4', flush=True)


if __name__ == '__main__':
    main()
