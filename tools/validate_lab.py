"""Exercise laboratory physics and save actual Gaussian-rendered camera views."""
import json
import argparse
import hashlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = str(ROOT / '.venv/bin') + os.pathsep + os.environ['PATH']
os.environ.setdefault('XDG_CACHE_HOME', str(ROOT / '.runtime-cache'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.runtime-cache/matplotlib'))
os.environ.setdefault('TORCH_EXTENSIONS_DIR', str(ROOT / '.runtime-cache/torch_extensions'))
os.environ.setdefault('MAX_JOBS', '4')
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '8.9')
sys.path.insert(0, str(ROOT / 'demo/navigation'))
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image
import torch
from motrixsim import msd, SceneData, step
from gaussian_renderer import GSRendererMotrixSim
from robot_locomotion import apply_initial_qpos, collect_robot_gaussians, apply_gaussian_links
from utils.robot import Go2Robot
from utils.policy import Go2LocomotionPolicy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='go2_lab.json')
    parser.add_argument('--output', default='validation')
    parser.add_argument('--walk', action='store_true')
    args = parser.parse_args()
    nav = ROOT / 'demo/navigation'
    config = json.loads((nav / 'configs' / args.config).read_text())
    scene = msd.from_file(str(nav / config['scene']))
    scene.attach(msd.from_file(str(Go2Robot.mjcf_path)))
    model = scene.build()
    data = SceneData(model)
    apply_initial_qpos(data, model, None, config['spawn_position'])
    robot = Go2Robot(model.get_body('base'))
    policy = Go2LocomotionPolicy(robot)
    initial = robot.base_pose(data).tolist()
    for i in range(1500):
        if i % 10 == 0:
            policy.step(data, np.zeros(3))
        step(model, data)
    final = robot.base_pose(data).tolist()
    assert np.isfinite(data.dof_pos).all(), 'Nonfinite simulation state'
    assert not policy.is_fallen(data), 'Robot fell during standing check'
    assert .15 < final[2] < .8, f'Unexpected standing height {final[2]}'
    print('PHYSICS_OK', initial, final, flush=True)
    walking = None
    if args.walk:
        start_xy = np.array(final[:2])
        for i in range(1000):
            if i % 10 == 0:
                policy.step(data, np.array([.25, 0, 0]))
            step(model, data)
        walked_pose = robot.base_pose(data).tolist()
        distance = float(np.linalg.norm(np.array(walked_pose[:2]) - start_xy))
        assert not policy.is_fallen(data), 'Robot fell during walking check'
        assert distance > .1, f'Robot did not walk: {distance}'
        walking = dict(steps=1000, displacement_m=distance, final_pose=walked_pose)
        print('WALK_OK', walking, flush=True)
    gaussians = {name: str(nav / path) for name, path in config['scene_gaussians'].items()}
    robot_gs, links = collect_robot_gaussians('go2', model, nav / 'assets/go2')
    gaussians.update(robot_gs)
    renderer = GSRendererMotrixSim(gaussians, model)
    apply_gaussian_links(renderer, model, links)
    renderer.update_gaussians(data)
    output = ROOT / args.output
    output.mkdir(exist_ok=True, parents=True)
    images = []
    for i, angle in enumerate([0, np.pi / 2, np.pi, -np.pi / 2]):
        forward = np.array([np.cos(angle), np.sin(angle), -.12])
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        quat = Rotation.from_matrix(np.column_stack([right, up, -forward])).as_quat()
        camera = SimpleNamespace(pose=np.r_[config['spawn_position'][:2], 1.4, quat])
        rgb, _ = renderer.render(model, data, [-1], 800, 600, system_camera=camera)[-1]
        pixels = rgb.detach().cpu().numpy()
        if pixels.dtype != np.uint8:
            pixels = (pixels.clip(0, 1) * 255).astype(np.uint8)
        assert pixels.std() > 5, 'Empty render'
        image = Image.fromarray(pixels)
        image.save(output / f'lab_view_{i}.png')
        images.append(image)
    mosaic = Image.new('RGB', (1600, 1200))
    for i, image in enumerate(images):
        mosaic.paste(image, ((i % 2) * 800, (i // 2) * 600))
    mosaic.save(output / 'lab_views.png')
    asset_hashes = {name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                    for name, path in gaussians.items() if name in config['scene_gaussians']}
    report = dict(config=args.config, scene_asset_sha256=asset_hashes,
                  gpu=torch.cuda.get_device_name(), initial_pose=initial, final_pose=final,
                  physics_steps=1500, timestep=model.options.timestep, views=4,
                  walking=walking,
                  peak_gpu_memory_mb=torch.cuda.max_memory_allocated() / 1024**2)
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('RENDER_OK', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
