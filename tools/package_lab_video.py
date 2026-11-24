"""Package a trained PLY and calibrated camera into the navigation demo."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--step', type=int, default=30000)
    args = parser.parse_args()
    trained = ROOT / 'reconstruction/trained'
    source = trained / f'point_cloud_{args.step}.ply'
    metrics = json.loads((trained / f'metrics_{args.step}.json').read_text())
    alignment = json.loads((ROOT / 'reconstruction/world_transform.json').read_text())
    if not source.exists() or alignment.get('fitness', 0) < .55:
        raise RuntimeError('Trained asset or validated scan alignment is missing')
    nav = ROOT / 'demo/navigation'
    output = nav / 'lab_video_scene'
    output.mkdir(exist_ok=True)
    shutil.copy2(source, output / 'point_cloud.ply')
    shutil.copy2(nav / 'lab_scene/scene.xml', output / 'scene.xml')
    rec = pycolmap.Reconstruction(str(ROOT / 'reconstruction/dataset/sparse'))
    frames = sorted(rec.images.values(), key=lambda im: im.name)
    frame = frames[6]
    camera = rec.cameras[frame.camera_id]
    fovy = float(np.degrees(2 * np.arctan(camera.height / (2 * camera.focal_length_y))))
    pose = frame.cam_from_world().inverse().matrix()
    transform = np.array(alignment['matrix'])
    scale = np.linalg.norm(transform[:3, 0])
    position = transform[:3, :3] @ pose[:3, 3] + transform[:3, 3]
    rotation = transform[:3, :3] @ pose[:3, :3] / scale
    rotation = rotation @ np.diag([1, -1, -1])  # COLMAP to OpenGL camera axes
    camera_pose = np.r_[position, Rotation.from_matrix(rotation).as_quat()].tolist()
    config = json.loads((nav / 'configs/go2_lab.json').read_text())
    config.update(scene='lab_video_scene/scene.xml',
                  scene_gaussians={'scene': 'lab_video_scene/point_cloud.ply'},
                  save_dir='data/navigation_lab_video', gs_fullscreen=True, gs_dual_view=True,
                  render_size=[960, 540], system_camera_pose=camera_pose, system_camera_fovy=fovy,
                  follower_camera_position=[-1.5, 0, 1.2],
                  prompt='Navigate in the laboratory reconstructed from real video')
    (nav / 'configs/go2_lab_video.json').write_text(json.dumps(config, indent=2) + '\n')
    metadata = dict(method='gsplat 1.5.3 MCMC trained on video images', step=args.step,
        source_videos=['1.mp4', '2.mp4'], duplicate_video='3.mp4 equals 1.mp4',
        metrics=metrics, alignment=alignment, initial_camera_frame=frame.name,
        collision='Existing scan mesh visual and approximate 15cm voxel collision geometry',
        limitations='Unobserved regions are not guaranteed; physical scale inherited from previous scan.')
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('PACKAGED', output, 'PSNR', metrics['mean_psnr'], 'SSIM', metrics['mean_ssim'])


if __name__ == '__main__':
    main()
