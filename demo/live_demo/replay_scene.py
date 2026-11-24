"""Render the supplied cup-hanging trajectory in the reconstructed scene."""
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scene_workstation import arm_surfaces, choose_position, extract_station
import replay
from gaussian_renderer import GSRendererMotrixSim

ROOT = Path(__file__).resolve().parents[2]
NAV = ROOT / 'demo/navigation'


def main():
    config = json.loads((NAV / 'configs/go2_lab_video_only.json').read_text())
    world = replay.mx.msd.from_file(str(replay.MODEL_XML))
    replay.apply_scene_overrides(world)
    room = ET.parse(NAV / config['scene']).getroot()
    room.find(".//geom[@name='floor']").set('name', 'reconstructed_floor')
    wide = np.array(config['system_camera_pose'])
    dense = np.load(ROOT / 'reconstruction_video_only/dense_support.npz')['points']
    offset, report = choose_position(dense, room, wide)
    for element in (room.find(".//body[@name='scene']"), room.find(".//geom[@name='reconstructed_floor']")):
        position = np.fromstring(element.get('pos', '0 0 0'), sep=' ') - offset
        element.set('pos', ' '.join(map(str, position)))
    wide[:3] -= offset
    # Aim the overview at the station from the calibrated laboratory camera position.
    forward = np.array([.27, .05, .95]) - wide[:3]
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0,0,1])
    right /= np.linalg.norm(right)
    wide[3:] = Rotation.from_matrix(np.column_stack([right,np.cross(right,forward),-forward])).as_quat()
    world.attach(replay.mx.msd.from_str(ET.tostring(room, encoding='unicode')))
    out = ROOT / 'validation/arm_scene'
    out.mkdir(parents=True, exist_ok=True)
    support = out / 'workstation.ply'
    report['station_splats'] = extract_station(replay.ROBOT_DIR, world, str(support))
    print(report, flush=True)
    model = world.build()
    data = replay.SceneData(model)
    trajectory, fps = replay.load_replay_data_dir(replay.DEMO_DIR / 'replay_data_16', 1, '0,0')
    assets = replay.task_gaussians()
    assets.update(arm_surfaces(replay.ROBOT_DIR, out))
    assets['background'] = str(support)
    assets['scene'] = str(NAV / config['scene_gaussians']['scene'])
    renderer = GSRendererMotrixSim(assets, model)
    wrist = model.cameras['hand_cam']
    front = model.cameras['front']
    target = out / 'hang_cup.mp4'
    temp = out / 'hang_cup.partial.mp4'
    encoder = subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s','2304x576','-r',str(fps),'-i','-','-c:v','libx264','-crf','16','-threads','4','-pix_fmt','yuv420p',str(temp)],
        stdin=subprocess.PIPE)
    wrist_positions = []
    try:
        for i, positions in enumerate(trajectory[:, 0]):
            data.set_dof_pos(positions, model)
            model.forward_kinematic(data)
            renderer.update_gaussians(data)
            poses = np.stack([wide, front.get_pose(data), wrist.get_pose(data)])
            wrist_positions.append(poses[2, :3].copy())
            rotations = Rotation.from_quat(poses[:, 3:]).as_matrix().reshape(3, 9)
            rgb, _ = renderer.render_batch(poses[:, :3], rotations, 576, 768,
                np.array([65.,front.fovy,wrist.fovy]))
            frame = (np.concatenate(rgb.detach().cpu().numpy(), axis=1).clip(0,1)*255).astype('uint8')
            for j, label in enumerate(('Laboratory', 'Task camera', 'Wrist camera')):
                cv2.rectangle(frame, (768*j,0),(768*j+150,32),(25,25,25),-1)
                cv2.putText(frame,label,(768*j+8,23),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA)
            encoder.stdin.write(frame.tobytes())
            if i == len(trajectory)//2:
                cv2.imwrite(str(out/'preview.jpg'), frame[:,:,::-1])
    finally:
        encoder.stdin.close()
        status = encoder.wait()
    if status:
        raise RuntimeError(f'ffmpeg failed ({status})')
    report['wrist_travel_bounds_m'] = np.ptp(wrist_positions,axis=0).tolist()
    report['frames'] = len(trajectory)
    (out/'placement.json').write_text(json.dumps(report,indent=2))
    temp.replace(target)
    print(f'{len(trajectory)} frames at {fps} fps: {target}')

if __name__ == '__main__':
    main()
