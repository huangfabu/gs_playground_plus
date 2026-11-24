"""Convert the local RGB point cloud to approximate Gaussians and collision voxels.

This initializes splats from samples; it does not train a 3DGS reconstruction.
Original assets are read only. Run from any directory with the project Python.
"""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT.parent / 'Lab_3D_reconstruction')
    parser.add_argument('--floor-y', type=float, default=-1.467)
    parser.add_argument('--voxel', type=float, default=0.018)
    args = parser.parse_args()
    out = ROOT / 'demo/navigation/lab_scene'
    out.mkdir(parents=True, exist_ok=True)
    source = args.source / 'assets/Lab_scenario_point_cloud.ply'
    raw = PlyData.read(source)['vertex'].data
    xyz = np.column_stack([raw[k] for k in 'xyz'])
    rgb = np.column_stack([raw[k] for k in ('red', 'green', 'blue')])
    # Right-handed rotation +90 degrees about X: (x,y,z) -> (x,-z,y).
    xyz = xyz[:, [0, 2, 1]] * [1, -1, 1]
    xyz[:, 2] -= args.floor_y
    valid = np.isfinite(xyz).all(axis=1)
    # Remove distant scanning artifacts, retaining the central reconstructed room.
    low, high = np.quantile(xyz[valid], [.005, .995], axis=0)
    valid &= ((xyz >= low) & (xyz <= high)).all(axis=1)
    valid &= (xyz[:, 2] >= -.12) & (xyz[:, 2] <= 4.5)
    xyz, rgb = xyz[valid], rgb[valid]
    _, ids = np.unique(np.floor(xyz / args.voxel).astype(np.int32), axis=0, return_index=True)
    xyz, rgb = xyz[ids], rgb[ids]
    distances, _ = cKDTree(xyz).query(xyz, k=4, workers=-1)
    sigma = np.clip(np.sqrt(np.mean(distances[:, 1:] ** 2, axis=1)) * .65, .008, .06)
    fields = ['x', 'y', 'z', 'nx', 'ny', 'nz']
    fields += [f'f_dc_{i}' for i in range(3)]
    fields += [f'f_rest_{i}' for i in range(45)]
    fields += ['opacity'] + [f'scale_{i}' for i in range(3)] + [f'rot_{i}' for i in range(4)]
    splats = np.zeros(len(xyz), dtype=[(k, '<f4') for k in fields])
    for i, key in enumerate('xyz'):
        splats[key] = xyz[:, i]
        splats[f'f_dc_{i}'] = (rgb[:, i] / 255. - .5) / .28209479177387814
        splats[f'scale_{i}'] = np.log(sigma)
    splats['opacity'] = np.log(.9 / .1)
    splats['rot_0'] = 1
    PlyData([PlyElement.describe(splats, 'vertex')]).write(out / 'point_cloud.ply')

    # Conservative 15 cm occupied voxels, not a convex hull around the whole room.
    cell = .15
    obstacles = xyz[(xyz[:, 2] > .18) & (xyz[:, 2] < 2.4)]
    voxels, counts = np.unique(np.floor(obstacles / cell).astype(int), axis=0, return_counts=True)
    centers = (voxels[counts >= 5] + .5) * cell
    # Pick a supported, open floor location near the origin.
    floor = xyz[np.abs(xyz[:, 2]) < .05]
    candidates = np.unique(np.round(floor[:, :2] / .25) * .25, axis=0)
    clearance = cKDTree(centers[:, :2]).query(candidates)[0]
    available = candidates[clearance > .75]
    if len(available) == 0:
        raise RuntimeError('No safe spawn found; inspect the coordinate transform.')
    spawn = available[np.argmin(np.linalg.norm(available, axis=1))]
    mujoco = ET.Element('mujoco', model='lab_reconstruction')
    ET.SubElement(mujoco, 'option', timestep='0.002', gravity='0 0 -9.81')
    asset = ET.SubElement(mujoco, 'asset')
    mesh = args.source / 'Lab_scenario_textured_mesh_obj/mesh.obj'
    ET.SubElement(asset, 'mesh', name='lab_visual', file=str(mesh.resolve()))
    world = ET.SubElement(mujoco, 'worldbody')
    ET.SubElement(world, 'light', pos='0 0 5', dir='0 0 -1', directional='true')
    ET.SubElement(world, 'geom', name='floor', type='plane', size='20 20 .1', rgba='.3 .3 .3 1', friction='.9 .01 .001')
    body = ET.SubElement(world, 'body', name='scene')
    ET.SubElement(body, 'geom', name='lab_visual', type='mesh', mesh='lab_visual',
                  pos=f'0 0 {-args.floor_y}', quat='.7071067812 .7071067812 0 0',
                  contype='0', conaffinity='0', group='2', rgba='.7 .7 .7 1')
    for i, center in enumerate(centers):
        ET.SubElement(body, 'geom', name=f'collision_{i}', type='box',
                      pos=' '.join(map(str, center)), size='.075 .075 .075',
                      group='3', rgba='.8 .5 .1 0', friction='.9 .01 .001')
    ET.indent(mujoco)
    ET.ElementTree(mujoco).write(out / 'scene.xml', encoding='unicode')
    metadata = dict(source=str(source.resolve()), source_points=len(raw), gaussians=len(xyz),
                    floor_y=args.floor_y, rotation='x,-z,y', collision_voxels=len(centers),
                    spawn_xy=spawn.tolist(), bounds=[xyz.min(0).tolist(), xyz.max(0).tolist()],
                    limitations='Untrained RGB splats; approximate voxel collisions; source units assumed meters.')
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    config = dict(robot='go2', scene='lab_scene/scene.xml', scene_gaussians={'scene': 'lab_scene/point_cloud.ply'},
                  assets_dir='assets', robot_gs_dir='assets/go2', auto_reset=True,
                  spawn_position=[*spawn.tolist(), .445], prompt='Navigate in the reconstructed laboratory')
    (ROOT / 'demo/navigation/configs/go2_lab.json').write_text(json.dumps(config, indent=2) + '\n')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
