"""Build standalone scene and collision geometry using only video-derived results."""
import argparse
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
import numpy as np
import open3d as o3d
import pycolmap
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'reconstruction_video_only'

def voxel_mesh(keys,cell):
    occupied=set(map(tuple,keys)); vertices=[];faces=[]
    # Each exposed face is outward facing; hidden internal faces are omitted.
    patterns=[((1,0,0),[(1,0,0),(1,1,0),(1,1,1),(1,0,1)]),
      ((-1,0,0),[(0,0,0),(0,0,1),(0,1,1),(0,1,0)]),
      ((0,1,0),[(0,1,0),(0,1,1),(1,1,1),(1,1,0)]),
      ((0,-1,0),[(0,0,0),(1,0,0),(1,0,1),(0,0,1)]),
      ((0,0,1),[(0,0,1),(1,0,1),(1,1,1),(0,1,1)]),
      ((0,0,-1),[(0,0,0),(0,1,0),(1,1,0),(1,0,0)])]
    for key in keys:
        for normal,corners in patterns:
            if tuple(key+normal) in occupied:continue
            n=len(vertices);vertices.extend((key+np.array(corners))*cell)
            faces.extend([[n,n+1,n+2],[n,n+2,n+3]])
    mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(faces))
    mesh.remove_duplicated_vertices();mesh.compute_vertex_normals();return mesh

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--step', type=int, default=30000)
    parser.add_argument('--collision-cell', type=float, default=.12)
    parser.add_argument('--collision-min-points', type=int, default=3)
    parser.add_argument('--collision-min-height', type=float, default=.16)
    parser.add_argument('--collision-max-height', type=float, default=2.5)
    parser.add_argument('--spawn-clearance', type=float, default=.5)
    parser.add_argument('--render-width', type=int, default=960)
    parser.add_argument('--render-height', type=int, default=540)
    a = parser.parse_args()
    nav=ROOT/'demo/navigation';out=nav/'lab_video_only_scene';out.mkdir(exist_ok=True)
    trained=WORK/'trained'/f'point_cloud_{a.step}.ply'
    if not trained.exists():raise FileNotFoundError(trained)
    dense=np.load(WORK/'dense_support.npz');xyz=dense['points']
    cell = a.collision_cell
    tf=json.loads((WORK/'world_transform.json').read_text())
    transform=np.array(tf['matrix'])
    scale=np.linalg.norm(transform[:3,0])
    rec=pycolmap.Reconstruction(str(WORK/'dataset/sparse'))
    def supported_cells(points):
        z = points[:, 2]
        selected = points[(z > a.collision_min_height) & (z < a.collision_max_height)]
        indices, counts = np.unique(np.floor(selected / cell).astype(int), axis=0, return_counts=True)
        return indices[counts >= a.collision_min_points]

    keys = supported_cells(xyz)
    stereo_cells = len(keys)
    if stereo_cells < 100:
        # Use independently triangulated landmarks seen in at least five images.
        tracks = [p.xyz for p in rec.points3D.values() if p.track.length() >= 5 and p.error < 1.]
        if tracks:
            world = np.asarray(tracks) @ transform[:3, :3].T + transform[:3, 3]
            settings = (WORK / 'geometry.settings').read_text().split()
            radius, ceiling = map(float, settings[-2:])
            world = world[(abs(world[:, :2]) < radius).all(axis=1) &
                          (world[:, 2] > -.12) & (world[:, 2] < ceiling)]
            combined = np.vstack([xyz, world])
            _, indices = np.unique(np.floor(combined / .05), axis=0, return_index=True)
            xyz = combined[indices]
            keys = supported_cells(xyz)
        print(f'Stereo supported {stereo_cells} collision cells; with tracked landmarks: {len(keys)}', flush=True)
    if len(keys) < 100:
        raise RuntimeError(f'Only {len(keys)} supported collision cells after multi-view fusion')
    centers = (keys + .5) * cell
    floor=xyz[np.abs(xyz[:,2])<.07]
    if len(floor)<100:raise RuntimeError('Insufficient observed floor')
    candidates=np.unique(np.round(floor[:,:2]/.15)*.15,axis=0)
    # Select space clear for body height and for a short forward walking check.
    low=centers[centers[:,2]<.85]
    tree=cKDTree(low[:,:2]);dist=tree.query(candidates)[0]
    ahead=tree.query(candidates+[.5,0])[0]
    available=(dist>a.spawn_clearance)&(ahead>a.spawn_clearance)
    if not available.any():raise RuntimeError('No safe supported spawn found')
    # Pick a recorded viewpoint and an observed patch together. Keep a short
    # forward path on the floor and the robot body within the camera framing.
    ground_tree = cKDTree(floor[:, :2])
    best = None
    for xy in candidates[available]:
        path = xy + np.column_stack([np.linspace(-.2,.55,9), np.zeros(9)])
        ground_gap = ground_tree.query(path)[0].mean()
        for im in sorted(rec.images.values(), key=lambda im: im.name):
            cam = rec.cameras[im.camera_id]
            pose = im.cam_from_world().inverse().matrix()
            eye = transform[:3,:3] @ pose[:3,3] + transform[:3,3]
            axes = transform[:3,:3] @ pose[:3,:3] / scale
            local = axes.T @ (np.r_[xy,.28] - eye)
            if local[2] <= .1:
                continue
            pixel = cam.calibration_matrix() @ local / local[2]
            error = np.linalg.norm(pixel[:2] / [cam.width,cam.height] - [.5,.58])
            score = error + .18 * abs(local[2]-1.8) + 2*ground_gap
            if best is None or score < best[0]:
                best = score, xy, im
    if best is None:
        raise RuntimeError('No spawn visible from a registered camera')
    _,spawn,frame = best
    bounds=np.quantile(floor[:,:2],[.005,.995],axis=0)
    root=ET.Element('mujoco',model='video_only_lab')
    ET.SubElement(root,'option',timestep='.002',gravity='0 0 -9.81')
    world=ET.SubElement(root,'worldbody')
    ET.SubElement(world,'light',pos='0 0 4',dir='0 0 -1',directional='true')
    mid=bounds.mean(0);half=(bounds[1]-bounds[0])/2+.2
    ET.SubElement(world,'geom',name='floor',type='box',pos=f'{mid[0]} {mid[1]} -.05',
        size=f'{half[0]} {half[1]} .05',rgba='.35 .35 .35 1',friction='.9 .01 .001')
    body=ET.SubElement(world,'body',name='scene')
    for i,center in enumerate(centers):
        ET.SubElement(body,'geom',name=f'video_collision_{i}',type='box',
            pos=' '.join(map(str,center)),size=' '.join([str(cell/2)]*3),
            group='3',rgba='.55 .65 .75 1',friction='.9 .01 .001')
    ET.indent(root);ET.ElementTree(root).write(out/'scene.xml',encoding='unicode')
    # Mesh is for inspection/export; collision uses the same occupied boxes directly.
    mesh=voxel_mesh(keys,cell);o3d.io.write_triangle_mesh(str(out/'collision_surface.obj'),mesh)
    shutil.copy2(trained,out/'point_cloud.ply')
    camera=rec.cameras[frame.camera_id]
    pose=frame.cam_from_world().inverse().matrix()
    position=transform[:3,:3]@pose[:3,3]+transform[:3,3]
    rotation=transform[:3,:3]@pose[:3,:3]/scale@np.diag([1,-1,-1])
    config=dict(robot='go2',scene='lab_video_only_scene/scene.xml',
        scene_gaussians={'scene':'lab_video_only_scene/point_cloud.ply'},assets_dir='assets',robot_gs_dir='assets/go2',
        auto_reset=True,spawn_position=[*spawn.tolist(),.445],gs_fullscreen=True,gs_dual_view=True,
        render_size=[a.render_width,a.render_height],system_camera_pose=np.r_[position,Rotation.from_matrix(rotation).as_quat()].tolist(),
        system_camera_fovy=float(np.degrees(2*np.arctan(camera.height/(2*camera.focal_length_y)))),
        follower_camera_position=[-1.5,0,1.2],save_dir='data/navigation_video_only',
        prompt='Navigate the reconstructed scene')
    (nav/'configs/go2_lab_video_only.json').write_text(json.dumps(config,indent=2))
    metadata=dict(source='video only',external_scan_used=False,step=a.step,world_transform=tf,
        stereo_cells=stereo_cells, initial_camera_frame=frame.name, collision_cells=len(keys),cell_size_m=cell,dense_points=len(xyz),floor_bounds=bounds.tolist(),
        spawn_clearance_m=float(tree.query(spawn)[0]),spawn_position=config['spawn_position'],
        metrics=json.loads((WORK/'trained'/f'metrics_{a.step}.json').read_text()),
        limitations=[f"Scale estimated from {tf['assumed_median_camera_height_m']}m median camera height, not measured",
            'Stereo misses unobserved or textureless surfaces; empty cells are not certified free space',
            'Collision mesh is a voxel approximation, not watertight reconstruction of all furniture',
            'Floor is a fitted flat support bounded by observed floor extent'])
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    print('VIDEO_ONLY_PACKAGED',len(keys),'collision cells; spawn',config['spawn_position'],flush=True)

if __name__=='__main__':main()
