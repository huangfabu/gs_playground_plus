"""Create a video-only workspace and floor-based world frame. Never reads scan assets."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import open3d as o3d
import pycolmap

ROOT = Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--camera-height',type=float,default=1.6)
    p.add_argument('--sfm-workspace',type=Path,default=ROOT/'reconstruction_video_only')
    a=p.parse_args()
    if a.camera_height <= 0: raise ValueError('Height must be positive')
    out=ROOT/'reconstruction_video_only'; out.mkdir(exist_ok=True)
    # These are exclusively video-derived outputs, without any previous world transform.
    source=a.sfm_workspace.resolve()
    if not (out/'dataset').exists(): shutil.copytree(source/'dataset',out/'dataset')
    if source != out: shutil.copy2(source/'frames_manifest.json',out/'frames_manifest.json')
    rec=pycolmap.Reconstruction(str(out/'dataset/sparse'))
    frames=sorted(rec.images.values(),key=lambda x:x.name)
    poses=np.array([im.cam_from_world().inverse().matrix() for im in frames])
    points=np.array([v.xyz for v in rec.points3D.values() if v.error<2])
    up=-poses[:,:3,1].mean(0);up/=np.linalg.norm(up)
    # With little camera roll, image-right stays horizontal even when the
    # operator tilts the lens down. Several headings constrain gravity.
    _, singular, axes = np.linalg.svd(poses[:, :3, 0], full_matrices=False)
    vertical_source = 'mean image up'
    if singular[1] > .12 * singular[0] and singular[2] < .18 * singular[1]:
        vertical = axes[-1] * np.sign(axes[-1] @ up)
        if vertical @ up > .75:
            up = vertical
            vertical_source = 'normal to camera right axes'
    pc=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    o3d.utility.random.seed(42)
    candidates=[]
    remaining=pc
    for _ in range(10):
        if len(remaining.points) < 3: break
        plane,idx=remaining.segment_plane(.035,3,2000)
        plane=np.array(plane)*np.sign(np.dot(plane[:3],up))
        height=poses[:,:3,3]@plane[:3]+plane[3]
        pts=np.asarray(remaining.points)[idx].copy()
        below = np.mean(points @ plane[:3] + plane[3] < -.07)
        if plane[:3]@up>.95 and np.quantile(height,.05)>0 and below < .15 and len(idx)>=max(30,.01*len(points)):
            candidates.append((len(idx),plane,pts))
        remaining=remaining.select_by_index(idx,invert=True)
    if not candidates: raise RuntimeError('No supported horizontal floor found')
    count,plane,floor=max(candidates,key=lambda x:x[0])
    z=plane[:3]
    x=poses[min(6,len(poses)-1),:3,0].copy();x-=z*np.dot(x,z);x/=np.linalg.norm(x)
    y=np.cross(z,x);rotation=np.stack([x,y,z])
    height=poses[:,:3,3]@z+plane[3]
    scale=a.camera_height/np.median(height)
    origin=np.median(floor,axis=0);origin-=z*(origin@z+plane[3])
    transform=np.eye(4);transform[:3,:3]=scale*rotation;transform[:3,3]=-scale*rotation@origin
    report=dict(matrix=transform.tolist(),scale=float(scale),floor_plane_sfm=plane.tolist(),
        vertical_source=vertical_source, floor_support=count,assumed_median_camera_height_m=a.camera_height,
        scale_status='ESTIMATED from assumed median camera height, not measured',
        source='Video-derived COLMAP data only; no scan alignment or old trained model',
        camera_heights_m=(height*scale).tolist())
    (out/'world_transform.json').write_text(json.dumps(report,indent=2))
    pc.transform(transform);o3d.io.write_point_cloud(str(out/'sparse_world.ply'),pc)
    print('VIDEO_FRAME_OK',json.dumps({k:v for k,v in report.items() if k not in ['camera_heights_m','matrix']}),flush=True)

if __name__=='__main__':main()
