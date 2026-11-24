"""Calibrated multi-pair stereo from video only; fuse mutually supported surfaces."""
import argparse
import json
import os
from pathlib import Path
import cv2
import numpy as np
import open3d as o3d
import pycolmap

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reconstruction_video_only'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stereo-width', type=int, default=800)
    parser.add_argument('--max-depth', type=float, default=8)
    parser.add_argument('--scene-radius', type=float, default=7)
    parser.add_argument('--scene-height', type=float, default=3.2)
    args = parser.parse_args()
    cv2.setNumThreads(min(4, int(os.getenv('OMP_NUM_THREADS', '4'))))
    rec=pycolmap.Reconstruction(str(OUT/'dataset/sparse'))
    frames=sorted(rec.images.values(),key=lambda x:x.name)
    poses=np.array([im.cam_from_world().inverse().matrix() for im in frames])
    transform=np.array(json.loads((OUT/'world_transform.json').read_text())['matrix'])
    scale=np.linalg.norm(transform[:3,0])
    centers=poses[:,:3,3]; directions=poses[:,:3,2]
    all_xyz=[];all_rgb=[];all_pair=[];reports=[];used=set()
    width = args.stereo_width
    short_sequence = len(frames) < 100
    for i in range(0,len(frames),1 if short_sequence else 2):
        baseline=np.linalg.norm(centers-centers[i],axis=1)*scale
        angle=np.degrees(np.arccos(np.clip(directions@directions[i],-1,1)))
        options=np.where((baseline>(.045 if short_sequence else .09))&(baseline<.45)&(angle<18))[0]
        if not len(options):continue
        options=sorted(options,key=lambda j: abs(baseline[j]-.20)+angle[j]*.012)
        for j in options[:6 if short_sequence else 2]:
            if tuple(sorted((i,int(j)))) in used:continue
            used.add(tuple(sorted((i,int(j)))))
            pair=[i,int(j)]
            # Put the second camera on the right, making positive horizontal disparities.
            t=(centers[j]-centers[i])@poses[i,:3,:3]
            if abs(t[0])<abs(t[1])*1.3 or abs(t[0])<abs(t[2])*.6:continue
            if t[0]<0:pair.reverse()
            ia,ib=pair; ca=rec.cameras[frames[ia].camera_id];cb=rec.cameras[frames[ib].camera_id]
            height=round(ca.height*width/ca.width);size=(width,height)
            Ka=ca.calibration_matrix().copy();Kb=cb.calibration_matrix().copy()
            Ka[0] *= width / ca.width; Ka[1] *= height / ca.height
            Kb[0] *= width / cb.width; Kb[1] *= height / cb.height
            Ra=poses[ia,:3,:3];Rb=poses[ib,:3,:3]
            R=Rb.T@Ra;T=Rb.T@(centers[ia]-centers[ib])
            r1,r2,p1,p2,Q,roi1,roi2=cv2.stereoRectify(Ka,None,Kb,None,size,R,T,flags=cv2.CALIB_ZERO_DISPARITY,alpha=0)
            if abs(p2[1,3])>abs(p2[0,3]) or p2[0,3]>=0:continue
            imgs=[]
            for idx,K,rr,pp in [(ia,Ka,r1,p1),(ib,Kb,r2,p2)]:
                src=cv2.imread(str(OUT/'dataset/images'/frames[idx].name));src=cv2.resize(src,size)
                mx,my=cv2.initUndistortRectifyMap(K,None,rr,pp,size,cv2.CV_32FC1)
                imgs.append(cv2.remap(src,mx,my,cv2.INTER_LINEAR))
            gray=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in imgs]
            kwargs=dict(numDisparities=128,blockSize=5,P1=8*25,P2=32*25,disp12MaxDiff=1,
                uniquenessRatio=12,speckleWindowSize=80,speckleRange=2,preFilterCap=31,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
            d=cv2.StereoSGBM_create(minDisparity=0,**kwargs).compute(*gray).astype(float)/16
            dr=cv2.StereoSGBM_create(minDisparity=-128,**kwargs).compute(gray[1],gray[0]).astype(float)/16
            yy,xx=np.indices(d.shape);xr=np.rint(xx-d).astype(int);inside=(xr>=0)&(xr<width)
            xr=xr.clip(0,width-1)
            valid=inside&(d>1)&(d<126)&(np.abs(d+dr[yy,xr])<1.25)
            valid &= np.abs(gray[0].astype(float)-gray[1][yy,xr].astype(float))<35
            xyzrect=cv2.reprojectImageTo3D(d.astype(np.float32),Q)
            xyzcam=xyzrect@r1
            xyzworld=xyzcam@Ra.T+centers[ia]
            xyz=xyzworld@transform[:3,:3].T+transform[:3,3]
            valid &= np.isfinite(xyz).all(2)&(xyzcam[:,:,2]*scale>.25)&(xyzcam[:,:,2]*scale<args.max_depth)
            valid &= (xyz[:,:,2]>-.12)&(xyz[:,:,2]<args.scene_height)&(np.abs(xyz[:,:,:2])<args.scene_radius).all(2)
            # Sample every second pixel; fusion below counts distinct pairs, not pixel density.
            valid[1::2,:]=False;valid[:,1::2]=False
            pts=xyz[valid];colors=imgs[0][valid,::-1]/255.
            if len(pts)<300:continue
            keys=np.floor(pts/.035).astype(np.int32)
            _,ids=np.unique(keys,axis=0,return_index=True)
            all_xyz.append(pts[ids]);all_rgb.append(colors[ids]);all_pair.append(np.full(len(ids),len(reports)))
            reports.append(dict(left=frames[ia].name,right=frames[ib].name,baseline_m=float(baseline[j]),points=len(ids)))
            if len(reports)%10==0:print('STEREO_PAIRS',len(reports),'points',sum(map(len,all_xyz)),flush=True)
    if not reports:raise RuntimeError('No valid stereo pairs')
    xyz=np.concatenate(all_xyz);rgb=np.concatenate(all_rgb);pairids=np.concatenate(all_pair)
    keys=np.floor(xyz/.05).astype(int)
    unique,inverse=np.unique(keys,axis=0,return_inverse=True)
    keypairs=np.unique(np.column_stack([inverse,pairids]),axis=0)
    votes=np.bincount(keypairs[:,0],minlength=len(unique))
    counts=np.bincount(inverse);pts=np.column_stack([np.bincount(inverse,weights=xyz[:,i])/counts for i in range(3)])
    colors=np.column_stack([np.bincount(inverse,weights=rgb[:,i])/counts for i in range(3)])
    keep=votes>=3
    pc=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[keep]));pc.colors=o3d.utility.Vector3dVector(colors[keep])
    pc,ind=pc.remove_statistical_outlier(nb_neighbors=20,std_ratio=2.)
    o3d.io.write_point_cloud(str(OUT/'dense_world.ply'),pc)
    np.savez_compressed(OUT/'dense_support.npz',points=pts[keep][ind],colors=colors[keep][ind],pair_votes=votes[keep][ind])
    report=dict(method='Calibrated rectified SGBM with left-right and photometric consistency; >=3 distinct stereo-pair votes per 5cm cell',
        pairs=reports,raw_points=len(xyz),fused_points=len(pc.points),scale='estimated',external_scan_used=False)
    (OUT/'geometry_report.json').write_text(json.dumps(report,indent=2))
    print('DENSE_OK',len(reports),'pairs',len(pc.points),'points',flush=True)

if __name__=='__main__':main()
