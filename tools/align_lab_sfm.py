"""Estimate a similarity transform from SfM to the existing laboratory scan."""
import json
from pathlib import Path
import numpy as np
import open3d as o3d
import pycolmap

ROOT = Path(__file__).resolve().parents[1]
REG = o3d.pipelines.registration


def cloud(points, colors=None):
    result = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    if colors is not None:
        result.colors = o3d.utility.Vector3dVector(colors)
    return result


def features(pc, voxel):
    pc = pc.voxel_down_sample(voxel)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 3, max_nn=30))
    return pc, REG.compute_fpfh_feature(pc, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 6, max_nn=100))


def main():
    report = json.loads((ROOT / 'reconstruction/sfm_report.json').read_text())
    rec = pycolmap.Reconstruction(str(ROOT / 'reconstruction/sparse' / str(report['best'])))
    points = np.array([p.xyz for p in rec.points3D.values()])
    colors = np.array([p.color for p in rec.points3D.values()]) / 255.
    errors = np.array([p.error for p in rec.points3D.values()])
    lo, hi = np.quantile(points, [.01, .99], axis=0)
    valid = ((points >= lo) & (points <= hi)).all(1) & (errors < 2)
    source = cloud(points[valid], colors[valid])
    target = o3d.io.read_point_cloud(str(ROOT.parent / 'Lab_3D_reconstruction/assets/Lab_scenario_point_cloud.ply'))
    xyz = np.asarray(target.points)[:, [0, 2, 1]] * [1, -1, 1]
    xyz[:, 2] += 1.467
    valid = (np.abs(xyz[:, 0]) < 10) & (np.abs(xyz[:, 1]) < 10) & (xyz[:, 2] > -.1) & (xyz[:, 2] < 3.5)
    target = cloud(xyz[valid], np.asarray(target.colors)[valid])
    target, target_features = features(target, .12)
    source_extent = np.linalg.norm(np.quantile(np.asarray(source.points), .95, axis=0) - np.quantile(np.asarray(source.points), .05, axis=0))
    target_extent = np.linalg.norm(np.quantile(np.asarray(target.points), .95, axis=0) - np.quantile(np.asarray(target.points), .05, axis=0))
    guess = target_extent / source_extent
    up = np.mean([-im.cam_from_world().inverse().rotation.matrix()[:, 1] for im in rec.images.values() if im.has_pose], axis=0)
    up /= np.linalg.norm(up)
    candidates = []
    o3d.utility.random.seed(42)
    for factor in [.65, .85, 1., 1.2, 1.5]:
        scale = guess * factor
        scaled, feat = features(cloud(np.asarray(source.points) * scale, np.asarray(source.colors)), .12)
        fit = REG.registration_ransac_based_on_feature_matching(scaled, target, feat, target_features,
            True, .24, REG.TransformationEstimationPointToPoint(True), 3,
            [REG.CorrespondenceCheckerBasedOnEdgeLength(.8), REG.CorrespondenceCheckerBasedOnDistance(.24)],
            REG.RANSACConvergenceCriteria(150000, .999))
        fit = REG.registration_icp(scaled, target, .24, fit.transformation,
            REG.TransformationEstimationPointToPoint(True), REG.ICPConvergenceCriteria(max_iteration=80))
        transform = fit.transformation.copy()
        transform[:3, :3] *= scale
        total_scale = np.linalg.norm(transform[:3, 0])
        vertical = float((transform[:3, :3] @ up)[2] / total_scale)
        result = dict(scale=total_scale, fitness=fit.fitness, rmse=fit.inlier_rmse,
                      up_alignment=vertical, matrix=transform.tolist())
        candidates.append(result)
        print('CANDIDATE', json.dumps(result), flush=True)
    (ROOT / 'reconstruction/alignment_candidates.json').write_text(json.dumps(candidates, indent=2))
    valid = [c for c in candidates if c['up_alignment'] > .9 and c['fitness'] > .55 and c['rmse'] < .17]
    if not valid:
        raise RuntimeError('Automatic scan alignment did not pass quality thresholds; inspect candidates.')
    best = max(valid, key=lambda c: c['fitness'] - c['rmse'])
    best['scale_status'] = 'Aligned to existing laboratory scan; inherits its assumed meter scale.'
    (ROOT / 'reconstruction/world_transform.json').write_text(json.dumps(best, indent=2))
    source.transform(np.array(best['matrix']))
    o3d.io.write_point_cloud(str(ROOT / 'reconstruction/aligned_sfm.ply'), source)
    print('ALIGNMENT_OK', json.dumps(best), flush=True)


if __name__ == '__main__':
    main()
