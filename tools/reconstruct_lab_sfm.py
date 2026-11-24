"""Deduplicate videos, select sharp frames, then run COLMAP SfM and undistortion."""
import hashlib
import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import pycolmap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reconstruction'
IMAGES = OUT / 'frames'


def extract(video_dir, sample_fps):
    IMAGES.mkdir(parents=True, exist_ok=True)
    seen, manifest = {}, []
    for video in sorted(video_dir.glob('*.mp4')):
        digest = hashlib.sha256(video.read_bytes()).hexdigest()
        if digest in seen:
            manifest.append(dict(video=video.name, duplicate_of=seen[digest], sha256=digest))
            continue
        seen[digest] = video.name
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        bucket, candidates, records = -1, [], []
        frame_id = 0

        def save():
            if not candidates:
                return
            score, index, frame = max(candidates, key=lambda x: x[0])
            height, width = frame.shape[:2]
            group = IMAGES / video.name / f'{width}x{height}'
            group.mkdir(parents=True, exist_ok=True)
            name = (group / f'{index:06d}.jpg').relative_to(IMAGES).as_posix()
            if not cv2.imwrite(str(IMAGES / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 97]):
                raise IOError(f'Cannot save {name}')
            records.append(dict(name=name, time=index / fps, sharpness=score))

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            current = int(frame_id / fps * sample_fps)
            if current != bucket:
                save()
                candidates = []
                bucket = current
            if frame_id % 3 == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                score = cv2.Laplacian(gray, cv2.CV_32F).var()
                candidates.append((float(score), frame_id, frame))
            frame_id += 1
        save()
        cap.release()
        if not records:
            raise ValueError(f'No readable frames in {video}')
        sizes = sorted({Path(r['name']).parent.name for r in records})
        print('VIDEO_INPUT', video.name, sizes, len(records), flush=True)
        manifest.append(dict(video=video.name, sha256=digest, frame_sizes=sizes, selected_frames=records))
    (OUT / 'frames_manifest.json').write_text(json.dumps(manifest, indent=2))
    print('EXTRACTION_OK', len(list(IMAGES.rglob('*.jpg'))), flush=True)


def verify_dataset(dataset, reference):
    restored = pycolmap.Reconstruction(str(dataset / 'sparse'))
    def names(model):
        return {model.images[i].name for i in model.reg_image_ids()}
    expected = names(reference)
    if names(restored) != expected or any(not (dataset / 'images' / n).is_file() for n in expected):
        raise RuntimeError('Undistorted images do not match the selected SfM model')


def main():
    global OUT, IMAGES
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, default=OUT)
    parser.add_argument('--video-dir', type=Path, default=ROOT / 'scene_videos')
    parser.add_argument('--sample-fps', type=float, default=2)
    parser.add_argument('--sfm-width', type=int, default=1280)
    parser.add_argument('--sfm-features', type=int, default=4096)
    parser.add_argument('--sfm-threads', type=int, default=8)
    args = parser.parse_args()
    OUT = args.workspace.resolve()
    IMAGES = OUT / 'frames'
    if not (OUT / 'frames_manifest.json').exists():
        extract(args.video_dir, args.sample_fps)
    manifest = json.loads((OUT / 'frames_manifest.json').read_text())
    inputs = {v['video']: v for v in manifest if 'selected_frames' in v}
    if not inputs or any(not v.get('frame_sizes') for v in inputs.values()):
        raise ValueError('Expected per-video frame folders. Use a fresh SfM workspace.')
    db = str(OUT / 'colmap.db')
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.num_threads = args.sfm_threads
    extraction.max_image_size = args.sfm_width
    extraction.sift.max_num_features = args.sfm_features
    pycolmap.extract_features(db, str(IMAGES), camera_mode=pycolmap.CameraMode.PER_FOLDER,
                             camera_model='SIMPLE_RADIAL', extraction_options=extraction,
                             device=pycolmap.Device.cpu)
    with sqlite3.connect(db) as connection:
        imported = {row[0] for row in connection.execute('SELECT name FROM images')}
    expected = {f['name'] for v in inputs.values() for f in v['selected_frames']}
    if expected != imported:
        raise RuntimeError(f'Feature database mismatch: {len(expected-imported)} missing frames, {len(imported-expected)} unexpected')
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = args.sfm_threads
    pycolmap.match_exhaustive(db, matching_options=matching, device=pycolmap.Device.cpu)
    sparse = OUT / 'sparse'
    sparse.mkdir(exist_ok=True)
    options = pycolmap.IncrementalPipelineOptions()
    options.num_threads = args.sfm_threads
    options.random_seed = 42
    models = pycolmap.incremental_mapping(db, str(IMAGES), str(sparse), options=options)
    if not models:
        raise RuntimeError('COLMAP could not reconstruct a scene')
    best = max(models, key=lambda k: models[k].num_reg_images())
    report = {str(k): dict(images=m.num_reg_images(), points=m.num_points3D(),
                           reprojection_error=m.compute_mean_reprojection_error()) for k, m in models.items()}
    for key, model in models.items():
        counts = Counter(Path(model.images[i].name).parts[0] for i in model.reg_image_ids())
        report[str(key)]['registered_by_video'] = {name: counts[name] for name in inputs}
    summary = {name: dict(sizes=v['frame_sizes'], extracted=len(v['selected_frames']),
                          registered=report[str(best)]['registered_by_video'][name])
               for name, v in inputs.items()}
    (OUT / 'sfm_report.json').write_text(json.dumps(dict(best=best, models=report, videos=summary), indent=2))
    print('SFM_OK', report, flush=True)
    # The mapper can reorder its numbered export directories independently of
    # the keys in its returned model dictionary. Export the selected object.
    selected = OUT / 'selected_sparse'
    selected.mkdir(exist_ok=True)
    models[best].write(str(selected))
    pycolmap.undistort_images(str(OUT / 'dataset'), str(selected), str(IMAGES))
    verify_dataset(OUT / 'dataset', models[best])
    print('UNDISTORT_OK', flush=True)


if __name__ == '__main__':
    main()
