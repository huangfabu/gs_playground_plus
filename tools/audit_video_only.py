"""Record runtime dependency audit and input provenance for the video-only scene."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main():
    work=ROOT/'reconstruction_video_only'
    nav=ROOT/'demo/navigation'
    config_path=nav/'configs/go2_lab_video_only.json'
    config=json.loads(config_path.read_text())
    scene=nav/config['scene']
    xml=ET.parse(scene)
    references=[e.attrib['file'] for e in xml.iter() if 'file' in e.attrib]
    assert not references, references
    assets=[scene,*[nav/value for value in config['scene_gaussians'].values()]]
    assert all(p.is_file() and p.resolve().is_relative_to(ROOT) for p in assets)
    trace=work/'validation_files.trace'
    text=trace.read_text()
    forbidden=['Lab_3D_reconstruction','/lab_scene/','/lab_video_scene/','/reconstruction/trained/','/reconstruction/world_transform.json']
    hits={name:sum(name in line for line in text.splitlines()) for name in forbidden}
    assert not any(hits.values()),hits
    validation=json.loads((ROOT/'validation/video_only/report.json').read_text())
    ply=nav/config['scene_gaussians']['scene']
    assert validation['scene_asset_sha256']['scene']==digest(ply),'Validation used a different PLY'
    report=dict(external_scan_required=False,xml_file_references=references,
        runtime_file_trace=str(trace.relative_to(ROOT)),forbidden_path_access_counts=hits,
        asset_hashes={str(p.relative_to(ROOT)):digest(p) for p in [config_path,*assets]},
        pipeline_script_hashes={p.name:digest(p) for p in (ROOT/'tools').glob('*video*.py')},
        video_hashes={str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'scene_videos').glob('*.mp4'))},
        colmap_hashes={str(p.relative_to(ROOT)):digest(p) for p in (work/'dataset/sparse').glob('*.bin')},
        world_transform=json.loads((work/'world_transform.json').read_text()),
        provenance='Raw COLMAP cameras/points and undistorted images came from video SfM. New world frame and fresh Gaussian optimization; no old alignment or trained checkpoint reused.',
        scope='File trace covers validation process and children, not every possible future user action')
    (ROOT/'validation/video_only/dependency_audit.json').write_text(json.dumps(report,indent=2))
    print('DEPENDENCY_AUDIT_OK',hits,flush=True)

if __name__=='__main__':main()
