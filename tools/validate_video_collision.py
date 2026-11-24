"""Drop a physical probe onto video-derived obstacles and audit asset references."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from motrixsim import msd,SceneData,step

ROOT=Path(__file__).resolve().parents[1]

def main():
    nav=ROOT/'demo/navigation';scene=nav/'lab_video_only_scene/scene.xml'
    root=ET.parse(scene).getroot()
    refs=[e.attrib['file'] for e in root.iter() if 'file' in e.attrib]
    if refs:raise RuntimeError(f'Video-only XML unexpectedly references assets: {refs}')
    boxes=root.findall('.//body[@name="scene"]/geom')
    centers=np.array([list(map(float,g.attrib['pos'].split())) for g in boxes])
    # Choose the highest voxel: no other geometry can obstruct the drop from above.
    half_heights = np.array([float(geom.attrib['size'].split()[2]) for geom in boxes])
    tops = centers[:, 2] + half_heights
    idx = np.argmax(tops)
    center, top = centers[idx], tops[idx]
    radius=.045
    world=root.find('worldbody')
    body=ET.SubElement(world,'body',name='collision_probe',pos=f'{center[0]} {center[1]} {top+.45}')
    ET.SubElement(body,'joint',name='probe_free',type='free')
    ET.SubElement(body,'geom',type='sphere',size=str(radius),mass='.1',friction='.9 .01 .001')
    model=msd.from_str(ET.tostring(root,encoding='unicode')).build();data=SceneData(model)
    for _ in range(1200):step(model,data)
    final=np.array(data.dof_pos[:3]);expected=top+radius
    assert np.isfinite(final).all()
    assert abs(final[2]-expected)<.025,(final,expected)
    assert np.linalg.norm(final[:2]-center[:2])<.05
    report=dict(xml_asset_references=refs,collision_boxes=len(boxes),probe_final_position=final.tolist(),
        expected_rest_height=float(expected),passed=True,scope='Tests one reconstructed obstacle contact, not all geometry accuracy')
    out=ROOT/'validation/video_only';out.mkdir(exist_ok=True,parents=True)
    (out/'collision_probe.json').write_text(json.dumps(report,indent=2))
    print('COLLISION_PROBE_OK',json.dumps(report),flush=True)

if __name__=='__main__':main()
