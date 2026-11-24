"""Place the task on observed floor and prepare the supplied visual assets."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
import open3d as o3d


def choose_position(points, room, camera):
    floor = points[np.abs(points[:, 2]) < .07, :2]
    boxes = room.findall(".//body[@name='scene']/geom")
    centers = np.array([np.fromstring(box.get('pos'), sep=' ') for box in boxes])
    sizes = np.array([np.fromstring(box.get('size'), sep=' ') for box in boxes])
    obstacles = (centers[:, 2] - sizes[:, 2]) < 1.9
    # Rectangle covers the pedestal, table legs and the arm's working area.
    lower = np.array([-.51, -.59])
    upper = np.array([.84, .66])
    grid = np.array(np.meshgrid(np.linspace(lower[0], upper[0], 10),
                                np.linspace(lower[1], upper[1], 10))).reshape(2, -1).T
    tree = cKDTree(floor)
    candidates = np.unique(np.round(floor / .15) * .15, axis=0)
    best = None
    for xy in candidates:
        distances = np.maximum(np.maximum(xy + lower - centers[obstacles, :2],
                               centers[obstacles, :2] - xy - upper) - sizes[obstacles, :2], 0)
        clearance = np.linalg.norm(distances, axis=1).min()
        support = np.mean(tree.query(xy + grid)[0] < .16)
        view_distance = np.linalg.norm(xy - camera[:2])
        if clearance < .10 or support < .85 or view_distance < 1.8:
            continue
        score = support + min(clearance, .7) - .09 * view_distance
        if best is None or score > best[0]:
            best = score, xy, clearance, support
    if best is None:
        raise ValueError('No observed clear floor patch large enough for the task station')
    _, xy, clearance, support = best
    return np.r_[xy, 0.], dict(base_xy_m=xy.tolist(), clearance_m=clearance, floor_support=support)


def extract_station(directory, world, output):
    # This task's registered background includes the original bench and pedestal.
    data = PlyData.read(directory / '3dgs/background_085.ply')['vertex'].data
    xyz = np.column_stack([data[k] for k in 'xyz'])
    table = next(geom for geom in world.hierarchy.geoms if geom.name == 'table')
    local = xyz - np.asarray(table.position)
    from scipy.spatial.transform import Rotation
    local = Rotation.from_quat(table.orientation).inv().apply(local)
    tabletop = (np.abs(local) < [.35, .55, .055]).all(axis=1)
    legs = ((np.abs(np.abs(local[:, 0]) - .295) < .055) &
            (np.abs(np.abs(local[:, 1]) - .49) < .055) & (local[:, 2] < 0) & (xyz[:, 2] > 0))
    pedestal = ((xyz[:, 0] > -.55) & (xyz[:, 0] < .11) & (np.abs(xyz[:, 1]) < .35)
                & (xyz[:, 2] > .015) & (xyz[:, 2] < .85))
    selected = data[tabletop | legs | pedestal]
    colors = np.column_stack([selected[f'f_dc_{i}'] for i in range(3)])
    tree = cKDTree(np.column_stack([selected[k] for k in 'xyz']))
    rot = Rotation.from_quat(table.orientation)
    boxes = [(np.asarray(table.position), [.33, .525, .01], rot)]
    for x in (-.295, .295):
        for y in (-.49, .49):
            boxes.append((np.asarray(table.position) + rot.apply([x,y,-.45]), [.025,.025,.45], rot))
    boxes.append(([-.07,0,.425], [.15,.13,.425], Rotation.identity()))
    surfaces = []
    for origin, half, orientation in boxes:
        for axis in range(3):
            u, v = [i for i in range(3) if i != axis]
            grid = np.meshgrid(*[np.linspace(-half[i], half[i], max(2, int(half[i]*2/.006))) for i in (u,v)])
            for sign in (-1, 1):
                points = np.zeros((grid[0].size,3))
                points[:,axis] = sign*half[axis]
                points[:,u], points[:,v] = [g.ravel() for g in grid]
                points = orientation.apply(points) + origin
                _, near = tree.query(points, k=5)
                tint = np.median(colors[near],axis=1)
                verts = np.zeros(len(points),dtype=data.dtype)
                for i,k in enumerate('xyz'):
                    verts[k] = points[:,i]
                    verts[f'f_dc_{i}'] = tint[:,i]
                    verts[f'scale_{i}'] = np.log(.0036)
                verts['rot_0'],verts['opacity'] = 1., 5.
                surfaces.append(verts)
    PlyData([PlyElement.describe(np.concatenate(surfaces),'vertex')]).write(output)
    return len(selected)


def arm_surfaces(directory, output):
    xml = ET.parse(directory / 'xmls/panda_robotiq.xml')
    mesh_files = {m.get('name', Path(m.get('file')).stem): m.get('file') for m in xml.findall('.//asset/mesh')}
    materials = {m.get('name'): np.fromstring(m.get('rgba'), sep=' ')[:3]
                 for m in xml.findall('.//asset/material') if m.get('rgba')}
    template = PlyData.read(directory / '3dgs/franka/link1.ply')['vertex'].data.dtype
    result = {}
    o3d.utility.random.seed(42)
    for i in range(8):
        name = f'link{i}'
        body = xml.find(f".//body[@name='{name}']")
        parts = []
        for geom in body.findall("geom[@class='visual']"):
            mesh = o3d.io.read_triangle_mesh(str(directory / 'xmls/assets' / mesh_files[geom.get('mesh')]))
            mesh.compute_vertex_normals()
            cloud = mesh.sample_points_uniformly(max(60, int(mesh.get_surface_area() / .0025**2)))
            xyz, normals = np.asarray(cloud.points), np.asarray(cloud.normals)
            color = materials[geom.get('material')] * (.73 + .25 * np.clip(normals @ [.25,-.4,.85], -1, 1))[:, None]
            vertices = np.zeros(len(xyz), dtype=template)
            for axis, k in enumerate('xyz'):
                vertices[k] = xyz[:, axis]
                vertices[f'f_dc_{axis}'] = (color[:, axis] - .5) / .28209479
                vertices[f'scale_{axis}'] = np.log(.0026)
            vertices['rot_0'], vertices['opacity'] = 1., 5.
            parts.append(vertices)
        path = output / f'{name}.ply'
        PlyData([PlyElement.describe(np.concatenate(parts), 'vertex')]).write(path)
        result[name] = str(path)
    return result
