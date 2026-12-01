"""
Build the lower-body mesh asset of the 3D pose view from the MakeHuman base mesh (CC0).

    python scripts/build_lower_body_mesh.py <makehuman base.obj> [src/pysioviz/qt/assets/lower_body_mesh.npz]

base.obj: https://github.com/makehumancommunity/makehuman (makehuman/data/3dobjs/base.obj), released as CC0 in 2020.

The 'body' group is cut at the waist and the largest connected piece (pelvis + legs) is kept. Coordinates become the
Xsens frame in metres (x forward, y left, z up). Joint centres come from MakeHuman's joint helper groups. Every
vertex gets smooth skinning weights over the 9 Xsens lower-body segments (Pelvis, Upper Leg, Lower Leg, Foot, Toe per
side), blended across a band around the hip, knee, ankle and ball-of-foot planes. Per segment the asset stores its
rest origin (the Xsens segment origin: hip midpoint, hip, knee, ankle, ball of foot) and the rest rotation that maps
the Xsens segment frame of a neutral standing pose onto the mesh limb, so the viewer can pose the mesh with the
recorded segment positions and orientations (linear blend skinning).
"""

import sys

import numpy as np

SEGMENTS = ['Pelvis', 'Right Upper Leg', 'Right Lower Leg', 'Right Foot', 'Right Toe',
            'Left Upper Leg', 'Left Lower Leg', 'Left Foot', 'Left Toe']
WAIST_DM = 1.6           # cut height (MakeHuman y, dm), between joint-spine-4 and joint-spine-3
BANDS_M = {'hip': 0.07, 'knee': 0.05, 'ankle': 0.035, 'ball': 0.025}  # blend width around each joint plane
# Xsens foot frame: the ball of the foot lies along this direction from the ankle (measured on RevalExo data)
FOOT_DIR_XSENS = np.array([0.93, 0.0, -0.36]) / np.linalg.norm([0.93, 0.0, -0.36])


def read_obj(path):
    verts, faces, group = [], {}, None
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.startswith('v '):
                verts.append([float(t) for t in line.split()[1:4]])
            elif line.startswith('g '):
                group = line[2:].strip()
            elif line.startswith('f '):
                faces.setdefault(group, []).append([int(t.split('/')[0]) - 1 for t in line.split()[1:]])
    return np.array(verts), faces


def to_xsens(v_dm):
    """MakeHuman (x left, y up, z forward; dm) -> Xsens (x forward, y left, z up; m)."""
    v = np.asarray(v_dm, float)
    return np.stack([v[..., 2], v[..., 0], v[..., 1]], -1) * 0.1


def rotation_between(a, b):
    """Smallest rotation taking unit vector a onto unit vector b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def largest_component(faces, n_verts):
    parent = np.arange(n_verts)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for f in faces:
        r0 = find(f[0])
        for j in f[1:]:
            rj = find(j)
            if rj != r0:
                parent[rj] = r0
    roots = np.array([find(f[0]) for f in faces])
    best = np.bincount(roots).argmax()
    return [f for f, r in zip(faces, roots) if r == best]


def smoothstep(d, band):
    """0 -> 1 as the signed distance d crosses 0, over +-band/2."""
    t = np.clip(0.5 + d / band, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def build(obj_path, out_path):
    v_dm, groups = read_obj(obj_path)

    def joint(name):
        idx = np.unique([i for f in groups[name] for i in f])
        return to_xsens(v_dm[idx].mean(0))

    faces = [f for f in groups['body'] if all(v_dm[i, 1] < WAIST_DM for i in f)]
    faces = largest_component(faces, len(v_dm))
    used = np.unique([i for f in faces for i in f])
    remap = -np.ones(len(v_dm), int)
    remap[used] = np.arange(len(used))
    tris = np.array([[remap[f[0]], remap[f[k]], remap[f[k + 1]]] for f in faces for k in range(1, len(f) - 1)], np.int32)
    v = to_xsens(v_dm[used])

    origins, rest_rot = np.zeros((len(SEGMENTS), 3)), np.tile(np.eye(3), (len(SEGMENTS), 1, 1))
    hips = {s: joint(f'joint-{s[0].lower()}-upper-leg') for s in ('left', 'right')}
    origins[0] = (hips['left'] + hips['right']) / 2
    weights = np.zeros((len(v), len(SEGMENTS)))
    pelvis_w = np.ones(len(v))
    for side in ('right', 'left'):
        c = side[0]
        hip, knee, ankle = hips[side], joint(f'joint-{c}-knee'), joint(f'joint-{c}-ankle')
        ball = joint(f'joint-{c}-foot-2')
        i_thigh = SEGMENTS.index(f'{side.title()} Upper Leg')
        segs = [i_thigh, i_thigh + 1, i_thigh + 2, i_thigh + 3]
        origins[segs] = [hip, knee, ankle, ball]
        thigh_dir, shank_dir = (knee - hip) / np.linalg.norm(knee - hip), (ankle - knee) / np.linalg.norm(ankle - knee)
        foot_dir = (ball - ankle) / np.linalg.norm(ball - ankle)
        rest_rot[segs[0]] = rotation_between(np.array([0, 0, -1.0]), thigh_dir)
        rest_rot[segs[1]] = rotation_between(np.array([0, 0, -1.0]), shank_dir)
        rest_rot[segs[2]] = rotation_between(FOOT_DIR_XSENS, foot_dir)
        rest_rot[segs[3]] = np.eye(3)

        on_side = (v[:, 1] > 0) if side == 'left' else (v[:, 1] <= 0)
        s_hip = smoothstep((v - hip) @ thigh_dir, BANDS_M['hip'])
        s_knee = smoothstep((v - knee) @ shank_dir, BANDS_M['knee'])
        # the ankle plane is horizontal: the heel lies behind the ankle, below it
        s_ankle = smoothstep(ankle[2] - v[:, 2], BANDS_M['ankle'])
        s_ball = smoothstep(v[:, 0] - ball[0], BANDS_M['ball'])
        w = np.stack([s_hip * (1 - s_knee), s_knee * (1 - s_ankle), s_ankle * (1 - s_ball), s_ankle * s_ball], 1)
        w[~on_side] = 0
        weights[:, segs] = w
        pelvis_w -= np.where(on_side, s_hip, 0)
    weights[:, 0] = np.clip(pelvis_w, 0, 1)
    weights /= weights.sum(1, keepdims=True)

    lengths = {'thigh': float(np.linalg.norm(origins[1] - origins[2])), 'shank': float(np.linalg.norm(origins[2] - origins[3])),
               'foot': float(np.linalg.norm(origins[3] - origins[4])), 'hip_width': float(np.linalg.norm(origins[1] - origins[5]))}
    np.savez_compressed(out_path, vertices=v.astype(np.float32), faces=tris, weights=weights.astype(np.float32),
                        segments=np.array(SEGMENTS), origins=origins.astype(np.float32),
                        rest_rotations=rest_rot.astype(np.float32),
                        rest_lengths=np.array([lengths[k] for k in ('thigh', 'shank', 'foot', 'hip_width')], np.float32),
                        source=np.array('MakeHuman base.obj (CC0 1.0), https://github.com/makehumancommunity/makehuman'))
    print(f'{out_path}: {len(v)} vertices, {len(tris)} triangles; rest lengths thigh {lengths["thigh"]:.3f} '
          f'shank {lengths["shank"]:.3f} ankle-ball {lengths["foot"]:.3f} hip width {lengths["hip_width"]:.3f} m')


if __name__ == '__main__':
    build(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'src/pysioviz/qt/assets/lower_body_mesh.npz')
