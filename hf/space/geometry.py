"""The footprint frame, network input, decode and mesh for the height-field model.

A numpy copy of scripts/server/town_generate_service.py and train_height_map_generator.py, so the
Space runs without the research code. scripts/site/test_space_parity.py checks that it still matches.
"""
import numpy as np
import trimesh
from scipy import ndimage
from skimage.draw import polygon2mask

RES = 64
SPACING = 2.0 / (RES - 1)
MARGIN = 1.05
N_REGIONS = 3


def _index(v):
    return np.clip(np.round((v + 1) / SPACING), 0, RES - 1).astype(int)


def footprint_grid(points, height):
    """Metre corners -> (footprint mask indexed [z, x], height in voxels, voxel size in metres)."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    centre = (lo + hi) / 2
    s = max(*(hi - lo), height) / 2 * MARGIN
    n = (points - centre) / s
    mask = polygon2mask((RES, RES), np.stack([_index(n[:, 1]), _index(n[:, 0])], axis=1))
    half = height / (2 * s)
    y0, y1 = int(_index(-half)), int(_index(half))
    if y1 <= y0:
        y1 = min(y0 + 1, RES - 1)
    return mask, y1 - y0 + 1, s * SPACING


def condition_channels(mask, extent, height_m, region):
    edt = ndimage.distance_transform_edt(mask).astype(np.float32) / 8.0
    channels = [mask.astype(np.float32),
                np.full(mask.shape, extent / RES, np.float32),
                np.full(mask.shape, np.log1p(max(height_m, 0.0)) / 4.0, np.float32),
                np.clip(edt, 0.0, 4.0)]
    channels += [np.full(mask.shape, float(region == r), np.float32) for r in range(N_REGIONS)]
    return np.stack(channels).astype(np.float32)


def decode(logits, mask, extent, how):
    """[K, z, x] carve-depth logits -> height field. "mode" is the likeliest depth, "median" the 0.5 quantile."""
    z = np.asarray(logits, np.float64)
    if how == "mode":
        depth = np.argmax(z, axis=0)
    else:
        p = np.exp(z - z.max(axis=0, keepdims=True))
        depth = np.argmax(np.cumsum(p / p.sum(axis=0, keepdims=True), axis=0) >= 0.5, axis=0)
    return np.where(mask, np.clip(extent - depth, 1, max(extent, 1)), 0)


def to_mesh(h, cell):
    """The voxel solid (y up): a top and bottom per column, walls where a neighbour is lower."""
    pad = np.pad(h, 1)
    quads = []
    for r, c in zip(*np.nonzero(h)):
        v = int(h[r, c])
        x0, x1 = (c - RES / 2) * cell, (c + 1 - RES / 2) * cell
        z0, z1 = (r - RES / 2) * cell, (r + 1 - RES / 2) * cell
        y = v * cell
        quads += [[(x0, y, z0), (x0, y, z1), (x1, y, z1), (x1, y, z0)],
                  [(x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1)]]
        for low, (ax, az), (bx, bz) in [(pad[r + 1, c], (x0, z0), (x0, z1)), (pad[r + 1, c + 2], (x1, z1), (x1, z0)),
                                        (pad[r, c + 1], (x1, z0), (x0, z0)), (pad[r + 2, c + 1], (x0, z1), (x1, z1))]:
            if low < v:
                b = int(low) * cell
                quads.append([(ax, b, az), (bx, b, bz), (bx, y, bz), (ax, y, az)])
    # Four vertices of its own per quad, so shading stays flat on every face.
    faces = np.arange(len(quads) * 4).reshape(-1, 4)[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    material = trimesh.visual.material.PBRMaterial(baseColorFactor=[170, 158, 138, 255],
                                                   metallicFactor=0.0, roughnessFactor=1.0, doubleSided=True)
    return trimesh.Trimesh(np.array(quads).reshape(-1, 3), faces, process=False,
                           visual=trimesh.visual.TextureVisuals(material=material))
