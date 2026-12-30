"""Step 1: every place on one slice where a WRITING SIDE begins. No traced line, no trained network, no ink.

  python find_dots.py --scroll scroll_0139.json --slice 4205 --radius 900 --cache DOWNLOADS --out WORK

A papyrus sheet is two layers of strips glued crosswise. On the writing side the fibers run around the scroll, on the back they run up the scroll. The fine scan shows them, so every
point of papyrus can be told apart by the direction of its fibers. That is the standard structure tensor: the direction in which the picture changes least.
A page faces the middle with its writing side. So at each point we follow the direction perpendicular to the local sheet, oriented away from the middle, and place a dot where writing-side fibers begin:
  kind 1, open      there is air in front of it
  kind 2, pressed   the back of the page before lies right on it, no air at all. A tracer that needs a gap cannot see this one.

Result: WORK/dots_<slice>.npz
  state   0 air, 1 writing-side fibers, 2 back fibers; two points a voxel
  ny, nx  the direction straight out of the page, times 127
  gray    the scan itself: step 3 sees the movement of the papyrus in it
  dots    one row a dot: y, x, kind, depth of the writing-side layer in voxels
"""
import argparse, os, time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, label, map_coordinates

from scan import Scan, settings, to_scan

FINE = 2                # points a voxel
DEEP = 20               # points above and below the slice that help to see the fiber direction
PAD, STEP = 24, 400     # the slice is worked on in squares of STEP points, each with a margin of PAD
PAPER = 80              # gray value above which a point is papyrus
UP = .62                # a fiber whose up-part is larger than this runs up the scroll
ALONG = 10              # points by which the answer is averaged along the page, so that single fibers and dirt make no dots
SPECK = 40              # patches smaller than this many points take the other color


def square(z, i, j, corner, scan, s, pool):
    """One square: gray value, up-part of the fiber direction, and the direction across the page."""
    a, b = np.array([i, j]) - PAD, np.array([i, j]) + STEP + PAD
    ends = np.array([[zz, y, x] for zz in (z - DEEP / FINE - 1, z + DEEP / FINE + 1) for y in (corner[0] + a[0] / FINE, corner[0] + b[0] / FINE)
                     for x in (corner[1] + a[1] / FINE, corner[1] + b[1] / FINE)], float)
    ends = to_scan(ends, s)
    low, high = np.floor(ends.min(0)).astype(int) - 2, np.ceil(ends.max(0)).astype(int) + 3
    voxels = scan.box(low, high)

    def picture(zz):
        y, x = np.meshgrid(corner[0] + np.arange(a[0], b[0]) / FINE, corner[1] + np.arange(a[1], b[1]) / FINE, indexing='ij')
        at = to_scan(np.stack([np.full(y.size, zz), y.ravel(), x.ravel()], 1), s) - low
        return map_coordinates(voxels, at.T, order=1, mode='nearest', output=np.float32).reshape(y.shape)

    block = np.stack(list(pool.map(picture, [z + k / FINE for k in range(-DEEP, DEEP + 1)])))
    slope = list(pool.map(lambda o: gaussian_filter(np.clip(block, 40, 200), 1., order=o), [(1, 0, 0), (0, 1, 0), (0, 0, 1)]))
    weight = np.exp(-.5 * (np.arange(-DEEP, DEEP + 1) / 7.) ** 2)[:, None, None]
    weight /= weight.sum()
    pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    raw = list(pool.map(lambda c: (slope[c[0]] * slope[c[1]] * weight).sum(0), pairs))
    smooth = list(pool.map(lambda v: gaussian_filter(v, 2.2), raw))

    gray = block[DEEP - 1:DEEP + 2].mean(0)
    paper = gaussian_filter(gray, .8) > PAPER
    tensor = np.zeros((int(paper.sum()), 3, 3), 'f4')
    for (u, v), w in zip(pairs, smooth):
        tensor[:, u, v] = tensor[:, v, u] = w[paper]
    up = np.zeros(paper.shape, 'f4')
    up[paper] = np.abs(np.linalg.eigh(tensor)[1][:, 0, 0])      # the direction of least change is the fiber; its part along z says how steeply it climbs
    yy, yx, xx = (gaussian_filter(raw[k], 5.) for k in (3, 4, 5))
    across = .5 * np.arctan2(2 * yx, yy - xx)
    inner = (slice(PAD, -PAD),) * 2
    return gray[inner], up[inner], np.cos(across)[inner], np.sin(across)[inner]


def look(picture, y, x):
    """Values of a picture at many places. OpenCV takes at most 32,767 columns, so the places are laid out in rows of 30,000."""
    n, wide = len(y), 30000
    rows = lambda v: np.pad(v.astype('f4'), (0, -n % wide)).reshape(-1, wide)
    return cv2.remap(picture, rows(x), rows(y), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()[:n]


def patches(mask):
    """Only the connected patches of at least SPECK points."""
    number, _ = label(mask)
    return mask & (np.bincount(number.ravel())[number] >= SPECK)


def find(z, radius, scan, s):
    n, middle = 2 * radius * FINE, s['middle']
    corner = middle - radius
    gray, up, ny, nx = (np.zeros((n, n), 'f4') for _ in range(4))
    pool = ThreadPoolExecutor(8)
    for i in range(0, n, STEP):
        for j in range(0, n, STEP):
            o = (slice(i, i + STEP), slice(j, j + STEP))
            gray[o], up[o], ny[o], nx[o] = square(z, i, j, corner, scan, s, pool)

    # let every direction across the page point away from the middle
    y, x = np.meshgrid(corner[0] + np.arange(n) / FINE - middle[0], corner[1] + np.arange(n) / FINE - middle[1], indexing='ij')
    flip = np.where(ny * y + nx * x < 0, -1., 1.).astype('f4')
    ny *= flip
    nx *= flip

    # average the up-part along the page, over papyrus only
    paper = gaussian_filter(gray, .8) > PAPER
    r, c = np.nonzero(paper)
    a, b = ny[r, c], nx[r, c]
    paper_f = paper.astype('f4')
    total, weight = np.zeros(len(r), 'f4'), np.zeros(len(r), 'f4')
    for d in range(-2 * ALONG, 2 * ALONG + 1, 2):
        there = look(paper_f, r - b * d, c + a * d)
        w = there * np.exp(-.5 * (d / ALONG) ** 2)
        total += w * look(up * paper_f, r - b * d, c + a * d) / np.maximum(there, .2)
        weight += w
    state = np.zeros((n, n), 'u1')
    state[r, c] = np.where(total / np.maximum(weight, 1e-3) < UP, 1, 2)
    writing, back = patches(state == 1), patches(state == 2)
    state = np.where(paper, np.where(writing, 1, np.where(back, 2, 3 - state)), 0).astype('u1')

    # a dot: writing-side fibers here, something else just before
    r, c = np.nonzero(state == 1)
    a, b = ny[r, c], nx[r, c]
    at = lambda d: state[np.clip(np.rint(r + a * d).astype(int), 0, n - 1), np.clip(np.rint(c + b * d).astype(int), 0, n - 1)]
    first = at(-1.5) != 1
    r, c, a, b = r[first], c[first], a[first], b[first]
    before = np.stack([at(-d) for d in (1.5, 2.5, 3.5, 4.5, 5.5)])
    behind = np.stack([at(d) for d in range(21)]) != 1
    depth = np.where(behind.any(0), behind.argmax(0), 21) / FINE
    kind = np.where((before == 0).sum(0) >= 3, 1, np.where((before == 2).sum(0) >= 3, 2, 0))
    ok = (kind > 0) & (depth >= 1.)
    dots = np.stack([corner[0] + r / FINE, corner[1] + c / FINE, kind, depth], 1)[ok].astype('f4')
    return dict(state=state, ny=(ny * 127).astype('i1'), nx=(nx * 127).astype('i1'), gray=np.clip((gray - 26) * 255 / 133, 0, 255).astype('u1'), dots=dots, z=z, org=corner, G=FINE)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scroll', required=True)
    p.add_argument('--slice', type=int, nargs='+', required=True)
    p.add_argument('--radius', type=int, default=900, help='voxels, a multiple of 100')
    p.add_argument('--cache', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    s = settings(a.scroll)
    assert a.radius % 100 == 0
    os.makedirs(a.out, exist_ok=True)
    scan = Scan(a.cache, s['scan'])
    for z in a.slice:
        assert z <= s['highest_slice'], 'above this slice the pages are reserved for a later test'
        t0 = time.time()
        got = find(z, a.radius, scan, s)
        np.savez_compressed(os.path.join(a.out, f'dots_{z}.npz'), **got)
        print(f"slice {z}: {(got['dots'][:, 2] == 1).sum()} open dots, {(got['dots'][:, 2] == 2).sum()} pressed dots, {time.time() - t0:.0f} s", flush=True)
