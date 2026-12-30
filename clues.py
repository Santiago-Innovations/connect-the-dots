"""The clues that tie strokes together, each one turned into odds. The odds were learned once on strokes whose turn is known (plain logistic fits, no picture goes in) and are kept in odds.json:
  ray, face  two strokes that face each other: odds for 0, 1, 2, 3 or 4 turns between them, from everything that lies between them along the whole stretch
  link       a stroke that ends where another begins, or that the walkers reached: odds that it is the same page
  up         two strokes that touch from one slice to the next: odds that it is the same page
  moved      a line of known turn, carried to this slice by the movement of the papyrus: odds that the stroke lying on it has its turn
"""
import os

import cv2
import numpy as np
from scipy.spatial import cKDTree

from make_strokes import RAY, RAYS

TOUCH = 4.              # voxels within which strokes of two slices touch


def odds(X, W):
    z = np.asarray(X) @ W
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def against_neighborhood(X, ray, r):
    """Adds the paper and the distance between two strokes measured against what is usual around that place: 24 parts of the circle, rings of 40 voxels, each with its neighbors."""
    X = np.asarray(X, float)
    paper, gap = X[:, 2] * 10, X[:, 4] * 50
    i, j = (np.asarray(ray) * 24 // RAYS).astype(int) % 24, (np.asarray(r) // 40).astype(int)
    rings = j.max() + 1
    usual_p, usual_g = np.ones((24, rings)) * np.median(paper), np.ones((24, rings)) * np.median(gap)
    cell = [[np.flatnonzero((i == u) & (j == v)) for v in range(rings)] for u in range(24)]
    for u in range(24):
        for v in range(rings):
            m = np.concatenate([cell[(u + a) % 24][v + c] for a in (-1, 0, 1) for c in (-1, 0, 1) if 0 <= v + c < rings])
            if len(m) >= 60:
                usual_p[u, v], usual_g[u, v] = max(np.median(paper[m]), 2.), max(np.median(gap[m]), 2.)
    a, g = usual_p[i, j], usual_g[i, j]
    return np.c_[X, paper / a, np.sqrt(paper / a), np.minimum(gap / g, 8), np.sqrt(gap / g), np.log(a / 6), np.log(g / 8)]


def face(A, W):
    """Facing pairs of one slice: key (inner stroke, outer stroke, whole circles) and measures over the whole stretch on which they face each other."""
    seen, X, L = A['seen'], A['X'], A['L']
    Z = against_neighborhood(X, seen[:, 3], seen[:, 4])
    by_ray = np.log(.95 * odds(Z, W) + .01)
    arc_ray = seen[:, 4] * RAY
    key, inv = np.unique(seen[:, :3].astype(int), axis=0, return_inverse=True)
    inv, n = inv.ravel(), len(key)
    arc = np.bincount(inv, arc_ray, n)
    mean = lambda v: np.bincount(inv, v * arc_ray, n) / arc
    paper, gap = X[:, 2] * 10, X[:, 4] * 50
    air = np.maximum(gap - paper, 0)
    g = mean(gap)
    narrowest = np.full(n, 1e9)
    np.minimum.at(narrowest, inv, gap)
    o = np.lexsort((seen[:, 3], inv))
    first, last = np.searchsorted(inv[o], np.arange(n)), np.searchsorted(inv[o], np.arange(n), side='right') - 1
    ends = np.stack([gap[o][first], gap[o][last]], 1) / g[:, None]
    la = np.log(arc + 1)
    rays = np.stack([mean(by_ray[:, k] - by_ray[:, 1]) for k in (0, 2, 3, 4)], 1)
    back, open_ = mean((X[:, 7] ** 2 >= 1.5).astype(float)), mean((air >= 1.5).astype(float))
    spread = np.sqrt(np.maximum(mean(gap ** 2) - g ** 2, 0)) / g
    inner, outer = L[key[:, 0]], L[key[:, 1]]
    a, c = A['body'][key[:, 0]].astype(float), A['body'][key[:, 1]].astype(float)       # what lies in front of and behind both strokes
    F = np.c_[np.ones(n), la, la ** 2 / 5, back, back * la, open_, open_ * la, back * open_, mean(X[:, 7]), mean(X[:, 5]), mean(X[:, 6]), mean(np.sqrt(paper)), mean(np.sqrt(air)),
              mean(Z[:, 9]), mean(Z[:, 10]), mean(Z[:, 11]), mean(Z[:, 12]), mean(Z[:, 13]), mean(Z[:, 14]), narrowest / g, ends.min(1), ends.max(1), spread, np.log(inner), np.log(outer),
              np.minimum(arc / inner, 1.5), np.minimum(arc / outer, 1.5), rays, rays * la[:, None] / 4,
              a, c, (1 - a[:, 4]) * a[:, 7], (1 - a[:, 4]) * a[:, 7] * (1 - c[:, 0]), a[:, 4] * c[:, 0], (1 - a[:, 4]) * back, c[:, 0] * back, c[:, 8] * c[:, 0], np.log(outer) * (1 - c[:, 0]), np.log(inner) * (1 - a[:, 0])]
    return key, F


def link(A):
    """Strokes that go on into each other, end to end or found by the walkers: key (lower number, higher number, whole circles) and measures."""
    L, table = A['L'], {}
    new = lambda: [0., 0., 300., 1., 0.]                # walkers one way, walkers the other way, shortest walk, least air, weight of the end-to-end fit
    for a, c, w, walkers, steps, air in A['follow']:
        a, c, w = int(a), int(c), int(w)
        k, side = ((a, c, w), 0) if a < c else ((c, a, -w), 1)
        v = table.setdefault(k, new())
        v[side], v[2], v[3] = max(v[side], walkers), min(v[2], steps), min(v[3], air)
    for a, c, w, weight in A['go']:
        a, c, w = int(a), int(c), int(w)
        v = table.setdefault((a, c, w) if a < c else (c, a, -w), new())
        v[4] = max(v[4], weight)
    key, v = np.array(list(table)), np.array(list(table.values()))
    most, least = np.maximum(v[:, 0], v[:, 1]), np.minimum(v[:, 0], v[:, 1])
    short_long = np.sort(L[key[:, :2]], 1)
    walk, none = np.log(v[:, 2] + 1), (most == 0).astype(float)
    rivals = np.bincount(key[:, :2].ravel(), minlength=len(L))[key[:, :2]].max(1)
    return key, np.c_[np.ones(len(key)), most, most ** 2 / 5, least, least ** 2 / 5, most * least / 5, (1 - none) * walk, (1 - none) * walk ** 2 / 5, none, (1 - none) * v[:, 3],
                      np.sqrt(v[:, 4]), v[:, 4] / 10, np.sqrt(v[:, 4]) * most / 5, np.log(short_long), np.log(rivals), walk * most / 5]


class Movement:
    """How the papyrus moves from one slice to the next: dense optical flow (OpenCV's DIS method) between the two scan pictures. Kept on disk."""
    def __init__(self, work):
        self.work = work

    def picture(self, z):
        f = np.load(os.path.join(self.work, f'dots_{z}.npz'))
        g = f['gray'].astype('f4')
        g = (g[::2, ::2] + g[1::2, ::2] + g[::2, 1::2] + g[1::2, 1::2]) / 4             # one point a voxel
        low, high = np.percentile(g[::7, ::7], [2, 99.5])
        return (np.clip((g - low) / (high - low), 0, 1) * 255).astype('u1'), f['org'].astype(float)

    def field(self, z0, z1):
        path = os.path.join(self.work, f'moved_{z0}_{z1}.npz')
        if not os.path.exists(path):
            a, corner = self.picture(z0)
            b, _ = self.picture(z1)
            flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            flow.setFinestScale(0)
            F = cv2.GaussianBlur(flow.calc(a, b, None), (0, 0), 3)
            np.savez_compressed(path, F=F[::3, ::3].astype('f2'), corner=corner)
        f = np.load(path)
        return f['F'].astype(float), f['corner']

    def up(self, z0, z1, P):
        """Shift of the points P from slice z0 to the higher slice z1, voxels."""
        F, corner = self.field(z0, z1)
        i = np.clip(np.rint((P - corner) / 3).astype(int), 0, np.array(F.shape[:2]) - 1)
        return F[i[:, 0], i[:, 1]][:, ::-1]

    def carry(self, P, z0, z1):
        """The points P of slice z0 on slice z1, up or down."""
        if z1 > z0:
            return P + self.up(z0, z1, P)
        Q = P.copy()
        for again in range(4):
            Q = P - self.up(z1, z0, Q)
        return Q


def touch(low, high, step, move):
    """Strokes of two slices that touch once the movement is taken out: key (stroke of the lower slice, stroke of the higher one, whole circles) and measures. step: 1 for neighbors, 2 for every other slice."""
    A, B = low, high
    d, i = cKDTree(B['P']).query(A['P'] + move.up(A['z'], B['z'], A['P']), 6, distance_upper_bound=TOUCH)
    ok = np.isfinite(d)
    i = np.where(ok, i, 0)
    ok &= (A['N'][:, None] * B['N'][i]).sum(2) > .8
    has, f = ok.any(1), ok.argmax(1)
    rows = np.arange(len(i))
    j, dist = i[rows, f][has], d[rows, f][has]
    key, inv, count = np.unique(np.stack([A['own'][has], B['own'][j], np.round((B['bn'][j] - A['bn'][has]) / RAYS).astype(int)], 1), axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    na = np.bincount(A['own'], minlength=len(A['L']))[key[:, 0]]
    nb = np.bincount(B['own'], minlength=len(B['L']))[key[:, 1]]
    lc = np.log(count)
    best_a, best_b = np.zeros(len(A['L'])), np.zeros(len(B['L']))
    np.maximum.at(best_a, key[:, 0], count)
    np.maximum.at(best_b, key[:, 1], count)
    return key, np.c_[np.ones(len(key)), lc, lc ** 2 / 5, count / na, count / nb, count / np.minimum(na, nb), count / best_a[key[:, 0]], count / best_b[key[:, 1]], np.bincount(inv, dist) / count,
                      np.full(len(key), step - 1.), (step - 1.) * lc]


def on_line(A, P, turn, steps, s, phase):
    """The carried line on this slice. Per stroke: the whole-turn number most of its dots lie on, and how clear that is (length, share of the dots, distance to the line, how much farther the next turn's line is, slices carried)."""
    D, own, L = A['P'], A['own'], A['L']
    q = P - s['middle']
    odd = np.round(turn + np.arctan2(q[:, 0], q[:, 1]) / (2 * np.pi) % 1 - phase).astype(int) % 2
    near = []
    for k in (0, 1):                                    # odd and even turns apart, so that the second one is always another turn
        d, j = cKDTree(P[odd == k]).query(D)
        near.append((d, np.flatnonzero(odd == k)[j]))
    (d0, j0), (d1, j1) = near
    d, j = np.minimum(d0, d1), np.where(d0 <= d1, j0, j1)
    v = np.round(turn[j] - s['winding'] * A['bn'] / RAYS - phase).astype(int)
    key, count = np.unique(np.stack([own, v], 1), axis=0, return_counts=True)
    o = np.lexsort((count, key[:, 0]))
    key, count = key[o], count[o]
    last = np.r_[key[1:, 0] != key[:-1, 0], True]
    dots = np.bincount(own)
    number = np.zeros(len(L), int)
    number[key[last, 0]] = key[last, 1]
    mean = lambda x: np.bincount(own, x, len(L)) / dots
    miss, clear = mean(np.minimum(d, 30)), mean(np.minimum(np.abs(d0 - d1), 30))
    return number, np.c_[np.ones(len(L)), np.log(L), count[last] / dots, miss, np.sqrt(clear), clear / 5, miss / (clear + 1), np.full(len(L), steps), steps * miss / 10, steps * np.exp(-clear / 5)].astype('f4').astype(float)
