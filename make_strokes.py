"""Step 2: join dots that touch into strokes, and note what every stroke has around it.

  python make_strokes.py --scroll scroll_0139.json --slice 4205 --work WORK

A stroke is a run of touching dots that point the same way: a piece of one writing side. Nothing here decides which turn of the scroll a stroke belongs to. It only collects what can be seen:
  seen, X   which stroke faces which along 3,600 rays from the middle, and what lies between them on that ray (papyrus, back fibers, air)
  go        which stroke ends where another begins, a little farther around
  follow    where a stroke stops because its writing side is hidden, five walkers go on INSIDE the papyrus along its layers, until they meet the next stroke
  body      what lies right in front of and right behind the stroke

Angles are counted in rays (0 to 3,599), and on past 3,600 when a stroke runs across the start.
Result: WORK/strokes_<slice>.npz
"""
import argparse, os, time

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from scan import settings

RAYS = 3600
RAY = 2 * np.pi / RAYS
LEAST_DOTS, LEAST_LENGTH = 24, 10       # a shorter run of dots is not a stroke
WALKERS = (1., 2., 3., 4., 5.)          # voxels behind the dots at which the walkers start
FAR = 300                               # voxels a walker may go


def join(dots, slices, middle, radius):
    """Dots no more than 1.6 voxels apart that point the same way belong together. Returns the owner and ray of every dot and, per stroke, its first ray, its distance from the middle ray by ray, its length."""
    state, ny, nx, corner, fine = slices
    P = dots[(np.abs(dots - middle) < radius - 1).all(1)]
    at = tuple(np.rint((P - corner) * fine).astype(int).T)
    N = np.stack([ny[at], nx[at]], 1)
    # order: 1 where all pages around run the same way, near 0 in dirt
    paper = (state > 0).astype('f4')
    around = lambda v: gaussian_filter(v * paper, 5 * fine)
    order = (np.hypot(around(ny * ny - nx * nx), 2 * around(ny * nx)) / (around(np.ones_like(paper)) + 1e-3))[at]

    i, j = cKDTree(P).query_pairs(1.6, output_type='ndarray').T
    step = P[j] - P[i]
    ok = ((N[i] * N[j]).sum(1) > .8) & (np.abs((step * N[i]).sum(1)) <= .8)
    _, group = connected_components(coo_matrix((np.ones(ok.sum()), (i[ok], j[ok])), (len(P), len(P))), directed=False)
    size = np.bincount(group)
    out = P - middle
    far, angle = np.hypot(*out.T), np.arctan2(out[:, 0], out[:, 1])
    by_group = np.argsort(group, kind='stable')
    start = np.r_[0, np.cumsum(size)]
    own, ray, found = np.full(len(P), -1), np.zeros(len(P), int), []
    for g in np.flatnonzero(size >= LEAST_DOTS):
        m = by_group[start[g]:start[g + 1]]
        o = m[np.argsort(angle[m])]
        hole = np.diff(np.r_[angle[o], angle[o[0]] + 2 * np.pi])
        cut = hole.argmax()
        if hole[cut] <= .02 or np.median(order[m]) < .72:       # a full ring, or dirt
            continue
        turned = np.where(angle[m] <= angle[o[cut]], angle[m] + 2 * np.pi, angle[m])
        b = np.floor(turned / (2 * np.pi) * RAYS).astype(int)
        first = b.min()
        away = np.full(b.max() - first + 1, np.inf)
        np.minimum.at(away, b - first, far[m])
        known = np.isfinite(away)
        away = np.interp(np.arange(len(away)), np.flatnonzero(known), away[known])
        length = RAY * away.mean() * len(away)
        if length >= LEAST_LENGTH:
            own[m], ray[m] = len(found), b
            found.append((first, away, length))
    return P, N, own, ray, found


def between(s, gap):
    """What lies between two strokes on one ray. s: states two a voxel, gap: voxels."""
    def runs(k):
        a = np.diff(np.r_[0, (s == k).astype(int), 0])
        return np.flatnonzero(a == -1) - np.flatnonzero(a == 1)
    papyrus, back = (s > 0).sum() / 2, (s == 2).sum() / 2
    return [1., np.sqrt(papyrus), papyrus / 10, np.sqrt(gap), gap / 50, min((runs(0) >= 3).sum(), 6) / 2, min((runs(2) >= 3).sum(), 6) / 2, np.sqrt(back), float(back >= 1.5)]


def facing(found, slices, middle):
    """Neighbors along every ray: inner stroke, outer stroke, whole circles between their ray counts, ray, both distances from the middle."""
    state, _, _, corner, fine = slices
    on = [[] for _ in range(RAYS)]
    for a, (first, away, _) in enumerate(found):
        for c, r in enumerate(away):
            on[(first + c) % RAYS].append((r, a, (first + c) // RAYS))
    seen, X = [], []
    for b, l in enumerate(on):
        l.sort()
        cs, sn = np.cos((b + .5) * RAY), np.sin((b + .5) * RAY)
        for (r0, a, wa), (r1, c, wc) in zip(l[:-1], l[1:]):
            if a == c or r1 - r0 < 1:
                continue
            d = np.arange(r0 + .5, max(r1 - .25, r0 + .6), .5)
            y = np.rint((middle[0] + d * sn - corner[0]) * fine).astype(int)
            x = np.rint((middle[1] + d * cs - corner[1]) * fine).astype(int)
            ok = (y >= 0) & (x >= 0) & (y < state.shape[0]) & (x < state.shape[1])
            seen.append((a, c, wa - wc, b, r0, r1))
            X.append(between(state[y[ok], x[ok]], r1 - r0))
    return seen, X


def goes_on(found):
    """A stroke that ends where another begins, at most 40 voxels farther around and less than 5 voxels to the side: a weight from 0 to 80."""
    slope = lambda w: np.polyfit(np.arange(len(w)), w, 1)[0] if len(w) > 5 else 0.
    e = np.array([[first, away[0], slope(away[:40]), first + len(away) - 1, away[-1], slope(away[-40:]), length] for first, away, length in found])
    go = []
    for a in range(len(found)):
        ray1, r1, k1 = e[a, 3:6]
        gap = (e[:, 0] - ray1) % RAYS
        arc = gap * RAY * r1
        side = np.abs(e[:, 1] - r1 - .5 * (np.clip(k1, -.3, .3) + np.clip(e[:, 2], -.3, .3)) * gap)
        for c in np.flatnonzero((arc <= 40) & (gap > 0) & (side < 5)):
            if c != a:
                go.append((a, c, int((e[c, 0] - ray1 - gap[c]) // RAYS), min(80., .5 * min(e[a, 6], e[c, 6]) + 10) * np.exp(-arc[c] / 25) * np.exp(-(side[c] / 2) ** 2)))
    return go, e[:, 6]


def follow(P, own, ray, count, slices, middle, radius):
    """Walk on inside the papyrus from both ends of every stroke. One row a meeting: from stroke, to stroke, whole circles, walkers that arrived, length of the walk, share of air on the way."""
    state, ny, nx, corner, fine = slices
    paper, n = state > 0, len(state)
    # local direction across the layers, pointing outward
    pf = paper.astype('f4')
    sm = lambda v: gaussian_filter(v * pf, 2.5 * fine, truncate=2.5)
    yy, xy, xx = sm(ny * ny), sm(ny * nx), sm(nx * nx)
    across = .5 * np.arctan2(2 * xy, yy - xx)
    ty, tx = np.cos(across), np.sin(across)
    g, h = np.mgrid[0:n, 0:n].astype('f4')
    s = np.sign(ty * (g / fine - radius) + tx * (h / fine - radius))
    ty *= s
    tx *= s
    # which stroke lies at a point
    mark, circles = np.full((n, n), -1, 'i4'), np.zeros((n, n), 'i2')
    ij = np.rint((P - corner) * fine).astype(int)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            u = np.clip(ij + (a, b), 0, n - 1)
            mark[u[:, 0], u[:, 1]] = own
            circles[u[:, 0], u[:, 1]] = ray // RAYS
    mark[ij[:, 0], ij[:, 1]] = own
    at = lambda p: tuple(np.clip(np.rint((p - corner) * fine).astype(int), 0, n - 1).T)

    order = np.lexsort((ray, own))
    first = np.searchsorted(own[order], np.arange(count))
    last = np.searchsorted(own[order], np.arange(count), side='right') - 1
    rows = []
    for way in (1, -1):                                 # toward larger, then toward smaller angles
        end = order[last] if way > 0 else order[first]
        home = np.repeat(np.arange(count), len(WALKERS))
        p = P[end][home]
        i = at(p)
        p = p + np.stack([ty[i], tx[i]], 1) * np.tile(WALKERS, count)[:, None]
        ray0 = ray[end][home].astype(float)
        turned, air, falling = np.zeros(len(p)), np.zeros(len(p)), np.zeros(len(p))
        angle0 = np.arctan2(*(p - middle).T)
        live = np.arange(len(p))
        hit, hit_circles, steps = np.full(len(p), -1), np.zeros(len(p), int), np.zeros(len(p))
        for step in range(FAR):
            q = p[live]
            i = at(q)
            nn = np.stack([ty[i], tx[i]], 1)
            t = np.stack([nn[:, 1], -nn[:, 0]], 1)
            out = q - middle
            t *= (way * np.sign(t[:, 0] * out[:, 1] - t[:, 1] * out[:, 0]))[:, None]
            q = q + t                                   # one voxel along the layers
            here = paper[at(q)]
            for d in (.5, -.5, 1., -1., 1.5, -1.5):     # off the papyrus: step back onto it if it is near
                v = q + nn * d
                ok = ~here & paper[at(v)]
                q[ok] = v[ok]
                here |= ok
            p[live] = q
            falling[live] = np.where(here, 0, falling[live] + 1)
            air[live] += ~here
            angle = np.arctan2(*(q - middle).T)
            turned[live] += np.angle(np.exp(1j * (angle - angle0[live])))
            angle0[live] = angle
            # another stroke's dots just in front, with only papyrus between
            near, near_circles, clear = np.full(len(live), -1), np.zeros(len(live), int), np.ones(len(live), bool)
            for d in np.arange(0, 6.01, .5):
                i = at(q - nn * d)
                clear &= paper[i] | (mark[i] >= 0) | (d < .6)
                w = np.where(clear & (near < 0), mark[i], -1)
                new = (w >= 0) & (w != home[live])
                near[new], near_circles[new] = w[new], circles[i][new]
            done = near >= 0
            hit[live[done]], hit_circles[live[done]], steps[live[done]] = near[done], near_circles[done], step + 1
            live = live[~done & (falling[live] < 6) & (np.abs(p[live] - middle) < radius - 8).all(1)]
            if not len(live):
                break
        k = hit >= 0
        ray_end = ray0 + turned / RAY
        ray_there = np.floor((np.arctan2(*(p - middle).T) % (2 * np.pi)) / RAY).astype(int)
        w = np.round((hit_circles * RAYS + ray_there - ray_end) / RAYS).astype(int)
        key, inv, arrived = np.unique(np.stack([home[k], hit[k], w[k]], 1), axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        rows.append(np.c_[key, arrived, np.bincount(inv, steps[k]) / arrived, np.bincount(inv, (air / np.maximum(steps, 1))[k]) / arrived])
    return np.concatenate(rows)


def body(P, own, count, slices, middle):
    """Means over the dots of a stroke, lengths in voxels: 0 share with open air in front, 1 air in front (at most 12), 2 writing-side fibers behind, 3 back fibers in the same piece of papyrus, 4 share with back fibers
    in the same piece, 5 thickness of that piece, 6 air behind it (at most 12), 7 share where the next piece starts with back fibers, 8 share where the piece in front ends with back fibers."""
    state, _, _, corner, fine = slices
    u = P - middle
    u /= np.hypot(*u.T)[:, None]
    at = lambda d: state[tuple(np.clip(np.rint((P + u * d - corner) * fine).astype(int), 0, len(state) - 1).T)]
    behind = np.stack([at(d) for d in np.arange(.5, 30, .5)], 1)
    front = np.stack([at(-d) for d in np.arange(1., 16, .5)], 1)
    first = lambda m: np.where(m.any(1), m.argmax(1), m.shape[1])
    each, k, last = np.arange(len(P)), np.arange(behind.shape[1]), behind.shape[1] - 1
    end = first((behind == 0) & np.c_[behind[:, 1:] == 0, np.ones(len(P), bool)])           # two points of air end the piece
    piece = k[None] < end[:, None]
    writing, back = ((behind == 1) & piece).sum(1) / 2, ((behind == 2) & piece).sum(1) / 2
    following = first(~piece & (behind > 0) & np.c_[behind[:, 1:] > 0, np.zeros(len(P), bool)])
    air_behind = np.minimum((following - end) / 2, 12)
    loose = np.where(following <= last, behind[each, np.minimum(following + 1, last)] == 2, False)
    f = first(front > 0)
    air_front = np.minimum(f / 2, 12)
    back_before = np.where(f < front.shape[1], front[each, np.minimum(f + 1, front.shape[1] - 1)] == 2, False)
    columns = [air_front >= 1.5, air_front, writing, back, back >= 1.5, end / 2, air_behind, loose, back_before]
    dots = np.bincount(own, minlength=count)
    return np.stack([np.bincount(own, np.asarray(v, float), count) / dots for v in columns], 1)


def strokes(path, s):
    f = np.load(path)
    middle, fine = s['middle'], int(f['G'])
    corner = f['org'].astype(float)
    radius = int(middle[0] - corner[0])
    slices = f['state'], f['ny'].astype('f4') / 127, f['nx'].astype('f4') / 127, corner, fine
    P, N, own, ray, found = join(f['dots'][:, :2].astype(float), slices, middle, radius)
    seen, X = facing(found, slices, middle)
    go, length = goes_on(found)
    k = own >= 0
    P, N, own, ray = P[k], N[k], own[k], ray[k]
    return dict(P=P.astype('f4'), N=N.astype('f4'), own=own.astype('i4'), bn=ray.astype('i4'), L=length.astype('f4'), seen=np.array(seen, 'f4'), X=np.array(X, 'f4'), go=np.array(go, 'f4'),
                follow=follow(P, own, ray, len(found), slices, middle, radius).astype('f4'), body=body(P, own, len(found), slices, middle).astype('f4'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scroll', required=True)
    p.add_argument('--slice', type=int, nargs='+', required=True)
    p.add_argument('--work', required=True)
    a = p.parse_args()
    s = settings(a.scroll)
    for z in a.slice:
        t0 = time.time()
        got = strokes(os.path.join(a.work, f'dots_{z}.npz'), s)
        np.savez_compressed(os.path.join(a.work, f'strokes_{z}.npz'), **got)
        print(f"slice {z}: {len(got['L'])} strokes from {len(got['P'])} dots, {len(got['X'])} facing pairs, {len(got['go'])} go on, {len(got['follow'])} met by walkers, {time.time() - t0:.0f} s", flush=True)
