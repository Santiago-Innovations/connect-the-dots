"""Step 3: connect the dots. One slice whose turns are known gives the numbers; every other slice gets them from the slices next to it.

  python connect_dots.py --scroll scroll_0139.json --given given_4205.npz --odds odds.json --slices 4189 4221 8 --work WORK --out numbers.npz

A papyrus roll is one sheet, so every stroke of writing-side dots lies on one turn of one spiral. Its number is found slice by slice, upward and downward from the given slice, from four clues:
  1. it touches a stroke of a finished slice, once the movement of the papyrus between the slices is taken out
  2. it lies on the given line, carried along by that movement
  3. the page goes on into another stroke of the same slice
  4. it faces another stroke with so many turns between (weight .1 only: this clue is weak where the scroll is crushed)
All clues of a slice are settled together: least squares, rounding to whole turns, then groups of linked strokes move by whole turns as long as the clues as a whole get better. A finished slice is never changed again.

Result: one row a dot: z, yx, stroke, turn (whole turns plus the part of a turn at that angle), sure (0 to 1: how much worse the next best number of turns would be).
The columns that begin with s_ hold one row a stroke.
"""
import argparse, json, os, time

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from clues import Movement, face, link, odds, on_line, touch
from make_strokes import RAYS
from scan import settings

FACING = .1             # weight of clue 4
SHIFTS = (-3, -2, -1, 1, 2, 3)
FACE, LINK, TIE = 0, 1, 2


def same_page(p):
    """What a clue 'same page, odds p' is worth when the turns differ from it by -2 ... +6, and its weight in the least squares."""
    p = np.clip(p, .01, .995)
    T = np.repeat(np.log((1 - p) * .02)[:, None], 9, 1)
    T[:, 2] = np.log(p)
    T[:, 1] = T[:, 3] = np.log((1 - p) * .45)
    return T - np.log((1 - p) * .02)[:, None], 1 / ((1 - p) + .03)


def turns_apart(p):
    """The same for a facing pair with odds for 0 to 4 turns between."""
    p = .97 * p + .006
    mean = p @ np.arange(5)
    var = p @ np.arange(5.) ** 2 - mean ** 2
    T = np.full((len(p), 9), np.log(.001))
    T[:, 2:7] = np.log(p)
    T[:, 7], T[:, 8] = np.log(p[:, 4] / 3), np.log(p[:, 4] / 9)
    return T - np.log(.001), mean, 1 / (var + .05), p.max(1)


def settle(n, a, c, offset, worth, wish, weight, kind, p):
    """Whole-turn numbers of n nodes from clues 'number of c minus number of a is offset (plus wish)'. Node 0 is fixed at zero; clues of kind TIE hang on it."""
    m, rows = len(a), np.arange(len(a))
    M = csr_matrix((np.r_[-np.ones(m), np.ones(m)], (np.r_[rows, rows], np.r_[a, c])), (m, n))
    want, x, trust = offset + wish, np.zeros(n), np.ones(m)
    fix = np.full(n, 1e-6)
    fix[0] = 1e4
    for again in range(14):                             # least squares; links and ties that do not fit lose their say
        w = weight * trust
        K = (M.T @ diags(w) @ M + diags(fix)).tocsr()
        x, _ = cg(K, M.T @ (w * want), x0=x, rtol=1e-7, maxiter=3000, M=diags(1 / K.diagonal()))
        miss = M @ x - want
        trust = np.where(kind > FACE, 1 / (1 + (miss / .4) ** 2) ** 2, 1.)
    number = np.round(x).astype(int)
    number[0] = 0

    worth = np.c_[worth, np.zeros(m)]
    value = lambda d: worth[rows, np.where((d >= -2) & (d <= 6), d + 2, 9)]
    apart = lambda: number[c] - number[a] - offset
    rng = np.random.default_rng(1)
    now = value(apart()).sum()
    for again in range(12):
        was = now
        for level in (.6, .75, .85, .92, .96, .98, 2.):         # groups held together by ever fewer, ever surer links; at the end every stroke alone
            tie = (kind == LINK) & (p >= level) & (apart() == 0)
            _, g = connected_components(coo_matrix((np.ones(tie.sum()), (a[tie], c[tie])), (n, n)), directed=False)
            groups = g.max() + 1
            for turnover in range(6):
                d = apart()
                cross = g[a] != g[c]
                here = value(d)
                gain = np.stack([np.bincount(g[a][cross], (value(d - s) - here)[cross], groups) + np.bincount(g[c][cross], (value(d + s) - here)[cross], groups) for s in SHIFTS], 1)
                gain[g[0]] = -1
                best = gain.max(1)
                go = best > 1e-6
                if not go.any():
                    break
                draw = best * rng.random(groups)        # of two neighbors only one moves at a time
                draw[g[0]] = 0
                rival = np.zeros(groups)
                np.maximum.at(rival, g[a][cross], draw[g[c]][cross])
                np.maximum.at(rival, g[c][cross], draw[g[a]][cross])
                go &= draw > rival
                number += np.where(go, np.array(SHIFTS)[gain.argmax(1)], 0)[g]
        now = value(apart()).sum()
        if now - was < 1e-6 * abs(now):
            break
    d = apart()
    here = value(d)
    other = np.stack([np.bincount(a, value(d - s) - here, n) + np.bincount(c, value(d + s) - here, n) for s in SHIFTS], 1)
    return number, 1 - np.exp(np.minimum(other.max(1), 0) / 4)


def lying_on(A, P, turn, s, phase):
    """Strokes of the given slice that lie on the given line: stroke, whole-turn number."""
    d, j = cKDTree(P).query(A['P'])
    k = d <= 1.5
    v = np.round(turn[j[k]] - s['winding'] * A['bn'][k] / RAYS - phase).astype(int)
    key, count = np.unique(np.stack([A['own'][k], v], 1), axis=0, return_counts=True)
    total = np.bincount(key[:, 0], count, len(A['L']))
    ok = (count >= 8) & (count > .8 * total[key[:, 0]])
    return key[ok, 0], key[ok, 1]


def connect(slices, work, given, O, s):
    z0, P0, turn, phase, way = int(given['z']), given['yx'].astype(float), given['turn'].astype(float), float(given['phase']), s['winding']
    assert z0 in slices, 'the given slice must be one of the slices'
    step = slices[1] - slices[0]
    move = Movement(work)
    A = {z: {'z': z, **{k: v for k, v in np.load(os.path.join(work, f'strokes_{z}.npz')).items()}} for z in slices}
    number, sure, line, lies = {}, {}, {z0: P0}, {}
    order = [z0] + [z for z in slices if z > z0] + [z for z in reversed(slices) if z < z0]
    for z in order:
        t0, A_ = time.time(), A[z]
        n, clues = len(A_['L']) + 1, []                 # node 0 is what is known already
        key, F = face(A_, O['ray'])
        T, wish, w, p = turns_apart(odds(F, O['face']))
        clues.append((key[:, 0] + 1, key[:, 1] + 1, way * key[:, 2], T * FACING, wish, w * FACING, np.full(len(key), FACE), p))
        key, F = link(A_)
        p = odds(F, O['link'])[:, 1]
        T, w = same_page(p)
        clues.append((key[:, 0] + 1, key[:, 1] + 1, -way * key[:, 2], T, np.zeros(len(key)), w, np.full(len(key), LINK), p))
        if z == z0:
            i, k = lying_on(A_, P0, turn, s, phase)
            T = np.zeros((len(i), 9))
            T[:, 2] = 200
            clues.append((np.zeros(len(i), int), i + 1, k, T, np.zeros(len(i)), np.full(len(i), 100.), np.full(len(i), TIE), np.ones(len(i))))
        else:
            up = 1 if z > z0 else -1
            for far in (2, 1):                          # the finished slices beside it
                y = z - up * far * step
                if (y - z0) * up < 0:
                    continue
                key, F = touch(A[min(y, z)], A[max(y, z)], far, move)
                p = odds(F, O['up'])[:, 1]
                mine, his = (key[:, 1], key[:, 0]) if y < z else (key[:, 0], key[:, 1])
                T, w = same_page(p)
                trust = sure[y][his]
                clues.append((np.zeros(len(key), int), mine + 1, number[y][his] - up * way * key[:, 2], T * trust[:, None], np.zeros(len(key)), w * trust, np.full(len(key), TIE), p))
            line[z] = move.carry(line[z - up * step], z - up * step, z)
            k, F = lies[z] = on_line(A_, line[z], turn, abs(z - z0) / 8, s, phase)
            p = odds(F, O['moved'])[:, 1]
            T, w = same_page(p)
            clues.append((np.zeros(n - 1, int), np.arange(1, n), k, T, np.zeros(n - 1), w, np.full(n - 1, TIE), p))
        got, safe = settle(n, *(np.concatenate(v) for v in zip(*clues)))
        number[z], sure[z] = got[1:], safe[1:]
        print(f"slice {z}: {n - 1} strokes numbered, {time.time() - t0:.0f} s", flush=True)
    lies[z0] = number[z0], np.full((len(number[z0]), next(iter(lies.values()))[1].shape[1]), np.nan)       # the given slice needs no carried line
    first = dict(zip(slices, np.r_[0, np.cumsum([len(A[z]['L']) for z in slices])]))
    all_ = lambda f: np.concatenate([f(z, A[z]) for z in slices])
    per_stroke = dict(s_z=all_(lambda z, a: np.full(len(a['L']), z, 'i2')), s_number=all_(lambda z, a: number[z]), s_sure=all_(lambda z, a: sure[z]).astype('f4'),
                      s_line_number=all_(lambda z, a: lies[z][0]), s_line=all_(lambda z, a: lies[z][1]).astype('f4'), given_slice=z0)
    return dict(**per_stroke,z=all_(lambda z, a: np.full(len(a['own']), z, 'i2')), yx=all_(lambda z, a: a['P']), stroke=all_(lambda z, a: a['own'] + first[z]),
                turn=all_(lambda z, a: number[z][a['own']] + way * a['bn'] / RAYS + phase).astype('f4'), sure=all_(lambda z, a: sure[z][a['own']]).astype('f4'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scroll', required=True)
    p.add_argument('--given', required=True)
    p.add_argument('--odds', required=True)
    p.add_argument('--slices', type=int, nargs=3, required=True, metavar=('FIRST', 'LAST', 'STEP'))
    p.add_argument('--work', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    first, last, step = a.slices
    with open(a.odds) as f:
        O = {k: np.array(v) for k, v in json.load(f).items() if k in ('ray', 'face', 'link', 'up', 'moved')}
    np.savez_compressed(a.out, **connect(list(range(first, last + 1, step)), a.work, np.load(a.given), O, settings(a.scroll)))
