"""Step 4b: are the turn numbers right?

  python score_numbers.py --scroll scroll_0139.json --given given_4205.npz --numbers numbers.npz --pages pages.npz --work WORK --out score.json

Which strokes count is decided from the published pages and the strokes alone, never from the numbers: 8 or more dots of the stroke lie within 1.5 voxels of a published page, and more than 80% of those dots on one turn.
Right means the whole-turn number is the same; no shift is fitted. Within a slice strokes count by their length. A mean is the plain mean of the slices. The given slice is left out.
"""
import argparse, json, os

import numpy as np
from scipy.spatial import cKDTree

from make_strokes import RAYS
from scan import settings

FROM, TO = 20.8, 38.4       # turns at which the published pages are used


def counted_strokes(A, P, turn, s, phase):
    """Strokes that can be checked, and their true whole-turn number."""
    d, j = cKDTree(P).query(A['P'])
    k = d <= 1.5
    v = np.round(turn[j[k]] - s['winding'] * A['bn'][k] / RAYS - phase).astype(int)
    key, count = np.unique(np.stack([A['own'][k], v], 1), axis=0, return_counts=True)
    near = np.bincount(A['own'][k], minlength=len(A['L']))[key[:, 0]]
    ok = (near >= 8) & (count > .8 * near)
    return key[ok, 0], key[ok, 1]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scroll', required=True)
    p.add_argument('--given', required=True)
    p.add_argument('--numbers', required=True)
    p.add_argument('--pages', required=True)
    p.add_argument('--work', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    s, phase = settings(a.scroll), float(np.load(a.given)['phase'])
    D, R = ({k: v for k, v in np.load(f).items()} for f in (a.numbers, a.pages))
    rows, all_ = {}, []
    for z in np.unique(D['s_z']).tolist():
        here = (R['z'] == z) & (R['turn'] >= FROM) & (R['turn'] < TO)
        if z == int(D['given_slice']) or not here.any():
            continue
        A = {k: v for k, v in np.load(os.path.join(a.work, f'strokes_{z}.npz')).items()}
        L, N = A['L'].astype(float), len(A['L'])
        i, true = counted_strokes(A, R['yx'][here], R['turn'][here], s, phase)
        right = D['s_number'][D['s_z'] == z][i] == true
        rows[z] = dict(right=float(100 * L[i][right].sum() / L[i].sum()), strokes=len(i))
        middle = np.bincount(A['own'], A['bn'], N) / np.bincount(A['own'], minlength=N) / RAYS
        all_.append(np.c_[np.floor(true + phase - middle[i]), L[i], right])
    score = [r['right'] for r in rows.values()]
    t, L, right = np.concatenate(all_).T
    turns = {int(k): float(100 * L[(t == k) & (right > 0)].sum() / L[t == k].sum()) for k in np.unique(t)}
    with open(a.out, 'w') as f:
        json.dump(dict(mean=float(np.mean(score)), lowest_slice=float(min(score)), slices=rows, turns=turns), f, indent=1)
    print('slice  right turn number, % of the checked stroke length')
    for z, r in rows.items():
        print(f"{z}   {r['right']:6.2f}   ({r['strokes']} strokes)")
    print(f'mean   {np.mean(score):6.2f}   lowest {min(score):.2f}')
