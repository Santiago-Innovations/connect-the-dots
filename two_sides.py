"""Step 5: which numbers can be trusted? With TWO slices whose turns are known, the numbers are carried up from the lower one and down from the upper one, each without the other. A number is trusted where both give the same.

  python two_sides.py given --scroll scroll_0139.json --given given_4205.npz --pages pages.npz --slice 4197 --out given_4197.npz
  python two_sides.py agree --scroll scroll_0139.json --given given_4205.npz --below from_4197.npz --above from_4221.npz --work WORK --out trusted.npz --pages pages.npz --score score_two.json

given   makes a known slice from the published pages that cut_pages.py found on it. On a scroll without published pages, known slices have to come from somewhere else.
agree   compares two results of connect_dots.py on the slices between their two given slices. With --pages and --score it also checks the trusted numbers. Which strokes count is decided as in score_numbers.py.

Result: one row a dot on a trusted stroke: z, yx, stroke, turn. The columns that begin with s_ hold one row a stroke, trusted or not.
"""
import argparse, json, os

import numpy as np

from make_strokes import RAYS
from scan import settings
from score_numbers import FROM, TO, counted_strokes


MISSING = -999          # stands for 'this stroke has no number'


def same_number(b, u):
    """Trusted: both sides have a number, and it is the same one."""
    return (b == u) & (b != MISSING)


def agree(below, above):
    """The strokes between the two given slices: slice, number from below, number from above."""
    lo, hi = int(below['given_slice']), int(above['given_slice'])
    assert lo < hi, 'the first file must come from the lower given slice'
    b, u = (np.flatnonzero((D['s_z'] > lo) & (D['s_z'] < hi)) for D in (below, above))
    assert len(b) and np.array_equal(below['s_z'][b], above['s_z'][u]), 'the two files must hold the same slices and strokes'
    return below['s_z'][b], below['s_number'][b], above['s_number'][u]


def check(z, N, below, above, A, P, turn, s, phase):
    """For one slice, in % of the stroke length that can be checked: right from below, right from above, trusted; and right among the trusted."""
    i, true = counted_strokes(A, P, turn, s, phase)
    L, b, u = A['L'].astype(float)[i], below[i], above[i]
    part = lambda m, of: float(100 * L[m & of].sum() / L[of].sum()) if L[of].sum() > 0 else 0.
    every, trusted = np.ones(len(i), bool), same_number(b, u)
    return dict(from_below=part(b == true, every), from_above=part(u == true, every), trusted=part(trusted, every), right_where_trusted=part(b == true, trusted), strokes=len(i))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=('given', 'agree'))
    p.add_argument('--scroll', required=True)
    p.add_argument('--given', required=True, help='only its phase is used: where a turn begins')
    p.add_argument('--out', required=True)
    p.add_argument('--pages')
    p.add_argument('--slice', type=int)
    p.add_argument('--below')
    p.add_argument('--above')
    p.add_argument('--work')
    p.add_argument('--score')
    a = p.parse_args()
    s, phase = settings(a.scroll), float(np.load(a.given)['phase'])
    R = {k: v for k, v in np.load(a.pages).items()} if a.pages else None

    if a.what == 'given':
        here = (R['z'] == a.slice) & (R['turn'] >= FROM) & (R['turn'] < TO)
        assert here.any(), f'no published page on slice {a.slice} in this file'
        np.savez_compressed(a.out, z=a.slice, yx=R['yx'][here], turn=R['turn'][here], phase=phase)
        print(here.sum(), 'places on the known lines of slice', a.slice)
        raise SystemExit

    B, U = ({k: v for k, v in np.load(f).items()} for f in (a.below, a.above))
    s_z, b, u = agree(B, U)
    trusted, rows, dots, first = same_number(b, u), {},{k: [] for k in ('z', 'yx', 'stroke', 'turn')}, 0
    for z in np.unique(s_z).tolist():
        A = {k: v for k, v in np.load(os.path.join(a.work, f'strokes_{z}.npz')).items()}
        m = s_z == z
        assert m.sum() == len(A['L']), f'slice {z}: other strokes than in {a.work}'
        k = trusted[m][A['own']]
        own = A['own'][k]
        for name, value in (('z', np.full(k.sum(), z, 'i2')), ('yx', A['P'][k]), ('stroke', own + first), ('turn', (b[m][own] + s['winding'] * A['bn'][k] / RAYS + phase).astype('f4'))):
            dots[name].append(value)
        first += m.sum()
        if a.score and R is not None:
            here = (R['z'] == z) & (R['turn'] >= FROM) & (R['turn'] < TO)
            if here.any():
                rows[z] = check(z, m.sum(), b[m], u[m], A, R['yx'][here], R['turn'][here], s, phase)
    np.savez_compressed(a.out, s_z=s_z, s_number=b, s_trusted=trusted, **{k: np.concatenate(v) for k, v in dots.items()})
    print(f'{trusted.sum()} of {len(trusted)} strokes have the same number from both sides')
    if rows:
        mean = {k: float(np.mean([r[k] for r in rows.values()])) for k in ('from_below', 'from_above', 'trusted', 'right_where_trusted')}
        with open(a.score, 'w') as f:
            json.dump(dict(mean=mean, slices=rows), f, indent=1)
        print('slice  from below  from above  trusted  right where trusted')
        for z, r in [*rows.items(), ('mean', mean)]:
            print(f"{z}   {r['from_below']:9.2f} {r['from_above']:11.2f} {r['trusted']:8.2f} {r['right_where_trusted']:12.2f}")
