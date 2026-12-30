"""Step 4a: where the published pages cross each slice, and which turn that is. Used only to check the numbers, never to make them (apart from the one given slice).

  python cut_pages.py --scroll scroll_0139.json --given given_4205.npz --slice 4197 4213 4221 --radius 900 --cache DOWNLOADS --out pages.npz

Result: one row a voxel along a page: z, yx, turn, page
"""
import argparse, io, warnings

import numpy as np
import tifffile

from scan import Files, settings


def mesh(files, s, page):
    name = s['pages'][page]
    parts = []
    for axis in 'zyx':
        data = files.get(s['page_files'].format(name=name, date=name[:14], axis=axis))
        assert data is not None, f'page {page} is not there'
        parts.append(tifffile.imread(io.BytesIO(data)))
    p = np.stack(parts, -1).astype('f4')
    p[(p <= 0).any(-1)] = np.nan
    return p.astype(float)


def crossing(m, z):
    """The points at which the columns of a page mesh cross slice z, one a column, and the column numbers."""
    a, b = m[:-1, :, 0], m[1:, :, 0]
    i, j = np.nonzero(np.isfinite(a) & np.isfinite(b) & ((a - z) * (b - z) <= 0) & (a != b))
    w = ((z - a[i, j]) / (b[i, j] - a[i, j]))[:, None]
    q = (m[i, j] * (1 - w) + m[i + 1, j] * w)[:, 1:]
    o = np.argsort(j, kind='stable')
    q, j = q[o], j[o]
    one = np.r_[True, np.diff(j) > 0] if len(j) else np.zeros(0, bool)
    return q[one], j[one], len(o)


def cut(files, s, phase, slices, radius):
    out, end = {k: [] for k in ('z', 'yx', 'turn', 'page')}, {}
    first_page = min(map(int, s['pages']))
    for page in sorted(map(int, s['pages'])):
        m = mesh(files, s, str(page))
        for z in slices:
            q, j, found = crossing(m, z)
            if found < 3:
                end.pop(z, None)
                continue
            t = s['winding'] * np.unwrap(np.arctan2(*(q - s['middle']).T)) / (2 * np.pi) + phase
            if t[-1] < t[0]:
                q, j, t = q[::-1], j[::-1], t[::-1]
            wanted = end[z] if z in end and page > first_page else s['first_page_turn'] + page - first_page
            t += np.round(wanted - t[0])
            end[z] = t[-1]
            step = np.hypot(*np.diff(q, axis=0).T)
            for u in np.flatnonzero((np.abs(np.diff(j)) == 1) & (step < 45)):        # a larger jump is a hole in the page
                v = np.arange(0, 1, 1 / max(step[u], 1))[:, None]
                p, turn = q[u] + v * (q[u + 1] - q[u]), t[u] + v[:, 0] * (t[u + 1] - t[u])
                k = (np.abs(p - s['middle']) < radius - 4).all(1)
                for name, value in (('z', np.full(k.sum(), z)), ('yx', p[k]), ('turn', turn[k]), ('page', np.full(k.sum(), page))):
                    out[name].append(value)
    return {k: np.concatenate(v) for k, v in out.items()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scroll', required=True)
    p.add_argument('--given', required=True)
    p.add_argument('--slice', type=int, nargs='+', required=True)
    p.add_argument('--radius', type=int, default=900)
    p.add_argument('--cache', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    warnings.simplefilter('ignore', RuntimeWarning)
    got = cut(Files(a.cache), settings(a.scroll), float(np.load(a.given)['phase']), sorted(a.slice), a.radius)
    np.savez_compressed(a.out, **got)
    print(len(got['z']), 'places on', len(np.unique(got['page'])), 'pages and', len(np.unique(got['z'])), 'slices')
