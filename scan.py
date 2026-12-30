"""Reads any box of a public scan. Only the blocks that are needed are downloaded, each one once, into a cache folder. It stops at 30 GB."""
import json, os, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numcodecs
import numpy as np

BUCKET = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
CAP = 30e9


def settings(path):
    """The one file with everything that belongs to a scroll and not to the method. All places are (z, y, x) or (y, x)."""
    with open(path) as f:
        s = json.load(f)
    s['middle'] = np.array(s['middle_yx'], float)
    s['affine'] = np.array(s['grid_to_scan'], float)
    return s


def to_scan(points, s):
    """From the voxel grid all results are given in to the voxels of the scan that is read."""
    return (points @ s['affine'][:3] + s['affine'][3] + .5) * s['scan_scale'] - .5


class Files:
    """Public files, each fetched once."""
    def __init__(self, cache):
        self.cache = cache
        self.gate, self.busy, self.held = threading.Lock(), {}, None

    def reserve(self, size):
        with self.gate:
            if self.held is None:               # what earlier runs left in the folder counts too
                self.held = sum(os.path.getsize(os.path.join(d, f)) for d, _, files in os.walk(self.cache) for f in files)
            if self.held + size > CAP:
                raise SystemExit(f'download cap of {CAP / 1e9:.0f} GB reached; nothing more is fetched')
            self.held += size

    def get(self, key):
        """One public file, or None if there is no such file (a block with nothing but air is not stored)."""
        path = os.path.join(self.cache, *key.split('/'))
        with self.gate:
            mine = self.busy.setdefault(path, threading.Lock())
        with mine:
            if os.path.exists(path):
                with open(path, 'rb') as f:
                    return f.read()
            if os.path.exists(path + '.none'):
                return None
            os.makedirs(os.path.dirname(path), exist_ok=True)
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(BUCKET + key, timeout=60) as r:
                        self.reserve(int(r.headers['Content-Length']))
                        data = r.read()
                    with open(path + '.part', 'wb') as f:
                        f.write(data)
                    os.replace(path + '.part', path)
                    return data
                except urllib.error.HTTPError as e:
                    if e.code in (403, 404):
                        open(path + '.none', 'w').close()
                        return None
                    if attempt == 4:
                        raise
                except (urllib.error.URLError, OSError):
                    if attempt == 4:
                        raise
                time.sleep(2 ** attempt)


class Scan(Files):
    def __init__(self, cache, home):
        super().__init__(cache)
        self.home, self.pool = home, ThreadPoolExecutor(12)
        head = json.loads(self.get(home + '.zarray'))
        assert head['dtype'] == '|u1', 'only scans with one byte a voxel'
        self.block = np.array(head['chunks'])
        self.sep = head.get('dimension_separator', '.')
        self.codec = numcodecs.get_codec(head['compressor']) if head['compressor'] else None

    def one(self, k):
        data = self.get(self.home + self.sep.join(map(str, k))) if min(k) >= 0 else None
        return None if data is None else np.frombuffer(self.codec.decode(data) if self.codec else data, 'u1').reshape(self.block)

    def box(self, low, high):
        out = np.zeros(high - low, 'u1')
        first, last = low // self.block, (high - 1) // self.block
        keys = [tuple(int(v) for v in first + k) for k in np.ndindex(*(last - first + 1))]
        for k, data in zip(keys, self.pool.map(self.one, keys)):
            if data is not None:
                start = np.array(k) * self.block
                a, b = np.maximum(low, start), np.minimum(high, start + self.block)
                out[tuple(map(slice, a - low, b - low))] = data[tuple(map(slice, a - start, b - start))]
        return out
