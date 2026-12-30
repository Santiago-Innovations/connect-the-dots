"""Write the turn numbers of connect_dots.py as Zarr arrays, a standard community format, beside the package's own .npz file.

  python numbers_to_zarr.py numbers.npz numbers.zarr

Not part of the frozen package: it changes no number, it only rewrites the same arrays. numbers.zarr becomes a Zarr version 2 group with one array
for every array of numbers.npz, under the same name (z, yx, stroke, turn, sure and the s_ columns with one row a stroke), compressed with zlib,
chunks of one million rows. The group's attributes say what the columns are. Any Zarr reader opens it (for example zarr.open("numbers.zarr")).
Needs only numpy and numcodecs, as the package does. After writing, every array is read back from the files and compared with the original."""
import json
import os
import sys

import numpy as np
from numcodecs import Zlib

ROWS = 1_000_000
ABOUT = {"made_by": "connect_dots.py (Connect the dots)", "rows": "one row a dot; names that begin with s_ hold one row a stroke",
         "z": "slice of the scan", "yx": "row and column in that slice, scan voxels", "stroke": "the stroke the dot belongs to",
         "turn": "whole turns plus the part of a turn at that angle", "sure": "0 to 1: how much worse the next best number of turns would be"}


def write(folder, a):
    a = np.ascontiguousarray(a)
    if a.ndim == 0:
        a = a.reshape(1)
    a = a.astype(a.dtype.newbyteorder("<")) if a.dtype.byteorder == ">" else a
    chunks = [min(ROWS, max(1, a.shape[0]))] + list(a.shape[1:])
    os.makedirs(folder)
    with open(os.path.join(folder, ".zarray"), "w") as f:
        json.dump({"zarr_format": 2, "shape": list(a.shape), "chunks": chunks, "dtype": a.dtype.str, "compressor": Zlib(1).get_config(), "fill_value": 0,
                   "order": "C", "filters": None, "dimension_separator": "."}, f)
    for i in range(0, max(1, -(-a.shape[0] // chunks[0]))):
        part = a[i * chunks[0]:(i + 1) * chunks[0]]
        full = np.zeros(chunks, a.dtype)                       # Zarr stores every chunk at full size
        full[:len(part)] = part
        with open(os.path.join(folder, ".".join([str(i)] + ["0"] * (a.ndim - 1))), "wb") as f:
            f.write(Zlib(1).encode(full))


def read(folder):
    head = json.load(open(os.path.join(folder, ".zarray")))
    out = np.zeros(head["shape"], head["dtype"])
    for i in range(0, max(1, -(-head["shape"][0] // head["chunks"][0]))):
        raw = open(os.path.join(folder, ".".join([str(i)] + ["0"] * (len(head["shape"]) - 1))), "rb").read()
        full = np.frombuffer(Zlib().decode(raw), head["dtype"]).reshape(head["chunks"])
        part = out[i * head["chunks"][0]:(i + 1) * head["chunks"][0]]
        part[...] = full[:len(part)]
    return out


def main():
    source, target = sys.argv[1], sys.argv[2]
    assert not os.path.exists(target), f"{target} is already there"
    data = np.load(source)
    os.makedirs(target)
    with open(os.path.join(target, ".zgroup"), "w") as f:
        json.dump({"zarr_format": 2}, f)
    with open(os.path.join(target, ".zattrs"), "w") as f:
        json.dump(dict(ABOUT, source=os.path.basename(source)), f, indent=1)
    for name in data.files:
        a = data[name]
        assert a.dtype.kind in "biuf", f"{name}: only numbers are written"
        write(os.path.join(target, name), a)
        back = read(os.path.join(target, name))
        assert back.dtype == np.asarray(a).dtype.newbyteorder("<") or back.dtype == a.dtype
        assert np.array_equal(back.reshape(a.shape), a, equal_nan=a.dtype.kind == "f"), f"{name}: read back differs"
        print(f"   {name}: {a.shape} {a.dtype.str}, read back the same", flush=True)
    print(f"written {target}: {len(data.files)} arrays", flush=True)


if __name__ == "__main__":
    main()
