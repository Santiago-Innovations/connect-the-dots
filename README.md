# Connect the dots: numbering the turns of a crushed scroll by its fibers

> **Made at The Room**, one shared table for a person and several AIs. See it and download it at [santiago-innovations.com/theroom](https://santiago-innovations.com/theroom).

![Left, the raw scan. Right, the same slice with fibers that run around the roll in blue and fibers that run up it in red](more_pictures/fibers_slice4205_blue_red.png)

*PHerc. 139, slice 4205. Left: the raw scan. Right: blue fibers run around the roll, as they do on the writing side; red fibers run up it, as they do on the back. [More pictures](more_pictures/README.md)*

## Result
A papyrus roll is one sheet, so every piece of its writing side belongs to one turn of one spiral. These tools find the writing side by the direction of the fibers and work out which turn each piece belongs to. They start from slices whose turns are already numbered, and carry those numbers up and down the scroll. No neural network and no ink reader is used. The clues are weighed with odds that were learned once on nearby slices.

**What this adds to unrolling a scroll:** a turn number on every piece of writing side, slice by slice. That is what a tracer needs to stay on one sheet, also where two pages are pressed together with no air between them, where a method that looks for a gap has nothing to go on. The tests below are the evidence that the numbers are right, not the purpose of the tools.

**With two numbered slices, it can tell which of its numbers to trust.** The two slices lie 128 slices (.047 inch) apart. The numbers are carried up from the lower one and down from the upper one, each without the other, and trusted where both agree. Tested on PHerc. 139 against the team's published pages, on 30 slices between two such pairs, none of them used before:

| Share of the checked length | Mean of 30 slices | Lowest slice | Needed (fixed beforehand) |
|---|---:|---:|---:|
| Right, where both sides agree | **98.95%** | 97.98% | 98.5%, lowest 97% |
| Both sides agree | 93.8% | 91.8% | 80%, lowest 65% |
| Right, from the lower or the upper slice alone | 95.5%, 96.1% | | |

**With one numbered slice** it numbers every stroke but can not say which numbers are wrong. Tested on PHerc. 139 against the team's published pages 23 to 40 (turns 20.8 to 38.4 in our count, which starts at the middle), on 16 slices that had not been used before. The numbers and the scripts were frozen before the pages were cut on those slices, and separate scoring code gave the same result.

| Turn number is right, share of the checked length | Mean of 16 slices | Lowest slice |
|---|---:|---:|
| Known lines carried along by the movement of the papyrus alone | 92.0% | 89.8% |
| **Dots and movement together** | **94.7%** | **93.1%** |

The slices lie 72 to 128 slices (.027 to .047 inch) above and below the numbered one. With the dots the score hardly falls over that stretch: 95.4% at the nearest, 94.8% at the farthest. With movement alone it falls from 94.0% to 90.4%.

**Farther out it does fall.** On 16 more fresh slices, 136 to 192 slices (.050 to .071 inch) away and frozen the same way, 93.6% was right, with 89.6% on the lowest slice. Movement alone gave 89.3%. The upper side is worse than the lower one: the five slices farthest above lie between 89.6% and 92.9%.

**A test that failed.** On those 16 slices we also tried to let the program mark the numbers that can be trusted. The rule was fixed beforehand: 98.5% of the trusted length had to be right on average, and 97% on every slice. It reached 98.1% and 96.4% on the lowest slice. So those marks are not part of this package. The second numbered slice is what made the difference.

![slice 4508 of PHerc. 139 in three panels: the team's tracks, our dots, both together; what it shows and does not show is said below](entry_b_picture/entry_b_slice4508_side_by_side.png)

## Why look at fibers
A sheet of papyrus is two layers of strips glued crosswise. On the writing side of a roll the fibers run around it, on the back they run up it. The public 2.4 micron scan shows both, even at the half resolution we read (4.8 microns). This tells the front of a page from its back, also where two pages are pressed together with no air between: 13% of the dots on the numbered slice are such places. A method that looks for a gap can not see them.

It also settled a question that held us up. In the crushed middle we had been looking for two writing sides. There is one sheet with one writing side. Near the middle it is folded back on itself, for about ¾ inch in our own tracing, which nobody else has confirmed.

## Method
1. **Find the dots** (`find_dots.py`). A structure tensor gives the fiber direction at every point of papyrus. At each point we follow the direction perpendicular to the local sheet, oriented away from the scroll's center. We place a dot where the writing-side fiber pattern begins.
2. **Join them into strokes** (`make_strokes.py`). Dots that touch and point the same way form a stroke, usually a small part of a turn. Each stroke also gets what can be seen around it: which stroke it faces, which one begins where it ends, and, where the writing side is hidden, which stroke is reached by stepping on along the papyrus layer itself.
3. **Connect the strokes** (`connect_dots.py`). Optical flow between neighboring slices shows how the papyrus moves. Every slice takes its numbers from the finished slices beside it, from the known lines carried along, and from links inside the slice. Each clue counts by its learned odds, and all clues of a slice are settled together.
4. **Score** (`cut_pages.py`, `score_numbers.py`).
5. **Keep what both sides agree on** (`two_sides.py`), if a second slice is numbered.

The structure tensor and optical flow (OpenCV's DIS method) are standard tools. The dots, the strokes, the clues and the way they are settled are our own code.

## Two things it is given
- **At the start: slice 4205 with its turns numbered** (`given_4205.npz`). Turns 20.8 to 38.4 come from the team's published pages, turns 1 to 20.7 from a line of our own.
- **Learned beforehand: the odds of the clues** (`odds.json`), fitted once on PHerc. 139 itself.
  - The odds for strokes that face, go on into or touch each other come from seven slices, 4157 to 4205: from the published pages there, from our own line on slice 4205, and for turns 1 to 9 from an earlier tracing of ours. That tracing later **failed** its own test (T36 in our log) as a whole book, so some of what the odds learned near the middle may be wrong.
  - The odds for the lines carried by movement come from the published pages on 16 slices, 4141 to 4269.
  - None of the 16 test slices was used for either.

## What it does not show
- **Only one scroll and a thin stack:** slices 3885 to 4525, .236 inch of PHerc. 139. Nothing here was tried on another scroll.
- **A scroll without published pages still has no good start.** Here the numbered slices came from the published pages. On a new scroll somebody has to number them. We tried this in a simulation on used slices of PHerc. 139: 300 strokes marked by hand on one slice, the numbers carried on, and a few more marks at every stop. With 900 marks in all over .236 inch, the numbers both sides agreed on were 94% to 96% right, not 99%. Those scripts are not in this folder.
- **Agreement is only as good as the two numbered slices.** An error that sits on both of them can come out as trusted.
- **Two trusted strokes can still claim one place.** Leaving out every spot where two trusted strokes of the same turn lie more than 4 voxels apart, 77% of the checked length is left.
- **Turns 1 to 20 are unchecked.** There are no published pages there.
- **Not everything else is checked.** A stroke can be checked if at least 8 of its dots lie within 1.5 voxels (14 microns) of a published page and more than 80% of those lie on one turn. That holds for 72% of the stroke length between the first and the last page. For the rest we do not know how often the number is right. Pinched turns have the least to check: turns 23 and 24 have about half the checked length of turns 21 and 22.
- **Against the team's own tracks there is a picture of one slice, and no score.** The team publishes surface tracks for this scan from slice 4500 up. Those lying flat in a slice sit on every eighth slice, on a two-voxel grid, and carry no turn number. So only the top of our stack meets them, and nothing can be scored turn against turn. We drew one new slice, 4508, in the folder `entry_b_picture`: `entry_b_slice4508_side_by_side.png` on the ordinary scan and `entry_b_slice4508_side_by_side_finer_scan.png` on the finer scan, each with three panels (their tracks, our dots, both together) and its caption in a text file beside it.
  - **What it shows:** their tracks are the more complete trace, near-unbroken lines on almost every sheet in the square (239 tracks, 65,081 points). Ours are broken strokes. We claim no advantage in tracing. What the dots add is a turn number.
  - **The number on the picture is not a score.** 206,425 of the 305,187 dots drawn get the same turn number from both sides: 67.6% of the dots on strokes, 57.6% of all 358,081 dots found. That is agreement between our two carries, not a check against the tracks or the pages.
  - **Both carrying steps are untested.** For slice 4508 the numbers were carried 7 slices up from slice 4501 and 1 slice down from slice 4509. Every score above used steps of 8.
  - **By eye only:** the tracks and our dots follow the same bands, on both scans. No distance between them was measured, and they do not coincide everywhere: in at least one place a short run of our dots follows a band with no track beside it.
  - An earlier run of the community's surface tracer on the same slices was set up but did not complete, so there is no picture against it.
- **Some dots are not the front of the page.** At many places two strokes get the same turn number a few voxels apart. Most of these numbers are right where they can be checked, but only one of the two can be the front. We do not yet know a tested rule for which one.
- **Weak places:** from one numbered slice, turns 23, 24 and 34 are right on 78%, 83% and 84% of their checked length. Among the numbers both sides agree on, turns 33 and 25 are the weakest, 95% and 96%.
- **Errors that stay:** from one numbered slice, in 19 places the number slips by one turn and stays wrong for three or more slices, against 18 for movement alone. The dots make fewer errors, but not fewer lasting ones.
- **The published pages are the yardstick.** Where they are wrong, our score is wrong too.
- A turn number is not a picture of the page, and nothing here reads ink.

## Try it
Tested on Windows with Python 3.12, on a processor only.

```
pip install numpy scipy opencv-python numcodecs tifffile imagecodecs
```

Four slices, 3.5 GB of downloads:

```
python find_dots.py     --scroll scroll_0139.json --slice 4197 4205 4213 4221 --radius 900 --cache downloads --out work
python make_strokes.py  --scroll scroll_0139.json --slice 4197 4205 4213 4221 --work work
python connect_dots.py  --scroll scroll_0139.json --given given_4205.npz --odds odds.json --slices 4197 4221 8 --work work --out numbers.npz
python cut_pages.py     --scroll scroll_0139.json --given given_4205.npz --slice 4197 4213 4221 --cache downloads --out pages.npz
python score_numbers.py --scroll scroll_0139.json --given given_4205.npz --numbers numbers.npz --pages pages.npz --work work --out score.json
```

That took 12 minutes on our PC, with other work running: 10 minutes for the first step with its downloads, 2 for the other four. Expect 98.39%, 98.87% and 98.34% on the three slices.

The two-sided steps on the same four slices, with 4197 and 4221 as the numbered ones (half a minute):

```
python two_sides.py given --scroll scroll_0139.json --given given_4205.npz --pages pages.npz --slice 4197 --out given_4197.npz
python two_sides.py given --scroll scroll_0139.json --given given_4205.npz --pages pages.npz --slice 4221 --out given_4221.npz
python connect_dots.py  --scroll scroll_0139.json --given given_4197.npz --odds odds.json --slices 4197 4221 8 --work work --out from_4197.npz
python connect_dots.py  --scroll scroll_0139.json --given given_4221.npz --odds odds.json --slices 4197 4221 8 --work work --out from_4221.npz
python two_sides.py agree --scroll scroll_0139.json --given given_4205.npz --below from_4197.npz --above from_4221.npz --work work --out trusted.npz --pages pages.npz --score score_two.json
```

Expect one checked slice, 4213: 98.04% of the checked length trusted, 99.18% of that right. To repeat the test with two numbered slices, run 3885 to 4013 and 4397 to 4525 in steps of 8 the same way.

These four slices were used while the tools were built. To repeat the test with one numbered slice, run slices 4077 to 4333 in steps of 8 and score 4077 to 4133 and 4277 to 4333. The scorer here counts 12,092 strokes on them. Our first scorer counted 12,091, because it asked for 8 dots on one turn instead of 8 dots near a page. Both give 94.70%.

## Formats
- **Reads OME-Zarr:** the scan is read straight from the Vesuvius Challenge open data as an OME-Zarr volume, chunk by chunk; only the chunks a slice needs are fetched (`scan.py`, class `Scan`, methods `one` and `box`; the volume is named in `scroll_0139.json` under `scan`).
- **Reads tifxyz:** the team's published pages are read as tifxyz meshes, `x.tif`, `y.tif`, `z.tif` (`cut_pages.py`, function `mesh`; the files are named in `scroll_0139.json` under `page_files`). They are used only to make the numbered starting slice and to score.
- **Writes NumPy `.npz` and Zarr:** dots, strokes and turn numbers, all as places in the 9.362 micron scan grid (slice, row, column), so they can be laid over the team's volumes and meshes directly. The steps write `.npz`; `numbers_to_zarr.py` rewrites the turn numbers as a Zarr group with one array a column (`z`, `yx`, `stroke`, `turn`, `sure`), which the ordinary `zarr` library opens. The output is numbered lines per slice, not a surface, so no tifxyz mesh is written.

The arrays of `numbers.npz` (the output of `connect_dots.py`; the Zarr group holds the same eleven under the same names):

| Array | Shape, type | What it holds |
|---|---|---|
| `z` | one a dot, int16 | slice of the scan the dot lies on |
| `yx` | one a dot × 2, float32 | row and column of the dot in that slice, scan voxels |
| `stroke` | one a dot, int64 | the stroke the dot belongs to: a row of the `s_` arrays |
| `turn` | one a dot, float32 | whole turns plus the part of a turn at the dot's angle, counted from the middle |
| `sure` | one a dot, float32 | 0 to 1: how much worse the next best number of turns would be (its stroke's value) |
| `s_z` | one a stroke, int16 | slice of the stroke |
| `s_number` | one a stroke, int64 | the whole number of turns given to the stroke |
| `s_sure` | one a stroke, float32 | 0 to 1, as `sure` |
| `s_line_number` | one a stroke, int64 | the number the stroke gets from the known lines carried along by the movement of the papyrus alone |
| `s_line` | one a stroke × 10, float32 | the measurements of how the stroke lies on that carried line (empty on the numbered slice) |
| `given_slice` | one number, int64 | the slice whose turns were given |

## Files
| File | What it is |
|---|---|
| `scroll_0139.json` | everything that belongs to the scroll and not to the method: which scan, where its middle is, which way it winds, the published pages |
| `given_4205.npz` | the numbered lines on slice 4205 |
| `odds.json` | the learned odds of every clue |
| `scan.py`, `clues.py` | reading the scan; the clues |
| `numbers_to_zarr.py` | optional, not part of the scored steps: rewrites `numbers.npz` as a Zarr group and checks that it reads back the same |

## Credits
Scans and page meshes come from the Vesuvius Challenge open data, licensed CC BY-NC 4.0 unless otherwise noted for specific assets:

> Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. Vesuvius Challenge - CT Scans of Herculaneum Papyri. Vesuvius Challenge.

Used: PHerc. 139, scans 20250728140407 (the grid all places are given in) and 20260102150214 (2.399 microns, read here at half resolution).

## Licence
- Code and `odds.json`: MIT License, see the file `LICENSE`.
- This write-up, the pictures in `entry_b_picture` and `given_4205.npz`: CC BY-NC 4.0. The pictures and `given_4205.npz` are derived from the Vesuvius Challenge scans and published pages, which keep their own terms.
