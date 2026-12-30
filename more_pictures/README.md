# Two more pictures: fibers on PHerc. 139

These go with *Connect the dots*. Both are pictures of one slice each, not scores.

## The front and the back of a page, by its fibers

![Left, the raw scan. Right, the same slice with fibers that run around the roll in blue and fibers that run up it in red](fibers_slice4205_blue_red.png)

*PHerc. 139, slice 4205, a window .22 by .18 inch around the middle of the roll. Left: the raw scan. Right: the same window. Blue: the fibers run around the roll, as they do on the writing side. Red: they run up it, as they do on the back.*

A sheet of papyrus is two layers of strips glued crosswise, so the direction of the fibers tells the front of a page from its back, also where two pages touch with no air between them.

- **How it is made:** in every small block of papyrus, the direction in which the scan changes least is taken as the fiber direction (a structure tensor on scan 20260102150214, read at half resolution, 4.8 microns). No ink reader and no neural network is used.
- **What the colors mean:** of the papyrus in this window, 55% is counted as running around the roll, 30% as running up it, and 15% lies in between and gets a mixed color.
- **What it does not show:** we do not read single flecks of the other color inside a layer as a change of side. Nothing here was scored, and the picture does not say which turn a page belongs to.

## Next to the team's published fiber prediction

![Left, the team's fiber prediction. Middle, our dots on the scan. Right, both](fiber_prediction_slice4508.png)

*PHerc. 139, slice 4508, a square .66 inch across, with a part of it enlarged four times below. Left: the Vesuvius Challenge team's published fiber prediction. Blue: the predicted fiber runs around the roll. White: it runs up it. Middle: our dots, which mark where writing-side fibers begin, on the finer scan. Right: both.*

- **The prediction** is `20260102150214-fibers-20260915212757-L1`. It is a value at every point, not a set of traced fibers. Its finest published level has one value every 19 microns.
- **Agreement:** where the prediction is over 0.5 and our tool sees papyrus, the two give the same answer to "around the roll or up it" at 93.7% of 115,841 places. Two unrelated readings with the same shares would agree at 53.1%.
- **Limits:** it is one slice. Those places are 10% of the papyrus in the square; on the rest the prediction is not over 0.5 and nothing is compared. Neighboring places are not independent, so the evidence is weaker than their number suggests. The files do not say how the direction is stored. We inferred the coding from the team's fitter and checked it on this same slice.
- **What it does not show:** it says nothing about our turn numbers. We did not compare those with the team's winding inference model.

Our dots follow the edge of the writing side, so they are not expected to lie on every fiber.

## Credit and license

Scans and the fiber prediction: Vesuvius Challenge open data, CC BY-NC 4.0 (full credit in the write-up of *Connect the dots*). These two pictures and this text: CC BY-NC 4.0.
