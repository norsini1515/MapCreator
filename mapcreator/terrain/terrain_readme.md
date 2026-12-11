# terrain (planned)

The heightmap (DEM) stage: resolved masks, class layers and line features in,
elevation in meters out (land above 0, sea below, lakes flat). Nothing is
implemented yet.

## Intended steps

From the first Wonderdraft-to-DEM prototype:

1. Lowland base: rises with distance from the coast, plus gentle noise.
2. Mountains: ink density at two blur scales (ranges and peaks), plus ridged noise.
3. Cliffs: a step on the high side of each cliff line.
4. Rivers: thinned to lines, flow distance to the sea, carved so beds always run
   downhill, valleys as a continuous lower envelope from every channel.
5. Ocean floor: depth from distance to coast and the map's sea shading.

Outputs: a float32 GeoTIFF in meters, a 16-bit heightmap PNG, and a shaded
preview.

## What to know before jumping in

- Registry parameters (`strength`, `smooth_px`, `roughness`) are meant to feed
  this stage.
- Each step should save its layer, so any of them can get an edit layer and
  re-run only what follows.
- Watch for over-carving: in the prototype the main river cut more than 800 m
  through a range. A no-carve edit layer is the planned control.

Open work: [TODOS.md, terrain](../../TODOS.md#terrain).
