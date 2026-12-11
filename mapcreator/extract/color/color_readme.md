# extract/color (planned)

Color-rule extraction for painted maps, starting with Wonderdraft exports.
Nothing is implemented yet.

## Intended design

An extraction profile is a list of color rules. Each rule sends a color range
to a class in a schema:

- elevation (default): water, mountain ink, cliff shading
- climate or biome: forest greens, grassland olive, arid sand, tundra white

Outputs are masks on the world grid, plus line features where a class needs a
direction (cliffs with a high side, rivers with a flow direction).

## What to know before jumping in

- A prototype exists from the first Wonderdraft-to-DEM run (water by blue over
  red, ink by darkness relative to local paper color, cliffs by red-brown
  saturation). It will be brought in here.
- Rules belong in YAML so the tuner can edit them and a new map style is a new
  profile, not new code.

Open work: [TODOS.md, extract](../../../TODOS.md#extract).
