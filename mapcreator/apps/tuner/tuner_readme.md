# apps/tuner (planned)

A parameter tuner for extraction. Nothing is implemented yet.

## Intended design

- Load an image; a sidebar of sliders for the extraction profile; panels
  previewing each stage (masks, ink density, cliff detection, and so on).
- An eyedropper: click a pixel to set a color rule, so a new map style takes a
  few clicks, not guessed RGB thresholds.
- Previews run on a downsampled copy (about 1000 px) for speed; full
  resolution only on save.
- Saving writes a profile YAML that `mapc` commands read unchanged.

## What to know before jumping in

- Streamlit, not Qt: a sidebar plus image panels is a few hundred lines with no
  custom canvas, undo stack or layer list.
- It stays a tuner. If it starts editing layers, that belongs in QGIS.

Open work: [TODOS.md, apps](../../../TODOS.md#apps).
