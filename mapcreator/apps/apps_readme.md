# apps

Interactive tools built on the pipeline. Nothing is implemented yet.

| Folder   | Purpose |
|----------|---------|
| `tuner/` | tune extraction parameters against an image with live stage previews |

## What to know before jumping in

- **No pipeline logic lives here.** An app calls the same stage functions the
  CLI does, and its only output is settings (YAML). Anything an app can do, a
  command can do.
- Apps exist for what is hard without seeing results. Editing layers happens in
  QGIS, not in a custom editor.
