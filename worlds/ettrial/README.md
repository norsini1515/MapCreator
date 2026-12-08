# Ettrial

World settings and edits for Ettrial. The folder structure comes from
`mapcreator/config/shared/directories.yml`.

| Folder       | Tracked | Contents |
|--------------|---------|----------|
| `config/`    | yes     | `world.yml`: overrides of the shared defaults, and where the source art is |
| `edits/`     | yes     | edit layers (your corrections on top of generated layers) |
| `generated/` | no      | everything the pipeline writes; rebuild it from source art + edits |
| `logs/`      | no      | run logs, one folder per command |

Source art stays out of git because every new export would add tens of MB to
the history for good. It lives under `MAPCREATOR_DATA_ROOT`; `world.yml` says
where (`sources.SKETCH_DIR`, `sources.SKETCH_GLOB`), and each run picks the
newest matching file.

Rule of thumb: track what you author, ignore what the pipeline can regenerate
or what is too large to version.
