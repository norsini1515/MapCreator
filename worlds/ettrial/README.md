# Ettrial

World settings and edits for Ettrial.

| Folder       | Tracked | Contents |
|--------------|---------|----------|
| `config/`    | yes     | world configs; relative paths resolve against the config file |
| `edits/`     | yes     | edit layers (your corrections on top of generated layers) |
| `inputs/`    | no      | optional local copy of source art; or point `image:` anywhere on your machine |
| `generated/` | no      | everything the pipeline writes; rebuild it from inputs + edits |
| `logs/`      | no      | run logs, one folder per command |

Source images (Wonderdraft exports, drawings) stay out of git because every
new export would add tens of MB to the history for good. Keep them in a folder
on your machine and set the config's `image:` to the file, absolute or
relative to the config.

Rule of thumb: track what you author, ignore what the pipeline can regenerate
or what is too large to version.
