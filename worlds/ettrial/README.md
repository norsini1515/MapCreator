# Ettrial

World data for Ettrial. Tracked here so it travels between machines.

| Folder       | Tracked | Contents |
|--------------|---------|----------|
| `config/`    | yes     | world configs; relative paths resolve against the config file |
| `inputs/`    | yes     | source art: `wonderdraft/` exports, `legacy/` hand-drawn and painted layers |
| `edits/`     | yes     | edit layers (your corrections on top of generated layers) |
| `generated/` | no      | everything the pipeline writes; rebuild it from inputs + edits |
| `logs/`      | no      | run logs, one folder per command |

Rule of thumb: track what you author, ignore what the pipeline can regenerate.
