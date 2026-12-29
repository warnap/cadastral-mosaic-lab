# Working directory

Local data only; nothing here except this file is committed.

- `<name>.zip`: an archive of map scans; `<name>` matches `directory` in a
  layout file (e.g. `Bartne.zip`). Download the scans by hand, see
  `docs/downloading_scans.md`.
- `layouts/`: layout files (JSON or YAML), one per archive: the village,
  its directory, the survey section of each scan and the flaps.
- `scans/<name>/`: scans unpacked from the archive (created automatically).
- `outputs/`: figures and finished maps.

Set `CADASTRAL_MOSAIC_WORKDIR` to use another folder.
