"""Cadastral mosaic: detect and assemble historical cadastral map sheets.

The pipeline, one module or package per stage:

- ``scan``: working copy, scanner background, paper colour.
- ``ink``: thin dark strokes without a hue of their own.
- ``frame``: the map frame: lines, ink checks, bowed sides, scale bar.
- ``fragment``: straightened map fragments and their edges.
- ``matching``: comparing two fragment edges, scoring a seam.
- ``layout``: layout files and the connection grid (search, strips,
  mending).
- ``content``: the map's content and the village boundary.
- ``export``: the finished map as one image.

Parameters come from ``config`` (``config.yaml``, see ``Config``).
"""
