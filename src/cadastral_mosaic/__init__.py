"""Cadastral mosaic: detect and assemble historical cadastral map sheets.

The pipeline, one module per stage:

- ``scan``: working copy, scanner background, paper colour.
- ``ink_extraction``: thin dark strokes without a hue of their own.
- ``line_detection``: straight lines of the ink, grouped per side.
- ``frame_detection``: the map frame, refined, bowed and verified.
- ``fragment``: straightened map fragments and their edges.
- ``matching``: comparing two fragment edges, scoring a seam.
- ``grid``: the connection grid of fragments (declared or searched).
- ``content``: the map's content and the village boundary.
- ``export``: the finished map as one image.

Parameters come from ``config.yaml`` (see ``config.Config``).
"""
