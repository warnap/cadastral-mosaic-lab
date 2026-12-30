"""Frame detection on scan files, in parallel worker processes.

Each worker reads a scan, runs ``FrameDetector`` and, if asked, draws the
figures of the result (``plotting``), so the detection itself never
depends on the figures.
"""

import multiprocessing
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from PIL import Image

from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.frame.detection import FrameDetector, FrameSummary


def detect_file(
    path: str,
    name: str,
    config: Config = DEFAULT,
    folder: str | None = None,
    figures: bool = True,
) -> FrameSummary:
    """Detect the frame on one scan file; return it in brief.

    For a worker process: with ``figures``, the overview and corner
    figures are drawn as JPEG thumbnails (and saved full size as PNG in
    ``folder``, if given); matplotlib is loaded only then. A scan that
    cannot be read or analysed returns its error.
    """
    try:
        with Image.open(path) as opened:
            scan = np.asarray(opened.convert("RGB"))
        result = FrameDetector(config).detect(scan)
    except (OSError, ValueError) as error:
        return FrameSummary(name=name, error=str(error))
    summary = result.summary(name)
    if figures:
        from cadastral_mosaic.plotting import FramePlots

        drawn = FramePlots(config).render(scan, result, name, folder)
        summary.figures, summary.files = drawn
    return summary


def detect_files(
    paths: list[Any],
    names: list[str],
    config: Config = DEFAULT,
    folder: Any = None,
    figures: bool = True,
) -> Iterator[FrameSummary]:
    """Detect frames on scan files in parallel processes; yield in order.

    See detect_file; ``runtime.workers`` processes at once (memory bounds
    it).
    """
    context = multiprocessing.get_context("spawn")
    workers = config.runtime.workers
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        futures = [
            pool.submit(
                detect_file,
                str(path),
                name,
                config,
                folder and str(folder),
                figures,
            )
            for path, name in zip(paths, names, strict=True)
        ]
        for future in futures:
            yield future.result()
