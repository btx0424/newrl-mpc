"""Write a closed-loop run as data and pictures a report can load.

``results.json`` holds the run's summary and per-step series, so a report
plots the run rather than numbers retyped from a log. The frame strip shows
the run at a glance where the video needs opening.
"""

import json
import math
from pathlib import Path
from typing import Any


def _finite(value: Any) -> Any:
    """JSON has no NaN or infinity; write them as null rather than invalid JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def write_results(path: str | Path, results: dict[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_finite(results), indent=1))
    return out


def frame_strip(video: str | Path, out: str | Path, *, frames: int = 5, scale: int = 3) -> Path:
    """Evenly spaced frames of ``video`` side by side, downscaled, as a JPEG."""
    import imageio
    import numpy as np

    reader = imageio.get_reader(str(video))
    count = reader.count_frames()
    picks = {round(i * (count - 1) / (frames - 1)) for i in range(frames)}
    chosen = [frame for index, frame in enumerate(reader) if index in picks]
    reader.close()
    strip = np.concatenate(chosen, 1)[::scale, ::scale]
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(str(target), strip, quality=80)
    return target
