"""Top-down SVG overlays of what a planner expected against what happened.

SVG so this needs no plotting dependency and opens in any browser, and because
a path overlay answers the question a video cannot: whether a run went wrong
because the plan was bad or because the controller did not follow a good plan.
"""

from pathlib import Path
from collections.abc import Mapping, Sequence


def _project(points: Sequence[tuple[float, float]], box: tuple[float, ...], size: int):
    """World xy to SVG pixels, y up, preserving aspect."""
    low_x, low_y, span = box
    return [
        (size * (x - low_x) / span, size * (1.0 - (y - low_y) / span))
        for x, y in points
    ]


TRACE_COLORS = ("#4fc3f7", "#e05c8a", "#c6a5ff")
"""Colors for the executed traces, assigned in the order they are given."""


def write_path_svg(
    path: str | Path,
    *,
    traces: Mapping[str, Sequence[tuple[float, float]]],
    predicted: Sequence[Sequence[tuple[float, float]]] = (),
    target: tuple[float, float] | None = None,
    goal_radius: float = 0.5,
    size: int = 640,
    margin: float = 1.0,
) -> Path:
    """Draw each executed trace, each plan's predicted path, and the target.

    ``traces`` maps a legend label to the path that body followed, such as the
    base and the box it pushed. ``predicted`` holds one path per plan, in the
    order they were planned, for whichever body the planner recorded.
    """
    if len(traces) > len(TRACE_COLORS):
        raise ValueError(f"At most {len(TRACE_COLORS)} traces have colors")
    points = [
        *(point for trace in traces.values() for point in trace),
        *(point for plan in predicted for point in plan),
    ]
    if target is not None:
        points = [*points, target]
    if not points:
        raise ValueError("Nothing to draw")
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    span = max(max(xs) - min(xs), max(ys) - min(ys)) + 2 * margin
    box = (
        (min(xs) + max(xs)) / 2 - span / 2,
        (min(ys) + max(ys)) / 2 - span / 2,
        span,
    )
    scale = size / span

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 {size} {size}">',
        f'<rect width="{size}" height="{size}" fill="#11131a"/>',
    ]
    for index, plan in enumerate(predicted):
        if len(plan) < 2:
            continue
        # Fade the earliest plans, so the sequence of intentions reads in order.
        alpha = 0.25 + 0.45 * (index / max(len(predicted) - 1, 1))
        line = " ".join(f"{x:.1f},{y:.1f}" for x, y in _project(plan, box, size))
        parts.append(
            f'<polyline points="{line}" fill="none" stroke="#ffb347" '
            f'stroke-width="1.5" stroke-opacity="{alpha:.2f}"/>'
        )
    for color, trace in zip(TRACE_COLORS, traces.values()):
        if len(trace) >= 2:
            line = " ".join(f"{x:.1f},{y:.1f}" for x, y in _project(trace, box, size))
            parts.append(
                f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="3"/>'
            )
        if trace:
            sx, sy = _project([trace[0]], box, size)[0]
            parts.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="5" fill="{color}"/>')
    if target is not None:
        tx, ty = _project([target], box, size)[0]
        parts.append(
            f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="{goal_radius * scale:.1f}" '
            f'fill="none" stroke="#8bc34a" stroke-width="2"/>'
            f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="4" fill="#8bc34a"/>'
        )
    legend = [*zip(TRACE_COLORS, traces), ("#ffb347", "planned (faded = earlier)")]
    for row, (color, label) in enumerate(reversed(legend)):
        parts.append(
            f'<text x="12" y="{size - 20 - 16 * row}" fill="{color}" '
            f'font-family="monospace" font-size="14">{label}</text>'
        )
    parts.append(
        f'<text x="12" y="22" fill="#6b7280" font-family="monospace" '
        f'font-size="13">{span:.1f} m across</text>'
    )
    parts.append("</svg>")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts))
    return out
