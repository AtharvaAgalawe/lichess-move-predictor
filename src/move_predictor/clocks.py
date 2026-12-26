"""Clock derivation helpers.

Lichess broadcast PGNs attach `[%clk ...]` comments with the mover's clock after
the move. For a normal incremental time control, the clock at the start of a
player's next move is:

    previous post-move clock + increment

and for their first move it is the base time. A small number of feeds do not
apply the first increment or report an offset on move one; those rows are
flagged invalid by the non-negative think-time check and can be filtered out.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import chess

_SIMPLE_TC = re.compile(r"^\s*(\d+)\s*\+\s*(\d+)\s*$")


@dataclass(frozen=True)
class ClockState:
    """What we know about one move's clock, given the previous clock for its mover."""

    start_s: float | None
    post_s: float | None
    think_s: float | None
    valid: bool
    reason: str


def start_clock_for_move(
    previous_post_clock_s: float | None,
    post_clock_s: float | None,
    *,
    base_s: float,
    increment_s: float,
) -> ClockState:
    """Compute the mover's clock at the start of this move.

    `previous_post_clock_s` is the mover's own clock after their previous move
    (not the opponent's clock), or None if this is their first move.
    """
    start_s = base_s if previous_post_clock_s is None else previous_post_clock_s + increment_s
    if post_clock_s is None:
        return ClockState(start_s=start_s, post_s=None, think_s=None, valid=False, reason="missing_post_clock")
    think_s = start_s - post_clock_s
    if think_s < -1e-6:
        return ClockState(
            start_s=start_s,
            post_s=post_clock_s,
            think_s=think_s,
            valid=False,
            reason="post_clock_exceeds_start",
        )
    return ClockState(start_s=start_s, post_s=post_clock_s, think_s=max(0.0, think_s), valid=True, reason="ok")


def parse_simple_time_control(raw: str | None) -> tuple[int, int] | None:
    """Parse simple `base+increment` PGN tags as found in most top broadcasts.

    Examples: "15+10" -> (900, 10), "90+30" -> (5400, 30), "2700+30" -> (2700, 30).
    A base of 300 or less is treated as minutes; larger values as seconds.
    This intentionally does not handle multi-stage or prose time controls.
    """
    if not raw:
        return None
    match = _SIMPLE_TC.match(raw)
    if not match:
        return None
    base, increment = int(match.group(1)), int(match.group(2))
    base_s = base * 60 if base <= 300 else base
    return base_s, increment


def color_name(color: chess.Color) -> str:
    return "white" if color == chess.WHITE else "black"
