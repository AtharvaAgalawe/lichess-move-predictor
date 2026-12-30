"""Generate the self-contained board mockup HTML from mockups/example.json.

Run:  uv run python mockups/generate_mockup.py
Then open mockups/broadcast-prediction-arrow.html or screenshot it with a browser.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOARD_PX = 560
SQ = BOARD_PX / 8

PIECES = {
    "k": "♚",
    "q": "♛",
    "r": "♜",
    "b": "♝",
    "n": "♞",
    "p": "♟",
}

ENGINE_BLUE = "#3478f6"
LIKELY_VIOLET = "#bf5af2"


def fmt_clock(seconds: float) -> str:
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def parse_fen(fen: str) -> dict[str, str]:
    placement = fen.split()[0]
    board: dict[str, str] = {}
    for rank_index, row in enumerate(placement.split("/")):
        rank = 8 - rank_index
        file_index = 0
        for ch in row:
            if ch.isdigit():
                file_index += int(ch)
            else:
                board[f"{'abcdefgh'[file_index]}{rank}"] = ch
                file_index += 1
    return board


def center(square: str) -> tuple[float, float]:
    file_index = ord(square[0]) - 97
    rank = int(square[1])
    return (file_index + 0.5) * SQ, (8 - rank + 0.5) * SQ


def arrow_primitives(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    width: float,
    opacity: float,
    color: str,
    start_trim: float,
    end_trim: float,
    head_len: float,
    head_w: float,
    extra: str = "",
) -> str:
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    ax, ay = x1 + ux * start_trim, y1 + uy * start_trim
    bx, by = x2 - ux * end_trim, y2 - uy * end_trim
    base_x, base_y = bx - ux * head_len, by - uy * head_len
    px, py = -uy, ux
    left = (base_x + px * head_w / 2, base_y + py * head_w / 2)
    right = (base_x - px * head_w / 2, base_y - py * head_w / 2)
    return (
        f'<g opacity="{opacity}"{extra}>'
        f'<line x1="{ax:.2f}" y1="{ay:.2f}" x2="{base_x:.2f}" y2="{base_y:.2f}" '
        f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'
        f'<polygon points="{bx:.2f},{by:.2f} {left[0]:.2f},{left[1]:.2f} {right[0]:.2f},{right[1]:.2f}" fill="{color}"/>'
        "</g>"
    )


def board_arrow(from_sq: str, to_sq: str, *, color: str, width: float, opacity: float, underlay: bool = False) -> str:
    x1, y1 = center(from_sq)
    x2, y2 = center(to_sq)
    if underlay:
        return arrow_primitives(
            x1, y1, x2, y2, width=width, opacity=opacity, color=color,
            start_trim=15, end_trim=15, head_len=26, head_w=40,
        )
    return arrow_primitives(
        x1, y1, x2, y2, width=width, opacity=opacity, color=color,
        start_trim=17, end_trim=17, head_len=22, head_w=29,
    )


def swatch_arrow(*, underline: bool = False) -> str:
    """Small horizontal arrow swatch for the legend (viewBox 0 0 52 28)."""
    if underline:
        wide = arrow_primitives(
            5, 14, 47, 14, width=12, opacity=0.62, color=LIKELY_VIOLET,
            start_trim=0, end_trim=0, head_len=9, head_w=20,
        )
        thin = arrow_primitives(
            5, 14, 47, 14, width=5, opacity=0.96, color=ENGINE_BLUE,
            start_trim=0, end_trim=0, head_len=8, head_w=13,
        )
        return wide + thin
    return arrow_primitives(
        5, 14, 47, 14, width=8, opacity=0.95, color=ENGINE_BLUE,
        start_trim=0, end_trim=0, head_len=8, head_w=16,
    )


def swatch_violet() -> str:
    return arrow_primitives(
        5, 14, 47, 14, width=8, opacity=0.95, color=LIKELY_VIOLET,
        start_trim=0, end_trim=0, head_len=8, head_w=16,
    )


def render_squares(fen: str) -> str:
    board = parse_fen(fen)
    parts: list[str] = []
    for rank in range(8, 0, -1):
        for file_index, file_letter in enumerate("abcdefgh"):
            square = f"{file_letter}{rank}"
            light = (file_index + (8 - rank)) % 2 == 0
            piece = board.get(square)
            piece_html = ""
            if piece:
                glyph = PIECES[piece.lower()]
                color_class = "white" if piece.isupper() else "black"
                piece_html = f'<span class="piece {color_class}">{glyph}</span>'
            file_coord = f'<span class="coord coord-file">{file_letter}</span>' if rank == 1 else ""
            rank_coord = f'<span class="coord coord-rank">{rank}</span>' if file_letter == "a" else ""
            parts.append(
                f'<div class="sq {"light" if light else "dark"}" data-square="{square}">'
                f"{piece_html}{file_coord}{rank_coord}</div>"
            )
    return "\n".join(parts)


def render_last_move(fen: str, uci: str) -> str:
    from_sq, to_sq = uci[:2], uci[2:4]
    rects = []
    for square in (from_sq, to_sq):
        x, y = center(square)
        rects.append(f'<rect x="{x - SQ / 2:.1f}" y="{y - SQ / 2:.1f}" width="{SQ:.1f}" height="{SQ:.1f}" fill="#ffd866" opacity="0.34"/>')
    return "".join(rects)


def build_html(example: dict) -> str:
    e = json.loads(json.dumps(example))
    white, black = e["white"], e["black"]
    engine, allie = e["engine"], e["allie"]
    white_clock = fmt_clock(white["clock_s"])
    black_clock = fmt_clock(black["clock_s"])
    allie_pct = round(allie["prob"] * 100)
    eval_str = f"+0.{engine['cp']}" if engine["cp"] >= 0 else f"−0.{abs(engine['cp'])}"

    def player_row(player: dict, color: str, clock: str, active: bool = False) -> str:
        return f"""
          <div class="player {'active' if active else ''}">
            <div class="player-who">
              <span class="color-chip {color}" aria-hidden="true"></span>
              <span class="player-name">{html.escape(player['name'])}</span>
              <span class="player-meta">{html.escape(player.get('title') or '')} · {player['elo']}</span>
            </div>
            <div class="clock {'running' if active else ''}">
              <span class="clock-icon" aria-hidden="true">{'▮▮' if active else ''}</span>
              {clock}
            </div>
          </div>"""

    last_rects = render_last_move(e["fen"], e["last_move"]["uci"])
    likely_arrow = board_arrow("c2", "b2", color=LIKELY_VIOLET, width=13, opacity=0.94)
    engine_arrow = board_arrow("c2", "d3", color=ENGINE_BLUE, width=13, opacity=0.94)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Likely move arrow — Lichess broadcast mockup</title>
<style>
  :root {{
    --bg: #15130f;
    --panel: #201d19;
    --panel-2: #2a2621;
    --line: #3b352e;
    --text: #f0ebe3;
    --muted: #a89f94;
    --soft: #c9c1b6;
    --blue: {ENGINE_BLUE};
    --violet: {LIKELY_VIOLET};
    --board-light: #f0d9b5;
    --board-dark: #b58863;
    --green: #95bb72;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; background: var(--bg); color: var(--text); }}
  body {{
    font-family: "Noto Sans", "Segoe UI", system-ui, -apple-system, sans-serif;
    -webkit-font-smoothing: antialiased;
    min-height: 100vh;
    padding: 28px 34px 26px;
  }}
  .page {{ max-width: 1212px; margin: 0 auto; }}
  .topbar {{
    display: flex; align-items: center; justify-content: space-between; gap: 24px;
    padding-bottom: 14px; margin-bottom: 22px; border-bottom: 1px solid var(--line);
    font-size: 13px; color: var(--muted);
  }}
  .crumbs span {{ color: #6c6258; margin: 0 7px; }}
  .crumbs strong {{ color: var(--soft); font-weight: 600; }}
  .tag {{
    font-size: 12px; color: var(--soft); border: 1px solid var(--line);
    padding: 4px 9px; border-radius: 3px; background: rgba(255,255,255,0.025);
  }}
  .layout {{
    display: grid; grid-template-columns: 560px minmax(0, 1fr); gap: 42px; align-items: start;
  }}
  /* board column */
  .board-col {{ min-width: 0; }}
  .player {{
    display: flex; align-items: center; justify-content: space-between; gap: 16px;
    height: 42px; margin: 0 2px;
  }}
  .player-who {{ display: flex; align-items: center; gap: 9px; min-width: 0; }}
  .color-chip {{
    width: 12px; height: 12px; border-radius: 2px; border: 1px solid #64594f; flex: none;
  }}
  .color-chip.white {{ background: #f4f1e8; }}
  .color-chip.black {{ background: #1a1613; }}
  .player-name {{ font-weight: 600; font-size: 15px; letter-spacing: 0.005em; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .player-meta {{ color: var(--muted); font-size: 13px; white-space: nowrap; }}
  .clock {{
    font-variant-numeric: tabular-nums; font-size: 17px; font-weight: 650;
    color: var(--soft); background: #1b1815; border: 1px solid #2f2a24;
    border-radius: 4px; padding: 5px 9px 5px 10px; display: inline-flex; align-items: center; gap: 6px;
    letter-spacing: 0.01em;
  }}
  .clock.running {{ color: #f6f0e8; background: #29241e; border-color: #51463a; }}
  .clock-icon {{ font-size: 8px; letter-spacing: 1px; color: var(--green); }}
  .board-wrap {{
    position: relative; width: {BOARD_PX}px; height: {BOARD_PX}px;
    border-radius: 3px; overflow: hidden; box-shadow: 0 14px 34px rgba(0, 0, 0, 0.34);
  }}
  .board {{ display: grid; grid-template-columns: repeat(8, 1fr); grid-template-rows: repeat(8, 1fr); width: 100%; height: 100%; }}
  .sq {{ position: relative; display: flex; align-items: center; justify-content: center; }}
  .sq.light {{ background: var(--board-light); }}
  .sq.dark {{ background: var(--board-dark); }}
  .piece {{
    font-family: "Segoe UI Symbol", "Noto Sans Symbols 2", "DejaVu Sans", sans-serif;
    font-size: 49px; line-height: 1; position: relative; z-index: 1; user-select: none;
    transform: translateY(-1px);
  }}
  .piece.white {{ color: #ffffff; -webkit-text-stroke: 1.6px #211b16; text-shadow: 0 2px 1px rgba(0,0,0,0.25); }}
  .piece.black {{ color: #1d1814; -webkit-text-stroke: 1.1px #efe5d6; text-shadow: 0 2px 1px rgba(0,0,0,0.25); }}
  .coord {{ position: absolute; font-size: 11px; font-weight: 700; line-height: 1; opacity: 0.62; letter-spacing: 0.02em; }}
  .light .coord {{ color: #9b6c45; }}
  .dark .coord {{ color: #f0d9b5; }}
  .coord-file {{ right: 4px; bottom: 3px; }}
  .coord-rank {{ left: 4px; top: 3px; }}
  .arrows {{ position: absolute; inset: 0; width: 100%; height: 100%; z-index: 2; pointer-events: none; }}
  .arrows g {{ filter: drop-shadow(0 2px 2px rgba(0,0,0,0.35)); }}
  .board-caption {{
    display: flex; justify-content: space-between; gap: 18px; align-items: baseline;
    margin-top: 11px; color: var(--muted); font-size: 13px;
  }}
  .board-caption strong {{ color: var(--soft); font-weight: 600; }}
  .board-caption .moves {{ font-variant-numeric: tabular-nums; color: #958b80; white-space: nowrap; }}
  /* brief column */
  .brief {{ padding-top: 4px; min-width: 0; }}
  h1 {{ font-size: 34px; line-height: 1.08; letter-spacing: -0.015em; font-weight: 680; margin: 0 0 12px; }}
  .lede {{ font-size: 16px; line-height: 1.55; color: var(--soft); margin: 0 0 22px; max-width: 54ch; }}
  .legend {{ border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); }}
  .legend-row {{ display: flex; gap: 15px; align-items: center; padding: 13px 0; }}
  .legend-row + .legend-row {{ border-top: 1px solid rgba(59,53,46,0.62); }}
  .swatch {{ flex: none; width: 58px; height: 30px; overflow: visible; }}
  .swatch g {{ filter: drop-shadow(0 1px 1px rgba(0,0,0,0.3)); }}
  .row-title {{ font-size: 15px; font-weight: 600; color: var(--text); line-height: 1.25; }}
  .row-sub {{ font-size: 13.5px; color: var(--muted); margin-top: 2px; font-variant-numeric: tabular-nums; }}
  .row-sub b {{ color: var(--text); font-weight: 600; }}
  .note {{ margin: 11px 0 0; color: var(--muted); font-size: 13.5px; line-height: 1.5; }}
  .rule {{ height: 1px; background: var(--line); margin: 19px 0; border: 0; }}
  .inputs {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 18px; margin: 0; }}
  .inputs dt {{ font-size: 12px; color: var(--muted); margin: 0 0 4px; }}
  .inputs dd {{ margin: 0; font-size: 15px; font-weight: 600; color: var(--text); font-variant-numeric: tabular-nums; }}
  .frozen {{
    font-size: 11px; font-weight: 600; color: #d9c8b3; background: #2f2922;
    border: 1px solid #4a4035; border-radius: 3px; padding: 1px 5px; margin-left: 4px; vertical-align: 1px;
  }}
  .agree {{ display: flex; gap: 15px; align-items: flex-start; }}
  .agree .swatch {{ margin-top: 1px; }}
  .agree .note {{ margin-top: 3px; }}
  .evidence {{ background: #1b1815; border: 1px solid var(--line); border-radius: 4px; padding: 15px 16px 14px; }}
  .evidence-head {{ display: flex; justify-content: space-between; gap: 12px; align-items: baseline; margin-bottom: 11px; }}
  .evidence-title {{ font-size: 13px; font-weight: 600; color: var(--soft); }}
  .evidence-sub {{ font-size: 12px; color: #8f857a; }}
  .stat-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 13px 22px; }}
  .stat-num {{ font-size: 25px; font-weight: 680; letter-spacing: -0.01em; font-variant-numeric: tabular-nums; line-height: 1.1; }}
  .stat-num.blue {{ color: #8db4ff; }}
  .stat-num.violet {{ color: #d9a6ff; }}
  .stat-label {{ font-size: 12.5px; color: var(--muted); margin-top: 2px; line-height: 1.35; }}
  .fineprint {{ margin: 12px 0 0; padding-top: 10px; border-top: 1px solid rgba(59,53,46,0.7); font-size: 12px; line-height: 1.55; color: #948a7f; }}
  .fineprint b {{ color: var(--soft); font-weight: 600; }}
  .footnote {{ margin-top: 20px; padding-top: 13px; border-top: 1px solid var(--line); color: #8e8479; font-size: 12px; line-height: 1.55; }}
  .footnote a {{ color: #b5a99b; text-decoration: none; border-bottom: 1px solid #4d443b; }}
  @media (max-width: 1040px) {{
    body {{ padding: 20px; }}
    .layout {{ grid-template-columns: 1fr; gap: 28px; }}
    .board-col {{ max-width: 560px; }}
    .board-wrap {{ width: 100%; height: auto; aspect-ratio: 1; }}
  }}
  @media (max-width: 620px) {{
    .topbar {{ align-items: flex-start; flex-direction: column; gap: 9px; }}
    .inputs {{ grid-template-columns: 1fr 1fr; }}
    .player-meta {{ display: none; }}
    h1 {{ font-size: 29px; }}
    .board-caption {{ flex-direction: column; gap: 4px; }}
  }}
</style>
</head>
<body>
<div class="page">
  <header class="topbar">
    <div class="crumbs">Broadcasts<span>/</span>{html.escape(e['event'])}<span>/</span><strong>{html.escape(e['round'])}</strong></div>
    <div class="tag">Feature mockup · not live</div>
  </header>

  <main class="layout">
    <section class="board-col" aria-label="Broadcast board mockup">
      {player_row(black, "black", black_clock)}
      <div class="board-wrap">
        <div class="board" role="img" aria-label="Chess position after 16...Na3, White to move">
          {render_squares(e['fen'])}
        </div>
        <svg class="arrows" viewBox="0 0 {BOARD_PX} {BOARD_PX}" aria-hidden="true">
          {last_rects}
          {likely_arrow}
          {engine_arrow}
        </svg>
      </div>
      {player_row(white, "white", white_clock, active=True)}
      <div class="board-caption">
        <div><strong>White to move</strong> · Move {e['move_number']} · {html.escape(e['time_control_label'])} {html.escape(e['time_control'])}</div>
        <div class="moves">{html.escape(e['move_list_tail'])}</div>
      </div>
    </section>

    <aside class="brief" aria-label="Feature explanation">
      <h1>Likely move arrow</h1>
      <p class="lede">A second arrow on broadcast boards shows the move the player to move is most likely to play — from their rating, the clock at the start of the move, and the position.</p>

      <div class="legend">
        <div class="legend-row">
          <svg class="swatch" viewBox="0 0 52 28" aria-hidden="true">{swatch_arrow()}</svg>
          <div>
            <div class="row-title">Engine top move</div>
            <div class="row-sub"><b>{html.escape(engine['san'])}</b> · {eval_str} · {html.escape(engine['name'])}</div>
          </div>
        </div>
        <div class="legend-row">
          <svg class="swatch" viewBox="0 0 52 28" aria-hidden="true">{swatch_violet()}</svg>
          <div>
            <div class="row-title">Likely human move</div>
            <div class="row-sub"><b>{html.escape(allie['san'])}</b> · {allie_pct}% likely · {html.escape(allie['name'])}</div>
          </div>
        </div>
      </div>
      <p class="note">Two different questions on one board: what is best, and what is this player likely to play?</p>

      <hr class="rule">
      <dl class="inputs">
        <div><dt>White rating</dt><dd>{white['elo']}</dd></div>
        <div><dt>Black rating</dt><dd>{black['elo']}</dd></div>
        <div><dt>Clock at move start</dt><dd>{white_clock} <span class="frozen">frozen</span></dd></div>
      </dl>

      <hr class="rule">
      <div class="agree">
        <svg class="swatch" viewBox="0 0 52 28" aria-hidden="true">{swatch_arrow(underline=True)}</svg>
        <div>
          <div class="row-title">When both arrows choose the same move</div>
          <p class="note">Draw the likely-move arrow wider underneath, so the engine arrow stays visible.</p>
        </div>
      </div>

      <hr class="rule">
      <div class="evidence">
        <div class="evidence-head">
          <div class="evidence-title">Offline check on held-out broadcasts</div>
          <div class="evidence-sub">Allie 2.3, pure policy</div>
        </div>
        <div class="stat-grid">
          <div>
            <div class="stat-num violet">62.6%</div>
            <div class="stat-label">Allie 2.3 top-1 on 7,896 held-out positions</div>
          </div>
          <div>
            <div class="stat-num blue">52.0%</div>
            <div class="stat-label">Engine top move on the same positions</div>
          </div>
        </div>
        <p class="fineprint">Against Stockfish 19 at 5,000,000 nodes (300-position check): <b>65.3% vs 55.7%</b>. Raw FIDE ratings; clocks from broadcast PGN; no current or future move information used.</p>
      </div>
    </aside>
  </main>

  <footer class="footnote">
    Example: Chennai Grand Masters 2026, Round 3 · Erigaisi Arjun–Niemann, Hans Moke (<a href="{html.escape(e['source_url'])}">{html.escape(e['source_url'].split('/')[-1])}</a>, {e['move_number']}.{html.escape(e['actual']['san'])} was played). Allie 2.3 gave {html.escape(allie['san'])} {allie_pct}%; Stockfish preferred {html.escape(engine['san'])}. Colours and placement are proposals, not a final Lichess UI.
  </footer>
</div>
</body>
</html>
"""


def main() -> None:
    example = json.loads((HERE / "example.json").read_text(encoding="utf-8"))
    html_text = build_html(example)
    out = HERE / "broadcast-prediction-arrow.html"
    out.write_text(html_text, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
