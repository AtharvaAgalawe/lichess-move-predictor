"""Download configured broadcast events and round PGNs from Lichess.

Requests are sequential and cached on disk. Unauthenticated broadcast endpoints
are rate-limited, so we stay polite: one request at a time, a short delay
between requests, and exponential backoff on 429/5xx.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from typing import Any

import httpx

from .config import EventConfig, load_events

BASE_URL = "https://lichess.org"
USER_AGENT = "lichess-move-predictor-experiment/0.1 (research; sequential read-only requests)"


def _get(client: httpx.Client, url: str, *, attempts: int = 5) -> httpx.Response:
    delay = 2.0
    for attempt in range(1, attempts + 1):
        try:
            response = client.get(url)
            if response.status_code == 200:
                return response
            if response.status_code in {429, 500, 502, 503, 504} and attempt < attempts:
                wait = delay
                retry_after = response.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    wait = max(wait, float(retry_after))
                print(f"  HTTP {response.status_code} for {url}; retrying in {wait:.0f}s")
                time.sleep(wait)
                delay *= 2
                continue
            response.raise_for_status()
        except httpx.TransportError as exc:
            if attempt >= attempts:
                raise
            print(f"  network error ({exc}); retrying in {delay:.0f}s")
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"Failed to fetch {url}")


def _rounds_to_fetch(event: EventConfig, tour_json: dict[str, Any]) -> list[dict[str, Any]]:
    rounds = tour_json.get("rounds") or []
    if event.rounds:
        wanted = list(event.rounds)
        by_id = {round_["id"]: round_ for round_ in rounds}
        missing = [round_id for round_id in wanted if round_id not in by_id]
        if missing:
            raise ValueError(f"Event {event.id}: configured rounds not found: {missing}")
        selected = [by_id[round_id] for round_id in wanted]
    else:
        selected = [round_ for round_ in rounds if round_.get("finished")]
    if event.max_rounds:
        selected = selected[: event.max_rounds]
    return selected


def fetch_event(client: httpx.Client, event: EventConfig, *, force: bool = False) -> dict[str, Any]:
    event.raw_dir.mkdir(parents=True, exist_ok=True)
    rounds_dir = event.raw_dir / "rounds"
    rounds_dir.mkdir(exist_ok=True)

    tour_path = event.raw_dir / "tour.json"
    if force or not tour_path.exists():
        print(f"[{event.id}] fetching tournament metadata")
        response = _get(client, f"{BASE_URL}/api/broadcast/{event.id}")
        tour_path.write_text(response.text, encoding="utf-8")
        time.sleep(0.75)
    tour_json = json.loads(tour_path.read_text(encoding="utf-8"))
    if tour_json.get("tour", {}).get("id") != event.id:
        raise ValueError(f"Unexpected tournament payload for {event.id}")

    selected = _rounds_to_fetch(event, tour_json)
    fetched: list[dict[str, Any]] = []
    for round_ in selected:
        round_id = round_["id"]
        pgn_path = rounds_dir / f"{round_id}.pgn"
        if force or not pgn_path.exists() or pgn_path.stat().st_size == 0:
            print(f"[{event.id}] fetching round {round_.get('name', round_id)} ({round_id})")
            response = _get(client, f"{BASE_URL}/api/broadcast/round/{round_id}.pgn")
            pgn_path.write_text(response.text, encoding="utf-8")
            time.sleep(0.75)
        fetched.append(
            {
                "id": round_id,
                "name": round_.get("name"),
                "finished": bool(round_.get("finished")),
                "startsAt": round_.get("startsAt"),
                "finishedAt": round_.get("finishedAt"),
                "pgn_file": str(pgn_path.relative_to(event.raw_dir)).replace("\\", "/"),
                "pgn_bytes": pgn_path.stat().st_size,
            }
        )

    manifest = {
        "event": asdict(event),
        "tour": {
            "id": tour_json["tour"]["id"],
            "name": tour_json["tour"].get("name"),
            "tier": tour_json["tour"].get("tier"),
            "info": tour_json["tour"].get("info", {}),
        },
        "rounds": fetched,
    }
    (event.raw_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", action="append", help="Only fetch this event id (repeatable)")
    parser.add_argument("--force", action="store_true", help="Re-download cached files")
    args = parser.parse_args()

    events = load_events()
    if args.event:
        events = [event for event in events if event.id in set(args.event)]
        if not events:
            raise SystemExit("No configured event matched --event")

    headers = {"User-Agent": USER_AGENT, "Accept": "application/json, application/x-chess-pgn"}
    with httpx.Client(headers=headers, timeout=60.0, follow_redirects=True) as client:
        for event in events:
            manifest = fetch_event(client, event, force=args.force)
            print(
                f"[{event.id}] {event.split}: {len(manifest['rounds'])} round(s), "
                f"{sum(r['pgn_bytes'] for r in manifest['rounds']) / 1024:.0f} KiB PGN"
            )


if __name__ == "__main__":
    main()
