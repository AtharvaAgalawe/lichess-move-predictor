"""Train cheap candidate rerankers on broadcast positions and evaluate on unseen events.

The point of this experiment is not to ship a final model. It is to measure:

1. How often the actual move is even among Stockfish's top MultiPV candidates.
2. Whether a reranker can beat "always pick Stockfish's top move" on held-out
   top-level events.
3. Whether adding player rating and start-of-move clock features improves over
   the same models using only position/move/engine features.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ENGINE_DIR, MODELS_DIR, REPORTS_DIR, TOOLS_DIR, EventConfig, load_events
from .features import (
    CONDITIONAL_FEATURES,
    ENGINE_ONLY_FEATURES,
    INTERACTION_FEATURES,
    RATING_CLOCK_FEATURES,
    build_frames,
    load_moves,
)
from .models import ConditionalLogit

LINEAR_FULL_FEATURES = ENGINE_ONLY_FEATURES + RATING_CLOCK_FEATURES + INTERACTION_FEATURES
TREE_FULL_FEATURES = ENGINE_ONLY_FEATURES + RATING_CLOCK_FEATURES


def _pct(value: float | None) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "–"
    return f"{100 * value:.1f}%"


def _md_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(_md_cell(h) for h in headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_md_cell(cell) for cell in row) + " |")
    return "\n".join(lines)


def _make_models() -> dict[str, tuple[Any, list[str]]]:
    """Return name -> (estimator, feature columns)."""
    return {
        "logreg_engine_only": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=3000, alpha=1.0)),
                ]
            ),
            ENGINE_ONLY_FEATURES,
        ),
        "logreg_full": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=3000, alpha=1.0)),
                ]
            ),
            LINEAR_FULL_FEATURES,
        ),
        "hgb_engine_only": (
            HistGradientBoostingClassifier(
                max_iter=250,
                learning_rate=0.05,
                max_leaf_nodes=31,
                min_samples_leaf=40,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=42,
            ),
            ENGINE_ONLY_FEATURES,
        ),
        "hgb_full": (
            HistGradientBoostingClassifier(
                max_iter=250,
                learning_rate=0.05,
                max_leaf_nodes=31,
                min_samples_leaf=40,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=42,
            ),
            TREE_FULL_FEATURES,
        ),
        "conditional_logit_full": (
            ConditionalLogit(l2=0.01, max_iter=500),
            CONDITIONAL_FEATURES,
        ),
    }


def _predict_candidates(model: Any, frame: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    x = frame[feature_cols].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        bad = frame.loc[~np.isfinite(x).all(axis=1), feature_cols].head(3)
        raise ValueError(f"Non-finite model features:\n{bad}")
    if isinstance(model, ConditionalLogit):
        score = model.predict_proba(x, frame["key"].to_numpy())
    else:
        score = model.predict_proba(x)[:, 1]
    out = frame[["key", "candidate_uci", "candidate_rank", "is_actual"]].copy()
    out["score"] = score
    out = out.sort_values(["key", "score", "candidate_rank"], ascending=[True, False, True])
    return out.drop_duplicates("key").set_index("key")


def _position_correctness(positions: pd.DataFrame, predictions: pd.DataFrame) -> pd.Series:
    """Return a boolean Series aligned to `positions`: was the top pick the actual move?"""
    mapped = positions["key"].map(predictions["candidate_uci"])
    return (mapped == positions["actual_uci"]).fillna(False).astype(bool)


def _top_gap_by_key(candidates: pd.DataFrame) -> pd.Series:
    def gap(group: pd.DataFrame) -> float:
        group = group.sort_values("candidate_rank")
        if len(group) < 2:
            return float("nan")
        return float(group["score_cp"].iloc[0] - group["score_cp"].iloc[1])

    return candidates.groupby("key")[["candidate_rank", "score_cp"]].apply(gap)


def _bucket_breakdown(
    positions: pd.DataFrame,
    column: str,
    labels: list[str],
    *,
    bins: list[float] | None = None,
    order: list[str] | None = None,
    model_names: list[str],
) -> list[dict[str, Any]]:
    frame = positions.copy()
    if bins is not None:
        frame["_bucket"] = pd.cut(frame[column], bins=bins, labels=labels, right=False)
        if isinstance(frame["_bucket"].dtype, pd.CategoricalDtype):
            # Make sure empty buckets still show up in order.
            frame["_bucket"] = frame["_bucket"].cat.add_categories(
                [label for label in labels if label not in frame["_bucket"].cat.categories]
            )
    else:
        frame["_bucket"] = frame[column]
    group_order = order or labels
    rows: list[dict[str, Any]] = []
    for label in group_order:
        group = frame[frame["_bucket"] == label]
        if group.empty:
            continue
        row: dict[str, Any] = {
            "bucket": str(label),
            "n": int(len(group)),
            "coverage": float(group["covered"].mean()),
        }
        for name in model_names:
            row[name] = float(group[f"correct_{name}"].mean())
        rows.append(row)
    return rows


def _breakdown_table(
    rows: list[dict[str, Any]], first_col: str, model_names: list[str]
) -> str:
    headers = [first_col, "positions", "top-8 coverage"] + [
        "engine top move" if m == "engine_top" else m for m in model_names
    ]
    table_rows = []
    for row in rows:
        table_rows.append(
            [row["bucket"], row["n"], _pct(row["coverage"])] + [_pct(row[m]) for m in model_names]
        )
    return _markdown_table(headers, table_rows)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return None if np.isnan(value) else value
    if isinstance(obj, float) and np.isnan(obj):
        return None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def run_experiment(
    *,
    events: list[EventConfig],
    engine_tag: str,
    min_rating: int,
    min_ply: int,
    report_path: Path | None = None,
    results_path: Path | None = None,
) -> dict[str, Any]:
    engine_path = ENGINE_DIR / f"{engine_tag}.jsonl"
    if not engine_path.exists():
        raise FileNotFoundError(f"{engine_path} not found; run analyse first")

    moves = load_moves(events)
    positions, candidates = build_frames(moves, engine_path, min_rating=min_rating, min_ply=min_ply)
    if positions.empty or candidates.empty:
        raise RuntimeError("No positions/candidates after filtering")

    positions["top_gap_cp"] = positions["key"].map(_top_gap_by_key(candidates))
    positions["correct_engine_top"] = positions["engine_top_correct"].astype(bool)

    train_mask = candidates["split"] == "train"
    test_mask = candidates["split"] == "test"
    if not train_mask.any() or not test_mask.any():
        raise RuntimeError("Need both train and test candidates")
    if candidates.loc[train_mask, "is_actual"].sum() == 0:
        raise RuntimeError("No positive training labels")

    models = _make_models()
    fitted: dict[str, Any] = {}
    correctness: dict[str, pd.Series] = {"engine_top": positions["correct_engine_top"].copy()}
    mean_p_actual: dict[str, float | None] = {"engine_top": None}
    feature_cols_used: dict[str, list[str]] = {}

    train_part = positions[positions["split"] == "train"]
    test_part = positions[positions["split"] == "test"]

    for name, (estimator, feature_cols) in models.items():
        train_rows = candidates[train_mask]
        x_train = train_rows[feature_cols].to_numpy(dtype=float)
        if not np.isfinite(x_train).all():
            bad = train_rows.loc[~np.isfinite(x_train).all(axis=1), feature_cols].head(3)
            raise ValueError(f"Non-finite training features for {name}:\n{bad}")
        y_train = train_rows["is_actual"].astype(int).to_numpy()
        if isinstance(estimator, ConditionalLogit):
            estimator.fit(x_train, y_train, train_rows["key"].to_numpy())
        else:
            estimator.fit(x_train, y_train)
        fitted[name] = estimator
        feature_cols_used[name] = feature_cols

        train_pred = _predict_candidates(estimator, train_rows, feature_cols)
        test_pred = _predict_candidates(estimator, candidates[test_mask], feature_cols)
        train_correct = _position_correctness(train_part, train_pred)
        test_correct = _position_correctness(test_part, test_pred)
        correctness[name] = pd.Series(False, index=positions.index, dtype=bool)
        correctness[name].loc[train_part.index] = train_correct.to_numpy()
        correctness[name].loc[test_part.index] = test_correct.to_numpy()

        # Mean probability assigned to the actual move among covered test positions.
        test_actual_scores = test_pred.reindex(test_part["key"].to_numpy())
        p_vals = np.where(
            test_part["covered"].to_numpy()
            & (test_actual_scores["candidate_uci"].to_numpy() == test_part["actual_uci"].to_numpy()),
            test_actual_scores["score"].to_numpy(),
            np.nan,
        )
        mean_p_actual[name] = float(np.nanmean(p_vals)) if np.isfinite(p_vals).any() else None

    model_names = ["engine_top"] + list(models.keys())
    for name in model_names:
        positions[f"correct_{name}"] = correctness[name].to_numpy(dtype=bool)

    positions["clock_bucket"] = pd.cut(
        positions["start_clock_s"],
        bins=[-1, 15, 60, 300, 900, 3600, float("inf")],
        labels=["<15s", "15-60s", "1-5m", "5-15m", "15-60m", ">=60m"],
        right=False,
    )
    positions["rating_bucket"] = pd.cut(
        positions["mover_elo"],
        bins=[0, 2500, 2600, 2700, 4000],
        labels=["<2500", "2500-2599", "2600-2699", ">=2700"],
        right=False,
    )
    positions["tc_bucket"] = positions["fide_tc"]

    train_positions = positions[positions["split"] == "train"]
    test_positions = positions[positions["split"] == "test"]

    # ---- Main metrics ----
    metric_rows: list[dict[str, Any]] = []
    for name in model_names:
        tr = train_positions[f"correct_{name}"]
        te = test_positions[f"correct_{name}"]
        te_covered = test_positions.loc[test_positions["covered"], f"correct_{name}"]
        tr_covered = train_positions.loc[train_positions["covered"], f"correct_{name}"]
        base_te = test_positions["correct_engine_top"]
        wins = int(((~base_te) & te).sum())
        losses = int((base_te & (~te)).sum())
        discordant = wins + losses
        p_value = float(binomtest(wins, discordant, 0.5).pvalue) if discordant else 1.0
        metric_rows.append(
            {
                "model": name,
                "train_top1_all": float(tr.mean()),
                "train_top1_covered": float(tr_covered.mean()),
                "test_top1_all": float(te.mean()),
                "test_top1_covered": float(te_covered.mean()),
                "test_wins_vs_engine_top": wins,
                "test_losses_vs_engine_top": losses,
                "test_net_gain_positions": wins - losses,
                "mcnemar_exact_p": p_value,
                "test_mean_p_actual_covered": mean_p_actual.get(name),
            }
        )
    metrics_df = pd.DataFrame(metric_rows)
    best_model = max(
        [m for m in model_names if m != "engine_top"],
        key=lambda m: float(metrics_df.loc[metrics_df["model"] == m, "test_top1_all"].iloc[0]),
    )

    # ---- Breakdown helpers ----
    display_models = ["engine_top", "logreg_full", "hgb_full", "conditional_logit_full"]
    if best_model not in display_models:
        display_models.append(best_model)

    event_rows: list[dict[str, Any]] = []
    for event in events:
        group = test_positions[test_positions["event_id"] == event.id]
        if group.empty:
            continue
        row: dict[str, Any] = {
            "bucket": f"{event.name} ({event.fide_tc})",
            "event_id": event.id,
            "n": int(len(group)),
            "coverage": float(group["covered"].mean()),
        }
        for name in display_models:
            row[name] = float(group[f"correct_{name}"].mean())
        event_rows.append(row)

    tc_rows = _bucket_breakdown(
        test_positions,
        "tc_bucket",
        ["standard", "rapid", "blitz"],
        order=["standard", "rapid", "blitz"],
        model_names=display_models,
    )
    clock_rows = _bucket_breakdown(
        test_positions,
        "clock_bucket",
        ["<15s", "15-60s", "1-5m", "5-15m", "15-60m", ">=60m"],
        model_names=display_models,
    )
    rating_rows = _bucket_breakdown(
        test_positions,
        "rating_bucket",
        ["<2500", "2500-2599", "2600-2699", ">=2700"],
        model_names=display_models,
    )
    gap_positions = test_positions.copy()
    gap_positions["gap_bucket"] = pd.cut(
        gap_positions["top_gap_cp"],
        bins=[-0.01, 30, 100, float("inf")],
        labels=["<30 cp", "30-99 cp", ">=100 cp"],
        right=False,
    )
    gap_positions["gap_bucket"] = gap_positions["gap_bucket"].astype("object").fillna("single candidate")
    gap_rows = _bucket_breakdown(
        gap_positions,
        "gap_bucket",
        ["<30 cp", "30-99 cp", ">=100 cp", "single candidate"],
        model_names=display_models,
    )

    # ---- Dataset summary ----
    parse_summary_path = Path(__file__).resolve().parents[2] / "data" / "processed" / "parse_summary.json"
    parse_summary = json.loads(parse_summary_path.read_text(encoding="utf-8")) if parse_summary_path.exists() else []
    engine_meta = {
        "tag": engine_tag,
        "multipv": int(candidates["candidate_rank"].max()),
        "source": None,
    }
    source_txt = TOOLS_DIR / "stockfish" / "SOURCE.txt"
    if source_txt.exists():
        engine_meta["source"] = source_txt.read_text(encoding="utf-8").splitlines()[0]
    engine_meta["mean_ms_per_position"] = float(positions["engine_mean_ms"].mean())

    data_summary = {
        "positions_total": int(len(positions)),
        "train_positions": int(len(train_positions)),
        "test_positions": int(len(test_positions)),
        "train_covered": int(train_positions["covered"].sum()),
        "test_covered": int(test_positions["covered"].sum()),
        "train_coverage": float(train_positions["covered"].mean()),
        "test_coverage": float(test_positions["covered"].mean()),
        "train_candidates": int(train_mask.sum()),
        "test_candidates": int(test_mask.sum()),
        "events": [
            {
                "id": e.id,
                "name": e.name,
                "tier": e.tier,
                "fide_tc": e.fide_tc,
                "split": e.split,
                "base_s": e.base_s,
                "increment_s": e.increment_s,
            }
            for e in events
        ],
    }

    results: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "experiment": "candidate reranking on top-level Lichess broadcasts",
        "filters": {"min_rating_both": min_rating, "min_ply": min_ply},
        "engine": engine_meta,
        "data_summary": data_summary,
        "parse_summary": parse_summary,
        "model_metrics": metric_rows,
        "best_model": best_model,
        "display_models": display_models,
        "breakdowns": {
            "by_event": event_rows,
            "by_time_control": tc_rows,
            "by_start_clock": clock_rows,
            "by_mover_rating": rating_rows,
            "by_engine_ambiguity": gap_rows,
        },
        "model_details": {
            "linear_engine_only_features": ENGINE_ONLY_FEATURES,
            "linear_full_features": LINEAR_FULL_FEATURES,
            "tree_full_features": TREE_FULL_FEATURES,
            "conditional_logit_features": CONDITIONAL_FEATURES,
            "conditional_logit_l2": 0.01,
            "logreg_alpha": 1.0,
            "hgb": {
                "max_iter": 250,
                "learning_rate": 0.05,
                "max_leaf_nodes": 31,
                "min_samples_leaf": 40,
                "l2_regularization": 1.0,
                "early_stopping": False,
                "random_state": 42,
            },
        },
        "caveats": [
            "FIDE ratings from broadcasts are used directly; models such as Allie/Maia are trained on Lichess ratings.",
            "Only 6 events are included in this first run; each test time control is a single unseen event, so per-event and per-time-control numbers are noisy and event style can matter.",
            "Predictions are restricted to Stockfish's top-8 MultiPV candidates at 60k nodes; out-of-candidate moves count as misses.",
            "The engine baseline is Stockfish at the same 60k-node budget, not Lichess's deeper server analysis; beating (or failing to beat) this baseline does not directly prove the same against the live broadcast arrow.",
            "Clock at start of move is derived from previous post-move clock + increment; move-1 rows with feed offsets are excluded by the non-negative think-time check.",
            "This is an exploratory experiment, not a merged Lichess feature or a calibration study.",
        ],
    }

    report_path = report_path or (REPORTS_DIR / "RESULTS.md")
    results_path = results_path or (REPORTS_DIR / "results.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(_json_safe(results), indent=2, ensure_ascii=False), encoding="utf-8")

    # Save fitted models for later inspection.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, estimator in fitted.items():
        joblib.dump(
            {"model": estimator, "features": feature_cols_used[name], "engine_tag": engine_tag},
            MODELS_DIR / f"{name}.joblib",
        )

    report_path.write_text(_render_report(results, metrics_df, best_model, display_models), encoding="utf-8")
    return results


def _render_report(
    results: dict[str, Any],
    metrics_df: pd.DataFrame,
    best_model: str,
    display_models: list[str],
) -> str:
    ds = results["data_summary"]
    eng = results["engine"]
    base = metrics_df.set_index("model").loc["engine_top"]
    best = metrics_df.set_index("model").loc[best_model]
    gain = 100 * (best["test_top1_all"] - base["test_top1_all"])

    lines: list[str] = []
    lines.append("# Experiment results: top-level broadcast move prediction")
    lines.append("")
    lines.append(f"Generated: {results['generated_at_utc']}  ")
    lines.append("Status: preliminary standalone experiment, not a final model and not part of Lichess.")
    lines.append("")
    lines.append("## Question")
    lines.append("")
    lines.append(
        "On held-out top-level Lichess broadcast positions, can a cheap reranker over "
        "Stockfish candidate moves beat \"always predict Stockfish's top move\" when "
        "given player rating and the clock at the start of the move?"
    )
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append(
        f"- Events: tier-4/5 Lichess broadcasts from `configs/events.toml`; both players rated "
        f">= {results['filters']['min_rating_both']} (FIDE), moves from ply {results['filters']['min_ply']} onward."
    )
    lines.append(
        f"- Engine: {eng.get('source') or 'Stockfish'} via python-chess; MultiPV {eng['multipv']}, "
        f"60k nodes per position, mean {eng['mean_ms_per_position']:.0f} ms/position on this machine."
    )
    lines.append(
        f"- Dataset after filtering: {ds['positions_total']} positions total "
        f"({ds['train_positions']} train, {ds['test_positions']} test); actual move in top-8 candidates: "
        f"{_pct(ds['train_coverage'])} train, {_pct(ds['test_coverage'])} test."
    )
    lines.append(
        "- Clock rule: start-of-move clock = mover's previous post-move clock + event increment "
        "(first move: base time); rows where post-clock exceeds start-clock are dropped."
    )
    lines.append("- Split: by whole event; test events are unseen tournaments (Chennai Grand Masters, "
                 "Gashimov Blitz, FIDE World Rapid R1).")
    lines.append("")
    lines.append("### Events")
    lines.append("")
    event_rows = []
    for e in ds["events"]:
        event_rows.append(
            [
                e["split"],
                e["fide_tc"],
                f"tier {e['tier']}",
                e["name"],
                f"{e['base_s'] // 60}+{e['increment_s']}",
            ]
        )
    lines.append(_markdown_table(["split", "time control", "tier", "event", "base+inc"], event_rows))
    lines.append("")

    lines.append("## Main results (top-1 match with the actual move)")
    lines.append("")
    main_rows = []
    for _, row in metrics_df.iterrows():
        model_label = "engine_top (always rank 1)" if row["model"] == "engine_top" else row["model"]
        main_rows.append(
            [
                model_label,
                _pct(row["test_top1_all"]),
                _pct(row["test_top1_covered"]),
                f"{int(row['test_wins_vs_engine_top'])}/{int(row['test_losses_vs_engine_top'])}",
                f"{int(row['test_net_gain_positions']):+d}",
                f"{row['mcnemar_exact_p']:.4f}",
                _pct(row["test_mean_p_actual_covered"]),
                _pct(row["train_top1_covered"]),
            ]
        )
    lines.append(
        _markdown_table(
            [
                "model",
                "test top-1 (all)",
                "test top-1 (covered)",
                "wins/losses vs engine top",
                "net gain (positions)",
                "McNemar exact p",
                "mean P(actual) covered",
                "train top-1 (covered)",
            ],
            main_rows,
        )
    )
    lines.append("")
    p_value = float(best["mcnemar_exact_p"])
    significant = p_value < 0.05 and gain > 0
    verdict = (
        "This is a statistically significant improvement on the test set."
        if significant
        else "This is not a statistically significant improvement over always showing the engine's top move."
    )
    lines.append(
        f"**Headline:** the best learned reranker, `{best_model}`, scored {_pct(best['test_top1_all'])} top-1 on "
        f"test positions versus {_pct(base['test_top1_all'])} for the engine's top move: "
        f"{gain:+.2f} percentage points ({int(best['test_wins_vs_engine_top'])} positions won, "
        f"{int(best['test_losses_vs_engine_top'])} lost; exact McNemar p = {p_value:.3f}). {verdict}"
    )
    lines.append("")

    for key, title, first_col in (
        ("by_time_control", "Test accuracy by time control", "time control"),
        ("by_start_clock", "Test accuracy by clock at start of move", "start clock"),
        ("by_mover_rating", "Test accuracy by mover FIDE rating", "mover rating"),
        ("by_engine_ambiguity", "Test accuracy by engine gap between rank 1 and rank 2", "engine gap"),
    ):
        lines.append(f"### {title}")
        lines.append("")
        lines.append(_breakdown_table(results["breakdowns"][key], first_col, display_models))
        lines.append("")

    lines.append("### Test accuracy by unseen event")
    lines.append("")
    lines.append(_breakdown_table(results["breakdowns"]["by_event"], "event", display_models))
    lines.append("")

    # Ablation summary: does adding rating/clock features help within each model family?
    by_name = metrics_df.set_index("model")
    lines.append("## What the ablations say")
    lines.append("")
    for eng_only, full, family in (
        ("logreg_engine_only", "logreg_full", "logistic regression"),
        ("hgb_engine_only", "hgb_full", "histogram gradient boosting"),
    ):
        if eng_only in by_name.index and full in by_name.index:
            a = 100 * by_name.loc[eng_only, "test_top1_all"]
            b = 100 * by_name.loc[full, "test_top1_all"]
            lines.append(
                f"- {family}: engine/move features only {a:.2f}% -> full (adds rating, clock, interactions) "
                f"{b:.2f}% ({b - a:+.2f} pp)."
            )
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    base_to_1 = 100 * base["test_top1_all"]
    best_to_1 = 100 * best["test_top1_all"]
    lines.append(
        f"- Always showing Stockfish's top move (at 60k nodes) matched {base_to_1:.1f}% of the held-out moves; "
        f"the actual move was among the top-8 candidates {100 * ds['test_coverage']:.1f}% of the time."
    )
    lines.append(
        f"- The best reranker changed the pick on {int(best['test_wins_vs_engine_top']) + int(best['test_losses_vs_engine_top'])} "
        f"test positions, winning {int(best['test_wins_vs_engine_top'])} and losing {int(best['test_losses_vs_engine_top'])}; "
        f"that is noise-level, not a reliable gain."
    )
    logreg_gain = 100 * (by_name.loc["logreg_full", "test_top1_all"] - by_name.loc["logreg_engine_only", "test_top1_all"])
    hgb_gain = 100 * (by_name.loc["hgb_full", "test_top1_all"] - by_name.loc["hgb_engine_only", "test_top1_all"])
    lines.append(
        f"- Adding FIDE rating and start-of-move clock features changed top-1 accuracy by only "
        f"{logreg_gain:+.2f} pp for logistic regression and {hgb_gain:+.2f} pp for gradient boosting. "
        "In this setup, knowing the player's rating and clock did not make a cheap candidate reranker meaningfully better."
    )
    lines.append(
        "- Conclusion of this experiment: a small feature reranker over Stockfish's top-8 moves is **not** enough "
        "to justify a second arrow. The next test is a model with a real position-specific human policy "
        "(Allie 2.2). If that also fails to beat the engine baseline on held-out broadcasts, the feature should not be pursued."
    )
    lines.append("")
    lines.append("## Caveats")
    lines.append("")
    for caveat in results["caveats"]:
        lines.append(f"- {caveat}")
    lines.append("")
    lines.append("## Next steps")
    lines.append("")
    lines.append(
        "- Run Allie 2.2 on the same held-out positions (and ideally the same candidate coverage) and compare top-1 "
        "accuracy, time-pressure/rating breakdowns, and CPU latency against this engine baseline."
    )
    lines.append(
        "- Check whether Allie's ratings need calibration before feeding FIDE ratings, and whether its clock inputs "
        "should be mapped to time-control-relative values."
    )
    lines.append("- Expand the event set and use event-level cross-validation before treating any gain as reliable.")
    lines.append("- Only if a predictor clearly beats the baseline should we prototype the UI arrow and pitch it to maintainers.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-tag", default="sf19_mpv8_n60k")
    parser.add_argument("--min-rating", type=int, default=2400)
    parser.add_argument("--min-ply", type=int, default=8)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--results", type=Path, default=None)
    args = parser.parse_args()

    results = run_experiment(
        events=load_events(),
        engine_tag=args.engine_tag,
        min_rating=args.min_rating,
        min_ply=args.min_ply,
        report_path=args.report,
        results_path=args.results,
    )
    metrics = {row["model"]: row for row in results["model_metrics"]}
    print(json.dumps({k: round(100 * v["test_top1_all"], 2) for k, v in metrics.items()}, indent=2))
    print("best model:", results["best_model"])
    print("report:", args.report or (REPORTS_DIR / "RESULTS.md"))


if __name__ == "__main__":
    main()
