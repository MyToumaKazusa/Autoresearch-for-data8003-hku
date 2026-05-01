"""FID result loading and per-budget summary generation."""

from __future__ import annotations

import pandas as pd

SEARCH_MODES = {"search", "search_refine"}

def load_trials(csv_path: str) -> pd.DataFrame:
    """Load successful FID trial rows from CSV."""
    frame = pd.read_csv(csv_path)
    return frame[(frame["status"] == "ok") & (frame["fid"].notna())]

def _best_row(frame: pd.DataFrame, budget_name: str, modes: set[str]):
    valid = frame[
        (frame["budget"] == budget_name)
        & (frame["status"] == "ok")
        & (frame["fid"].notna())
        & (frame["mode"].isin(modes))
    ].copy()
    if valid.empty:
        return None
    valid["fid"] = valid["fid"].astype(float)
    return valid.loc[valid["fid"].idxmin()]

def _as_float(row, column: str):
    if row is None or pd.isna(row.get(column)):
        return None
    return float(row[column])

def _as_int(row, column: str):
    if row is None or pd.isna(row.get(column)):
        return None
    return int(row[column])

def _as_text(row, column: str):
    if row is None or pd.isna(row.get(column)):
        return None
    return str(row[column])

def summarize_budget(frame: pd.DataFrame, budget_name: str) -> dict:
    """Summarize baseline and best search result for one budget."""
    baseline = _best_row(frame, budget_name, {"baseline"})
    best = _best_row(frame, budget_name, SEARCH_MODES)

    baseline_fid = _as_float(baseline, "fid")
    best_fid = _as_float(best, "fid")
    improvement = baseline_fid - best_fid if baseline_fid is not None and best_fid is not None else None

    return {
        "budget": budget_name,
        "baseline_fid": baseline_fid,
        "best_fid": best_fid,
        "improvement": improvement,
        "baseline_nfe": _as_int(baseline, "nfe_estimate"),
        "best_nfe": _as_int(best, "nfe_estimate"),
        "baseline_sampler": _as_text(baseline, "sampler"),
        "best_sampler": _as_text(best, "sampler"),
    }
