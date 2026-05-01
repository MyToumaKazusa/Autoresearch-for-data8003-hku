"""Command-line interface for running sampling experiments."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import pandas as pd

from .config import load_config
from .search_agent import SamplerSearchAgent
from .search_space import SamplerConfig, estimate_nfe, random_candidate
from .edm_bridge import run_trial
from .metrics import summarize_budget
from .utils import ensure_dir, now_tag, append_jsonl, set_seed

# CSV column order used for all trial logs.
_CSV_COLUMNS = [
    "timestamp", "mode", "budget", "trial_id",
    "status", "fid", "note", "nfe_estimate", "sampler",
]


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _log_path(root: Path) -> Path:
    return root / "logs" / "trials.csv"


def _init_log(path: Path) -> None:
    """Create the CSV log with a header row if it does not exist yet."""
    ensure_dir(path.parent)
    if path.exists():
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, fieldnames=_CSV_COLUMNS).writeheader()


def _write_row(path: Path, row: dict) -> None:
    with path.open("a", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, fieldnames=_CSV_COLUMNS).writerow(row)


def _default_sampler(cfg: dict) -> SamplerConfig:
    """Construct the default (baseline) sampler from a budget config."""
    nfe_cap = int(cfg["budget"]["max_nfe"])
    solver = cfg["baseline"]["solver"]
    steps = {
        "heun": nfe_cap // 2,
        "multistep": int(nfe_cap / 1.5),
    }.get(solver, nfe_cap)

    return SamplerConfig(
        solver=solver,
        num_steps=max(1, steps),
        discretization=cfg["baseline"]["discretization"],
        schedule=cfg["baseline"]["schedule"],
        scaling=cfg["baseline"]["scaling"],
        stochastic=bool(cfg["baseline"]["stochastic"]),
        noise_scale=0.0,
    )


def _apply_overrides(cfg: dict, *, num_images=None, batch_size=None, eval_device=None):
    """Patch runtime overrides into the loaded config dict (in-place)."""
    if num_images is not None:
        cfg["sampling"]["num_images"] = int(num_images)
    if batch_size is not None:
        cfg["sampling"]["batch_size"] = int(batch_size)
    if eval_device is not None:
        cfg["evaluation"]["eval_device"] = eval_device


def _trial_kwargs(root: Path, cfg: dict) -> dict:
    """Build the keyword arguments shared by every run_trial call."""
    return dict(
        project_root=root,
        edm_repo=root / cfg["paths"]["edm_repo"],
        checkpoint=root / cfg["paths"]["checkpoint"],
        batch_size=int(cfg["sampling"]["batch_size"]),
        seed=int(cfg["runtime"]["base_seed"]),
        device=cfg["runtime"]["device"],
        fid_ref_stats=root / cfg["evaluation"]["fid_ref_stats"],
        eval_device=cfg["evaluation"].get("eval_device", "auto"),
    )


def _normalize(candidate: SamplerConfig) -> SamplerConfig:
    """Return a copy with noise_scale zeroed when stochastic is off."""
    out = SamplerConfig(**candidate.to_dict())
    if not out.stochastic:
        out.noise_scale = 0.0
    return out


def _signature(candidate: SamplerConfig) -> str:
    return json.dumps(_normalize(candidate).to_dict(), sort_keys=True, ensure_ascii=False)


# ── Baseline ────────────────────────────────────────────────────────

def run_baseline(budget: str, num_images_override=None,
                 batch_size_override=None, eval_device_override=None) -> None:
    root = _project_root()
    cfg = load_config(root, budget)
    set_seed(int(cfg["runtime"]["base_seed"]))
    _apply_overrides(cfg, num_images=num_images_override,
                     batch_size=batch_size_override, eval_device=eval_device_override)

    log = _log_path(root)
    _init_log(log)

    sampler = _default_sampler(cfg)
    out_dir = ensure_dir(root / cfg["paths"]["output_root"] / budget / "baseline" / now_tag())

    status, fid, note = run_trial(
        **_trial_kwargs(root, cfg),
        output_dir=out_dir,
        sampler=sampler,
        num_images=int(cfg["sampling"]["num_images"]),
    )

    row = dict(timestamp=now_tag(), mode="baseline", budget=budget, trial_id=0,
               status=status, fid=fid, note=note,
               nfe_estimate=estimate_nfe(sampler),
               sampler=json.dumps(sampler.to_dict(), ensure_ascii=False))
    _write_row(log, row)
    append_jsonl(root / "logs" / "trials.jsonl", row)
    print(f"[baseline] budget={budget}, status={status}, fid={fid}, note={note}")


# ── Search ──────────────────────────────────────────────────────────

def run_search(budget: str, trials: int, num_images_override=None,
               batch_size_override=None, eval_device_override=None) -> None:
    root = _project_root()
    cfg = load_config(root, budget)
    set_seed(int(cfg["runtime"]["base_seed"]))
    _apply_overrides(cfg, num_images=num_images_override,
                     batch_size=batch_size_override, eval_device=eval_device_override)

    total_images = int(cfg["sampling"]["num_images"])
    search_images = total_images if num_images_override else min(
        total_images, int(cfg["search"].get("quick_num_images", min(1200, total_images))))
    seed = int(cfg["runtime"]["base_seed"])

    log = _log_path(root)
    _init_log(log)

    nfe_cap = int(cfg["budget"]["max_nfe"])
    nfe_floor = 40 if nfe_cap >= 50 else (16 if nfe_cap >= 20 else 1)
    margin = float(cfg["search"].get(
        "significant_margin", 0.05 if nfe_cap >= 50 else 0.1))

    agent = SamplerSearchAgent(
        max_nfe=nfe_cap,
        warmup_trials=4 if nfe_cap >= 50 else 6,
        significant_margin=margin,
    )
    seen: set[str] = set()
    top_k = max(0, int(cfg["search"].get("keep_top_k", 3)))
    good_rows: list[dict] = []
    anchor = _default_sampler(cfg)
    common = _trial_kwargs(root, cfg)

    for tid in range(1, trials + 1):
        # First trial replays the baseline; subsequent trials use the agent.
        candidate = _normalize(SamplerConfig(**anchor.to_dict())) if tid == 1 \
            else _normalize(agent.propose())

        # De-duplicate and enforce minimum NFE.
        for _ in range(80):
            candidate = _normalize(candidate)
            if _signature(candidate) not in seen and estimate_nfe(candidate) >= nfe_floor:
                break
            if tid == 1:
                candidate = _normalize(SamplerConfig(**anchor.to_dict()))
            elif nfe_cap >= 50:
                candidate = _normalize(agent.propose())
            elif random.random() < 0.5:
                candidate = _normalize(random_candidate(nfe_cap))
            else:
                candidate = _normalize(agent.propose())

        candidate = _normalize(candidate)
        seen.add(_signature(candidate))
        out_dir = ensure_dir(
            root / cfg["paths"]["output_root"] / budget / "search" / f"trial_{tid:03d}")

        status, fid, note = run_trial(
            **common, output_dir=out_dir, sampler=candidate, num_images=search_images)

        # Retry obvious outliers for the high-budget case.
        if status == "ok" and fid is not None and nfe_cap >= 50 and float(fid) > 20.0:
            retry_dir = ensure_dir(
                root / cfg["paths"]["output_root"] / budget / "search_retry" / f"trial_{tid:03d}")
            r_status, r_fid, r_note = run_trial(
                **common, output_dir=retry_dir, sampler=candidate, num_images=search_images)
            if r_status == "ok" and r_fid is not None:
                note = f"{note} | retry_for_outlier:first={float(fid):.4f},second={float(r_fid):.4f}"
                fid = float(r_fid)
                status = "ok"
            else:
                note = f"{note} | retry_for_outlier_failed:{r_note}"

        row = dict(timestamp=now_tag(), mode="search", budget=budget, trial_id=tid,
                   status=status, fid=fid, note=f"{note};images={search_images}",
                   nfe_estimate=estimate_nfe(candidate),
                   sampler=json.dumps(candidate.to_dict(), ensure_ascii=False))

        if status == "ok" and fid is not None:
            good_rows.append(dict(trial_id=tid, fid=float(fid),
                                  sampler=_normalize(candidate).to_dict()))

        _write_row(log, row)
        append_jsonl(root / "logs" / "trials.jsonl", row)
        agent.update(dict(status=status, fid=fid, sampler=_normalize(candidate).to_dict(),
                          trial_id=tid, is_baseline_anchor=(tid == 1)))
        print(f"[search] budget={budget}, trial={tid}, status={status}, "
              f"fid={fid}, nfe={estimate_nfe(candidate)}, images={search_images}", flush=True)

    # Refine the top-K quick results with the full image count.
    if search_images < total_images and top_k > 0 and good_rows:
        ranked = sorted(good_rows, key=lambda r: r["fid"])[:top_k]
        print(f"[refine] budget={budget}, top_k={len(ranked)}, "
              f"quick={search_images}, full={total_images}")

        for rank, gr in enumerate(ranked, 1):
            ref_sampler = _normalize(SamplerConfig(**gr["sampler"]))
            src_tid = int(gr["trial_id"])
            ref_dir = ensure_dir(
                root / cfg["paths"]["output_root"] / budget
                / "search_refine" / f"trial_{src_tid:03d}_rank_{rank:02d}")

            ref_status, ref_fid, ref_note = run_trial(
                **common, output_dir=ref_dir, sampler=ref_sampler, num_images=total_images)

            ref_row = dict(
                timestamp=now_tag(), mode="search_refine", budget=budget,
                trial_id=src_tid, status=ref_status, fid=ref_fid,
                note=f"{ref_note};from_trial={src_tid};quick_fid={gr['fid']};images={total_images}",
                nfe_estimate=estimate_nfe(ref_sampler),
                sampler=json.dumps(ref_sampler.to_dict(), ensure_ascii=False))
            _write_row(log, ref_row)
            append_jsonl(root / "logs" / "trials.jsonl", ref_row)
            print(f"[refine] budget={budget}, src_trial={src_tid}, "
                  f"rank={rank}, status={ref_status}, fid={ref_fid}, images={total_images}")


# ── Summarize ───────────────────────────────────────────────────────

def summarize() -> None:
    root = _project_root()
    log = _log_path(root)
    if not log.exists():
        print("No trial logs found. Run baseline/search first.")
        return

    df = pd.read_csv(log)
    rows = [summarize_budget(df, b) for b in ("nfe20", "nfe50")]
    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))

    ensure_dir(root / "results")
    summary.to_csv(root / "results" / "summary.csv", index=False)
    summary.to_csv(root / "results" / "report_ready_summary.csv", index=False)


# ── CLI ─────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Diffusion sampler search")
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("baseline", "search"):
        sp = sub.add_parser(name)
        sp.add_argument("--budget", choices=["nfe50", "nfe20"], required=True)
        sp.add_argument("--num-images", type=int, default=None)
        sp.add_argument("--batch-size", type=int, default=None)
        sp.add_argument("--eval-device", choices=["auto", "gpu", "cpu"], default=None)
        if name == "search":
            sp.add_argument("--trials", type=int, default=20)

    sub.add_parser("summarize")
    args = parser.parse_args()

    if args.command == "baseline":
        run_baseline(args.budget, args.num_images, args.batch_size, args.eval_device)
    elif args.command == "search":
        run_search(args.budget, args.trials, args.num_images, args.batch_size, args.eval_device)
    elif args.command == "summarize":
        summarize()


if __name__ == "__main__":
    main()
