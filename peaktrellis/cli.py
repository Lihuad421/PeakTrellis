"""Replay an experiment, plan an independent request or verify saved evidence."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import torch

from .atomic import write_report
from .calendar import TEST_START, TRAIN_STOP, read_opsd
from .contract import campus
from .design import prepare
from .dispatch import Settings
from .exhibit import render, toy
from .forecast import assemble
from .foundation import materialize
from .planner import Request, plan, verify
from .replay import run, stream
from .report import audit
from .risk import Risk
from .sources import LOAD, MODEL, collect
from .training import VARIANTS, fit_variant


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="peaktrellis", description=__doc__)
    cli.add_argument("--data", type=Path, default=Path(".peak/data"))
    cli.add_argument("--cache", type=Path, default=Path(".peak/chronos"))
    cli.add_argument("--models", type=Path, default=Path(".peak/models"))
    cli.add_argument("--threads", type=int, default=1)
    cmds = cli.add_subparsers(dest="action", required=True)
    fetch = cmds.add_parser(
        "fetch", help="explicitly download the pinned dataset and foundation model"
    )
    fetch.add_argument("--loads-only", action="store_true")
    demo = cmds.add_parser("demo", help="offline correlated batch workload")
    demo.add_argument("--out", type=Path, default=Path("toy"))
    demo.add_argument("--seed", type=int, default=37)
    demo.add_argument("--scenarios", type=int, default=48)
    planner = cmds.add_parser("plan", help="solve a normalized scenario cube")
    planner.add_argument("request", type=Path)
    planner.add_argument("--out", type=Path, required=True)
    check = cmds.add_parser(
        "verify", help="reprice and check a saved decision against a full solve"
    )
    check.add_argument("request", type=Path)
    check.add_argument("decision", type=Path)
    view = cmds.add_parser("view", help="pre-solve a scenario budget sweep into a single HTML file")
    view.add_argument("request", type=Path)
    view.add_argument("--out", type=Path, required=True)
    cmds.add_parser("audit", help="recompute all summary metrics from tables").add_argument(
        "folder", type=Path
    )
    foundation = cmds.add_parser("forecast", help="populate the resumable frozen model cache")
    foundation.add_argument("--block", type=int, default=8)
    train = cmds.add_parser("train", help="fit or verify graph correction and ablations")
    train.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
    score = cmds.add_parser("replay", help="run the paired chronological study")
    export = cmds.add_parser("issue", help="export one issue without future labels")
    export.add_argument("date", type=date.fromisoformat)
    export.add_argument("--max-regret", type=float, default=0.005)
    for sub in (score, export):
        sub.add_argument("--out", required=True, type=Path)
        sub.add_argument("--budget", type=int, default=10)
        sub.add_argument("--window", type=int, default=84)
        sub.add_argument("--tail", type=float, default=0.7)
        sub.add_argument("--alpha", type=float, default=0.8)
        sub.add_argument("--work", type=float, default=0.068)
    return cli


def execute(args: argparse.Namespace) -> dict:
    cmd = args.action
    if cmd == "fetch":
        paths = [
            collect(args.data, src) for src in ((LOAD,) if args.loads_only else (LOAD, *MODEL))
        ]
        return {"verified": [str(p) for p in paths]}
    if cmd == "demo":
        req = toy(args.seed, args.scenarios)
        req.export(args.out / "request.json")
        decision = plan(req)
        path = args.out / "decision.json"
        decision.export(req, path)
        render(req, args.out / "index.html", f"Synthetic campus / Seed {args.seed}")
        result = verify(req, path)
        write_report(args.out / "check.json", result)
        return result
    if cmd in ("plan", "verify", "view"):
        req = Request.read(args.request)
        if cmd == "plan":
            result = plan(req)
            result.export(req, args.out)
            return {
                "route": result.route,
                "compact_bound": result.compact_bound,
                "objective": result.full_cost,
            }
        if cmd == "verify":
            return verify(req, args.decision)
        render(req, args.out, "Scenario budget sweep")
        return {"view": str(args.out)}
    if cmd == "audit":
        return audit(args.folder)

    panel = read_opsd(args.data / LOAD.name)
    prior = materialize(panel, args.data, args.cache, getattr(args, "block", 8))
    if cmd == "forecast":
        return {"shape": list(prior.shape)}
    design = prepare(panel, prior, panel.offset(TRAIN_STOP))
    if cmd == "train":
        for name in args.variants:
            fit_variant(args.models, design, name)
        return {"variants": args.variants, "days": len(design.train)}
    settings = Settings(
        window=args.window, budget=args.budget, risk=Risk(alpha=args.alpha, tail=args.tail)
    )
    forecasts, outcomes = assemble(panel, design, args.models)
    contract = campus(forecasts.sites, args.work)
    if cmd == "issue":
        if args.date < TEST_START:
            raise ValueError("choose a date in the evaluation period")
        for event in stream(forecasts, outcomes, args.date, settings):
            if event.stamp != args.date.isoformat():
                break
            req = Request(contract, event.draws, settings.budget, args.max_regret, settings.risk)
            req.export(args.out)
            return {
                "date": event.stamp,
                "sources": [panel.day(i).isoformat() for i in event.sources],
                "fingerprint": req.fingerprint(),
            }
        raise ValueError("requested day is not available")
    return run(forecasts, outcomes, contract, settings, TEST_START, args.out)


def main(argv: list[str] | None = None) -> None:
    cli = parser()
    args = cli.parse_args(argv)
    if not 1 <= args.threads <= 128:
        cli.error("threads must be in [1,128]")
    torch.set_num_threads(args.threads)
    try:
        print(json.dumps(execute(args), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        cli.error(str(e))
