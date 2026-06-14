"""Command-line entry point: ``alpha-mine``."""
from __future__ import annotations

import argparse
import json
import logging

from . import __version__
from .data import load_dataset
from .expression import to_str
from .search import EvolutionarySearch, SearchConfig


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="alpha-mine",
        description="LLM + evolutionary cross-sectional alpha factor mining.",
    )
    p.add_argument("--source", default="auto", choices=["auto", "synthetic", "qlib"],
                   help="data backend (auto falls back to synthetic).")
    p.add_argument("--generations", type=int, default=8)
    p.add_argument("--population", type=int, default=12)
    p.add_argument("--elite", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--backend", default="auto", choices=["auto", "rule", "llm"],
                   help="mutation backend (auto uses LLM if OPENAI_API_KEY set).")
    p.add_argument("--accept-oos-ic", type=float, default=0.02)
    p.add_argument("--n-symbols", type=int, default=60)
    p.add_argument("--n-days", type=int, default=500)
    p.add_argument("--json", action="store_true", help="emit JSON result to stdout.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("-v", "--verbose", action="count", default=0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(message)s",
    )

    ds = load_dataset(args.source, n_symbols=args.n_symbols, n_days=args.n_days,
                      seed=args.seed)
    cfg = SearchConfig(
        generations=args.generations, population=args.population, elite=args.elite,
        accept_oos_ic=args.accept_oos_ic, seed=args.seed, backend=args.backend,
    )
    search = EvolutionarySearch(ds, cfg)
    result = search.run()

    if args.json:
        payload = {
            "best": {
                "expr": to_str(result.best.ast) if result.best else None,
                "ast": result.best.ast if result.best else None,
                "evaluation": result.best.evaluation.summary() if result.best else None,
            },
            "pool": [
                {"expr": to_str(c.ast), "oos_ic": c.evaluation.oos_metrics.rank_ic,
                 "icir": c.evaluation.oos_metrics.icir, "novelty": c.novelty}
                for c in result.pool
            ],
            "history": result.history,
        }
        print(json.dumps(payload, indent=2, default=str))
        return 0

    _print_report(result, ds)
    return 0


def _print_report(result, ds) -> None:
    print(f"\n[data] dates={len(ds.dates)} symbols={len(ds.symbols)}")
    print(f"\nAccepted factor pool ({len(result.pool)}):")
    for c in result.pool:
        m = c.evaluation.oos_metrics
        print(f"  OOS RankIC={m.rank_ic:+.4f} ICIR={m.icir:+.2f} "
              f"novelty={c.novelty:.2f}  {to_str(c.ast)}")
    if result.best is not None:
        b = result.best
        is_m, oos_m = b.evaluation.is_metrics, b.evaluation.oos_metrics
        print("\nBest factor overall:")
        print(f"  expr : {to_str(b.ast)}")
        print(f"  IS   : RankIC={is_m.rank_ic:+.4f} ICIR={is_m.icir:+.2f}")
        print(f"  OOS  : RankIC={oos_m.rank_ic:+.4f} ICIR={oos_m.icir:+.2f} "
              f"Sharpe={oos_m.ls_sharpe:+.2f}")
        print(f"  decay: IS->OOS RankIC = {b.evaluation.ic_decay:+.4f}"
              + ("   <-- possible overfit" if b.evaluation.ic_decay > 0.03 else ""))
        print(f"  DSR  : deflated Sharpe prob = {b.evaluation.deflated_sharpe:.3f}")


if __name__ == "__main__":
    raise SystemExit(main())
