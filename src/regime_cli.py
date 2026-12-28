"""Command-line arguments and game construction shared by the two regime-game scripts."""
from __future__ import annotations

from src.arms import (ROOT, WEEKLY, WEEKLY_MIN_ROWS, WEEKLY_NAIVE, check_arm, columns_for, load_daily, load_weekly)
from src.regime_game import RegimeGame, build_regime_frame, load_vix


def add_arm_arguments(parser):
    parser.add_argument("--model", default="HAR", choices=("HAR", "XGBoost"))
    parser.add_argument("--horizon", default="daily", choices=("daily", "weekly"))
    parser.add_argument("--variance", default="session", choices=("session", "total"))
    parser.add_argument("--sample", default="S7", help="Weekly sample (S7, S14, L).")
    parser.add_argument("--info", default="rv", help="Weekly information set.")
    parser.add_argument("--depth", type=int, default=None, help="XGBoost depth sensitivity (default 4).")
    parser.add_argument("--train-end", default="2016-12-31")
    parser.add_argument("--cuts", type=float, nargs="*", default=[10, 50, 90])
    parser.add_argument("--smear", action="store_true", help="Duan-corrected forecasts (the amended primary conversion).")


def model_tag(args):
    """File-name stem used inside an arm's output directory (unchanged for the original daily runs)."""
    depth = f"_d{args.depth}" if args.depth else ""
    cuts = "" if list(args.cuts) == [10, 50, 90] else "_cuts" + "-".join(f"{c:g}" for c in args.cuts)
    return f"{args.model}{depth}{cuts}"


def build_game(args) -> RegimeGame:
    kwargs = {"max_depth": args.depth} if args.depth else {}
    if args.horizon == "daily":
        frame = build_regime_frame(load_daily(args.variance), load_vix(ROOT / "data/raw/VIX_History.csv"))
        return RegimeGame(frame, args.train_end, model=args.model, cuts=tuple(args.cuts), model_kwargs=kwargs,
                          smear=args.smear)
    check_arm(args.sample, args.info)
    frame = load_weekly(args.sample, args.variance)
    frame = frame.dropna(subset=["vix"]).reset_index(drop=True)
    # Test rows are the week-end origins from the first test origin; the rest of the frame trains.
    return RegimeGame(frame, WEEKLY["train_end"], model=args.model, cuts=tuple(args.cuts), min_rows=WEEKLY_MIN_ROWS,
                      columns=columns_for(args.info), naive_column=WEEKLY_NAIVE, model_kwargs=kwargs, smear=args.smear)
