"""Command line entry point.

    python run.py prepare   --config config.yaml     load data, build the design
    python run.py integrate --config config.yaml     run the methods (slow; can be resumed)
    python run.py status    --config config.yaml     how many runs are done
    python run.py evaluate  --config config.yaml     score every finished run
    python run.py analyze   --config config.yaml     statistics and figures
    python run.py all       --config config.yaml     everything in order

Options:
    --design titration      work on the titration experiment instead of the main one
    --methods wnn totalvi   only these methods
    --limit 10              stop the integrate step after 10 runs
    --force                 score runs again even if their scores are saved
"""

import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["prepare", "integrate", "status", "evaluate", "analyze", "all"])
    parser.add_argument("--config", required=True, help="path to a YAML config file")
    parser.add_argument("--design", default="main", choices=["main", "titration"])
    parser.add_argument("--methods", nargs="+", default=None, help="subset of methods to run or score")
    parser.add_argument("--limit", type=int, default=None, help="maximum number of runs in this session")
    parser.add_argument("--force", action="store_true", help="recompute saved scores")
    args = parser.parse_args(argv)

    from stability.config import load_config

    cfg = load_config(args.config)
    print(f"Work folder: {cfg['work_dir']}\n")

    if args.step in ("prepare", "all"):
        from stability.prepare import prepare
        prepare(cfg)

    if args.step in ("integrate", "all"):
        from stability.runner import run_design
        run_design(cfg, args.design, args.methods, args.limit)

    if args.step == "status":
        from stability.runner import status_table
        print(status_table(cfg, args.design, args.methods).to_string(index=False))

    if args.step in ("evaluate", "all"):
        from stability.evaluate import evaluate
        evaluate(cfg, args.design, args.methods, args.force)

    if args.step in ("analyze", "all"):
        from stability.analyze import analyze
        analyze(cfg, args.design)


if __name__ == "__main__":
    sys.exit(main())
