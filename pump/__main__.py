"""Run with python -m pump. See TRAINING.md for examples."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

from . import MODELS


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least one")
    return n


def main():
    parser = argparse.ArgumentParser(description="Pump it Up CPU experiments")
    sub = parser.add_subparsers(dest="action", required=True)
    train = sub.add_parser("train", help="Run development CV, default: all four models and comparison")
    compare = sub.add_parser("compare", help="Verify and rank four existing CV results")
    final = sub.add_parser("finalize", help="Evaluate one selected model and refit on all rows")
    for p in (train, compare, final):
        p.add_argument("--run", type=Path, required=True, help="Unique, shared experiment directory")
    for p in (train, final):
        p.add_argument("--data", type=Path, default=Path("."), help="Directory holding the CSV files")
        p.add_argument("--threads", type=positive, default=1, help="CPU threads per model")
    train.add_argument("--model", choices=MODELS, help="Only train one member of a Slurm array")
    train.add_argument("--jobs", type=positive, default=1, help="Concurrent local processes (1-4)")
    train.add_argument("--smoke", action="store_true", help="Small pipeline check, no real benchmark")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--split", choices=("stratified", "ward"), default="stratified")
    train.add_argument("--no-neighbors", dest="neighbors", action="store_false")
    final.add_argument("--model", choices=MODELS, required=True)
    args = parser.parse_args()
    jobs = getattr(args, "jobs", 1)
    threads = getattr(args, "threads", 1)
    if jobs > len(MODELS) or (getattr(args, "model", None) and jobs > 1):
        parser.error("Use --jobs 1 for a single model, and at most 4 for all models")
    if "SLURM_CPUS_PER_TASK" in os.environ and jobs * threads > int(os.environ["SLURM_CPUS_PER_TASK"]):
        parser.error("More CPU threads requested than assigned by Slurm")
    # Set limits before importing numpy and model runtimes, including in spawned workers.
    os.environ["OMP_NUM_THREADS"] = str(threads)
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"

    from . import experiment

    if args.action == "compare":
        experiment.compare(args.run)
    elif args.action == "finalize":
        experiment.finalize(args)
    elif args.model:
        experiment.train(args.model, args)
    else:
        if jobs == 1:
            for name in MODELS:
                experiment.train(name, args)
        else:
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                tasks = [pool.submit(experiment.train, name, args) for name in MODELS]
                for task in tasks:
                    task.result()
        experiment.compare(args.run)


if __name__ == "__main__":
    main()
