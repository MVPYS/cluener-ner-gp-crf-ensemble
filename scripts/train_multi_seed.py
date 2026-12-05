#!/usr/bin/env python
"""Train multiple seeds, optionally in parallel.

Usage:
    python scripts/train_multi_seed.py --runs 3 --base-seed 42 --parallel 3
    python scripts/train_multi_seed.py --runs 5 --parallel 3 --evaluate
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_command(cmd, label):
    print(f"[{label}]")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="Multi-seed training for NER")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--output-root", type=str, default="outputs/multi_seed")
    parser.add_argument("--parallel", type=int, default=1, help="Number of seeds trained at the same time")
    parser.add_argument("--evaluate", action="store_true", help="Run formal best/EMA evaluation after training")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_root, exist_ok=True)
    train_script = os.path.join(BASE_DIR, "scripts", "train.py")

    if args.parallel > 1:
        json_cache = os.path.join(BASE_DIR, "data", "processed", "geonames_cache.json")
        binary_cache = os.path.join(BASE_DIR, "data", "processed", "geonames_cache.pt")
        if not os.path.exists(binary_cache):
            print("Binary GeoNames cache missing. Converting JSON to .pt first...")
            convert_script = os.path.join(BASE_DIR, "scripts", "convert_geonames_cache.py")
            subprocess.run([sys.executable, convert_script], check=True)

    jobs = []
    parallel_memory_args = []
    if args.parallel > 1:
        parallel_memory_args = [
            "--batch-size", "8",
            "--accum", "4",
            "--eval-batch-size", "16",
        ]
        print("Parallel mode: using batch=8, accum=4, eval_batch=16 to reduce GPU peak memory")

    for i in range(args.runs):
        seed = args.base_seed + i
        out_dir = os.path.join(args.output_root, f"seed_{seed}")
        os.makedirs(out_dir, exist_ok=True)
        best_path = os.path.join(out_dir, "best_model.pt")

        if args.skip_existing and os.path.exists(best_path):
            print(f"[skip] seed={seed} already exists: {best_path}")
            continue

        cmd = [
            sys.executable,
            train_script,
            "--config", os.path.join(BASE_DIR, args.config),
            "--seed", str(seed),
            "--output-dir", out_dir,
        ]
        cmd.extend(parallel_memory_args)
        jobs.append({
            "seed": seed,
            "out_dir": out_dir,
            "cmd": cmd,
        })

    if args.parallel > 1:
        print(f"Training {len(jobs)} seed(s) with parallelism={args.parallel}")
        with ThreadPoolExecutor(max_workers=args.parallel) as executor:
            futures = [
                executor.submit(run_command, job["cmd"], f"train seed={job['seed']}")
                for job in jobs
            ]
            for future in futures:
                future.result()
    else:
        for job in jobs:
            run_command(job["cmd"], f"train seed={job['seed']}")

    if args.evaluate:
        for i in range(args.runs):
            seed = args.base_seed + i
            out_dir = os.path.join(args.output_root, f"seed_{seed}")
            best_path = os.path.join(out_dir, "best_model.pt")
            if not os.path.exists(best_path):
                print(f"[skip-eval] seed={seed} missing best_model.pt")
                continue

            for ckpt_name in ("best_model.pt", "ema_model.pt"):
                formal_cmd = [
                    sys.executable,
                    os.path.join(BASE_DIR, "scripts", "evaluate.py"),
                    "--config", os.path.join(BASE_DIR, args.config),
                    "--checkpoint", os.path.join(out_dir, ckpt_name),
                    "--output", os.path.join(out_dir, f"formal_{ckpt_name.replace('.pt', '')}.json"),
                ]
                run_command(formal_cmd, f"formal-eval seed={seed} {ckpt_name}")

            eval_cmd = [
                sys.executable,
                os.path.join(BASE_DIR, "scripts", "ensemble_eval.py"),
                "--config", os.path.join(BASE_DIR, args.config),
                "--swa", os.path.join(out_dir, "ema_model.pt"),
                "--best", best_path,
            ]
            run_command(eval_cmd, f"eval seed={seed} best+EMA")

    print("Multi-seed training finished.")
    print(f"Outputs: {os.path.abspath(args.output_root)}")


if __name__ == "__main__":
    main()
