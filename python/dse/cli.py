"""Command-line interface for DSE."""

import argparse
import json
import sys
from pathlib import Path

from python.dse.runner import DSE
from python.dse.visualize import plot_pareto_front
from python.surrogate.model import SurrogateModel
from python.surrogate.train import train_surrogate


def main():
    parser = argparse.ArgumentParser(description="Multi-objective Design Space Exploration")
    parser.add_argument("--workloads", required=True, help="Comma-separated paths to workload JSON files")
    parser.add_argument("--surrogate", default=None, help="Path to Parquet dataset to train surrogate on (default: roofline)")
    parser.add_argument("--objectives", default="throughput_gops,latency_ms,energy_mj",
                        help="Comma-separated objective metrics")
    parser.add_argument("--directions", default="maximize,minimize,minimize",
                        help="Comma-separated directions (minimize/maximize) matching --objectives")
    parser.add_argument("--n-random", type=int, default=2000, help="Number of random configs to evaluate")
    parser.add_argument("--n-mutations", type=int, default=500, help="Number of mutation steps")
    parser.add_argument("--constraints", default=None, help="JSON dict of hard constraints (e.g. '{\"latency_ms\": 100}')")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", default="dse_results", help="Output directory")
    parser.add_argument("--validate-top", type=int, default=0, help="Run SystemC validation on top-N Pareto configs")
    parser.add_argument("--plot", action="store_true", help="Generate Pareto front plots")
    args = parser.parse_args()

    # Load workloads
    workload_paths = [p.strip() for p in args.workloads.split(",")]
    workloads = []
    for p in workload_paths:
        with open(p) as f:
            wl = json.load(f)
            # Support both single-workload and multi-workload JSON files
            if "workloads" in wl:
                workloads.append(wl)
            else:
                workloads.append(wl)

    # Parse objectives
    metrics = [m.strip() for m in args.objectives.split(",")]
    directions = [d.strip() for d in args.directions.split(",")]
    if len(metrics) != len(directions):
        print("Error: --objectives and --directions must have the same length", file=sys.stderr)
        sys.exit(1)
    objectives = [{"metric": m, "direction": d} for m, d in zip(metrics, directions)]

    # Parse constraints
    constraints = None
    if args.constraints:
        try:
            raw = json.loads(args.constraints)
            constraints = {}
            for col, bound in raw.items():
                if isinstance(bound, (int, float)):
                    constraints[col] = lambda s, b=bound: s < b
                else:
                    constraints[col] = eval(f"lambda s: s {bound}")
        except Exception as e:
            print(f"Error parsing constraints: {e}", file=sys.stderr)
            sys.exit(1)

    # Train / load surrogate
    print("Loading surrogate...")
    if args.surrogate:
        result = train_surrogate(dataset_path=args.surrogate, output_dir=Path(args.output_dir) / "surrogate")
    else:
        result = train_surrogate(dataset_path=None, output_dir=Path(args.output_dir) / "surrogate")
    surrogate = result["model"]

    # Run DSE
    print(f"Running multi-workload DSE on {len(workloads)} workload(s)...")
    print(f"  {args.n_random} random + {args.n_mutations} mutations")
    dse = DSE(surrogate=surrogate)
    if len(workloads) == 1:
        wl = workloads[0]
        base_wl = wl.get("workloads", [wl]) if isinstance(wl, dict) else wl
        if isinstance(base_wl, list) and len(base_wl) == 1:
            base_wl = base_wl[0]
        res = dse.search(
            base_workload=base_wl if isinstance(base_wl, dict) else base_wl[0],
            objectives=objectives,
            n_random=args.n_random,
            n_mutations=args.n_mutations,
            constraints=constraints,
            seed=args.seed,
        )
    else:
        res = dse.search_multi_workload(
            workloads=workloads,
            objectives=objectives,
            n_random=args.n_random,
            n_mutations=args.n_mutations,
            constraints=constraints,
            seed=args.seed,
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res.save(str(out_dir / "results.parquet"))

    print(f"\nEvaluated {len(res.all_configs)} configs in {res.elapsed_seconds:.1f}s")
    print(f"Pareto front size: {len(res.pareto_front)}")
    print(f"\nTop 5 Pareto configs:")
    print(res.pareto_front.head(5)[metrics + ["bottleneck"]].to_string())

    # Optional SystemC validation
    if args.validate_top > 0:
        print(f"\nValidating top {args.validate_top} with SystemC...")
        validated = dse.validate(res.pareto_front, n_top=args.validate_top)
        validated.to_parquet(out_dir / "validated.parquet", index=False)
        print(validated[[f"systemc_{m}" for m in metrics] + ["systemc_bottleneck"]].to_string())

    # Optional plots
    if args.plot:
        print("\nGenerating plots...")
        plot_pareto_front(
            res.all_configs, metrics, directions,
            pareto_df=res.pareto_front,
            save_path=str(out_dir / "pareto_front.png"),
        )

    print(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    main()
