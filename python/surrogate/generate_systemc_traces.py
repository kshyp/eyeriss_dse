"""Generate SystemC simulation traces for surrogate training.

This script generates random architecture configs, runs each through the
SystemC TLM simulator, and exports the results to a Parquet file. The
output schema matches the synthetic roofline dataset so that train.py can
consume it without modification.

Because the SystemC singleton in top.cpp cannot reliably handle changing
PE-array dimensions across calls, each simulation runs in a fresh child
process (multiprocessing with maxtasksperchild=1). 1 000 configs typically
finish in 10--60 s depending on core count.
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Any

import pandas as pd

# Ensure project root is on path so `python.surrogate.*` imports work.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from python.surrogate.roofline import generate_random_config, roofline_predict
from python.surrogate.features import extract_features


def _run_single_simulation(args: tuple) -> Dict[str, Any]:
    """Worker: run one SystemC simulation in a fresh process."""
    config: Dict[str, Any] = args[0]

    # accel_sim must be imported *inside* the worker so that each child
    # process gets a fresh SystemC singleton.
    import accel_sim

    config_json = json.dumps(config)
    result = accel_sim.run_simulation(config_json)

    features = extract_features(config)
    workload_ops = 10 ** features[6]

    ns_per_cycle = 1000.0 / config["pe_array"]["pe_freq_mhz"]
    total_ns = result.total_cycles * ns_per_cycle
    total_ms = total_ns / 1e6

    throughput_gops = (
        (workload_ops / total_ms) / 1e6 if total_ms > 0 else 0.0
    )
    latency_ms = total_ms

    # Clamp to physically plausible bounds (matches roofline model conventions).
    # Near-zero latencies and throughputs below 1% of peak blow up MAPE.
    pe_count = config["pe_array"]["rows"] * config["pe_array"]["cols"]
    compute_peak = pe_count * config["pe_array"]["ops_per_cycle"] * (config["pe_array"]["pe_freq_mhz"] / 1000.0)
    throughput_gops = max(throughput_gops, compute_peak * 0.01)
    throughput_gops = min(throughput_gops, compute_peak)
    latency_ms = max(latency_ms, 0.01)

    # Energy from C++ SystemC simulation (replaces analytical model).
    energy_mj = max(result.total_energy_mj, 0.001)

    # Roofline predictions as strong prior features
    roof = roofline_predict(config)

    return {
        "config_json": config_json,
        "log2_pe_count": features[0],
        "pe_freq_ghz": features[1],
        "log2_ops_per_cycle": features[2],
        "log2_sram_size_kb": features[3],
        "log2_sram_bw_gbps": features[4],
        "log2_dram_bw_gbps": features[5],
        "log10_workload_ops": features[6],
        "log10_workload_bytes": features[7],
        "operational_intensity": features[8],
        "pe_array_aspect_ratio": features[9],
        "memory_compute_ratio": features[10],
        "log2_peak_compute": features[11],
        "log10_groups": features[12],
        "log2_l1_sram_kb": features[13],
        "log10_min_latency_ms": features[14],
        "log10_unique_bytes": features[15],
        "unique_to_total_ratio": features[16],
        "l2_utilization": features[17],
        "log10_max_tile_ops": features[18],
        "log10_oh_per_pe": features[19],
        "log10_oc_per_pe": features[20],
        "log2_glb_broadcast_bw_gbps": features[21],
        "control_overhead_pct": features[22],
        "dataflow_row_stationary": features[23],
        "dataflow_weight_stationary": features[24],
        "dataflow_output_stationary": features[25],
        "log10_sram_refills": features[26],
        "log10_roofline_throughput": math.log10(max(roof["throughput_gops"], 1.0)),
        "log10_roofline_latency": math.log10(max(roof["latency_ms"], 0.001)),
        "log10_roofline_energy": math.log10(max(roof["energy_mj"], 0.001)),
        "roofline_bottleneck": roof["bottleneck"],
        "throughput_gops": throughput_gops,
        "latency_ms": latency_ms,
        "energy_mj": energy_mj,
        "bottleneck": result.bottleneck,
        # Raw SystemC metrics kept for debugging / analysis.
        "total_cycles": int(result.total_cycles),
        "compute_cycles": int(result.compute_cycles),
        "memory_stall_cycles": int(result.memory_stall_cycles),
        "noc_stall_cycles": int(result.noc_stall_cycles),
        "pe_utilization": float(result.pe_utilization),
        "bytes_read": int(result.bytes_read),
        "bytes_written": int(result.bytes_written),
        # Energy components from C++ (new)
        "compute_energy_mj": float(result.compute_energy_mj),
        "mem_energy_mj": float(result.mem_energy_mj),
        "noc_energy_mj": float(result.noc_energy_mj),
    }


def generate_systemc_traces(
    n_samples: int = 1000,
    seed: int = 42,
    n_workers: int = None,
    output_path: str = "systemc_traces.parquet",
) -> pd.DataFrame:
    """Generate random configs, simulate them in SystemC, and save to Parquet.

    Parameters
    ----------
    n_samples : int
        Number of random configs to simulate.
    seed : int
        Random seed for reproducible config generation.
    n_workers : int or None
        Number of parallel worker processes.  Defaults to max(1, cpu_count() // 2).
    output_path : str
        Path to write the Parquet file.

    Returns
    -------
    pd.DataFrame
        DataFrame with the same schema as the roofline synthetic dataset
        (plus a few extra raw SystemC columns).
    """
    if n_workers is None:
        n_workers = max(1, mp.cpu_count() // 2)

    random.seed(seed)
    configs = []
    for i in range(n_samples):
        # Same ridge-skewed distribution as the roofline generator.
        near_ridge = (i % 5) < 2
        configs.append(generate_random_config(near_ridge=near_ridge))

    print(
        f"Running {n_samples} SystemC simulations using {n_workers} workers..."
    )
    start = time.time()

    # Use spawn so that each child gets a completely fresh Python interpreter
    # and therefore a fresh SystemC singleton, regardless of whether the
    # parent process has already imported accel_sim.
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers, maxtasksperchild=1) as pool:
        rows = pool.map(_run_single_simulation, [(c,) for c in configs])

    elapsed = time.time() - start
    print(
        f"Completed {n_samples} simulations in {elapsed:.1f}s "
        f"({elapsed / max(n_samples, 1):.3f}s per sim)"
    )

    df = pd.DataFrame(rows)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    print(f"Saved traces to {output_path}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate SystemC simulation traces for surrogate training"
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=1000,
        help="Number of configs to simulate (default: 1000)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=None,
        help="Number of parallel workers (default: half CPU count)",
    )
    parser.add_argument(
        "--output",
        default="systemc_traces.parquet",
        help="Output Parquet file path",
    )
    args = parser.parse_args()
    generate_systemc_traces(
        n_samples=args.n_samples,
        seed=args.seed,
        n_workers=args.n_workers,
        output_path=args.output,
    )
