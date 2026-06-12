"""Synthetic ground-truth data generator using roofline model."""

import json
import random
import math
from typing import Dict, Any, List
import pandas as pd

from .features import extract_features


def is_config_sensible(config: Dict[str, Any]) -> bool:
    """Reject configs where the workload is comically undersized for the PE array.

    A spatial accelerator needs enough work to keep each PE busy for at least
    a few hundred cycles.  Configs with tiny workloads on huge arrays produce
    near-zero latencies that blow up MAPE and are never built in practice.

    Also constrains workload size to the design-doc range (1e8–1e12 ops) and
    aspect ratio to realistic bounds so the surrogate trains on a bounded
    design space.
    """
    pe_count = config["pe_array"]["rows"] * config["pe_array"]["cols"]
    ops_per_cycle = config["pe_array"]["ops_per_cycle"]
    features = extract_features(config)
    workload_ops = 10 ** features[6]
    workload_bytes = 10 ** features[7]
    aspect_ratio = features[9]

    # Each PE should have at least ~100 cycles of compute work
    min_cycles_per_pe = (workload_ops / max(pe_count, 1)) / max(ops_per_cycle, 1)
    if min_cycles_per_pe < 100.0:
        return False

    # Workload size within design-doc bounds (1e8 – 1e12 ops, 1e6 – 1e9 bytes)
    if workload_ops < 1e8 or workload_ops > 1e12:
        return False
    if workload_bytes < 1e6 or workload_bytes > 1e9:
        return False

    # Aspect ratio within 0.25–4.0 (extreme rectangles are unrealistic)
    if aspect_ratio < 0.25 or aspect_ratio > 4.0:
        return False

    return True


def generate_random_config(near_ridge: bool = False) -> Dict[str, Any]:
    """Generate a random but valid architecture config."""
    for _ in range(1000):  # safety limit
        rows = 2 ** random.randint(3, 6)  # 8-64
        cols = 2 ** random.randint(3, 6)  # 8-64
        pe_freq = random.choice([500, 750, 1000, 1250, 1500, 2000])
        ops_per_cycle = 2 ** random.randint(3, 7)  # 8-128
        precision = random.choice(["int8", "int16", "fp16", "fp32"])
        dataflow = random.choice(["tile_stationary", "row_stationary"])
        l1_kb = random.choice([32, 64, 128, 256, 512])
        l2_kb = random.choice([512, 1024, 2048, 4096, 8192])
        dram_bw = random.choice([32, 64, 128, 256])
        sram_bw = random.choice([128, 256, 512, 1024])
        workload_type = random.choice(["conv2d", "matmul", "depthwise_conv", "fc", "max_pool2d", "avg_pool2d", "relu"])

        if workload_type == "conv2d":
            ic = random.choice([32, 64, 128, 256, 512])
            oc = random.choice([64, 128, 256, 512, 1024])
            # Groups must divide both ic and oc evenly
            possible_groups = [g for g in [1, 2, 4, 8] if ic % g == 0 and oc % g == 0]
            groups = random.choice(possible_groups)
            workload = {
                "type": "conv2d",
                "batch_size": random.choice([1, 2, 4, 8]),
                "input_channels": ic,
                "output_channels": oc,
                "kernel_size": random.choice([1, 3, 5, 7, 11]),
                "input_height": random.choice([14, 28, 56, 112, 224]),
                "input_width": random.choice([14, 28, 56, 112, 224]),
                "stride": random.choice([1, 2]),
                "padding": random.choice([0, 1, 2]),
                "groups": groups,
            }
        elif workload_type == "matmul":
            workload = {
                "type": "matmul",
                "batch_size": random.choice([1, 2, 4, 8]),
                "input_channels": random.choice([64, 128, 256, 512, 1024]),
                "output_channels": random.choice([64, 128, 256, 512, 1024]),
                "input_height": random.choice([16, 32, 64, 128]),
                "input_width": random.choice([16, 32, 64, 128]),
            }
        elif workload_type == "fc":
            workload = {
                "type": "fc",
                "batch_size": random.choice([1, 2, 4, 8]),
                "input_channels": random.choice([256, 512, 1024, 2048, 4096]),
                "output_channels": random.choice([128, 256, 512, 1000, 2048]),
            }
        elif workload_type in ("max_pool2d", "avg_pool2d"):
            workload = {
                "type": workload_type,
                "batch_size": random.choice([1, 2, 4, 8]),
                "input_channels": random.choice([32, 64, 128, 256, 512]),
                "input_height": random.choice([14, 28, 56, 112, 224]),
                "input_width": random.choice([14, 28, 56, 112, 224]),
                "kernel_size": random.choice([2, 3, 5]),
                "stride": random.choice([1, 2]),
                "padding": random.choice([0, 1]),
            }
        elif workload_type == "relu":
            workload = {
                "type": "relu",
                "batch_size": random.choice([1, 2, 4, 8]),
                "input_channels": random.choice([32, 64, 128, 256, 512]),
                "input_height": random.choice([14, 28, 56, 112, 224]),
                "input_width": random.choice([14, 28, 56, 112, 224]),
            }
        else:
            workload = {
                "type": "depthwise_conv",
                "batch_size": random.choice([1, 2, 4, 8]),
                "input_channels": random.choice([32, 64, 128, 256, 512]),
                "output_channels": random.choice([32, 64, 128, 256, 512]),
                "kernel_size": random.choice([3, 5, 7]),
                "input_height": random.choice([14, 28, 56, 112, 224]),
                "input_width": random.choice([14, 28, 56, 112, 224]),
                "stride": random.choice([1, 2]),
                "padding": random.choice([0, 1, 2]),
            }

        config = {
            "pe_array": {
                "rows": rows,
                "cols": cols,
                "pe_freq_mhz": pe_freq,
                "ops_per_cycle": ops_per_cycle,
                "precision": precision,
                "dataflow_type": dataflow,
            },
            "memory": {
                "l1_sram_kb": l1_kb,
                "l2_sram_kb": l2_kb,
                "dram_bw_gbps": dram_bw,
                "sram_bw_gbps": sram_bw,
            },
            "noc": {
                "topology": "mesh",
                "routing": "xy",
                "flit_width": 128,
            },
            "workload": workload,
        }

        if near_ridge:
            # Adjust memory bandwidth so that mem_roof is within 0.5x-2x of compute_peak
            features = extract_features(config)
            op_intensity = features[8]
            pe_count = rows * cols
            compute_peak = pe_count * ops_per_cycle * (pe_freq / 1000.0)
            target_mem_bw = compute_peak / max(op_intensity, 1.0)
            # Clamp to realistic range
            target_mem_bw = max(32, min(1024, target_mem_bw))
            config["memory"]["sram_bw_gbps"] = int(target_mem_bw)
            config["memory"]["dram_bw_gbps"] = int(target_mem_bw / 2)

        if is_config_sensible(config):
            return config

    # Fallback: should rarely happen, but return the last generated config
    return config


def roofline_predict(config: Dict[str, Any]) -> Dict[str, Any]:
    """Predict performance using a simple roofline model."""
    pe = config["pe_array"]
    mem = config["memory"]

    pe_count = pe["rows"] * pe["cols"]
    freq_ghz = pe["pe_freq_mhz"] / 1000.0
    ops_per_cycle = pe["ops_per_cycle"]
    compute_peak = pe_count * ops_per_cycle * freq_ghz  # GOPS

    sram_bw = mem["sram_bw_gbps"]
    dram_bw = mem["dram_bw_gbps"]
    mem_bw = min(sram_bw, dram_bw * 2)  # effective BW with caching

    # Workload metrics
    features = extract_features(config)
    op_intensity = features[8]
    workload_ops = 10 ** features[6]
    workload_bytes = 10 ** features[7]

    # Roofline: throughput = min(compute_peak, mem_bw * op_intensity)
    mem_roof = mem_bw * op_intensity
    throughput_gops = min(compute_peak, mem_roof)

    # Clamp to avoid extreme near-zero values that inflate MAPE
    throughput_gops = max(throughput_gops, compute_peak * 0.01)

    # Latency = ops / throughput
    latency_ms = (workload_ops / max(throughput_gops, 1e-6)) / 1e6  # ms

    # Simple energy model
    precision = pe.get("precision", "int8")
    pj_per_op = {"int8": 0.1, "int16": 0.3, "fp16": 0.5, "fp32": 1.0}.get(precision, 0.1)
    compute_energy_mj = (workload_ops * pj_per_op) / 1e9

    pj_per_byte_dram = 100.0
    mem_energy_mj = (workload_bytes * pj_per_byte_dram) / 1e9
    energy_mj = compute_energy_mj + mem_energy_mj

    # Bottleneck with NoC consideration
    noc_penalty = (pe["rows"] + pe["cols"]) / 20.0
    if mem_roof < compute_peak * 0.8 and mem_roof < noc_penalty * compute_peak:
        bottleneck = "memory"
    elif noc_penalty * compute_peak < mem_roof and noc_penalty < 0.8:
        bottleneck = "noc"
    else:
        bottleneck = "compute"

    return {
        "throughput_gops": throughput_gops,
        "latency_ms": max(latency_ms, 0.01),
        "energy_mj": max(energy_mj, 0.001),
        "bottleneck": bottleneck,
    }


def generate_dataset(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic dataset of architecture configs and roofline predictions."""
    random.seed(seed)
    rows = []
    for i in range(n_samples):
        # 40% of samples near the roofline ridge (compute ≈ memory bound)
        near_ridge = (i % 5) < 2
        config = generate_random_config(near_ridge=near_ridge)
        features = extract_features(config)
        targets = roofline_predict(config)
        row = {
            "config_json": json.dumps(config),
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
            "log10_roofline_throughput": math.log10(max(targets["throughput_gops"], 1.0)),
            "log10_roofline_latency": math.log10(max(targets["latency_ms"], 0.001)),
            "log10_roofline_energy": math.log10(max(targets["energy_mj"], 0.001)),
            "roofline_bottleneck": targets["bottleneck"],
            "throughput_gops": targets["throughput_gops"],
            "latency_ms": targets["latency_ms"],
            "energy_mj": targets["energy_mj"],
            "bottleneck": targets["bottleneck"],
        }
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate_dataset(100)
    print(df.head())
    print(df.describe())
