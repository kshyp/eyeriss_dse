"""Feature extraction from architecture JSON configs."""

import json
import math
from typing import Dict, Any, List


def extract_features(config: Dict[str, Any]) -> List[float]:
    """Extract feature vector from architecture config."""
    pe = config.get("pe_array", {})
    mem = config.get("memory", {})
    wl = config.get("workload", {})

    rows = pe.get("rows", 16)
    cols = pe.get("cols", 16)
    pe_count = rows * cols
    pe_freq_ghz = pe.get("pe_freq_mhz", 1000) / 1000.0
    ops_per_cycle = pe.get("ops_per_cycle", 16)
    dataflow_type = pe.get("dataflow_type", "tile_stationary")
    sram_size_kb = mem.get("l2_sram_kb", 2048)
    sram_bw_gbps = mem.get("sram_bw_gbps", 256)
    dram_bw_gbps = mem.get("dram_bw_gbps", 64)
    glb_broadcast_bw_gbps = mem.get("glb_broadcast_bw_gbps", sram_bw_gbps)
    control_overhead_pct = pe.get("control_overhead_pct", 0.05)

    # Workload ops and bytes
    workload_type = wl.get("type", "conv2d")
    groups = wl.get("groups", 1)
    if workload_type == "conv2d":
        b = wl.get("batch_size", 1)
        ic = wl.get("input_channels", 64)
        oc = wl.get("output_channels", 128)
        kh = wl.get("kernel_size", 3)
        kw = kh
        ih = wl.get("input_height", 56)
        iw = wl.get("input_width", 56)
        stride = wl.get("stride", 1)
        pad = wl.get("padding", 1)
        oh = (ih + 2 * pad - kh) // stride + 1
        ow = (iw + 2 * pad - kw) // stride + 1
        macs = oh * ow * kh * kw * ic * oc * b // max(groups, 1)
        workload_ops = float(macs * 2)
        workload_bytes = float(
            b * ih * iw * ic + kh * kw * ic * oc // max(groups, 1) + b * oh * ow * oc
        )
    elif workload_type == "matmul":
        b = wl.get("batch_size", 1)
        m = b * wl.get("input_height", 56) * wl.get("input_width", 56)
        n = wl.get("output_channels", 128)
        k = wl.get("input_channels", 64)
        workload_ops = float(m * n * k * 2)
        workload_bytes = float(m * k + k * n + m * n)
    elif workload_type == "fc":
        b = wl.get("batch_size", 1)
        ic = wl.get("input_channels", 64)
        oc = wl.get("output_channels", 128)
        workload_ops = float(b * ic * oc * 2)
        workload_bytes = float(b * ic + ic * oc + b * oc)
    elif workload_type in ("max_pool2d", "avg_pool2d"):
        b = wl.get("batch_size", 1)
        ic = wl.get("input_channels", 64)
        kh = wl.get("kernel_size", 3)
        kw = kh
        ih = wl.get("input_height", 56)
        iw = wl.get("input_width", 56)
        stride = wl.get("stride", 1)
        pad = wl.get("padding", 1)
        oh = (ih + 2 * pad - kh) // stride + 1
        ow = (iw + 2 * pad - kw) // stride + 1
        # Pooling is memory-bound; ops are comparisons/adds.
        workload_ops = float(oh * ow * kh * kw * ic * b)
        workload_bytes = float(b * ih * iw * ic + b * oh * ow * ic)
    elif workload_type == "relu":
        b = wl.get("batch_size", 1)
        ic = wl.get("input_channels", 64)
        ih = wl.get("input_height", 56)
        iw = wl.get("input_width", 56)
        workload_ops = float(b * ic * ih * iw)  # 1 compare per element
        workload_bytes = float(b * ic * ih * iw * 2)  # read + write
    else:
        # depthwise_conv
        b = wl.get("batch_size", 1)
        ic = wl.get("input_channels", 64)
        kh = wl.get("kernel_size", 3)
        ih = wl.get("input_height", 56)
        iw = wl.get("input_width", 56)
        stride = wl.get("stride", 1)
        pad = wl.get("padding", 1)
        oh = (ih + 2 * pad - kh) // stride + 1
        ow = (iw + 2 * pad - kh) // stride + 1
        macs = oh * ow * kh * kh * ic * b
        workload_ops = float(macs * 2)
        workload_bytes = float(
            b * ih * iw * ic + kh * kh * ic + b * oh * ow * ic
        )

    # Precision-based byte scaling
    precision = pe.get("precision", "int8")
    bytes_per_elem = 1
    if precision in ("fp16", "int16"):
        bytes_per_elem = 2
    elif precision in ("fp32", "int32"):
        bytes_per_elem = 4
    workload_bytes *= bytes_per_elem

    # Engineered features
    compute_peak = pe_count * ops_per_cycle * pe_freq_ghz  # GOPS
    memory_compute_ratio = sram_bw_gbps / max(compute_peak, 1e-6)
    operational_intensity = workload_ops / max(workload_bytes, 1.0)
    pe_array_aspect_ratio = rows / max(cols, 1)

    # Additional interaction features
    log2_peak_compute = math.log2(max(compute_peak, 1.0))
    log10_ops_per_byte = math.log10(max(operational_intensity, 1.0))

    # Minimum theoretical latency at peak compute (ms).  Captures whether the
    # workload is large enough to keep the PE array busy.  Very small values
    # mean severe under-utilization (tiny workload on a huge array).
    min_latency_ms = (workload_ops / max(compute_peak, 1e-6)) / 1e6
    log10_min_latency_ms = math.log10(max(min_latency_ms, 1e-9))

    # Tiling / data-movement features (critical for predicting SystemC behaviour)
    l2_capacity_bytes = sram_size_kb * 1024
    l1_sram_kb = mem.get("l1_sram_kb", 64)

    if workload_type == "conv2d":
        unique_input_bytes = float(b * ih * iw * ic) * bytes_per_elem
        unique_weight_bytes = float(kh * kw * ic * oc // max(groups, 1)) * bytes_per_elem
        max_oh_per_pe = math.ceil(oh / max(rows, 1))
        max_oc_per_pe = math.ceil(oc / max(cols, 1))
        active_pe_count = min(oh, rows) * min(oc, cols)
    elif workload_type == "matmul":
        unique_input_bytes = float(m * k) * bytes_per_elem
        unique_weight_bytes = float(k * n) * bytes_per_elem
        max_oh_per_pe = 1
        max_oc_per_pe = 1
        active_pe_count = min(m, rows) * min(n, cols)
    elif workload_type == "fc":
        unique_input_bytes = float(b * ic) * bytes_per_elem
        unique_weight_bytes = float(ic * oc) * bytes_per_elem
        max_oh_per_pe = 1
        max_oc_per_pe = 1
        active_pe_count = min(b, rows) * min(oc, cols)
    elif workload_type in ("max_pool2d", "avg_pool2d"):
        unique_input_bytes = float(b * ih * iw * ic) * bytes_per_elem
        unique_weight_bytes = 0.0
        max_oh_per_pe = math.ceil(oh / max(rows, 1))
        max_oc_per_pe = 1
        active_pe_count = min(oh, rows) * min(ic, cols)
    elif workload_type == "relu":
        unique_input_bytes = float(b * ic * ih * iw) * bytes_per_elem
        unique_weight_bytes = 0.0
        max_oh_per_pe = math.ceil(ih / max(rows, 1))
        max_oc_per_pe = 1
        active_pe_count = min(ih, rows) * min(ic, cols)
    else:  # depthwise_conv
        unique_input_bytes = float(b * ih * iw * ic) * bytes_per_elem
        unique_weight_bytes = float(kh * kh * ic) * bytes_per_elem
        max_oh_per_pe = math.ceil(oh / max(rows, 1))
        max_oc_per_pe = 1  # channels are fused in depthwise
        active_pe_count = min(oh, rows) * min(ic, cols)

    unique_bytes = unique_input_bytes + unique_weight_bytes
    log10_unique_bytes = math.log10(max(unique_bytes, 1.0))
    unique_to_total_ratio = unique_bytes / max(workload_bytes, 1.0)
    l2_utilization = unique_bytes / max(l2_capacity_bytes, 1.0)
    log10_max_tile_ops = math.log10(max(workload_ops / max(active_pe_count, 1), 1.0))
    log10_oh_per_pe = math.log2(max(max_oh_per_pe, 1))
    log10_oc_per_pe = math.log2(max(max_oc_per_pe, 1))

    # Memory pressure: how many times the L2 SRAM must be filled to process
    # the workload.  High values (>1) mean the working set exceeds SRAM and
    # the smooth L2/DRAM blend model becomes less accurate.
    sram_capacity_bytes = sram_size_kb * 1024
    sram_refills = workload_bytes / max(sram_capacity_bytes, 1.0)
    log10_sram_refills = math.log10(max(sram_refills, 1.0))

    # Encode dataflow type as a simple categorical float
    dataflow_rs = 1.0 if dataflow_type == "row_stationary" else 0.0
    dataflow_ws = 1.0 if dataflow_type == "weight_stationary" else 0.0
    dataflow_os = 1.0 if dataflow_type == "output_stationary" else 0.0

    features = [
        math.log2(max(pe_count, 1)),
        pe_freq_ghz,
        math.log2(max(ops_per_cycle, 1)),
        math.log2(max(sram_size_kb, 1)),
        math.log2(max(sram_bw_gbps, 1)),
        math.log2(max(dram_bw_gbps, 1)),
        math.log10(max(workload_ops, 1.0)),
        math.log10(max(workload_bytes, 1.0)),
        operational_intensity,
        pe_array_aspect_ratio,
        memory_compute_ratio,
        log2_peak_compute,
        math.log10(max(groups, 1)),
        math.log2(max(l1_sram_kb, 1)),
        log10_min_latency_ms,
        log10_unique_bytes,
        unique_to_total_ratio,
        l2_utilization,
        log10_max_tile_ops,
        log10_oh_per_pe,
        log10_oc_per_pe,
        math.log2(max(glb_broadcast_bw_gbps, 1)),
        control_overhead_pct,
        dataflow_rs,
        dataflow_ws,
        dataflow_os,
        log10_sram_refills,
    ]
    return features


def feature_names() -> List[str]:
    return [
        "log2_pe_count",
        "pe_freq_ghz",
        "log2_ops_per_cycle",
        "log2_sram_size_kb",
        "log2_sram_bw_gbps",
        "log2_dram_bw_gbps",
        "log10_workload_ops",
        "log10_workload_bytes",
        "operational_intensity",
        "pe_array_aspect_ratio",
        "memory_compute_ratio",
        "log2_peak_compute",
        "log10_groups",
        "log2_l1_sram_kb",
        "log10_min_latency_ms",
        "log10_unique_bytes",
        "unique_to_total_ratio",
        "l2_utilization",
        "log10_max_tile_ops",
        "log10_oh_per_pe",
        "log10_oc_per_pe",
        "log2_glb_broadcast_bw_gbps",
        "control_overhead_pct",
        "dataflow_row_stationary",
        "dataflow_weight_stationary",
        "dataflow_output_stationary",
        "log10_sram_refills",
    ]
