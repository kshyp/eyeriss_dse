"""Tests for SystemC simulation module."""

import json
import sys
import os

# Ensure accel_sim package is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import accel_sim


def test_import():
    assert hasattr(accel_sim, "run_simulation")


def test_default_config():
    with open("configs/default.json") as f:
        config = f.read()
    result = accel_sim.run_simulation(config)
    assert result.total_cycles > 0
    assert result.compute_cycles > 0
    assert result.pe_utilization > 0
    assert result.bottleneck in ("compute", "memory", "noc")
    assert len(result.layer_breakdown) > 0
    # Energy tracking sanity checks
    assert result.compute_energy_mj >= 0
    assert result.mem_energy_mj >= 0
    assert result.noc_energy_mj >= 0
    assert result.total_energy_mj >= 0
    assert abs(result.total_energy_mj - (result.compute_energy_mj + result.mem_energy_mj + result.noc_energy_mj)) < 1e-9


def test_matmul_workload():
    config = json.dumps(
        {
            "pe_array": {"rows": 8, "cols": 8, "pe_freq_mhz": 1000, "ops_per_cycle": 16, "precision": "fp16"},
            "memory": {"l1_sram_kb": 64, "l2_sram_kb": 1024, "dram_bw_gbps": 64, "sram_bw_gbps": 256},
            "noc": {"topology": "mesh", "routing": "xy", "flit_width": 128},
            "workload": {
                "type": "matmul",
                "batch_size": 1,
                "input_channels": 256,
                "output_channels": 256,
                "input_height": 32,
                "input_width": 32,
            },
        }
    )
    result = accel_sim.run_simulation(config)
    assert result.total_cycles > 0
    assert result.bottleneck in ("compute", "memory", "noc")


def test_fc_workload():
    config = json.dumps(
        {
            "pe_array": {"rows": 8, "cols": 8, "pe_freq_mhz": 1000, "ops_per_cycle": 16, "precision": "int8"},
            "memory": {"l1_sram_kb": 64, "l2_sram_kb": 1024, "dram_bw_gbps": 64, "sram_bw_gbps": 256},
            "noc": {"topology": "mesh", "routing": "xy", "flit_width": 128},
            "workload": {
                "type": "fc",
                "batch_size": 4,
                "input_channels": 4096,
                "output_channels": 1000,
            },
        }
    )
    result = accel_sim.run_simulation(config)
    assert result.total_cycles > 0
    assert result.bottleneck in ("compute", "memory", "noc")


def test_pool_workload():
    config = json.dumps(
        {
            "pe_array": {"rows": 8, "cols": 8, "pe_freq_mhz": 1000, "ops_per_cycle": 16, "precision": "int8"},
            "memory": {"l1_sram_kb": 64, "l2_sram_kb": 1024, "dram_bw_gbps": 64, "sram_bw_gbps": 256},
            "noc": {"topology": "mesh", "routing": "xy", "flit_width": 128},
            "workload": {
                "type": "max_pool2d",
                "batch_size": 1,
                "input_channels": 64,
                "input_height": 56,
                "input_width": 56,
                "kernel_size": 3,
                "stride": 2,
                "padding": 1,
            },
        }
    )
    result = accel_sim.run_simulation(config)
    assert result.total_cycles > 0
    assert result.bottleneck in ("compute", "memory", "noc")


def test_relu_workload():
    config = json.dumps(
        {
            "pe_array": {"rows": 8, "cols": 8, "pe_freq_mhz": 1000, "ops_per_cycle": 16, "precision": "int8"},
            "memory": {"l1_sram_kb": 64, "l2_sram_kb": 1024, "dram_bw_gbps": 64, "sram_bw_gbps": 256},
            "noc": {"topology": "mesh", "routing": "xy", "flit_width": 128},
            "workload": {
                "type": "relu",
                "batch_size": 1,
                "input_channels": 128,
                "input_height": 28,
                "input_width": 28,
            },
        }
    )
    result = accel_sim.run_simulation(config)
    assert result.total_cycles > 0
    assert result.bottleneck in ("compute", "memory", "noc")


def test_energy_tracking():
    config = json.dumps(
        {
            "pe_array": {"rows": 16, "cols": 16, "pe_freq_mhz": 1000, "ops_per_cycle": 16, "precision": "int8"},
            "memory": {"l1_sram_kb": 64, "l2_sram_kb": 2048, "dram_bw_gbps": 64, "sram_bw_gbps": 256},
            "noc": {"topology": "mesh", "routing": "xy", "flit_width": 128},
            "workload": {
                "type": "conv2d",
                "batch_size": 1,
                "input_channels": 64,
                "output_channels": 128,
                "kernel_size": 3,
                "input_height": 56,
                "input_width": 56,
                "stride": 1,
                "padding": 1,
            },
        }
    )
    result = accel_sim.run_simulation(config)
    assert result.total_energy_mj > 0
    assert result.compute_energy_mj > 0
    assert result.mem_energy_mj > 0
    assert result.noc_energy_mj >= 0
    # Component sum should equal total
    assert abs(result.total_energy_mj - (result.compute_energy_mj + result.mem_energy_mj + result.noc_energy_mj)) < 1e-9


def _run_anchor_in_subprocess(config_dict: dict) -> dict:
    """Run a simulation in a fresh subprocess to avoid singleton dimension issues."""
    import subprocess
    import sys
    code = f'''
import accel_sim, json
config = json.dumps({config_dict!r})
result = accel_sim.run_simulation(config)
print(result.total_cycles)
print(result.compute_cycles)
print(result.memory_stall_cycles)
print(result.noc_stall_cycles)
print(result.bottleneck)
print(result.pe_utilization)
print(result.bytes_read)
print(result.bytes_written)
'''
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Anchor subprocess failed: {proc.stderr}")
    lines = proc.stdout.strip().splitlines()
    return {
        "total_cycles": int(lines[0]),
        "compute_cycles": int(lines[1]),
        "memory_stall_cycles": int(lines[2]),
        "noc_stall_cycles": int(lines[3]),
        "bottleneck": lines[4],
        "pe_utilization": float(lines[5]),
        "bytes_read": int(lines[6]),
        "bytes_written": int(lines[7]),
    }


def test_tpuv1_anchor():
    """Sanity-check TPUv1-like config: large systolic array should be compute-bound on dense CNN."""
    config = {
        "pe_array": {
            "rows": 256,
            "cols": 256,
            "pe_freq_mhz": 700,
            "ops_per_cycle": 2,
            "precision": "int8",
            "dataflow_type": "weight_stationary",
            "control_overhead_pct": 0.02,
        },
        "memory": {
            "l1_sram_kb": 16,
            "l2_sram_kb": 28672,
            "dram_bw_gbps": 34,
            "sram_bw_gbps": 8192,
            "glb_broadcast_bw_gbps": 8192,
            "l1_latency_cycles": 1,
            "l2_latency_cycles": 5,
            "dram_latency_cycles": 100,
        },
        "noc": {
            "topology": "mesh",
            "routing": "xy",
            "flit_width": 256,
            "link_latency_cycles": 1,
            "router_delay_cycles": 1,
        },
        "workload": {
            "type": "conv2d",
            "batch_size": 16,
            "input_channels": 256,
            "output_channels": 256,
            "kernel_size": 3,
            "input_height": 56,
            "input_width": 56,
            "stride": 1,
            "padding": 1,
        },
    }
    result = _run_anchor_in_subprocess(config)
    assert result["total_cycles"] > 0
    assert result["bottleneck"] == "compute", f"Expected compute-bound, got {result['bottleneck']}"
    # Peak = 256*256*2*0.7 = 91,750 GOP/s. Model should achieve >5% peak for this dense workload.
    ns_per_cycle = 1000.0 / 700.0
    total_ms = result["total_cycles"] * ns_per_cycle / 1e6
    ops = 2 * 16 * 256 * 256 * 3 * 3 * 56 * 56
    throughput_gops = (ops / total_ms) / 1e6
    assert throughput_gops > 5000, f"TPUv1 throughput too low: {throughput_gops:.1f} GOP/s"
    assert throughput_gops < 100000, f"TPUv1 throughput exceeds peak: {throughput_gops:.1f} GOP/s"


def test_groq_anchor():
    """Sanity-check Groq-like config: SRAM-only should be compute-bound."""
    config = {
        "pe_array": {
            "rows": 80,
            "cols": 72,
            "pe_freq_mhz": 1000,
            "ops_per_cycle": 16,
            "precision": "int8",
            "dataflow_type": "output_stationary",
            "control_overhead_pct": 0.01,
        },
        "memory": {
            "l1_sram_kb": 256,
            "l2_sram_kb": 225280,
            "dram_bw_gbps": 80000,
            "sram_bw_gbps": 80000,
            "glb_broadcast_bw_gbps": 80000,
            "l1_latency_cycles": 1,
            "l2_latency_cycles": 1,
            "dram_latency_cycles": 1,
        },
        "noc": {
            "topology": "mesh",
            "routing": "xy",
            "flit_width": 512,
            "link_latency_cycles": 1,
            "router_delay_cycles": 1,
        },
        "workload": {
            "type": "conv2d",
            "batch_size": 1,
            "input_channels": 3,
            "output_channels": 64,
            "kernel_size": 7,
            "input_height": 224,
            "input_width": 224,
            "stride": 2,
            "padding": 3,
        },
    }
    result = _run_anchor_in_subprocess(config)
    assert result["total_cycles"] > 0
    assert result["bottleneck"] == "compute", f"Expected compute-bound, got {result['bottleneck']}"
    # Peak = 80*72*16*1.0 = 92,160 GOP/s. Should achieve >1% for this layer.
    ns_per_cycle = 1000.0 / 1000.0
    total_ms = result["total_cycles"] * ns_per_cycle / 1e6
    ops = 2 * 1 * 64 * 3 * 7 * 7 * 112 * 112
    throughput_gops = (ops / total_ms) / 1e6
    assert throughput_gops > 1000, f"Groq throughput too low: {throughput_gops:.1f} GOP/s"
    assert throughput_gops < 100000, f"Groq throughput exceeds peak: {throughput_gops:.1f} GOP/s"


def test_inter_layer_overlap():
    """Verify that a 2-layer workload shows cycle reduction vs sequential sum."""
    config = json.dumps(
        {
            "pe_array": {"rows": 16, "cols": 16, "pe_freq_mhz": 1000, "ops_per_cycle": 16, "precision": "int8"},
            "memory": {"l1_sram_kb": 64, "l2_sram_kb": 2048, "dram_bw_gbps": 64, "sram_bw_gbps": 256},
            "noc": {"topology": "mesh", "routing": "xy", "flit_width": 128},
            "workloads": [
                {"type": "conv2d", "batch_size": 1, "input_channels": 64, "output_channels": 128, "kernel_size": 3, "input_height": 56, "input_width": 56, "stride": 1, "padding": 1},
                {"type": "conv2d", "batch_size": 1, "input_channels": 128, "output_channels": 256, "kernel_size": 3, "input_height": 56, "input_width": 56, "stride": 1, "padding": 1},
            ],
        }
    )
    result = accel_sim.run_simulation(config)
    assert result.total_cycles > 0
    assert len(result.layer_breakdown) == 2
    # There should be some overlap saved (weights of layer 1 prefetched during layer 0 compute)
    assert result.overlapped_cycles_saved > 0, "Expected overlap savings for 2-layer compute-bound workload"


def test_overlap_l2_capacity_limit():
    """Verify that overlap is zero when L2 cannot hold both layer output and next weights."""
    config = json.dumps(
        {
            "pe_array": {"rows": 8, "cols": 8, "pe_freq_mhz": 1000, "ops_per_cycle": 16, "precision": "int8"},
            "memory": {"l1_sram_kb": 16, "l2_sram_kb": 512, "dram_bw_gbps": 16, "sram_bw_gbps": 64},
            "noc": {"topology": "mesh", "routing": "xy", "flit_width": 128},
            "workloads": [
                {"type": "conv2d", "batch_size": 1, "input_channels": 256, "output_channels": 512, "kernel_size": 3, "input_height": 28, "input_width": 28, "stride": 1, "padding": 1},
                {"type": "conv2d", "batch_size": 1, "input_channels": 512, "output_channels": 512, "kernel_size": 3, "input_height": 28, "input_width": 28, "stride": 1, "padding": 1},
            ],
        }
    )
    result = accel_sim.run_simulation(config)
    assert result.total_cycles > 0
    # L2 is too small to hold layer0 output + layer1 weights, so no overlap
    assert result.overlapped_cycles_saved == 0, "Expected zero overlap when L2 capacity exceeded"


if __name__ == "__main__":
    test_import()
    test_default_config()
    test_matmul_workload()
    test_fc_workload()
    test_pool_workload()
    test_relu_workload()
    test_energy_tracking()
    test_tpuv1_anchor()
    test_groq_anchor()
    test_inter_layer_overlap()
    test_overlap_l2_capacity_limit()
    print("All SystemC tests passed!")
