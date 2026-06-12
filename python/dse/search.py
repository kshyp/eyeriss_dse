"""Design-space search utilities: sampling, mutation, and Pareto filtering."""

import copy
import random
from typing import Dict, Any, List, Callable, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Default architecture search space
# ---------------------------------------------------------------------------
ARCH_SEARCH_SPACE: Dict[str, List[Any]] = {
    "pe_array.rows": [8, 16, 32, 64],
    "pe_array.cols": [8, 16, 32, 64],
    "pe_array.pe_freq_mhz": [500, 750, 1000, 1250, 1500, 2000],
    "pe_array.ops_per_cycle": [8, 16, 32, 64, 128],
    "pe_array.precision": ["int8", "int16", "fp16", "fp32"],
    "pe_array.dataflow_type": ["tile_stationary", "row_stationary"],
    "memory.l1_sram_kb": [32, 64, 128, 256, 512],
    "memory.l2_sram_kb": [512, 1024, 2048, 4096, 8192],
    "memory.dram_bw_gbps": [32, 64, 128, 256],
    "memory.sram_bw_gbps": [128, 256, 512, 1024],
}

# Flat keys that affect area / cost most directly
AREA_KEYS = ["pe_array.rows", "pe_array.cols", "pe_array.ops_per_cycle"]


def estimate_area(config: Dict[str, Any]) -> float:
    """Rough relative area estimate for an architecture config.

    Returns an arbitrary unit; useful for area-constrained DSE where
    configs are compared relative to each other or to a baseline.
    """
    pe = config.get("pe_array", {})
    mem = config.get("memory", {})

    rows = pe.get("rows", 16)
    cols = pe.get("cols", 16)
    ops_per_cycle = pe.get("ops_per_cycle", 16)
    precision = pe.get("precision", "int8")

    l1_kb = mem.get("l1_sram_kb", 64)
    l2_kb = mem.get("l2_sram_kb", 2048)

    precision_factor = {
        "int8": 1.0,
        "int16": 1.5,
        "fp16": 1.8,
        "fp32": 3.5,
    }.get(precision, 1.0)

    # PE array area scales with count and MAC width
    pe_area = rows * cols * ops_per_cycle * precision_factor

    # SRAM area scales linearly with capacity (L2 dominates)
    sram_area = l1_kb * 0.1 + l2_kb * 1.0

    # NoC routers scale with grid size
    noc_area = rows * cols * 2.0

    return pe_area + sram_area + noc_area


def _get_nested(config: Dict[str, Any], key: str) -> Any:
    parts = key.split(".")
    d = config
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    return d[parts[-1]]


def _set_nested(config: Dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    d = config
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = value


def sample_random_config(
    search_space: Optional[Dict[str, List[Any]]] = None,
    base_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Sample a random config from the search space."""
    space = search_space if search_space is not None else ARCH_SEARCH_SPACE
    config = copy.deepcopy(base_config) if base_config is not None else {}
    for key, choices in space.items():
        _set_nested(config, key, random.choice(choices))
    return config


def mutate_config(
    config: Dict[str, Any],
    search_space: Optional[Dict[str, List[Any]]] = None,
    n_mutations: int = 1,
) -> Dict[str, Any]:
    """Return a new config with `n_mutations` parameters changed."""
    space = search_space if search_space is not None else ARCH_SEARCH_SPACE
    new_config = copy.deepcopy(config)
    keys = list(space.keys())
    mutated = random.sample(keys, min(n_mutations, len(keys)))
    for key in mutated:
        current = _get_nested(new_config, key)
        choices = [c for c in space[key] if c != current]
        if choices:
            _set_nested(new_config, key, random.choice(choices))
    return new_config


def is_dominated(
    row: np.ndarray,
    front: np.ndarray,
    directions: List[str],
) -> bool:
    """Return True if `row` is Pareto-dominated by any point in `front`.

    Parameters
    ----------
    row : (n_obj,) array
        Objective values for one config.
    front : (m, n_obj) array
        Current Pareto front.
    directions : list of "minimize" | "maximize"
        How to treat each objective.
    """
    if front.size == 0:
        return False
    # Normalize: maximize -> flip sign so lower is always better
    sign = np.array([-1 if d == "maximize" else 1 for d in directions])
    row_s = row * sign
    front_s = front * sign
    # A point p dominates q if p_i <= q_i for all i and p_j < q_j for at least one j
    better_or_equal = np.all(front_s <= row_s, axis=1)
    strictly_better = np.any(front_s < row_s, axis=1)
    dominated = np.logical_and(better_or_equal, strictly_better)
    return np.any(dominated)


def filter_pareto_front(
    df: pd.DataFrame,
    objective_cols: List[str],
    directions: List[str],
) -> pd.DataFrame:
    """Return the Pareto-optimal subset of `df`.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain `objective_cols`.
    objective_cols : list of str
        Column names for objectives.
    directions : list of str
        One per objective: "minimize" or "maximize".
    """
    vals = df[objective_cols].to_numpy(dtype=float)
    sign = np.array([-1 if d == "maximize" else 1 for d in directions])
    vals_s = vals * sign

    n = len(vals_s)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        # Any point that is dominated by i should be marked False
        # We also want to mark i False if it's dominated by a later point
        dominated_by_i = np.all(vals_s[i] <= vals_s, axis=1) & np.any(vals_s[i] < vals_s, axis=1)
        is_pareto[dominated_by_i] = False
        is_pareto[i] = True  # keep i unless dominated by something we haven't checked
    # Second pass: remove points that are dominated
    for i in range(n):
        if not is_pareto[i]:
            continue
        dominated = np.all(vals_s <= vals_s[i], axis=1) & np.any(vals_s < vals_s[i], axis=1)
        if np.any(dominated):
            is_pareto[i] = False

    return df.iloc[is_pareto].copy()


def apply_constraints(
    df: pd.DataFrame,
    constraints: Dict[str, Callable[[pd.Series], pd.Series]],
) -> pd.DataFrame:
    """Filter dataframe by constraint predicates.

    Example
    -------
    apply_constraints(df, {
        "latency_ms": lambda s: s < 100,
        "throughput_gops": lambda s: s > 50,
    })
    """
    mask = pd.Series(True, index=df.index)
    for col, pred in constraints.items():
        mask &= pred(df[col])
    return df[mask].copy()
