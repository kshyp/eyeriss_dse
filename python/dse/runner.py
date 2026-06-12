"""DSE runner: orchestrates multi-objective search using a surrogate model."""

import copy
import json
import random
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable

import numpy as np
import pandas as pd

from python.surrogate.model import SurrogateModel
from python.surrogate.roofline import roofline_predict
from .search import (
    ARCH_SEARCH_SPACE,
    sample_random_config,
    mutate_config,
    filter_pareto_front,
    apply_constraints,
    estimate_area,
)


class DSEResult:
    """Container for DSE search results."""

    def __init__(self, df: pd.DataFrame, pareto_df: pd.DataFrame, elapsed: float):
        self.all_configs = df.reset_index(drop=True)
        self.pareto_front = pareto_df.reset_index(drop=True)
        self.elapsed_seconds = elapsed

    def save(self, path: str) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.all_configs.to_parquet(out.with_stem(out.stem + "_all"), index=False)
        self.pareto_front.to_parquet(out.with_stem(out.stem + "_pareto"), index=False)


class DSE:
    """Multi-objective design-space exploration using a fast surrogate."""

    def __init__(
        self,
        surrogate: Optional[SurrogateModel] = None,
        search_space: Optional[Dict[str, List[Any]]] = None,
    ):
        self.surrogate = surrogate
        self.search_space = search_space if search_space is not None else ARCH_SEARCH_SPACE

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(
        self,
        base_workload: Dict[str, Any],
        objectives: List[Dict[str, Any]],
        n_random: int = 2000,
        n_mutations: int = 500,
        constraints: Optional[Dict[str, Callable[[pd.Series], pd.Series]]] = None,
        seed: int = 42,
    ) -> DSEResult:
        """Run DSE: random sampling + local mutation + Pareto filtering.

        Parameters
        ----------
        base_workload : dict
            Fixed workload specification (injected into every config).
        objectives : list of dict
            Each dict has keys ``metric`` (str) and ``direction``
            ("minimize" | "maximize").
            Supported metrics: ``throughput_gops``, ``latency_ms``,
            ``energy_mj``.
        n_random : int
            Number of random configs to evaluate.
        n_mutations : int
            Number of mutation steps starting from Pareto seeds.
        constraints : dict, optional
            Column-name -> predicate callable for hard constraints.
        seed : int
            RNG seed for reproducibility.

        Returns
        -------
        DSEResult
        """
        rng = np.random.default_rng(seed)
        random.seed(seed)

        obj_cols = [o["metric"] for o in objectives]
        directions = [o["direction"] for o in objectives]

        rows: List[Dict[str, Any]] = []

        # ------------------------------------------------------------------
        # Phase 1: Random global search
        # ------------------------------------------------------------------
        t0 = time.time()
        for _ in range(n_random):
            cfg = sample_random_config(self.search_space)
            cfg["workload"] = _workload_copy(base_workload)
            pred = self._predict(cfg)
            rows.append({"config_json": json.dumps(cfg), **pred})

        # ------------------------------------------------------------------
        # Phase 2: Local mutation from Pareto seeds
        # ------------------------------------------------------------------
        if n_mutations > 0:
            df_tmp = pd.DataFrame(rows)
            df_tmp["area"] = df_tmp["config_json"].apply(lambda j: estimate_area(json.loads(j)))
            if constraints:
                df_tmp = apply_constraints(df_tmp, constraints)
            if not df_tmp.empty:
                pareto_tmp = filter_pareto_front(df_tmp, obj_cols, directions)
                seeds = pareto_tmp["config_json"].tolist()[:20]  # top-20 seeds
                for _ in range(n_mutations):
                    seed_cfg = json.loads(rng.choice(seeds))
                    mutated = mutate_config(seed_cfg, self.search_space, n_mutations=1)
                    mutated["workload"] = _workload_copy(base_workload)
                    pred = self._predict(mutated)
                    rows.append({"config_json": json.dumps(mutated), **pred})

        df = pd.DataFrame(rows)
        df["area"] = df["config_json"].apply(lambda j: estimate_area(json.loads(j)))

        # ------------------------------------------------------------------
        # Apply constraints
        # ------------------------------------------------------------------
        if constraints:
            df = apply_constraints(df, constraints)

        if df.empty:
            raise RuntimeError("No configs satisfied the given constraints.")

        # ------------------------------------------------------------------
        # Pareto filter
        # ------------------------------------------------------------------
        pareto = filter_pareto_front(df.drop_duplicates(subset=["config_json"]), obj_cols, directions)

        elapsed = time.time() - t0
        return DSEResult(df, pareto, elapsed)

    def search_multi_workload(
        self,
        workloads: List[Dict[str, Any]],
        objectives: List[Dict[str, Any]],
        workload_weights: Optional[List[float]] = None,
        normalize_per_workload: bool = False,
        n_random: int = 2000,
        n_mutations: int = 500,
        constraints: Optional[Dict[str, Callable[[pd.Series], pd.Series]]] = None,
        seed: int = 42,
    ) -> DSEResult:
        """Run DSE across a portfolio of workloads.

        Each architecture candidate is evaluated on every workload.
        Latency and energy are summed across workloads.
        Throughput is aggregated as total-ops / total-time.
        Per-workload breakdowns are kept for analysis.

        Parameters
        ----------
        workloads : list of dict
            Workload specifications to evaluate.
        objectives : list of dict
            Same as ``search()`` — metrics and directions.
        workload_weights : list of float, optional
            If given, weighted average instead of sum.
        normalize_per_workload : bool
            If True, normalize each workload's metrics by the best value
            observed in the search space before weighting. This prevents
            dominant workloads (e.g., BERT) from swamping small ones.
        n_random : int
            Number of random configs to evaluate.
        n_mutations : int
            Number of mutation steps.
        constraints : dict, optional
            Hard constraints on aggregated metrics.
        seed : int
            RNG seed.

        Returns
        -------
        DSEResult
            Columns include aggregated metrics plus
            ``<metric>_wl<i>`` for each workload.
        """
        rng = np.random.default_rng(seed)
        random.seed(seed)

        if workload_weights is not None:
            weights = np.array(workload_weights, dtype=float)
            weights = weights / weights.sum()
        else:
            weights = np.ones(len(workloads), dtype=float)

        obj_cols = [o["metric"] for o in objectives]
        directions = [o["direction"] for o in objectives]

        rows: List[Dict[str, Any]] = []

        t0 = time.time()

        def _eval(cfg: Dict[str, Any]) -> Dict[str, Any]:
            """Evaluate one architecture against all workloads."""
            per_wl: List[Dict[str, Any]] = []
            total_latency = 0.0
            total_energy = 0.0
            weighted_throughput = 0.0
            for i, wl in enumerate(workloads):
                cfg["workload"] = _workload_copy(wl)
                pred = self._predict(cfg)
                per_wl.append(pred)
                total_latency += pred["latency_ms"] * weights[i]
                total_energy += pred["energy_mj"] * weights[i]
                weighted_throughput += pred["throughput_gops"] * weights[i]

            # Aggregate
            agg: Dict[str, Any] = {
                "config_json": json.dumps(cfg),
                "throughput_gops": weighted_throughput,
                "latency_ms": total_latency,
                "energy_mj": total_energy,
            }
            # Per-workload breakdown
            for i, pred in enumerate(per_wl):
                for k, v in pred.items():
                    agg[f"{k}_wl{i}"] = v
            return agg

        # Phase 1: Random search
        for _ in range(n_random):
            cfg = sample_random_config(self.search_space)
            rows.append(_eval(cfg))

        # Phase 2: Mutation from Pareto seeds
        if n_mutations > 0:
            df_tmp = pd.DataFrame(rows)
            df_tmp["area"] = df_tmp["config_json"].apply(lambda j: estimate_area(json.loads(j)))
            if constraints:
                df_tmp = apply_constraints(df_tmp, constraints)
            if not df_tmp.empty:
                pareto_tmp = filter_pareto_front(df_tmp, obj_cols, directions)
                seeds = pareto_tmp["config_json"].tolist()[:20]
                for _ in range(n_mutations):
                    seed_cfg = json.loads(rng.choice(seeds))
                    mutated = mutate_config(seed_cfg, self.search_space, n_mutations=1)
                    rows.append(_eval(mutated))

        df = pd.DataFrame(rows)
        df["area"] = df["config_json"].apply(lambda j: estimate_area(json.loads(j)))
        if constraints:
            df = apply_constraints(df, constraints)
        if df.empty:
            raise RuntimeError("No configs satisfied constraints.")

        # ------------------------------------------------------------------
        # Optional: per-workload normalization
        # ------------------------------------------------------------------
        if normalize_per_workload:
            # Compute per-workload best values across the searched space
            for metric, direction in [("latency_ms", "minimize"), ("energy_mj", "minimize"), ("throughput_gops", "maximize")]:
                norm_factors = []
                for i in range(len(workloads)):
                    col = f"{metric}_wl{i}"
                    if direction == "minimize":
                        best = df[col].min()
                    else:
                        best = df[col].max()
                    norm_factors.append(best if best != 0 else 1.0)

                # Add normalized per-workload columns
                for i in range(len(workloads)):
                    col = f"{metric}_wl{i}"
                    norm_col = f"{metric}_norm_wl{i}"
                    df[norm_col] = df[col] / norm_factors[i]

                # Recompute weighted aggregate using normalized values
                agg_norm = np.zeros(len(df))
                for i in range(len(workloads)):
                    agg_norm += df[f"{metric}_norm_wl{i}"].values * weights[i]
                df[f"{metric}_norm"] = agg_norm

            # Use normalized columns for Pareto filtering
            pareto_obj_cols = [f"{c}_norm" for c in obj_cols]
            pareto = filter_pareto_front(df.drop_duplicates(subset=["config_json"]), pareto_obj_cols, directions)
        else:
            pareto = filter_pareto_front(df.drop_duplicates(subset=["config_json"]), obj_cols, directions)

        elapsed = time.time() - t0
        return DSEResult(df, pareto, elapsed)

    def validate(
        self,
        configs: pd.DataFrame,
        n_top: int = 5,
    ) -> pd.DataFrame:
        """Run expensive SystemC validation on the top-N Pareto configs.

        Parameters
        ----------
        configs : pd.DataFrame
            Must contain a ``config_json`` column.
        n_top : int
            Number of configs to validate.

        Returns
        -------
        pd.DataFrame
            Original columns plus ``systemc_<metric>`` columns.
        """
        import accel_sim

        top = configs.head(n_top).copy()
        systemc_results: List[Dict[str, float]] = []

        for cfg_json in top["config_json"]:
            result = accel_sim.run_simulation(cfg_json)
            wl = json.loads(cfg_json).get("workload", {})
            features = self._extract_features(json.loads(cfg_json))
            workload_ops = 10 ** features[6]

            ns_per_cycle = 1000.0 / json.loads(cfg_json)["pe_array"]["pe_freq_mhz"]
            total_ms = result.total_cycles * ns_per_cycle / 1e6
            throughput = (workload_ops / total_ms) / 1e6 if total_ms > 0 else 0.0

            systemc_results.append({
                "systemc_throughput_gops": throughput,
                "systemc_latency_ms": total_ms,
                "systemc_energy_mj": result.total_energy_mj,
                "systemc_bottleneck": result.bottleneck,
            })

        sc_df = pd.DataFrame(systemc_results)
        return pd.concat([top.reset_index(drop=True), sc_df], axis=1)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _predict(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate one config via surrogate (or roofline fallback)."""
        if self.surrogate is not None:
            return self.surrogate.predict_config(config)
        return roofline_predict(config)

    @staticmethod
    def _extract_features(config: Dict[str, Any]) -> List[float]:
        from python.surrogate.features import extract_features
        return extract_features(config)

    @staticmethod
    def _workload_ops(config: Dict[str, Any]) -> float:
        """Return total ops for the workload in config."""
        from python.surrogate.features import extract_features
        features = extract_features(config)
        return 10.0 ** features[6]


def _workload_copy(wl: Dict[str, Any]) -> Dict[str, Any]:
    return copy.deepcopy(wl)
