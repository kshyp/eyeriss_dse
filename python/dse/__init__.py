"""Design Space Exploration (DSE) module.

Provides multi-objective search, Pareto filtering, and SystemC validation
for AI accelerator architecture exploration.
"""

from .runner import DSE, DSEResult
from .search import (
    ARCH_SEARCH_SPACE,
    sample_random_config,
    mutate_config,
    filter_pareto_front,
    apply_constraints,
)
from .visualize import plot_pareto_front, plot_objective_distribution

__all__ = [
    "DSE",
    "DSEResult",
    "ARCH_SEARCH_SPACE",
    "sample_random_config",
    "mutate_config",
    "filter_pareto_front",
    "apply_constraints",
    "plot_pareto_front",
    "plot_objective_distribution",
]
