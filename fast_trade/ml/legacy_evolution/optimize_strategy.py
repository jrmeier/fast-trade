from typing import Any, Dict, List, Optional

from fast_trade.ml.legacy_evolution.genetic_algorithm import GeneticAlgorithm
from fast_trade.ml.legacy_evolution.models import OptimizationConfig, OptimizationResult
from fast_trade.ml.legacy_evolution.utils import process_genes_from_config


def optimize_strategy(
    base_strategy: Dict[str, Any],
    genes: List[Dict[str, Any]],
    config: Optional[OptimizationConfig] = None,
    run_id: str = "default",
    config_file: Dict = {},
    api_url: Optional[str] = None,
) -> OptimizationResult:
    """
    Optimizes a trading strategy using a genetic algorithm.

    Args:
        base_strategy: A dictionary representing the base trading strategy.
        genes: A list of dictionaries containing gene definitions.
        config: Optional configuration for the genetic algorithm.
        run_id: Unique identifier for this optimization run.
        config_file: Configuration file contents.
        api_url: Optional URL to send progress updates to.

    Returns:
        OptimizationResult containing the best solution and metadata.
    """

    config = config or OptimizationConfig()

    # Get predefined sets from config_file
    predefined_sets = config_file.get("predefined_sets", {})

    # Process genes with predefined sets for categorical values
    gene_definitions = process_genes_from_config(genes, predefined_sets)

    # Create and run genetic algorithm
    ga = GeneticAlgorithm(
        base_strategy,
        gene_definitions,
        config,
        fitness=config.fitness,
        run_id=run_id,
        config_file=config_file,
        api_url=api_url,
    )
    result = ga.run()

    return result
