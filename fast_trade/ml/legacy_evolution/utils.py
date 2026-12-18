import datetime
import json
import math
import os
import tempfile
from typing import Any, Dict, List, Tuple

from fast_trade.ml.legacy_evolution.models import GeneDefinition
from fast_trade.ml.legacy_evolution.compat import get_kline


def sanitize_for_json(obj: Any) -> Any:
    """Sanitize objects for JSON serialization by replacing inf/nan with null."""
    if isinstance(obj, (datetime.datetime, datetime.date)):
        return obj.isoformat()
    if isinstance(obj, tuple):
        return [sanitize_for_json(item) for item in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
    elif isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_for_json(item) for item in obj]
    return obj


def atomic_write_json(path: str, data: Any) -> None:
    """Atomically write JSON to a file by writing to a temp file then renaming.

    Ensures readers never see a partially written file.
    """
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        # Best-effort cleanup
        try:
            os.remove(tmp_path)
        except Exception:
            pass
        raise


def to_numeric(value):
    if isinstance(value, str):
        if value.isdigit():
            return int(value)
        try:
            return float(value)
        except (ValueError, TypeError):
            return value
    return value


def deep_convert_to_numeric(data):
    if isinstance(data, dict):
        return {key: deep_convert_to_numeric(value) for key, value in data.items()}
    if isinstance(data, list):
        return [deep_convert_to_numeric(item) for item in data]
    return to_numeric(data)


def evaluate_solution_wrapper(
    solution: Dict[str, Any],
    base_strategy: Dict[str, Any],
    fitness_weights: Dict[str, Any],
    predefined_sets: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:
    """Standalone wrapper function for parallel evaluation of solutions.
    This must be at module level to be picklable for multiprocessing."""
    from fast_trade.ml.legacy_evolution.compat import run_backtest
    from fast_trade.ml.legacy_evolution.strategy_modifier import modify_strategy

    # Convert solution to list of tuples for modify_strategy
    solution_tuples = [(k, v) for k, v in solution.items()]
    strategy = modify_strategy(base_strategy.copy(), solution_tuples, predefined_sets)

    # Modify the strategy based on the solution's genes
    strategy = deep_convert_to_numeric(strategy)

    # Now, run the backtest with the modified strategy
    df = get_kline(
        symbol=strategy["symbol"],
        exchange=strategy["exchange"],
        start=strategy["start_date"],
        end=strategy["end_date"],
        freq=strategy["freq"],
    )
    result = run_backtest(backtest=strategy, df=df)

    # Calculate fitness using multiple metrics
    metrics = result.get("summary", {})
    fitness = 0

    def get_metric_value(metric: str) -> float:
        keys = metric.split(".")
        value = metrics
        for key in keys:
            value = value.get(key, 0)  # Default to 0 if the key is not found
        return value

    for metric, weight in fitness_weights.items():
        metric_value = get_metric_value(metric)
        fitness += metric_value * weight

    return (fitness, metrics)


def process_genes_from_config(input_genes: List[Dict], predefined_sets: Dict[str, Any] = None) -> List[GeneDefinition]:
    """Process genes from config and return a list of GeneDefinition objects with categories from predefined_sets.

    Args:
        input_genes: List of gene definitions from config
        predefined_sets: Dictionary of predefined sets for categorical genes

    Returns:
        List of GeneDefinition objects
    """
    new_genes = []
    predefined_sets = predefined_sets or {}

    for gene in input_genes:
        gene_type = gene.get("type", "int")
        gene_name = gene["name"]
        values_ref = gene.get("values_ref", "")
        args = gene.get("args", [])

        # Create the GeneDefinition object
        gene_definition = GeneDefinition(name=gene_name, type=gene_type, args=args, values_ref=values_ref)

        # Add categories for categorical genes
        if gene_type == "categorical" and values_ref and values_ref in predefined_sets:
            gene_definition.categories = predefined_sets[values_ref]

        new_genes.append(gene_definition)

    return new_genes
