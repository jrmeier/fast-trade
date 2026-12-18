#!/usr/bin/env python
"""Run the recovered EvolverMax configuration against the local archive."""

import argparse
import json
import os
from pathlib import Path
import random
import sys

for key in ('POLARS_MAX_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
            'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=ROOT / 'research/campaigns/EvolverMax.json')
    parser.add_argument('--output', required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--generations', type=int)
    parser.add_argument('--seed-winner', help='Seed a new population with a previous best.json genome')
    parser.add_argument('--random-seed', type=int, default=20261028)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)

    from fast_trade.ml.legacy_evolution import genetic_algorithm
    from fast_trade.ml.legacy_evolution.models import OptimizationConfig
    from fast_trade.ml.legacy_evolution.optimize_strategy import optimize_strategy
    from fast_trade.ml.legacy_evolution.utils import atomic_write_json, sanitize_for_json
    import numpy as np

    genetic_algorithm.ARCHIVE_PATH = str(output.parent)
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    config = json.loads(Path(args.config).read_text())
    config['random_seed'] = args.random_seed
    if args.workers is not None:
        if args.workers < 1:
            parser.error('--workers must be positive')
        config['config']['parallel_processing'] = args.workers
        config['config']['use_parallel'] = args.workers > 1
    if args.generations is not None:
        if args.generations < 1:
            parser.error('--generations must be positive')
        config['config']['num_generations'] = args.generations
    if args.seed_winner:
        winner_path = Path(args.seed_winner).resolve()
        winner = json.loads(winner_path.read_text())
        config['seed_genes'] = winner['genes']
        config['parent_winner'] = str(winner_path)
        atomic_write_json(str(output / 'parent_winner.json'), winner)
    if args.smoke:
        config['config'].update(num_generations=1, sol_per_pop=4, num_parents_mating=2,
                                elitism=1, K_tournament=2)
    atomic_write_json(str(output / 'config.json'), config)
    result = optimize_strategy(
        base_strategy=config['strategy'], genes=config['genes'],
        config=OptimizationConfig(**config['config'], fitness=config['fitness']),
        run_id=output.name, config_file=config,
    )
    atomic_write_json(str(output / 'result.json'), sanitize_for_json(result.__dict__))
    payload = genetic_algorithm.sanitize_for_json({
        'event': 'job_completed', 'status': 'completed', 'best_fitness': result.fitness,
        'generation_history': result.generation_history,
    })
    atomic_write_json(str(output / 'completion.json'), payload)
    print('Completed:', output, flush=True)


if __name__ == '__main__':
    main()
