#!/usr/bin/env python
"""Compare serial and process evaluation of the same recovered population."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import resource
import sys
import time

for key in ('POLARS_MAX_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
            'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=ROOT / 'research/campaigns/EvolverMax.json')
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, nargs='+', default=[1, 16, 24])
    args = parser.parse_args()
    from fast_trade.ml.legacy_evolution.evaluation import initialize_worker
    from fast_trade.ml.legacy_evolution.genetic_algorithm import GeneticAlgorithm
    from fast_trade.ml.legacy_evolution.utils import process_genes_from_config

    config = json.loads(Path(args.config).read_text())
    ga = GeneticAlgorithm.__new__(GeneticAlgorithm)
    ga.config_file, ga.base_strategy = config, config['strategy']
    ga.config = type('PopulationConfig', (), {'sol_per_pop': config['config']['sol_per_pop']})()
    ga.genes = process_genes_from_config(config['genes'], config['predefined_sets'])
    random.seed(20261028)
    ga.population = ga.create_initial_population()
    worker_args = (config['strategy'], config['fitness'], config['predefined_sets'])
    initialize_worker(*worker_args)
    reference = None
    records = []
    for workers in args.workers:
        ga._executor = None
        started = time.monotonic()
        if workers > 1:
            ga._executor = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'),
                                               initializer=initialize_worker, initargs=worker_args)
        try:
            for phase in ('cold', 'warm'):
                begin = time.monotonic()
                own_cpu = time.process_time()
                child = resource.getrusage(resource.RUSAGE_CHILDREN)
                before_child_cpu = child.ru_utime + child.ru_stime
                results = ga._evaluate_population(ga.population)
                elapsed = time.monotonic() - begin
                scores = [row[0] for row in results]
                if reference is None:
                    reference = scores
                if scores != reference:
                    raise RuntimeError('Serial/process score mismatch')
                record = dict(workers=workers, phase=phase, seconds=elapsed,
                              evaluations=len(scores), scores_match_serial=True)
                if workers == 1:
                    record['cpu_cores'] = (time.process_time() - own_cpu) / elapsed
                records.append(record)
                print(json.dumps(record), flush=True)
        finally:
            if ga._executor is not None:
                ga._executor.shutdown()
                child = resource.getrusage(resource.RUSAGE_CHILDREN)
                print(json.dumps(dict(workers=workers, total_seconds=time.monotonic() - started,
                                      child_cpu_seconds=child.ru_utime + child.ru_stime - before_child_cpu)),
                      flush=True)
        Path(args.output).write_text(json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    main()
