#!/usr/bin/env python3
"""Replicate 16-bit MIP versus MIP+CNN on independently sampled workloads."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from importlib import import_module
from itertools import chain
from pathlib import Path
import random

import duckdb
import numpy as np
import torch

from fpr_cnn import train_infix_bins

ablation = import_module('paper-ablation')
fpr, mip = ablation.fpr, ablation.mip
BITS = 16
SAMPLES = 10
ROWS = 50
QUERIES = 20
CNN_STEPS = 300
CNN_SEEDS = (7, 17, 29)
EXTENDED_MIP_SECONDS = 600
HOLDOUT_TITLE_COUNT = 8192


def connect(dataset):
    return duckdb.connect(str(fpr.ROOT / 'dbs' / f'{dataset}.duckdb'), read_only=True, config={'threads': 1})


def fresh_queries(titles, excluded, seed):
    """Draw ten per occurrence-frequency tercile, at each length 2–10."""
    rng = random.Random(seed)
    holdout = []
    for size in range(2, 11):
        counts = Counter(title[i:i + size] for title in titles for i in range(len(title) - size + 1))
        ranked = sorted((q for q in counts if q not in excluded and q.strip() and '%' not in q and '_' not in q),
                        key=lambda q: (-counts[q], q))
        first, second = len(ranked) // 3, 2 * len(ranked) // 3
        holdout.extend(q for band in (ranked[:first], ranked[first:second], ranked[second:])
                       for q in rng.sample(band, 10))
    return holdout


def make_plan():
    plan = {'bits': BITS, 'cnn_seeds': list(CNN_SEEDS), 'cnn_steps': CNN_STEPS, 'datasets': {}}
    for dataset_index, (dataset, (table, first)) in enumerate(fpr.DATASETS.items()):
        name = f'{table}-title'
        source = fpr.ROOT / 'results' / name / f'results_config_{name}_{first + 2}-words-{name}-block-0-{name}-queries.json'
        config = ablation.read_json(source)['configuration']
        config['gurobi_parameter']['threads'] = 1
        pool = fpr.lines(fpr.ROOT / 'queries/hyper-job' / f'{name}-queries.txt')
        with connect(dataset) as con:
            if dataset == 'imdb':
                rows = fpr.lines(fpr.ROOT / 'words/title-title-block-0.txt')
            else:
                rows = [word for word, in con.execute('SELECT title FROM wikipedia ORDER BY rowid LIMIT ?',
                                                      [fpr.BLOCK_SIZE]).fetchall()]
            held = [word for word, in con.execute(f'SELECT title FROM {table} WHERE rowid >= ? AND rowid < ? ORDER BY rowid',
                                                  [fpr.BLOCK_SIZE, fpr.BLOCK_SIZE + HOLDOUT_TITLE_COUNT]).fetchall()
                    if word and word.isascii() and word.isprintable()]
        if len(pool) != 300 or len(set(pool)) != 300 or len(rows) != fpr.BLOCK_SIZE:
            raise ValueError(f'Unexpected training pool size for {dataset}')
        holdout = fresh_queries(held, set(pool), 3000 + dataset_index)
        samples = []
        for trial in range(SAMPLES):
            seed = 1000 * (dataset_index + 1) + trial
            rng = random.Random(seed)
            samples.append({'sample_seed': seed, 'rows': rng.sample(rows, ROWS), 'queries': rng.sample(pool, QUERIES)})
        plan['datasets'][dataset] = {'optimizer_configuration': config, 'holdout': holdout, 'samples': samples}
    return plan


def fit_mip(output, dataset, config, sample, seconds=None):
    seed = sample['sample_seed']
    suffix = 'mip' if seconds is None else f'mip-{seconds}s'
    path = output / f'{dataset}-{seed}-{suffix}.json'
    if path.exists():
        return dataset, seed, ablation.read_json(path)
    if seconds is not None:
        config = {**config, 'gurobi_parameter': {**config['gurobi_parameter'], 'timelimit': seconds}}
    workload = {'configuration': config, 'words_in_optimization': sample['rows'],
                'patterns_in_optimization': sample['queries']}
    record = mip.solve_workload(workload, 1, f'{dataset} sample {seed} ({suffix})')
    ablation.save_json(path, record)
    return dataset, seed, record


def mip_mapping(record):
    return {char: int(bit) for bit, chars in record['partition'].items() for char in chars}


def fit(output, dataset, config, sample):
    seed = sample['sample_seed']
    path = output / f'{dataset}-{seed}-models.json'
    if path.exists():
        return dataset, seed, ablation.read_json(path)
    _, _, record = fit_mip(output, dataset, config, sample)
    mapping = mip_mapping(record)
    torch.set_num_threads(1)
    refinements = {}
    for cnn_seed in CNN_SEEDS:
        trained = train_infix_bins(sample['rows'], sample['queries'], ablation.ALPHABET, BITS, mapping,
                                  steps=CNN_STEPS, seed=cnn_seed)
        refinements[str(cnn_seed)] = trained._asdict()
    result = {'mip_mapping': mapping, 'mip_status': record['status'], 'mip_gap': record['gap'],
              'refinements': refinements}
    ablation.save_json(path, result)
    print(f'Fitted {dataset} sample {seed} with {len(refinements)} CNN seeds', flush=True)
    return dataset, seed, result


def results(dataset, models, extended, queries):
    longer = {seed: mip_mapping(record) for seed, record in extended.items()}
    original = (mapping for model in models.values() for mapping in
                chain([model['mip_mapping']], (fit['mapping'] for fit in model['refinements'].values())))
    with connect(dataset) as con:
        fps, negatives = ablation.score_partitions(con, dataset, queries, chain(original, longer.values()))
    means = {key: fpr.pooled(counts, negatives) for key, counts in fps.items()}
    key = ablation.fingerprint_key
    folds, extended_folds = [], []
    for sample_seed, model in sorted(models.items()):
        baseline = means[key(model['mip_mapping'])]
        extended_baseline = means[key(longer[sample_seed])]
        record = extended[sample_seed]
        for seed, fit in model['refinements'].items():
            refined = means[key(fit['mapping'])]
            pair = (dataset, sample_seed, int(seed))
            fit_info = (fit['best_step'], fit['elapsed'])
            folds.append((*pair, baseline, refined, refined - baseline,
                          model['mip_status'], model['mip_gap'], *fit_info))
            extended_folds.append((*pair, extended_baseline, refined, refined - extended_baseline,
                                   record['status'], record['gap'], *fit_info))
    return folds, extended_folds


def summarize(dataset, folds):
    # Three fits share the same training sample and MIP: average them before resampling samples.
    by_sample = {}
    for row in folds:
        by_sample.setdefault(row[1], []).append(row[3:6])
    values = np.array([group for group in by_sample.values()])
    averages = values.mean(axis=1)
    intervals = [number for metric in averages.T for number in fpr.paired_interval(metric)]
    return (dataset, BITS, len(by_sample), len(folds), int((averages[:, 2] < 0).sum()),
            int((values[:, :, 2] < 0).sum()), *intervals)


def save_csv(path, columns, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(columns)
        writer.writerows(rows)
    tmp.replace(path)


def save_comparison(output, suffix, folds, summaries):
    save_csv(output / f'replicates{suffix}.csv', ('dataset', 'sample_seed', 'cnn_seed', 'mip_fpr',
                                                  'mip_cnn_fpr', 'delta_vs_mip', 'mip_status', 'mip_gap',
                                                  'best_cnn_step', 'cnn_fit_seconds'), folds)
    save_csv(output / f'summary{suffix}.csv', ('dataset', 'bits', 'training_samples', 'cnn_fits',
                                               'samples_improved', 'cnn_fits_improved', 'mip_fpr',
                                               'mip_ci95_low', 'mip_ci95_high', 'mip_cnn_fpr',
                                               'mip_cnn_ci95_low', 'mip_cnn_ci95_high', 'delta_vs_mip',
                                               'delta_ci95_low', 'delta_ci95_high'), summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=mip.positive_int, choices=(1,), default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'workload.json'
    plan = make_plan()
    if path.exists() and ablation.read_json(path) != plan:
        raise ValueError('Replication workload changed; use a different output directory')
    ablation.save_json(path, plan)
    designs = plan['datasets']
    models = {dataset: {} for dataset in designs}
    extended = {dataset: {} for dataset in designs}
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        futures = {}
        for dataset, spec in designs.items():
            for sample in spec['samples']:
                fields = (args.output, dataset, spec['optimizer_configuration'], sample)
                futures[executor.submit(fit, *fields)] = models
                futures[executor.submit(fit_mip, *fields, EXTENDED_MIP_SECONDS)] = extended
        for future in as_completed(futures):
            dataset, seed, record = future.result()
            futures[future][dataset][seed] = record
    all_folds = {}
    for dataset, spec in designs.items():
        all_folds[dataset] = results(dataset, models[dataset], extended[dataset], spec['holdout'])
    for index, suffix in enumerate(('', f'-mip-{EXTENDED_MIP_SECONDS}s')):
        save_comparison(args.output, suffix,
                        (fold for paired in all_folds.values() for fold in paired[index]),
                        (summarize(dataset, paired[index]) for dataset, paired in all_folds.items()))


if __name__ == '__main__':
    main()
