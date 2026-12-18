#!/usr/bin/env python3
"""Compare fingerprint widths on the original split and two reproducible draws."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from importlib import import_module
from itertools import product
from pathlib import Path
import random
from statistics import fmean

import duckdb
import numpy as np
import torch

from fpr_cnn import train_infix_bins

timeline = import_module('paper-timeline')
a, fpr, mip = timeline.a, timeline.fpr, timeline.mip
BASE = fpr.ROOT / 'results/paper-timeline'
BASE_MIP = fpr.ROOT / 'results/paper-fpr-rerun'
WIDTHS = (4, 8)
SEEDS = (0, 1, 2)
METHODS = timeline.METHODS
RR, MIP, CNN, HYBRID = METHODS
METRICS = ('seen_fpr', 'unseen_fpr', 'combined_fpr')


def first_block(dataset):
    if dataset == 'imdb':
        with (fpr.ROOT / 'words/title-title-block-0.txt').open(encoding='utf-8') as stream:
            return [line.rstrip('\n') for line in stream]
    with duckdb.connect(str(fpr.ROOT / 'dbs/wikipedia.duckdb'), read_only=True, config={'threads': 1}) as con:
        return [row[0] for row in con.execute('SELECT title FROM wikipedia ORDER BY rowid LIMIT ?',
                                              [fpr.BLOCK_SIZE]).fetchall()]


def draw(pool, seed, count):
    shuffled = pool[:]
    random.Random(seed).shuffle(shuffled)
    return shuffled[:count]


def make_plan(widths=WIDTHS):
    original = a.read_json(BASE / 'workload.json')['datasets']
    datasets = {}
    for dataset, spec in original.items():
        rows = first_block(dataset)
        queries = spec['queries']
        if len(rows) != fpr.BLOCK_SIZE:
            raise ValueError(f'Unexpected first-block size for {dataset}')
        splits = {str(seed): {'words_in_optimization': draw(rows, seed, 50),
                              'patterns_in_optimization': draw(queries, seed, 20)} for seed in SEEDS}
        if any(splits['0'][k] != spec[k] for k in splits['0']):
            raise ValueError(f'Seed zero no longer matches the original {dataset} workload')
        configurations = {}
        for bits in widths:
            if bits == timeline.BITS:
                frozen = spec
            else:
                original_mip = a.read_json(BASE_MIP / f'{dataset}-{bits}.json')
                frozen = a.read_json(fpr.ROOT / original_mip['source'])
            config = frozen['configuration']
            if (config['number_of_bins'] != bits or config['gurobi_parameter']['timelimit'] != timeline.MIP_SECONDS
                    or any(frozen[key] != spec[key] for key in splits['0'])):
                raise ValueError(f'Unexpected original {dataset} {bits}-bit MIP input')
            config['gurobi_parameter']['threads'] = 1
            configurations[str(bits)] = config
        datasets[dataset] = {'queries': queries, 'splits': splits, 'configurations': configurations}
    return {'widths': list(widths), 'sample_seeds': list(SEEDS), 'mip_seconds': timeline.MIP_SECONDS,
            'threads': 1, 'cnn_seed': timeline.CNN_SEED, 'cnn_steps': timeline.CNN_STEPS, 'datasets': datasets}


def solve(output, dataset, bits, seed, spec):
    label = f'{dataset} {bits}-bit sample seed {seed}'
    path = output / f'{dataset}-{bits}bit-s{seed}-mip.json'
    if path.exists():
        return a.read_json(path)
    frozen = {'configuration': spec['configurations'][str(bits)], **spec['splits'][str(seed)]}
    result = mip.solve_workload(frozen, 1, label)
    a.save_json(path, result)
    return result


def fit_cnns(output, dataset, bits, seed, split, record):
    path = output / f'{dataset}-{bits}bit-s{seed}-models.json'
    if path.exists():
        return a.read_json(path)
    initial = timeline.mapping(record['partition'])
    models = {MIP: {'mapping': initial}}
    for name, start in ((CNN, None), (HYBRID, initial)):
        trained = train_infix_bins(split['words_in_optimization'], split['patterns_in_optimization'],
                                  a.ALPHABET, bits, start, steps=timeline.CNN_STEPS, seed=timeline.CNN_SEED)
        models[name] = trained._asdict()
    a.save_json(path, models)
    print(f'{dataset} {bits}-bit sample seed {seed}: fitted both CNNs', flush=True)
    return models


def score(output, dataset, spec, models):
    widths = dict.fromkeys(bits for bits, _ in models)
    originals = {bits: a.read_json(BASE / (f'{dataset}-scores.json' if bits == timeline.BITS
                                          else f'{dataset}-{bits}bit-scores.json')) for bits in widths}
    results = {(bits, 0): result for bits, result in originals.items()}
    pending = {}
    for case in models:
        bits, seed = case
        path = output / f'{dataset}-{bits}bit-s{seed}-scores.json'
        if path.exists():
            results[case] = a.read_json(path)
            if 'negatives' not in results[case]:
                raise ValueError(f'Legacy query-mean scores in {path}')
        else:
            pending[case] = path
    if not pending:
        return results

    # The 300 queries are unchanged, so RR's per-query FPR never needs to be rescored.
    queries = spec['queries']
    with duckdb.connect(str(fpr.ROOT / 'dbs' / f'{dataset}.duckdb'), read_only=True, config={'threads': 4}) as con:
        counts, negatives = a.score_partitions(con, dataset, queries,
                                   (fit['mapping'] for case in pending for fit in models[case].values()))
        rows, = con.execute('SELECT count(*) FROM words').fetchone()
    for (bits, seed), path in pending.items():
        variants = models[bits, seed]
        original = originals[bits]
        if original['rows'] != rows:
            raise ValueError(f'Title count changed for {dataset}')
        seen = np.isin(queries, spec['splits'][str(seed)]['patterns_in_optimization'])
        per_method = {RR: np.rint(np.asarray(original['summary'][RR]['query_fpr']) * negatives).astype(np.int64),
                      **{name: counts[a.fingerprint_key(fit['mapping'])] for name, fit in variants.items()}}
        result = {'rows': rows, 'negatives': negatives.tolist(),
                  'summary': timeline.summarize(per_method, seen, negatives)}
        a.save_json(path, result)
        results[bits, seed] = result
    return results


def average_rows(source, bits):
    splits = []
    for seed in SEEDS:
        with (source / f'fpr-{bits}bit-s{seed}.csv').open(encoding='utf-8') as stream:
            splits.append({(r['dataset'], r['method']): r for r in csv.DictReader(stream)})
    for dataset, method in splits[0]:
        results = [split[dataset, method] for split in splits]
        means = [fmean(float(r[key]) for r in results) for key in METRICS]
        if method == RR:
            contrast = (None, None, None)
        else:
            deltas = [float(r['unseen_delta_vs_rr']) for r in results]
            contrast = (fmean(deltas), min(deltas), max(deltas))
        yield dataset, method, *means, *contrast


def write_averages(output, bits, rows):
    with (output / f'fpr-{bits}bit-average.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('dataset', 'method', *METRICS, 'mean_unseen_delta_vs_rr',
                         'min_unseen_delta_vs_rr', 'max_unseen_delta_vs_rr'))
        writer.writerows(rows)


def latex_rows(rows):
    blocks = []
    for dataset, name in (('imdb', 'IMDb'), ('wikipedia', 'Wikipedia')):
        methods = [row[1:] for row in rows if row[0] == dataset]
        best = [min(row[col] for row in methods) for col in (1, 2, 3)]
        lines = []
        for method, seen, unseen, combined, delta, low, high in methods:
            scores = []
            for value, minimum in zip((seen, unseen, combined), best):
                text = f'{100 * value:.2f}'
                scores.append(r'\textbf{' + text + '}' if value == minimum else text)
            contrast = (r'\textemdash' if method == RR
                        else f'${100 * delta:+.2f}$ [${100 * low:+.2f}$, ${100 * high:+.2f}$]')
            label = r'MIP (300\,s cap)' if method == MIP else method
            lines.append(' & '.join((name, label, *scores[:2], contrast, scores[2])) + r' \\')
            name = ''
        blocks.append('\n'.join(lines))
    return '\n\\addlinespace\n'.join(blocks) + '\n'


def replay_paper(output):
    template = fpr.ROOT / 'paper' / 'tables-and-figures.tex'
    tex = template.read_text(encoding='utf-8')
    imdb_panels = []
    imdb_rows = []
    for bits, label, plot_name, timeline_dir in (
        (16, 'tab:neural-results', 'results-original-timeline.pdf', BASE),
        (4, 'tab:fpr-four', 'results-4bit-timeline.pdf', BASE.with_name('paper-timeline-4bit')),
        (8, 'tab:fpr-eight', 'results-8bit-timeline.pdf', BASE.with_name('paper-timeline-8bit')),
    ):
        source = BASE.with_name('width-resamples-16bit' if bits == 16 else 'width-resamples')
        rows = list(average_rows(source, bits))
        write_averages(output, bits, rows)
        imdb_rows.extend((bits, *row) for row in rows if row[0] == 'imdb')
        imdb_panels.append((bits, a.read_json(timeline_dir / 'imdb-scores.json')))
        label_pos = tex.index(r'\label{' + label + '}')
        start = tex.index('\\midrule\n', label_pos) + len('\\midrule\n')
        end = tex.index(r'\bottomrule', start)
        tex = tex[:start] + latex_rows(rows) + tex[end:]
        timeline.plot(output / plot_name, {d: a.read_json(timeline_dir / f'{d}-scores.json')
                                           for d in fpr.DATASETS})
    imdb_panels.sort()
    imdb_rows.sort(key=lambda row: (row[0], METHODS.index(row[2])))
    with (output / 'fpr-imdb-all-bits.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('bits', 'dataset', 'method', *METRICS, 'mean_unseen_delta_vs_rr',
                         'min_unseen_delta_vs_rr', 'max_unseen_delta_vs_rr'))
        writer.writerows(imdb_rows)
    timeline.plot(output / 'results-imdb-all-bits-timeline.pdf', {},
                  panels=[('imdb', '', result) for bits, result in imdb_panels])
    (output / template.name).write_text(tex, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--bits', type=int, choices=(*WIDTHS, timeline.BITS), action='append',
                       help='width to evaluate (repeatable; default: 4 and 8)')
    modes.add_argument('--replay-paper', action='store_true',
                       help='Rebuild the published tables and timelines from the recorded measurements')
    parser.add_argument('--jobs', type=mip.positive_int, choices=(1,), default=1, help='serial single-thread MIP solves')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.replay_paper:
        replay_paper(args.output)
        return
    widths = tuple(dict.fromkeys(args.bits or WIDTHS))
    plan = make_plan(widths)
    path = args.output / 'workload.json'
    if path.exists() and a.read_json(path) != plan:
        raise ValueError('Workload changed; choose another output directory')
    a.save_json(path, plan)
    datasets = plan['datasets']
    cases = [(d, b, s) for s, d, b in product(SEEDS[1:], datasets, widths)]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = {case: pool.submit(solve, args.output, *case, datasets[case[0]]) for case in cases}
        solved = {case: future.result() for case, future in jobs.items()}
    torch.set_num_threads(1)
    results = {}
    for dataset, spec in datasets.items():
        models = {(bits, seed): fit_cnns(args.output, dataset, bits, seed, spec['splits'][str(seed)],
                                       solved[dataset, bits, seed])
                  for bits, seed in product(widths, SEEDS[1:])}
        results[dataset] = score(args.output, dataset, spec, models)
    for bits, seed in product(widths, SEEDS):
        specs = {d: {'queries': spec['queries'], **spec['splits'][str(seed)]} for d, spec in datasets.items()}
        timeline.write_fpr(args.output / f'fpr-{bits}bit-s{seed}.csv',
                           {d: r[bits, seed] for d, r in results.items()}, specs)
    for bits in widths:
        write_averages(args.output, bits, average_rows(args.output, bits))


if __name__ == '__main__':
    main()
