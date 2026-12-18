#!/usr/bin/env python3
"""Run the nested training-size ablation on the full Wikipedia title table."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from importlib import import_module
from itertools import product
import json
from pathlib import Path
import random
import string

import duckdb
import numpy as np
import torch

from fpr_cnn import train_infix_bins

fpr = import_module('paper-fpr')
mip = import_module('paper-mip')
ROW_LEVELS = (50, 100, 200)
QUERY_LEVELS = (10, 20, 40)
ALPHABET = sorted(string.printable)
CNN_STEPS = 300


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def workloads(con):
    sources = {bits: fpr.ROOT / 'results/wikipedia-title' /
               f'results_config_wikipedia-title_{idx}-words-wikipedia-title-block-0-wikipedia-title-queries.json'
               for idx, bits in enumerate(fpr.BITS, 4)}
    frozen = {bits: read_json(path) for bits, path in sources.items()}
    rows = frozen[4]['words_in_optimization']
    seen = frozen[4]['patterns_in_optimization']
    queries = fpr.lines(fpr.ROOT / 'queries/hyper-job/wikipedia-title-queries.txt')
    if (len(set(rows)) != 50 or len(set(seen)) != 20 or len(set(queries)) != 300
            or any(d['words_in_optimization'] != rows or d['patterns_in_optimization'] != seen for d in frozen.values())):
        raise ValueError('Frozen Wikipedia training workload changed')
    block = [word for word, in con.execute('SELECT title FROM wikipedia ORDER BY rowid LIMIT ?',
                                          [fpr.BLOCK_SIZE]).fetchall()]
    if not set(rows).issubset(block) or not set(seen).issubset(queries):
        raise ValueError('Frozen training inputs do not match the benchmark data')
    return (sources, frozen, queries,
            rows + random.Random(0).sample(sorted(set(block) - set(rows)), max(ROW_LEVELS) - len(rows)),
            seen + random.Random(0).sample(sorted(set(queries) - set(seen)), max(QUERY_LEVELS) - len(seen)))


def fit_cell(output, cell, frozen, source, reuse):
    rows, queries, bits = cell
    label = f'{rows} rows / {queries} queries / {bits} bits'
    stem = f'r{rows}-q{queries}-b{bits}'
    result_path = output / f'{stem}-models.json'
    if result_path.exists():
        return cell, read_json(result_path)
    mip_path = output / f'{stem}-mip.json'
    if mip_path.exists():
        record = read_json(mip_path)
    else:
        if reuse is not None and (rows, queries) == (50, 20):
            record = read_json(reuse / f'wikipedia-{bits}.json')
            if (Path(record['source']) != source.relative_to(fpr.ROOT) or record['threads'] != 1
                    or record['time_limit_seconds'] != frozen['configuration']['gurobi_parameter']['timelimit']):
                raise ValueError(f'Incompatible reused MIP for {label}')
        else:
            record = mip.solve_workload(frozen, 1, label)
        save_json(mip_path, record)
    mapping = {char: int(bit) for bit, chars in record['partition'].items() for char in chars}
    result = {'MIP': {'mapping': mapping}}
    torch.set_num_threads(1)
    for method, initial in [('CNN', None), ('MIP+CNN', mapping)]:
        fit = train_infix_bins(frozen['words_in_optimization'], frozen['patterns_in_optimization'],
                               ALPHABET, bits, initial, steps=CNN_STEPS)
        result[method] = fit._asdict()
    save_json(result_path, result)
    print(f'Fitted {label}', flush=True)
    return cell, result


def fingerprint_key(mapping):
    return tuple(mapping[char] for char in ALPHABET)


def histograms(query, widths):
    """Scan ASCII titles once for all partitions; NUL separates rows, never title bytes."""
    hist = {key: np.zeros(1 << width, dtype=np.int64) for key, width in widths.items()}
    tables = {}
    for key in widths:
        lut = np.zeros(128, dtype=np.uint16)
        lut[[ord(char) for char in ALPHABET]] = [1 << bit for bit in key]
        tables[key] = lut
    while batch := query.fetchmany(262_144):
        data = np.frombuffer(('\0'.join(word for word, in batch) + '\0').encode('ascii'), dtype=np.uint8)
        ends = np.flatnonzero(data == 0)
        if len(ends) != len(batch):
            raise ValueError('NUL found inside a title')
        starts = np.empty_like(ends)
        starts[0] = 0
        starts[1:] = ends[:-1] + 1
        for key, lut in tables.items():
            masks = np.bitwise_or.reduceat(lut[data], starts)
            hist[key] += np.bincount(masks, minlength=len(hist[key]))
    return hist


def score_partitions(con, dataset, queries, mappings):
    rows = fpr.select_words(con, dataset, 'table')
    pos = np.array([con.execute('SELECT count(*) FROM words WHERE contains(word, ?)', [q]).fetchone()[0]
                    for q in queries])
    negatives = rows - pos
    widths = {fingerprint_key(mapping): max(mapping.values()) + 1 for mapping in mappings}
    print(f'Scoring {len(widths)} partitions on {rows} {dataset} titles', flush=True)
    counts = histograms(con.execute('SELECT word FROM words'), widths)
    fps = {}
    for key, accepted in counts.items():
        if accepted.sum() != rows:
            raise ValueError('Incomplete fingerprint histogram')
        for bit in range(widths[key]):
            pairs = accepted.reshape(-1, 2, 1 << bit)
            pairs[:, 0] += pairs[:, 1]
        mapping = {ord(char): bit for char, bit in zip(ALPHABET, key)}
        masks = [fpr.build_fingerprint(q, mapping) for q in queries]
        fps[key] = accepted[masks] - pos
        if (fps[key] < 0).any():
            raise ValueError('Fingerprint rejected a true match')
    return fps, negatives


def score(con, output, models, queries, training_queries):
    fps, negatives = score_partitions(con, 'wikipedia', queries,
                             (model['mapping'] for methods in models.values() for model in methods.values()))
    holdout = ~np.isin(queries, training_queries)
    tmp = output / 'fpr.csv.tmp'
    with tmp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('train_rows', 'train_queries', 'bits', 'method', 'seen_fpr', 'unseen_fpr', 'overall_fpr',
                         'fixed_holdout_fpr', 'fixed_holdout_delta_vs_mip', 'fixed_holdout_ci95_low',
                         'fixed_holdout_ci95_high'))
        for (r, q, b), methods in sorted(models.items()):
            seen = np.isin(queries, training_queries[:q])
            baseline = fps[fingerprint_key(methods['MIP']['mapping'])][holdout]
            for method, model in methods.items():
                score = fps[fingerprint_key(model['mapping'])]
                delta = (0., 0., 0.) if method == 'MIP' else fpr.paired_interval(score[holdout] - baseline, negatives[holdout])
                writer.writerow((r, q, b, method, fpr.pooled(score[seen], negatives[seen]),
                                 fpr.pooled(score[~seen], negatives[~seen]), fpr.pooled(score, negatives),
                                 fpr.pooled(score[holdout], negatives[holdout]), *delta))
    tmp.replace(output / 'fpr.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=mip.positive_int, choices=(1,), default=1)
    parser.add_argument('--reuse-mip-dir', type=Path, help='Reuse the original 50-row/20-query Gurobi runs')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(fpr.ROOT / 'dbs/wikipedia.duckdb'), read_only=True, config={'threads': 1}) as con:
        sources, frozen, queries, rows, patterns = workloads(con)
    manifest_path = args.output / 'workload.json'
    manifest = {'row_levels': list(ROW_LEVELS), 'query_levels': list(QUERY_LEVELS), 'bits': list(fpr.BITS),
                'training_rows': rows, 'training_queries': patterns, 'evaluation_queries': queries,
                'cnn_steps': CNN_STEPS, 'mip_time_limit_seconds': 300, 'threads_per_fit': 1,
                'reused_mip_dir': str(args.reuse_mip_dir) if args.reuse_mip_dir is not None else None}
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError('Ablation workload changed; use a different output directory')
    save_json(manifest_path, manifest)
    cells = sorted(product(ROW_LEVELS, QUERY_LEVELS, fpr.BITS), key=lambda c: -c[0]*c[1]*c[2])
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        futures = [executor.submit(fit_cell, args.output, cell,
                                   {**frozen[cell[2]], 'words_in_optimization': rows[:cell[0]],
                                    'patterns_in_optimization': patterns[:cell[1]]}, sources[cell[2]], args.reuse_mip_dir)
                   for cell in cells]
        models = dict(future.result() for future in as_completed(futures))
    with duckdb.connect(str(fpr.ROOT / 'dbs/wikipedia.duckdb'), read_only=True, config={'threads': 1}) as con:
        score(con, args.output, models, queries, patterns)


if __name__ == '__main__':
    main()
