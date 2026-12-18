#!/usr/bin/env python3
"""Reproduce the paper FPR grid from the frozen workloads and MIP incumbents."""
import argparse
import csv
import json
import math
from pathlib import Path
import string
import sys

import duckdb
import numpy as np
import pandas as pd
import torch

from fpr_cnn import train_infix_bins
from nutella import build_fingerprint

ROOT = Path(__file__).resolve().parent
BITS = (4, 8, 16)
BLOCK_SIZE = 65_536
DATASETS = {'imdb': ('title', 0), 'wikipedia': ('wikipedia', 4)}


def lines(path):
    # The IMDb workload contains a literal one-space query.
    return path.read_text(encoding='utf-8').splitlines()


def load_methods(dataset, widths, mip_dir, cnn_seconds=None):
    table, start = DATASETS[dataset]
    name = f'{table}-title'
    queries = lines(ROOT / 'queries/hyper-job' / f'{name}-queries.txt')
    split = None
    methods = {}
    if mip_dir is None:
        mip_dir = ROOT / 'results/paper-fpr-rerun'
    for bits in widths:
        idx = start + BITS.index(bits)
        path = ROOT / 'results' / name / f'results_config_{name}_{idx}-words-{name}-block-0-{name}-queries.json'
        result = json.loads(path.read_text(encoding='utf-8'))
        rows = result['words_in_optimization']
        seen = set(result['patterns_in_optimization'])
        flags = [query in seen for query in queries]
        if (len(rows) != 50 or len(set(queries)) != 300 or len(queries) != 300
                or len(seen) != 20 or sum(flags) != 20 or (split is not None and flags != split)):
            raise ValueError(f'Unexpected workload split in {path}')
        split = flags
        fresh_path = mip_dir / f'{dataset}-{bits}.json'
        fresh = json.loads(fresh_path.read_text(encoding='utf-8'))
        if (Path(fresh['source']) != path.relative_to(ROOT) or fresh['threads'] != 1
                or fresh['time_limit_seconds'] != result['configuration']['gurobi_parameter']['timelimit']):
            raise ValueError(f'MIP workload or solver settings differ: {fresh_path}')
        partition = fresh['partition']
        mip = {char: int(bit) for bit, chars in partition.items() for char in chars}
        alphabet = sorted(string.printable)
        if sorted(mip) != alphabet or set(map(int, partition)) != set(range(bits)):
            raise ValueError(f'Unexpected partition in {path}')
        train_queries = result['patterns_in_optimization']
        methods[bits] = {'MIP': mip}
        for method, initial in [('CNN', None), ('MIP+CNN', mip)]:
            if cnn_seconds is not None:
                print(f'{dataset} {bits}-bit {method}: training for up to {cnn_seconds:g}s',
                      file=sys.stderr, flush=True)
            trained = train_infix_bins(rows, train_queries, alphabet, bits, initial, max_seconds=cnn_seconds)
            print(f'{dataset} {bits}-bit {method}: {trained.steps} steps in {trained.elapsed:.2f}s '
                  f'(selected step {trained.best_step})', file=sys.stderr, flush=True)
            methods[bits][method] = trained.mapping
    return queries, np.array(split), methods


def select_words(con, dataset, scope):
    table, _ = DATASETS[dataset]
    if scope == 'block' and dataset == 'imdb':
        block = pd.DataFrame({'word': lines(ROOT / 'words/title-title-block-0.txt')})
        con.execute('CREATE TEMP TABLE words AS SELECT word FROM block')
    else:
        limit = f'ORDER BY rowid LIMIT {BLOCK_SIZE}' if scope == 'block' else ''
        con.execute(f"""
            CREATE TEMP TABLE words AS SELECT title AS word FROM {table}
            WHERE title ~ '^[\\x00-\\x7F]*$' {limit}
        """)
    rows = con.execute('SELECT count(*) FROM words').fetchone()[0]
    if not rows or (scope == 'block' and rows != BLOCK_SIZE):
        raise ValueError(f'Unexpected {dataset} {scope} row count: {rows}')
    return rows


def accepted_counts(con, mapping, bits):
    byte_mapping = {ord(char): bit for char, bit in mapping.items()}

    def fingerprint(word):
        return build_fingerprint(word, byte_mapping)

    con.create_function('paper_fp', fingerprint, ['VARCHAR'], 'INTEGER')
    try:
        histogram = con.execute('SELECT paper_fp(word), count(*) FROM words GROUP BY 1').fetchall()
    finally:
        con.remove_function('paper_fp')
    accepted = np.zeros(1 << bits, dtype=np.int64)
    for mask, count in histogram:
        accepted[mask] = count
    # Superset sums: accepted[mask] counts every row containing all query bits.
    for bit in range(bits):
        stride = 1 << bit
        pairs = accepted.reshape(-1, 2, stride)
        pairs[:, 0] += pairs[:, 1]
    return accepted, fingerprint


def query_counts(con, queries, positives, rows, mapping, bits):
    accepted, fingerprint = accepted_counts(con, mapping, bits)
    # Every literal substring match necessarily passes the fingerprint filter.
    false_positives = accepted[[fingerprint(q) for q in queries]] - positives
    if (false_positives < 0).any():
        raise ValueError('Fingerprint rejected a true match')
    return false_positives


def pooled(counts, negatives):
    total = negatives.sum()
    return counts.sum() / total if total else math.inf


def paired_interval(differences, negatives=None):
    """Resample paired queries (FP differences and negatives), or equally weighted splits."""
    rng = np.random.default_rng(42)
    boot = np.empty(50_000)
    for batch in boot.reshape(-1, 1000):
        indices = rng.integers(len(differences), size=(len(batch), len(differences)))
        if negatives is None:
            batch[:] = differences[indices].mean(axis=1)
        else:
            den = negatives[indices].sum(axis=1)
            batch[:] = np.divide(differences[indices].sum(axis=1), den,
                                 out=np.full(len(batch), np.nan), where=den != 0)
    low, high = np.nanpercentile(boot, (2.5, 97.5))
    estimate = differences.mean() if negatives is None else pooled(differences, negatives)
    return estimate, low, high


def evaluate(con, dataset, scope, queries, seen, methods):
    rows = select_words(con, dataset, scope)
    if any(not q or '%' in q or '_' in q for q in queries):
        raise ValueError('Expected literal infix queries, not LIKE wildcard patterns')
    positives = np.array([con.execute('SELECT count(*) FROM words WHERE contains(word, ?)', [q]).fetchone()[0]
                          for q in queries])
    negatives = rows - positives
    unseen = ~seen
    for bits, variants in methods.items():
        mip = variants['MIP']
        mip_counts = query_counts(con, queries, positives, rows, mip, bits)
        mip_unseen = mip_counts[unseen]
        # Avoid refingerprinting if the warm-started CNN retained the incumbent.
        counts_by_partition = {tuple(sorted(mip.items())): mip_counts}
        for method, mapping in variants.items():
            key = tuple(sorted(mapping.items()))
            if key not in counts_by_partition:
                counts_by_partition[key] = query_counts(con, queries, positives, rows, mapping, bits)
            counts = counts_by_partition[key]
            unseen_counts = counts[unseen]
            comparison = ((0.0, 0.0, 0.0) if counts is mip_counts
                          else paired_interval(unseen_counts - mip_unseen, negatives[unseen]))
            yield (dataset, scope, rows, bits, method, pooled(counts[seen], negatives[seen]),
                   pooled(unseen_counts, negatives[unseen]), pooled(counts, negatives),
                   *comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, action='append')
    parser.add_argument('--bits', choices=BITS, type=int, action='append')
    parser.add_argument('--scope', choices=('block', 'table'), action='append')
    parser.add_argument('--mip-dir', type=Path, help='Use fresh partitions from paper-mip.py instead of saved incumbents')
    parser.add_argument('--cnn-seconds', type=float,
                        help='Wall-clock cutoff per CNN fit; omitted uses 300 gradient steps')
    args = parser.parse_args()
    if args.cnn_seconds is not None and not (math.isfinite(args.cnn_seconds) and args.cnn_seconds > 0):
        parser.error('--cnn-seconds must be a positive finite number')
    torch.set_num_threads(1)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(('dataset', 'scope', 'rows', 'bits', 'method', 'seen_fpr', 'unseen_fpr', 'overall_fpr',
                     'unseen_fpr_delta_vs_mip', 'unseen_fpr_delta_ci95_low', 'unseen_fpr_delta_ci95_high'))
    for dataset in dict.fromkeys(args.dataset or DATASETS):
        queries, seen, methods = load_methods(dataset, list(dict.fromkeys(args.bits or BITS)),
                                             args.mip_dir, args.cnn_seconds)
        for scope in dict.fromkeys(args.scope or ('block', 'table')):
            database = ':memory:' if (dataset, scope) == ('imdb', 'block') else str(ROOT / 'dbs' / f'{dataset}.duckdb')
            with duckdb.connect(database, read_only=database != ':memory:', config={'threads': 1}) as con:
                for record in evaluate(con, dataset, scope, queries, seen, methods):
                    writer.writerow(record)
                    sys.stdout.flush()


if __name__ == '__main__':
    main()
