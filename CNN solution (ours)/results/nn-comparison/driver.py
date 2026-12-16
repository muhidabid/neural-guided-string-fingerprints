#!/usr/bin/env python3
"""Train on the saved optimization workload and evaluate complete DuckDB tables.

From the repository root, using the original repository's dependencies:
  uv pip install --python og-string-fingerprints/.venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
  mkdir -p og-string-fingerprints/data/imdb
  curl -L https://event.cwi.nl/da/job/imdb.tgz -o og-string-fingerprints/data/imdb.tgz
  tar -xzf og-string-fingerprints/data/imdb.tgz -C og-string-fingerprints/data/imdb title.csv
  og-string-fingerprints/.venv/bin/python og-string-fingerprints/results/nn-comparison/driver.py prepare-imdb
  og-string-fingerprints/.venv/bin/python og-string-fingerprints/results/nn-comparison/driver.py train
  og-string-fingerprints/.venv/bin/python og-string-fingerprints/results/nn-comparison/driver.py evaluate

The Wikipedia databases and query files are prepared as in WIKIPEDIA.md.
Evaluation uses the original project's ASCII filter, SQL LIKE semantics and
pair-weighted FPR, not the 50-row training-set score. Run one process at a time.
Existing result JSONs are skipped; remove a specific output to recompute it.
"""
import argparse
import hashlib
import json
import os
import sys
import re
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OG = HERE.parents[1]
ROOT = OG.parent
sys.path[:0] = [str(ROOT), str(OG)]
os.chdir(OG)

import common
import config_analyzer
import nutella
import torch
import nn

CONFIGS = {
    'imdb': [f'results/title-title/results_config_title-title_{i}-words-title-title-block-0-title-title-queries.json' for i in range(3)],
    'wikipedia': [f'results/wikipedia-title/results_config_wikipedia-title_{i}-words-wikipedia-title-block-0-wikipedia-title-queries.json' for i in range(4, 7)],
}
DATABASES = {
    'imdb': [('imdb', 'dbs/imdb.duckdb')],
    'wikipedia': [('wikipedia-2370000', 'dbs/wikipedia-2370000.duckdb'), ('wikipedia', 'dbs/wikipedia.duckdb')],
}


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True) + '\n', encoding='utf-8')


def workload(dataset, config):
    table = 'title' if dataset == 'imdb' else 'wikipedia'
    analyzer = config_analyzer.ConfigAnalyzer(table, 'title', config)
    train, seen, _, unseen = analyzer.get_data()
    entry = analyzer.config['intermediate_solutions_time_partition'][-1]
    partition = entry[1]
    mapping = {char: int(bit) for bit, chars in partition.items() for char in chars}
    return train, seen, unseen, mapping, entry


def prepare_imdb():
    import duckdb
    path = Path('dbs/imdb.duckdb')
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite {path}')
    schema = Path('metadata/imdb/schema.sql').read_text()
    create = re.search(r'CREATE TABLE title \(.*?\);', schema, re.S).group()
    copy = next(line for line in Path('metadata/imdb/load.sql').read_text().splitlines() if line.startswith('copy title '))
    con = duckdb.connect(str(path))
    try:
        con.execute('SET threads=1')
        con.execute(create)
        con.execute(copy)
        print('IMDb title rows:', con.execute('SELECT count(*) FROM title').fetchone()[0], flush=True)
    finally:
        con.close()



def train_models():
    torch.set_num_threads(1)
    for dataset, configs in CONFIGS.items():
        for config in configs:
            start = time.monotonic()
            rows, seen, unseen, mapping, entry = workload(dataset, config)
            bits = len(entry[1])
            learned = nn.train_infix_bins(rows, seen, sorted(mapping), bits, mapping, steps=300, beta=2.0)
            path = HERE / f'{dataset}-{bits}-model.json'
            save(path, {'dataset': dataset, 'bits': bits, 'config': config,
                        'config_sha256': hashlib.sha256(Path(config).read_bytes()).hexdigest(),
                        'nn_sha256': hashlib.sha256((ROOT / 'nn.py').read_bytes()).hexdigest(),
                        'torch_version': torch.__version__, 'seed': 7, 'steps': 300, 'beta': 2.0,
                        'training_rows': len(rows), 'seen_queries': len(seen), 'unseen_queries': len(unseen),
                        'optimizer_timestamp': entry[0], 'optimizer_objective': entry[2],
                        'original_mapping': mapping, 'learned_mapping': learned,
                        'changed_characters': sum(mapping[c] != learned[c] for c in mapping),
                        'training_seconds': time.monotonic() - start})
            print(f'TRAINED {path.name} changed={sum(mapping[c] != learned[c] for c in mapping)} seconds={time.monotonic() - start:.1f}', flush=True)


def evaluate(dataset_filter, kind_filter):
    import pandas as pd
    pd.options.future.infer_string = False
    for dataset, configs in CONFIGS.items():
        if dataset_filter and dataset != dataset_filter:
            continue
        for config in configs:
            rows, seen, unseen, original, entry = workload(dataset, config)
            bits = len(entry[1])
            model = json.loads((HERE / f'{dataset}-{bits}-model.json').read_text())
            if model['config_sha256'] != hashlib.sha256(Path(config).read_bytes()).hexdigest() or model['original_mapping'] != original:
                raise ValueError(f'Model does not match optimizer result: {config}')
            for label, db in DATABASES[dataset]:
                for kind, mapping in [('optimized', original), ('neural', model['learned_mapping'])]:
                    if kind_filter and kind != kind_filter:
                        continue
                    out = HERE / f'{label}-{bits}-{kind}.json'
                    if out.exists():
                        print(f'SKIP {out.name}', flush=True)
                        continue
                    baseline = HERE / f'{label}-{bits}-optimized.json'
                    if kind == 'neural' and mapping == original and baseline.exists():
                        result = json.loads(baseline.read_text())
                        result.update(kind='neural', identical_to=baseline.name)
                        save(out, result)
                        print(f'DONE {out.name} identical to optimized mapping', flush=True)
                        continue
                    partition = nutella.revert_byte_mapping(mapping)
                    start = time.monotonic()
                    table = 'title' if dataset == 'imdb' else 'wikipedia'
                    con = common.utils.open_duckdb(db, read_only=True, num_threads=1)
                    try:
                        common.load_table(con, table, 'title', partition)
                        count = con.execute('SELECT count(*) FROM words').fetchone()[0]
                        result = {}
                        for group, queries in [('seen', seen), ('unseen', unseen)]:
                            fps = negatives = 0
                            for i, query in enumerate(queries, 1):
                                counts = nutella.run_with_duckdb(con, query, partition)
                                fps += int(counts['#FPs'])
                                negatives += int(counts['#Ns'])
                                if i % 20 == 0:
                                    print(f'PROGRESS {label} {bits} {kind} {group} {i}/{len(queries)} elapsed={time.monotonic()-start:.1f}s', flush=True)
                            result[group] = {'false_positives': fps, 'negatives': negatives, 'fpr': fps / negatives}
                    finally:
                        con.close()
                    save(out, {'dataset': dataset, 'variant': label, 'database': db, 'bits': bits, 'kind': kind,
                               'config': config, 'config_sha256': model['config_sha256'],
                               'model': f'{dataset}-{bits}-model.json', 'rows': count,
                               'training_rows': len(rows), 'seen_queries': len(seen), 'unseen_queries': len(unseen),
                               'elapsed_seconds': time.monotonic()-start, 'result': result})
                    print(f'DONE {out.name} {result}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare-imdb', 'train', 'evaluate'])
    parser.add_argument('--dataset', choices=CONFIGS)
    parser.add_argument('--kind', choices=['optimized', 'neural'])
    args = parser.parse_args()
    if args.action == 'prepare-imdb':
        prepare_imdb()
    elif args.action == 'train':
        train_models()
    else:
        evaluate(args.dataset, args.kind)
