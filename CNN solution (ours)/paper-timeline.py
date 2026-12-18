#!/usr/bin/env python3
"""Plot the paper's IMDb and Wikipedia benchmarks from fresh or archived MIP traces."""
import argparse
from bisect import bisect_right
import csv
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import duckdb
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import torch

from fpr_cnn import train_infix_bins
from nutella import fetch_byte_mapping

a = import_module('paper-ablation')
fpr, mip = a.fpr, a.mip
BITS = 16
MIP_SECONDS = 300
CNN_STEPS = 300
CNN_SEED = 7
BUDGETS = (5, 15, 30, 60, 120, 240)
RR, MIP, CNN, HYBRID = 'Round robin', 'MIP', 'CNN from scratch', 'MIP+CNN'
METHODS = (RR, MIP, CNN, HYBRID)
RAW_SQL = 'SELECT count(*) FROM words WHERE word LIKE ?'
GATED_SQL = '''SELECT count(*) FROM fingerprinted
               WHERE CASE WHEN (fp & ?::USMALLINT) = ?::USMALLINT THEN word LIKE ? ELSE false END'''


def workload(dataset, bits=BITS):
    table, start = fpr.DATASETS[dataset]
    name = f'{table}-title'
    index = start + fpr.BITS.index(bits)
    source = fpr.ROOT / 'results' / name / f'results_config_{name}_{index}-words-{name}-block-0-{name}-queries.json'
    frozen = a.read_json(source)
    queries = fpr.lines(fpr.ROOT / 'queries/hyper-job' / f'{name}-queries.txt')
    seen = frozen['patterns_in_optimization']
    rows = frozen['words_in_optimization']
    if (len(queries) != 300 or len(set(queries)) != 300 or len(seen) != 20 or len(set(seen)) != 20
            or len(rows) != 50 or not set(seen) <= set(queries)
            or any(not q or '%' in q or '_' in q for q in queries)):
        raise ValueError(f'Unexpected fixed workload for {dataset}')
    rng = random.Random(42)
    training = set(seen)
    # Two unseen queries per original n-gram length, selected without looking at outcomes.
    timed = [i for size in range(1, 11) for i in rng.sample(
        [j for j, q in enumerate(queries) if len(q) == size and q not in training], 2)]
    config = frozen['configuration']
    config['gurobi_parameter']['threads'] = 1
    return {'source': source.relative_to(fpr.ROOT).as_posix(), 'source_sha256': sha256(source.read_bytes().replace(b'\r\n', b'\n')).hexdigest(),
            'configuration': config, 'words_in_optimization': rows,
            'patterns_in_optimization': seen, 'queries': queries, 'timed_indices': timed}


def solve(output, dataset, spec):
    path = output / f'{dataset}-mip.json'
    if path.exists():
        saved = a.read_json(path)
        if saved['threads'] != 1 or saved['time_limit_seconds'] != MIP_SECONDS or 'trace' not in saved:
            raise ValueError(f'Incompatible MIP trace in {path}')
        return saved
    config = spec['configuration']
    if config['gurobi_parameter']['timelimit'] != MIP_SECONDS:
        raise ValueError(f'Unexpected MIP configuration for {dataset}')
    record = mip.solve_workload(spec, 1, f"{dataset} {config['number_of_bins']}-bit timeline", keep_trace=True)
    a.save_json(path, record)
    return record


def mapping(partition):
    return {char: int(i) for i, chars in partition.items() for char in chars}


def fit_cnns(output, dataset, spec, initial):
    path = output / f'{dataset}-models.json'
    if path.exists():
        return a.read_json(path)
    fits = {}
    bits = spec['configuration']['number_of_bins']
    for name, start in ((CNN, None), (HYBRID, initial)):
        fit = train_infix_bins(spec['words_in_optimization'], spec['patterns_in_optimization'],
                               a.ALPHABET, bits, start, steps=CNN_STEPS, seed=CNN_SEED)
        fits[name] = fit._asdict()
        print(f'{dataset} {name}: {fit.steps} steps in {fit.elapsed:.2f}s (selected {fit.best_step})', flush=True)
    a.save_json(path, fits)
    return fits


def checkpoints(record):
    trace = record['trace']
    best = []
    for entry in trace['incumbents']:
        if not best or entry[2] > best[-1][2]:
            best.append(entry)
    times = [entry[0] for entry in best]
    indices = sorted({bisect_right(times, budget) - 1 for budget in BUDGETS} - {-1})
    selected = [best[i] for i in indices]
    final = trace['incumbents'][-1]
    if not selected or selected[-1] != final:
        selected.append(final)
    return [(trace['setup_seconds'] + t, mapping(partition)) for t, partition, _ in selected]


def encode_titles(con):
    chunks = []
    cursor = con.execute('SELECT word FROM words')
    while batch := cursor.fetchmany(262_144):
        data = np.frombuffer(('\0'.join(word for word, in batch) + '\0').encode('ascii'), dtype=np.uint8)
        starts = np.flatnonzero(data == 0)
        if len(starts) != len(batch):
            raise ValueError('NUL found inside a title')
        starts[1:] = starts[:-1] + 1
        starts[0] = 0
        chunks.append((data, starts))
    return chunks


def fingerprints(chunks, byte_mapping, out):
    lut = np.zeros(128, dtype=np.uint16)
    for byte, bit in byte_mapping.items():
        lut[byte] = 1 << bit
    i = 0
    for data, starts in chunks:
        j = i + len(starts)
        np.bitwise_or.reduceat(lut[data], starts, out=out[i:j])
        i = j
    if i != len(out):
        raise ValueError('Incomplete fingerprint column')


def query_counts(masks, wanted, positives, *, bits=BITS):
    accepted = np.bincount(masks, minlength=1 << bits)
    for bit in range(bits):
        pairs = accepted.reshape(-1, 2, 1 << bit)
        pairs[:, 0] += pairs[:, 1]
    fp = accepted[wanted] - positives
    if (fp < 0).any():
        raise ValueError('Fingerprint rejected a true match')
    return fp


def time_query(con, sql, args, expected, *, single_pass=False):
    def run():
        start = perf_counter_ns()
        count, = con.execute(sql, args).fetchone()
        elapsed = (perf_counter_ns() - start) / 1e6
        if count != expected:
            raise ValueError(f'Latency query returned {count} matches, expected {expected}')
        return elapsed

    first = run()
    return first if single_pass else median(run() for _ in range(3))


def time_fingerprint(con, masks, cases, rng, *, single_pass=False):
    con.register('pixels', pd.DataFrame({'fp': masks}, copy=False))
    try:
        con.execute('CREATE OR REPLACE TEMP TABLE fingerprinted AS SELECT word, fp FROM words POSITIONAL JOIN pixels')
    finally:
        con.unregister('pixels')
    order = list(range(len(cases)))
    rng.shuffle(order)
    elapsed = [0.] * len(cases)
    for i in order:
        pattern, wanted, count = cases[i]
        elapsed[i] = time_query(con, GATED_SQL, [wanted, wanted, pattern], count, single_pass=single_pass)
    return elapsed


def summarize(counts, seen, negatives):
    unseen = ~seen
    baseline = counts[MIP][unseen]
    return {name: {'seen': fpr.pooled(fp[seen], negatives[seen]),
                   'unseen': fpr.pooled(fp[unseen], negatives[unseen]),
                   'combined': fpr.pooled(fp, negatives),
                   'query_fpr': np.divide(fp, negatives, out=np.zeros(len(fp)), where=negatives != 0).tolist(),
                   'diff_mip_ci': list(fpr.paired_interval(fp[unseen] - baseline, negatives[unseen]))
                   if name != MIP else [0.] * 3}
            for name, fp in counts.items()}


def round_robin(bits):
    byte_mapping = fetch_byte_mapping(None, None, num_bins=bits)
    return {c: byte_mapping[ord(c)] for c in a.ALPHABET}


def measure(con, dataset, spec, methods, points, *, single_pass=False, cached=None):
    rows = fpr.select_words(con, dataset, 'table')
    queries, timed = spec['queries'], spec['timed_indices']
    bits = spec['configuration']['number_of_bins']
    training = set(spec['patterns_in_optimization'])
    seen = np.array([q in training for q in queries])
    con.execute('SET threads=4')  # Untimed ground truth only.
    positives = np.array([con.execute('SELECT count(*) FROM words WHERE contains(word, ?)', [q]).fetchone()[0]
                          for q in queries])
    con.execute('SET threads=1')
    chunks = encode_titles(con)
    masks = np.empty(rows, dtype=np.uint16)
    raw_ms = (cached['unfiltered_ms'] if cached else
              [time_query(con, RAW_SQL, [f'%{queries[i]}%'], positives[i], single_pass=single_pass) for i in timed])
    key = a.fingerprint_key
    timed_keys = {key(partition) for _, _, partition in points}
    partitions = {key(p): p for _, _, p in points}
    partitions.update((key(p), p) for p in methods.values())
    order = list(partitions)
    rng = random.Random(42)
    rng.shuffle(order)
    counts, latencies = {}, {}
    if cached:
        for point, (name, seconds, partition) in zip(cached['timeline'], points, strict=True):
            if (point['method'], point['seconds']) != (name, seconds):
                raise ValueError('Cached timeline differs from the solver trace')
            if point['latency_ms'] is not None:
                latencies[key(partition)] = point['latency_ms']
    for n, k in enumerate(order, 1):
        byte_mapping = {ord(c): bit for c, bit in partitions[k].items()}
        fingerprints(chunks, byte_mapping, masks)
        wanted = [fpr.build_fingerprint(q, byte_mapping) for q in queries]
        counts[k] = query_counts(masks, wanted, positives, bits=bits)
        if k in timed_keys:
            if k in latencies:
                rng.shuffle(list(range(len(timed))))
            else:
                cases = [(f'%{queries[i]}%', wanted[i], positives[i]) for i in timed]
                latencies[k] = time_fingerprint(con, masks, cases, rng, single_pass=single_pass)
        print(f'{dataset}: scored partition {n}/{len(order)}', flush=True)
    negatives = rows - positives
    summary = summarize({name: counts[key(p)] for name, p in methods.items()}, seen, negatives)
    timeline = [{'method': name, 'seconds': t, 'unseen': fpr.pooled(counts[key(p)][~seen], negatives[~seen]),
                 'latency_ms': latencies[key(p)]} for name, t, p in points]
    if cached:
        for point, old in zip(timeline, cached['timeline']):
            if 'unfiltered_ms' in old:
                point['unfiltered_ms'] = old['unfiltered_ms']
    return {'rows': rows, 'negatives': negatives.tolist(), 'summary': summary, 'unfiltered_ms': raw_ms, 'timeline': timeline,
            'latency_single_pass': single_pass}


def evaluate(output, dataset, spec, record, *, single_pass=False, complete_latency=False):
    path = output / f'{dataset}-scores.json'
    cached = None
    if path.exists():
        cached = a.read_json(path)
        if 'negatives' not in cached:
            raise ValueError(f'Legacy query-mean scores in {path}')
        if cached.get('latency_single_pass', False) != single_pass:
            raise ValueError(f'Latency protocol differs from {path}; choose another output directory')
        if not complete_latency or all(point['latency_ms'] is not None for point in cached['timeline']):
            return cached
    initial = mapping(record['partition'])
    fits = fit_cnns(output, dataset, spec, initial)
    methods = {RR: round_robin(spec['configuration']['number_of_bins']), MIP: initial,
               **{name: fit['mapping'] for name, fit in fits.items()}}
    trace = record['trace']
    end = trace['setup_seconds'] + trace['solver_seconds']
    points = [(RR, 0., methods[RR]), (CNN, fits[CNN]['elapsed'], methods[CNN]),
              *((MIP, t, p) for t, p in checkpoints(record)),
              (MIP, end, initial), (HYBRID, end + fits[HYBRID]['elapsed'], methods[HYBRID])]
    points.sort(key=lambda point: point[1])
    print(f'{dataset}: timing {len(spec["timed_indices"])} unseen queries at {len(points)} checkpoints', flush=True)
    with duckdb.connect(str(fpr.ROOT / 'dbs' / f'{dataset}.duckdb'), read_only=True, config={'threads': 1}) as con:
        result = measure(con, dataset, spec, methods, points, single_pass=single_pass, cached=cached)
    a.save_json(path, result)
    return result


def write_fpr(path, results, specs):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('dataset', 'method', 'rows', 'seen_fpr', 'unseen_fpr', 'combined_fpr',
                         'unseen_delta_vs_mip', 'unseen_ci95_low', 'unseen_ci95_high',
                         'unseen_delta_vs_rr', 'unseen_rr_ci95_low', 'unseen_rr_ci95_high'))
        for dataset, result in results.items():
            summary = result['summary']
            spec = specs[dataset]
            unseen = ~np.isin(spec['queries'], spec['patterns_in_optimization'])
            negatives = np.asarray(result['negatives'])[unseen]
            rr_rates = np.asarray(summary[RR]['query_fpr'])[unseen]
            for name in METHODS:
                s = summary[name]
                vs_rr = ((None, None, None) if name == RR
                         else fpr.paired_interval(np.rint((np.asarray(s['query_fpr'])[unseen] - rr_rates)
                                                          * negatives).astype(np.int64), negatives))
                writer.writerow((dataset, name, result['rows'], s['seen'], s['unseen'], s['combined'],
                                 *s['diff_mip_ci'], *vs_rr))


def score_smaller_widths(output, mip_dir, specs):
    widths = (4, 8)
    results = {bits: {} for bits in widths}
    for dataset, spec in specs.items():
        for bits in widths:
            path = mip_dir / f'{dataset}-{bits}.json'
            saved = a.read_json(path)
            source = a.read_json(fpr.ROOT / saved['source'])
            if (saved['threads'] != 1 or saved['time_limit_seconds'] != MIP_SECONDS
                    or any(source[k] != spec[k] for k in ('words_in_optimization', 'patterns_in_optimization'))):
                raise ValueError(f'{path} does not match the fixed paper workload and MIP budget')
        queries, seen, original = fpr.load_methods(dataset, widths, mip_dir)
        if queries != spec['queries']:
            raise ValueError(f'Query workload changed for {dataset}')
        variants = {b: {RR: round_robin(b), MIP: models[MIP], CNN: models['CNN'], HYBRID: models[HYBRID]}
                    for b, models in original.items()}
        with duckdb.connect(str(fpr.ROOT / 'dbs' / f'{dataset}.duckdb'), read_only=True, config={'threads': 4}) as con:
            counts, negatives = a.score_partitions(con, dataset, queries,
                                       (p for methods in variants.values() for p in methods.values()))
            rows, = con.execute('SELECT count(*) FROM words').fetchone()
        for bits, methods in variants.items():
            scored = {'rows': rows, 'negatives': negatives.tolist(),
                      'summary': summarize({name: counts[a.fingerprint_key(p)] for name, p in methods.items()},
                                           seen, negatives)}
            a.save_json(output / f'{dataset}-{bits}bit-scores.json', scored)
            results[bits][dataset] = scored
    for bits, scored in results.items():
        write_fpr(output / f'fpr-{bits}bit.csv', scored, specs)


def plot(path, results, endpoints=None, panels=None):
    plt.switch_backend('Agg')
    plt.rcParams['font.family'] = 'Times New Roman'
    panels = panels or [(dataset, {'imdb': 'IMDb', 'wikipedia': 'Wikipedia'}[dataset], results.get(dataset))
                        for dataset in fpr.DATASETS]
    font_scale = 1.5 if len(panels) == 3 else 1
    fig, axes = plt.subplots(2, len(panels), figsize=(2.5 * len(panels), 4.2 if len(panels) == 3 else 3.15),
                             sharex='col', layout='constrained', squeeze=False)
    right_edge = 316
    for (dataset, title, result), (top, bottom) in zip(panels, axes.T):
        top.set_title(title, fontsize=10 * font_scale)
        top.set_ylim(0, 100)
        bottom.set_ylim(0.6, 1.2)
        top.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}%'))
        bottom.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:.1f}×'))
        if result is None:
            fprs = [100 * endpoints[dataset][method] for method in (RR, CNN, MIP, HYBRID)]
            top.plot([2, 3], fprs[2:], color='#b22222', linewidth=1)
            for x, (value, color, marker) in enumerate(zip(fprs, ('.35', '#007f60', '#0072b2', '#b22222'),
                                                           ('_', '_', 'o', 'D'))):
                top.plot(x, value, color=color, marker=marker, markersize=5)
            top.set(xticks=range(4), xticklabels=['RR', 'CNN', 'MIP', 'MIP+CNN'])
            top.tick_params(labelsize=8 * font_scale, labelbottom=True)
            top.grid(axis='y', alpha=.22)
            bottom.set_axis_off()
            bottom.text(.5, .5, 'No saved latency timeline', transform=bottom.transAxes,
                        ha='center', va='center', fontsize=8 * font_scale)
            continue
        rr, = [p for p in result['timeline'] if p['method'] == RR]
        cnn, = [p for p in result['timeline'] if p['method'] == CNN]
        hybrid, = [p for p in result['timeline'] if p['method'] == HYBRID]
        incumbents = [p for p in result['timeline'] if p['method'] == MIP]
        final = incumbents[-1]
        unfiltered = np.mean(result['unfiltered_ms'])

        def latency(point):
            if point['latency_ms'] is None:
                return np.nan
            reference = np.mean(point['unfiltered_ms']) if 'unfiltered_ms' in point else unfiltered
            return np.mean(point['latency_ms']) / reference

        for ax, value in ((top, lambda point: 100 * point['unseen']), (bottom, latency)):
            ax.axhline(value(rr), color='.35', linestyle='--', linewidth=1, label=RR)
            ax.plot([p['seconds'] for p in incumbents], [value(p) for p in incumbents],
                    color='#0072b2', marker='o', markersize=2.5, linewidth=1, label=MIP)
            cnn_value = value(cnn)
            ax.plot([cnn['seconds'], right_edge], [cnn_value, cnn_value], color='#007f60',
                    linestyle=':', linewidth=1.3, label=CNN)
            ax.plot([final['seconds'], hybrid['seconds']], [value(final), value(hybrid)],
                    color='#b22222', marker='D', markevery=[1], markersize=4, linewidth=1, label=HYBRID)
            ax.grid(axis='y', alpha=.22)
            ax.tick_params(labelsize=8 * font_scale)
        bottom.set(xlabel='Optimization time (s)', xticks=[0, 100, 200, 300])
        bottom.xaxis.label.set_size(8 * font_scale)
        bottom.set_xlim(-4, right_edge)
    if len(panels) == 3:
        for ax in axes[:, 1:].flat:
            ax.tick_params(labelleft=False)
    axes[0, 0].set_ylabel('Unseen FPR (%)', fontsize=8 * font_scale)
    axes[1, 0].set_ylabel('Latency / unfiltered', fontsize=8 * font_scale)
    for ax in axes[0]:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc='outside upper center', ncols=4,
                       columnspacing=1.2, fontsize=8 * font_scale, frameon=False)
            break
    fig.savefig(path)
    plt.close(fig)


def emit(output, results, specs):
    plot(output / 'timeline.pdf', results)
    write_fpr(output / 'fpr.csv', results, specs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--smaller-mip-dir', type=Path, help='Score the 4- and 8-bit tables from saved MIP fits only')
    modes.add_argument('--archived-bits', type=int, choices=(4, 8),
                       help='Plot the original split using single-thread MIP snapshots at this bit width')
    modes.add_argument('--saved-fpr', type=Path,
                       help='Plot cached timelines only, using this CSV for datasets with final FPR only')
    parser.add_argument('--complete-latency-on-original-host', action='store_true',
                        help='Fill missing cached timings only when running on the original timing host')
    parser.add_argument('--single-pass-latency', choices=fpr.DATASETS, action='append', default=[],
                        help='Time each query once without a separate warm-up for this dataset')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.saved_fpr is not None:
        endpoints = {}
        with args.saved_fpr.open(encoding='utf-8', newline='') as stream:
            for row in csv.DictReader(stream):
                endpoints.setdefault(row['dataset'], {})[row['method']] = float(row['unseen_fpr'])
        paths = {d: args.output / f'{d}-scores.json' for d in fpr.DATASETS}
        plot(args.output / 'timeline.pdf',
             {d: a.read_json(path) for d, path in paths.items() if path.exists()}, endpoints)
        return
    torch.set_num_threads(1)
    bits = args.archived_bits or BITS
    specs = {dataset: workload(dataset, bits) for dataset in fpr.DATASETS}
    if args.smaller_mip_dir is not None:
        score_smaller_widths(args.output, args.smaller_mip_dir, specs)
        return
    manifest = {'bits': bits, 'mip_seconds': MIP_SECONDS, 'cnn_steps': CNN_STEPS, 'cnn_seed': CNN_SEED,
                'snapshot_budgets': list(BUDGETS), 'datasets': specs}
    if args.archived_bits:
        manifest['mip_source'] = 'single-thread'
    path = args.output / 'workload.json'
    if path.exists() and a.read_json(path) != manifest:
        raise ValueError('Workload changed; choose another output directory')
    a.save_json(path, manifest)
    solved = {d: solve(args.output, d, spec) for d, spec in specs.items()}
    # Time each dataset in isolation, after the solver jobs are done.
    emit(args.output, {d: evaluate(args.output, d, spec, solved[d], single_pass=d in args.single_pass_latency,
                                   complete_latency=args.complete_latency_on_original_host)
                       for d, spec in specs.items()}, specs)


if __name__ == '__main__':
    main()
