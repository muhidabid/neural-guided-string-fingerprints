"""Shared full-table evaluation and timeline rendering for paper-width-samples.py."""
from bisect import bisect_right
from importlib import import_module
import random
from statistics import median
import string
from time import perf_counter_ns

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nutella import build_fingerprint, fetch_byte_mapping

fpr = import_module('paper-fpr')
ALPHABET = sorted(string.printable)
RR, MIP, CNN, HYBRID = 'Round robin', 'MIP', 'CNN from scratch', 'MIP+CNN'
METHODS = (RR, MIP, CNN, HYBRID)
FPR_AGGREGATION = 'pooled'
LATENCY_WARMUPS = 1
LATENCY_REPEATS = 3
ORDER_SEED = 42
RAW_SQL = 'SELECT count(*) FROM words WHERE word LIKE ?'
GATED_SQL = '''SELECT count(*) FROM fingerprinted
               WHERE CASE WHEN (fp & ?::USMALLINT) = ?::USMALLINT THEN word LIKE ? ELSE false END'''


def mapping(partition):
    return {char: int(i) for i, chars in partition.items() for char in chars}


def fingerprint_key(assignment):
    return tuple(assignment[char] for char in ALPHABET)


def round_robin(bits):
    byte_mapping = fetch_byte_mapping(None, None, num_bins=bits)
    return {c: byte_mapping[ord(c)] for c in ALPHABET}


def checkpoints(fit, rr, budgets):
    trace = fit['mip']['trace']
    best = []
    for entry in trace['incumbents']:
        if not best or entry[2] > best[-1][2]:
            best.append(entry)
    times = [entry[0] for entry in best]
    indices = sorted({bisect_right(times, budget) - 1 for budget in budgets} - {-1})
    selected = [best[i] for i in indices]
    final = trace['incumbents'][-1]
    if not selected or selected[-1] != final:
        selected.append(final)
    setup = trace['setup_seconds']
    stop = setup + trace['solver_seconds']
    last = mapping(fit['mip']['partition'])
    cnn, hybrid = (fit['cnn'][method] for method in (CNN, HYBRID))
    points = [(RR, 0., rr), (CNN, cnn['elapsed'], cnn['mapping'])]
    points.extend((MIP, setup + t, mapping(partition)) for t, partition, _ in selected if t < trace['solver_seconds'])
    points.extend([(MIP, stop, last), (HYBRID, stop + hybrid['elapsed'], hybrid['mapping'])])
    return sorted(points, key=lambda point: point[1])


def prepare_table(con, dataset, queries):
    rows = fpr.select_words(con, dataset)
    positives = np.array([con.execute('SELECT count(*) FROM words WHERE contains(word, ?)', [q]).fetchone()[0]
                          for q in queries])
    return rows, positives, encode_titles(con)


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


def query_false_positives(masks, wanted, positives, bits):
    accepted = np.bincount(masks, minlength=1 << bits)
    for bit in range(bits):
        pairs = accepted.reshape(-1, 2, 1 << bit)
        pairs[:, 0] += pairs[:, 1]
    fp = accepted[wanted] - positives
    if (fp < 0).any():
        raise ValueError('Fingerprint rejected a true match')
    return fp


def time_query(con, sql, args, expected):
    def run():
        start = perf_counter_ns()
        count, = con.execute(sql, args).fetchone()
        elapsed = (perf_counter_ns() - start) / 1e6
        if count != expected:
            raise ValueError(f'Latency query returned {count} matches, expected {expected}')
        return elapsed

    for _ in range(LATENCY_WARMUPS):
        run()
    return median(run() for _ in range(LATENCY_REPEATS))


def time_fingerprint(con, masks, cases, rng):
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
        elapsed[i] = time_query(con, GATED_SQL, [wanted, wanted, pattern], count)
    return elapsed


def summarize(counts, negatives, seen):
    unseen = ~seen
    seen_negatives, unseen_negatives = negatives[seen], negatives[unseen]
    baselines = {method: counts[method][unseen] for method in (MIP, RR)}
    summary = {}
    for method, fp in counts.items():
        unseen_fp = fp[unseen]
        summary[method] = {'seen': fpr.pooled_fpr(fp[seen], seen_negatives),
                           'unseen': fpr.pooled_fpr(unseen_fp, unseen_negatives),
                           'combined': fpr.pooled_fpr(fp, negatives), 'false_positives': fp.tolist()}
        for name, reference in (('vs_mip', MIP), ('vs_rr', RR)):
            summary[method][name] = (None if method == reference else
                                     list(fpr.paired_interval(unseen_fp - baselines[reference],
                                                              negatives=unseen_negatives)))
    return summary


def measure(con, dataset, bits, spec, fits, prepared, budgets):
    rows, positives, chunks = prepared
    queries, timed = spec['queries'], spec['timed_indices']
    rr = round_robin(bits)
    variants = {seed: {RR: rr, MIP: mapping(fit['mip']['partition']),
                       **{method: cnn['mapping'] for method, cnn in fit['cnn'].items()}}
                for seed, fit in fits.items()}
    points = checkpoints(fits['0'], rr, budgets)
    key = fingerprint_key
    partitions = {key(p): p for _, _, p in points}
    timed_keys = set(partitions)
    partitions.update((key(p), p) for methods in variants.values() for p in methods.values())
    masks = np.empty(rows, dtype=np.uint16)
    patterns = [f'%{queries[i]}%' for i in timed]
    unfiltered = [time_query(con, RAW_SQL, [pattern], positives[i]) for pattern, i in zip(patterns, timed)]
    order = list(partitions)
    rng = random.Random(ORDER_SEED)
    rng.shuffle(order)
    counts, latencies = {}, {}
    for n, k in enumerate(order, 1):
        byte_mapping = {ord(c): bit for c, bit in partitions[k].items()}
        fingerprints(chunks, byte_mapping, masks)
        wanted = [build_fingerprint(q, byte_mapping) for q in queries]
        counts[k] = query_false_positives(masks, wanted, positives, bits)
        if k in timed_keys:
            cases = [(pattern, wanted[i], positives[i]) for pattern, i in zip(patterns, timed)]
            latencies[k] = time_fingerprint(con, masks, cases, rng)
        print(f'{dataset} {bits}-bit: scored partition {n}/{len(order)}', flush=True)
    seen = {seed: np.isin(queries, spec['splits'][seed]['patterns_in_optimization']) for seed in fits}
    negatives = rows - positives
    summaries = {seed: summarize({name: counts[key(p)] for name, p in methods.items()}, negatives, seen[seed])
                 for seed, methods in variants.items()}
    unseen = ~seen['0']
    unseen_negatives = negatives[unseen]
    trace = []
    for method, t, partition in points:
        k = key(partition)
        unseen_fp = counts[k][unseen]
        trace.append({'method': method, 'seconds': t, 'unseen': fpr.pooled_fpr(unseen_fp, unseen_negatives),
                      'unseen_false_positives': unseen_fp.tolist(), 'latency_ms': latencies[k]})
    return {'fpr_aggregation': FPR_AGGREGATION, 'rows': rows, 'positive_counts': positives.tolist(),
            'splits': summaries, 'unfiltered_ms': unfiltered, 'timeline': trace}


def plot(path, results, right_edge):
    plt.switch_backend('Agg')
    fig, axes = plt.subplots(2, 2, figsize=(5.0, 3.15), sharex=True, layout='constrained')
    for dataset, (top, bottom) in zip(fpr.DATASETS, axes.T):
        top.set_title({'imdb': 'IMDb', 'wikipedia': 'Wikipedia'}[dataset], fontsize=10)
        result = results[dataset]
        trace = result['timeline']
        rr, = [p for p in trace if p['method'] == RR]
        cnn, = [p for p in trace if p['method'] == CNN]
        hybrid, = [p for p in trace if p['method'] == HYBRID]
        incumbents = [p for p in trace if p['method'] == MIP]
        final = incumbents[-1]
        unfiltered = np.mean(result['unfiltered_ms'])
        for ax, value in ((top, lambda point: 100 * point['unseen']),
                          (bottom, lambda point: np.mean(point['latency_ms']) / unfiltered)):
            ax.axhline(value(rr), color='.35', linestyle='--', linewidth=1, label=RR)
            ax.plot([p['seconds'] for p in incumbents], [value(p) for p in incumbents],
                    color='#0072b2', marker='o', markersize=2.5, linewidth=1, label=MIP)
            ax.plot([cnn['seconds'], right_edge], [value(cnn)] * 2, color='#007f60',
                    linestyle=':', linewidth=1.3, label=CNN)
            ax.plot([final['seconds'], hybrid['seconds']], [value(final), value(hybrid)],
                    color='#b22222', marker='D', markevery=[1], markersize=4, linewidth=1, label=HYBRID)
            ax.grid(axis='y', alpha=.22)
            ax.tick_params(labelsize=8)
        bottom.set(xlabel='Optimization time (s)', xticks=[0, 100, 200, 300])
        bottom.xaxis.label.set_size(8)
    axes[1, 0].set_xlim(-4, right_edge)
    axes[0, 0].set_ylabel('Unseen FPR (%)', fontsize=8)
    axes[1, 0].set_ylabel('Latency / unfiltered', fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncols=4,
               columnspacing=1.2, fontsize=8, frameon=False)
    fig.savefig(path)
    plt.close(fig)
