#!/usr/bin/env python3
"""Run the paper's complete experiment, or render it from its saved measurements."""
import argparse
import csv
from hashlib import file_digest
from importlib import import_module, metadata
from itertools import product
import json
import math
import os
from pathlib import Path
import platform
from statistics import fmean
import subprocess

import duckdb
import numpy as np
import torch

from fpr_cnn import train_infix_bins

timeline = import_module('paper-timeline')
fpr = timeline.fpr
solve_workload = import_module('paper-mip').solve_workload
ROOT = Path(__file__).resolve().parent
RR, MIP, CNN, HYBRID = timeline.METHODS
WIDTHS = fpr.BITS
SEEDS = (0, 1, 2)
LABELS = {'imdb': 'IMDb', 'wikipedia': 'Wikipedia'}
ROW_COUNTS = {'imdb': 2_373_237, 'wikipedia': 17_801_740}
TABLES = {16: ('tab:neural-results', 'results-original-timeline.pdf'),
          4: ('tab:fpr-four', 'results-4bit-timeline.pdf'),
          8: ('tab:fpr-eight', 'results-8bit-timeline.pdf')}
METRICS = ('seen', 'unseen', 'combined')
FPR_COLS = tuple(f'{name}_fpr' for name in METRICS)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def database(dataset):
    return ROOT / 'dbs' / f'{dataset}.duckdb'


def connect(dataset):
    return duckdb.connect(str(database(dataset)), read_only=True, config={'threads': 1})


def make_plan():
    plan = read_json(ROOT / 'results/paper-experiment/workload.json')
    for dataset, spec in plan['datasets'].items():
        with database(dataset).open('rb') as stream:
            spec['database_sha256'] = file_digest(stream, 'sha256').hexdigest()
    return plan


def machine():
    info = subprocess.check_output(['lscpu', '--json'], text=True, env={**os.environ, 'LC_ALL': 'C'})
    cpu = {item['field'].rstrip(':'): item['data'] for item in json.loads(info)['lscpu']}
    sockets = int(cpu['Socket(s)'])
    return {'cpu_model': cpu['Model name'], 'architecture': platform.machine(), 'sockets': sockets,
            'physical_cores': sockets * int(cpu['Core(s) per socket']), 'logical_cpus': int(cpu['CPU(s)']),
            'threads_per_core': int(cpu['Thread(s) per core']), 'cpu_affinity': sorted(os.sched_getaffinity(0)),
            'ram_bytes': os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE'),
            'os': platform.freedesktop_os_release()['PRETTY_NAME'], 'kernel': platform.release(),
            'python': platform.python_version(),
            'packages': {p: metadata.version(p) for p in ('gurobipy', 'torch', 'duckdb', 'numpy', 'pandas', 'matplotlib')}}


def freeze(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f'{path.name} changed; use a new output directory')
    else:
        save_json(path, value)


def fit_case(path, dataset, bits, seed, spec, cnn):
    if path.exists():
        return read_json(path)
    label = f'{dataset} {bits}-bit split {seed}'
    split = spec['splits'][str(seed)]
    config = spec['configurations'][str(bits)]
    mip = solve_workload({'configuration': config, **split}, label)
    if not math.isfinite(mip['gap']):
        mip['gap'] = None
    initial = timeline.mapping(mip['partition'])
    variants = {}
    for method, start in ((CNN, None), (HYBRID, initial)):
        fit = train_infix_bins(split['words_in_optimization'], split['patterns_in_optimization'], timeline.ALPHABET,
                               bits, start, steps=cnn['steps'], seed=cnn['seed'], beta=cnn['beta'])
        variants[method] = fit._asdict()
    record = {'dataset': dataset, 'bits': bits, 'sampling_seed': seed, 'mip': mip, 'cnn': variants}
    save_json(path, record)
    print(f'Fitted {label}: {mip["status"]}, {mip["trace"]["solver_seconds"]:.2f} s', flush=True)
    return record


def measure_path(root, dataset, bits):
    return root / 'measurements' / f'{dataset}-{bits}bit.json'


def run(output):
    plan = make_plan()
    hardware = machine()
    if len(hardware['cpu_affinity']) < plan['mip']['threads']:
        raise ValueError('The paper protocol requires four available CPUs')
    freeze(output / 'workload.json', plan)
    freeze(output / 'machine.json', hardware)
    torch.set_num_threads(plan['cnn']['threads'])
    torch.set_num_interop_threads(plan['cnn']['threads'])
    (output / 'fits').mkdir(exist_ok=True)
    (output / 'measurements').mkdir(exist_ok=True)
    datasets = plan['datasets']
    fits = {}
    for dataset, bits, seed in product(datasets, WIDTHS, SEEDS):
        path = output / 'fits' / f'{dataset}-{bits}bit-s{seed}.json'
        fits[dataset, bits, str(seed)] = fit_case(path, dataset, bits, seed, datasets[dataset], plan['cnn'])
    for dataset, spec in datasets.items():
        pending = [bits for bits in WIDTHS if not measure_path(output, dataset, bits).exists()]
        if not pending:
            continue
        print(f'Preparing full-table scores for {dataset}', flush=True)
        with connect(dataset) as con:
            prepared = timeline.prepare_table(con, dataset, spec['queries'])
            if prepared[0] != ROW_COUNTS[dataset]:
                raise ValueError(f'Unexpected row count for {dataset}: {prepared[0]}')
            for bits in pending:
                variants = {str(seed): fits[dataset, bits, str(seed)] for seed in SEEDS}
                result = timeline.measure(con, dataset, bits, spec, variants, prepared,
                                          plan['timeline']['solver_checkpoints_s'])
                save_json(measure_path(output, dataset, bits), result)
            del prepared


def csv_out(path, columns, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(columns)
        writer.writerows(rows)


def average(methods):
    return {**{metric: fmean(m[metric] for m in methods) for metric in METRICS},
            **{name: (fmean(deltas), min(deltas), max(deltas)) if (deltas := [m[name][0] for m in methods if m[name]])
               else (None, None, None) for name in ('vs_mip', 'vs_rr')}}


def latex_rows(averages, bits):
    blocks = []
    for dataset, name in LABELS.items():
        methods = [averages[bits, dataset, method] for method in timeline.METHODS]
        best = [min(m[metric] for m in methods) for metric in METRICS]
        lines = []
        for method, m in zip(timeline.METHODS, methods):
            scores = []
            for metric, minimum in zip(METRICS, best):
                text = f'{100 * m[metric]:.2f}'
                scores.append(r'\textbf{' + text + '}' if m[metric] == minimum else text)
            delta, low, high = m['vs_rr']
            contrast = (r'\textemdash' if method == RR
                        else f'${100 * delta:+.2f}$ [${100 * low:+.2f}$, ${100 * high:+.2f}$]')
            label = r'MIP (300\,s cap)' if method == MIP else method
            lines.append(' & '.join((name, label, *scores[:2], contrast, scores[2])) + r' \\')
            name = ''
        blocks.append('\n'.join(lines))
    return '\n\\addlinespace\n'.join(blocks) + '\n'


def render(output, source):
    results = {(bits, dataset): read_json(measure_path(source, dataset, bits))
               for bits, dataset in product(WIDTHS, LABELS)}
    averages = {}
    per_split, latency = [], []
    for (bits, dataset), result in results.items():
        if result.get('fpr_aggregation') != timeline.FPR_AGGREGATION:
            raise ValueError(f'{measure_path(source, dataset, bits)} does not contain pooled FPR measurements')
        splits = result['splits']
        raw_ms = fmean(result['unfiltered_ms'])
        # The last occurrence of each method is its endpoint, not an earlier incumbent.
        endpoints = {p['method']: np.array(p['latency_ms']) for p in result['timeline']}
        latency.append((bits, dataset, 'Unfiltered', raw_ms, 1., *([None] * 6)))
        for method in timeline.METHODS:
            values = [splits[str(seed)][method] for seed in SEEDS]
            for seed, row in zip(SEEDS, values):
                per_split.append((bits, dataset, seed, method, result['rows'], *(row[k] for k in METRICS),
                                  *(row['vs_mip'] or (None,) * 3), *(row['vs_rr'] or (None,) * 3)))
            averages[bits, dataset, method] = average(values)
            timed = endpoints[method]
            latency.append((bits, dataset, method, timed.mean(), timed.mean() / raw_ms,
                            *(fpr.paired_interval(timed - endpoints[MIP]) if method != MIP else (None,) * 3),
                            *(fpr.paired_interval(timed - endpoints[RR]) if method != RR else (None,) * 3)))
    contrasts = ('delta_vs_mip', 'ci95_low_vs_mip', 'ci95_high_vs_mip', 'delta_vs_rr', 'ci95_low_vs_rr', 'ci95_high_vs_rr')
    csv_out(output / 'fpr.csv', ('bits', 'dataset', 'sampling_seed', 'method', 'rows', *FPR_COLS,
                                *(f'unseen_{c}' for c in contrasts)), per_split)
    csv_out(output / 'fpr-average.csv', ('bits', 'dataset', 'method', *FPR_COLS,
                                        *(f'{stat}_unseen_delta_{baseline}' for baseline in ('vs_mip', 'vs_rr')
                                          for stat in ('mean', 'min', 'max'))),
            ((*case, *(row[k] for k in METRICS), *row['vs_mip'], *row['vs_rr']) for case, row in averages.items()))
    csv_out(output / 'latency.csv', ('bits', 'dataset', 'method', 'mean_ms', 'normalized_latency', *contrasts), latency)
    right_edge = max(315, 1.03 * max(r['timeline'][-1]['seconds'] for r in results.values()))
    template = ROOT / 'paper' / 'tables-and-figures.tex'
    tex = template.read_text(encoding='utf-8')
    for bits, (label, figure) in TABLES.items():
        start = tex.index('\\midrule\n', tex.index(r'\label{' + label + '}')) + len('\\midrule\n')
        end = tex.index(r'\bottomrule', start)
        tex = tex[:start] + latex_rows(averages, bits) + tex[end:]
        timeline.plot(output / figure, {d: results[bits, d] for d in LABELS}, right_edge)
    (output / template.name).write_text(tex, encoding='utf-8')
    print(f'Wrote paper tables, figures, and CSVs to {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--replay', type=Path, help='Render from an existing run, without training or querying')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.replay is None:
        run(args.output)
    render(args.output, args.replay if args.replay is not None else args.output)


if __name__ == '__main__':
    main()
