#!/usr/bin/env python3
"""Rerun the original MIP on the paper's frozen training workloads."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import gurobipy

ROOT = Path(__file__).resolve().parent
OPTIMIZER = ROOT / 'optimizer'


def solve_workload(frozen, threads, label, *, keep_trace=False):
    if threads != 1:
        raise ValueError('Paper MIP experiments require one solver thread')
    config = {**frozen['configuration'], 'gurobi_parameter': {**frozen['configuration']['gurobi_parameter'],
                                                             'threads': threads}}
    with TemporaryDirectory(prefix='paper-mip-') as temp:
        work = Path(temp)
        for kind, field in [('words', 'words_in_optimization'), ('patterns', 'patterns_in_optimization')]:
            path = work / f'{kind}.txt'
            path.write_text('\n'.join(frozen[field]) + '\n', encoding='utf-8')
            config[f'file_path_{kind}'] = str(path)
            config[f'subset_{kind[:-1]}_selection_method'] = None
        config['store_dir_results'] = config['store_dir_logfiles'] = str(work)
        config_path = work / 'config.json'
        config_path.write_text(json.dumps(config), encoding='utf-8')
        log = work / 'stdout.log'
        print(f'Solving {label} MIP', flush=True)
        with log.open('w') as stream:
            proc = subprocess.run([sys.executable, str(OPTIMIZER / 'run_string_fingerprint_optimization.py'),
                                   '-config', str(config_path)], cwd=OPTIMIZER,
                                  stdout=stream, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f'{label} MIP failed:\n' + '\n'.join(log.read_text().splitlines()[-12:]))
        result_path, = work.glob('results_config-*.json')
        result = json.loads(result_path.read_text(encoding='utf-8'))
        if any(result[key] != frozen[key] for key in ('words_in_optimization', 'patterns_in_optimization')):
            raise ValueError(f'Optimizer changed the training workload: {label}')
        incumbents = result['intermediate_solutions_time_partition']
        time_point, partition, objective = incumbents[-1]
        if objective != result['optimal_objective_value']:
            raise ValueError(f'Final incumbent does not match the solver objective: {result_path}')
        params = result['configuration']['gurobi_parameter']
        if params != config['gurobi_parameter']:
            raise ValueError(f'Optimizer changed solver settings: {label}')
        record = {
            'gurobi_version': '.'.join(map(str, gurobipy.gurobi.version())),
            'threads': params['threads'],
            'time_limit_seconds': params['timelimit'],
            'status': result['gurobi_status'],
            'objective': objective,
            'gap': result['final_optimality_gap'],
            'incumbent_seconds': time_point,
            'partition': partition,
        }
        if keep_trace:
            timing = result['timing']
            record['trace'] = {
                'setup_seconds': timing['time_compute_data'] + timing['time_building_model'],
                'solver_seconds': timing['gurobi_solution_time'],
                'incumbents': incumbents,
            }
        print(f'{label}: objective={objective:g}, gap={record["gap"]:.2%}', flush=True)
        return record


def solve(dataset, bits, source, output_dir, threads):
    frozen = json.loads(source.read_text(encoding='utf-8'))
    record = solve_workload(frozen, threads, f'{dataset} {bits}-bit', keep_trace=True)
    path = output_dir / f'{dataset}-{bits}.json'
    path.write_text(json.dumps({'source': source.relative_to(ROOT).as_posix(), **record}, indent=2) + '\n',
                    encoding='utf-8')


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--threads', type=positive_int, choices=(1,), default=1, help='Gurobi threads per solve (default: 1)')
    parser.add_argument('--jobs', type=positive_int, choices=(1,), default=1, help='concurrent solver processes (default: 1)')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    for dataset, name, start in [('imdb', 'title-title', 0), ('wikipedia', 'wikipedia-title', 4)]:
        for idx, bits in enumerate((4, 8, 16), start):
            source = ROOT / 'results' / name / f'results_config_{name}_{idx}-words-{name}-block-0-{name}-queries.json'
            path = args.output_dir / f'{dataset}-{bits}.json'
            if path.exists():
                cached = json.loads(path.read_text(encoding='utf-8'))
                if (Path(cached['source']) != source.relative_to(ROOT) or cached['threads'] != 1
                        or cached['time_limit_seconds'] != 300):
                    raise ValueError(f'Incompatible cached MIP result in {path}')
            else:
                cases.append((dataset, bits, source))
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        for future in [executor.submit(solve, *case, args.output_dir, args.threads) for case in cases]:
            future.result()


if __name__ == '__main__':
    main()
