"""Run the original MIP on a frozen training workload."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import gurobipy

ROOT = Path(__file__).resolve().parent
OPTIMIZER = ROOT / 'optimizer'


def solve_workload(frozen, label):
    config = dict(frozen['configuration'])
    threads = config['gurobi_parameter']['threads']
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
        record = {
            'gurobi_version': '.'.join(map(str, gurobipy.gurobi.version())),
            'threads': threads,
            'seed': config['gurobi_parameter'].get('seed', 0),
            'time_limit_seconds': config['gurobi_parameter']['timelimit'],
            'status': result['gurobi_status'],
            'objective': objective,
            'gap': result['final_optimality_gap'],
            'incumbent_seconds': time_point,
            'partition': partition,
        }
        timing = result['timing']
        record['trace'] = {
            'setup_seconds': timing['time_compute_data'] + timing['time_building_model'],
            'solver_seconds': timing['gurobi_solution_time'],
            'incumbents': incumbents,
        }
        print(f'{label}: objective={objective:g}, gap={record["gap"]:.2%}', flush=True)
        return record
