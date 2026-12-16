import json
import os
import sys
import time
from pathlib import Path

import common
import config_analyzer
import nutella
import pandas as pd
pd.options.future.infer_string = False

bits, kind, db_path, output_dir = sys.argv[1:]
index_by_bits = {'4': '4', '8': '5', '16': '6'}
config_path = f'results/wikipedia-title/results_config_wikipedia-title_{index_by_bits[bits]}-words-wikipedia-title-block-0-wikipedia-title-queries.json'
analyzer = config_analyzer.ConfigAnalyzer('wikipedia', 'title', config_path)
train_words, train_queries, all_words, test_queries = analyzer.get_data()
entries = analyzer.config['intermediate_solutions_time_partition']
if kind == 'naive':
    partition = nutella.revert_byte_mapping(nutella.fetch_byte_mapping(None, None, num_bins=int(bits)))
    index = timestamp = solution_value = None
else:
    index = len(entries) - 1
    ts, partition, solution_value = entries[-1]
    timestamp = ts + analyzer.config['timing']['time_compute_data'] + analyzer.config['timing']['time_building_model']

original = nutella.run_with_duckdb
count = 0
def progress(*args, **kwargs):
    global count
    result = original(*args, **kwargs)
    count += 1
    if count % 20 == 0:
        print(f'PROGRESS queries_completed={count} elapsed_s={time.monotonic() - started:.1f}', flush=True)
    return result
nutella.run_with_duckdb = progress

started = time.monotonic()
print(f'START bits={bits} kind={kind} db={db_path} train_words={len(train_words)} all_words={len(all_words)} train_queries={len(train_queries)} test_queries={len(test_queries)}', flush=True)
result = common.compute_fpr_for_entry(index, len(entries), 'wikipedia', 'title', timestamp, partition, solution_value, train_words, train_queries, all_words, test_queries, generalization=True, table_generalization=True, verbose=True, db_path=db_path)
record = {'bits': int(bits), 'kind': kind, 'database': db_path, 'config': config_path, 'train_words': len(train_words), 'all_words': len(all_words), 'train_queries': len(train_queries), 'test_queries': len(test_queries), 'elapsed_seconds': time.monotonic() - started, 'result': result}
output = Path(output_dir) / f'{Path(db_path).stem}-{bits}-{kind}.json'
with output.open('w') as f:
    json.dump(record, f, indent=2, default=lambda obj: obj.item())
    f.write('\n')
print(f'DONE {output} elapsed_s={record["elapsed_seconds"]:.1f} result={result}', flush=True)
