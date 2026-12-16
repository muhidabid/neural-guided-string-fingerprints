import argparse
import os
import utils
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', choices=('imdb', 'wikipedia'), default='imdb')
WORDS_DIR = 'words'
QUERIES_DIR = 'queries/meta-job'
N_GRAM_MAX = 10
TOP_K = 10

os.makedirs(QUERIES_DIR, exist_ok=True)

def read_block_lines(tn, cn, i, preserve_spaces=False):
  path = f'{WORDS_DIR}/{tn}-{cn}-block-{i}.txt'
  if not os.path.exists(path):
    return []
  with open(path, 'r', encoding='utf-8') as f:
    if preserve_spaces:
      return [line.rstrip('\n') for line in f if line.rstrip('\n')]
    return [line.strip() for line in f if line.strip()]

def get_all_block_ids(tn, cn):
  i = 0
  ids = []
  while os.path.exists(f'{WORDS_DIR}/{tn}-{cn}-block-{i}.txt'):
    ids.append(i)
    i += 1
  return ids

def compute_ngrams_from_block(args, counters=None, literal_safe=False):
  tn, cn, blk_id = args
  lines = read_block_lines(tn, cn, blk_id, preserve_spaces=literal_safe)
  local_counters = counters if counters is not None else {n: Counter() for n in range(1, N_GRAM_MAX + 1)}
  for text in lines:
    length = len(text)
    for i in range(length):
      for n in range(1, N_GRAM_MAX + 1):
        if i + n <= length:
          ngram = text[i:i+n]
          if literal_safe and ('%' in ngram or '_' in ngram or not ngram.strip()):
            continue
          local_counters[n][ngram] += 1
  return local_counters

def merge_counters(global_counters, local_counters):
  for n in range(1, N_GRAM_MAX + 1):
    global_counters[n].update(local_counters[n])

def debug(n, vs, msg):
  print(f'==== {n}::{msg} ====')
  print(vs)

def get_top_bands(n, counter, top_k, deterministic=False):
  items = sorted(counter.items(), key=lambda item: (-item[1], item[0])) if deterministic else counter.most_common()
  total = len(items)
  if total == 0:
    return []

  one_third = total // 3
  high_band = items[:one_third]
  mid_band = items[one_third:2*one_third]
  low_band = items[2*one_third:]

  high = [item[0] for item in high_band[:top_k]]
  mid = [item[0] for item in mid_band[:top_k]]
  low = [item[0] for item in low_band[:top_k]]

  debug(n, high, 'high')
  debug(n, mid, 'mid')
  debug(n, low, 'low')
  return high + mid + low

if __name__ == '__main__':
  args = parser.parse_args()
  for tn, cn in utils.load_dataset_string_cols(args.dataset):
    print(f"Processing {tn}.{cn}...")

    ngram_counters = {n: Counter() for n in range(1, N_GRAM_MAX + 1)}
    block_ids = get_all_block_ids(tn, cn)
    tasks = [(tn, cn, blk_id) for blk_id in block_ids]

    if args.dataset == 'wikipedia':
      # Accumulate directly to avoid holding one large counter per worker.
      for task in tasks:
        compute_ngrams_from_block(task, ngram_counters, literal_safe=True)
    else:
      with ProcessPoolExecutor() as executor:
        futures = [executor.submit(compute_ngrams_from_block, task) for task in tasks]

        for future in as_completed(futures):
          result = future.result()
          merge_counters(ngram_counters, result)

    total_count = sum(len(ngram_counters[n]) for n in range(1, N_GRAM_MAX + 1))
    if not total_count:
      continue

    queries = []
    for n in range(1, N_GRAM_MAX + 1):
      top_patterns = get_top_bands(n, ngram_counters[n], TOP_K, deterministic=args.dataset == 'wikipedia')
      queries.extend(top_patterns)

    queries = list(filter(lambda x: x.strip(), queries))

    with open(f"{QUERIES_DIR}/{tn}-{cn}-queries.txt", 'w', encoding='utf-8') as f:
      f.write('\n'.join(queries))

  print("✅ Parallelized query generation complete.")