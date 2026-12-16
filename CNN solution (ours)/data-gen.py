import argparse
import os
import utils

BLOCK_SIZE = 2**16
NUM_BLOCKS = 10

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', choices=('imdb', 'wikipedia'), default='imdb')
args = parser.parse_args()

# Paths
DB_FILE = f'dbs/{args.dataset}.duckdb'

# Open DuckDB
con = utils.open_duckdb(db_path=DB_FILE, read_only=True, num_threads=os.cpu_count())

# Wikipedia is already shuffled during preparation. Row IDs preserve insertion
# order, including duplicate titles; only complete blocks are written.
if args.dataset == 'wikipedia':
  os.makedirs('words', exist_ok=True)
  rows = con.execute(f'SELECT title FROM wikipedia ORDER BY rowid LIMIT {BLOCK_SIZE * NUM_BLOCKS}')
  for i in range(NUM_BLOCKS):
    block = rows.fetchmany(BLOCK_SIZE)
    if len(block) < BLOCK_SIZE:
      for stale in range(i, NUM_BLOCKS):
        path = f'words/wikipedia-title-block-{stale}.txt'
        if os.path.exists(path):
          os.remove(path)
      break
    with open(f'words/wikipedia-title-block-{i}.txt', 'w', encoding='utf-8') as f:
      f.write('\n'.join(row[0] for row in block))
  con.close()
  print("✅ Block extraction complete.")
  raise SystemExit

# For each table and column
for tn, cn in utils.load_dataset_string_cols(args.dataset):
  print(f'Processing {tn}.{cn}..')
  
  # Check how many rows are available
  total_rows = con.execute(f"SELECT COUNT(*) FROM {tn} where {cn} ~ '^[[:ascii:]]+$'").fetchone()[0]
  if total_rows < BLOCK_SIZE:
    print(f"=> Not enough rows ({total_rows}) in {tn}.{cn} for even one full block.")
    continue
  
  # Determine the max number of full blocks we can extract
  max_possible_blocks = total_rows // BLOCK_SIZE
  blocks_to_extract = min(NUM_BLOCKS, max_possible_blocks)

  for i in range(blocks_to_extract):
    offset = i * BLOCK_SIZE
    query = f"""
      SELECT {cn}
      FROM {tn}
      WHERE {cn} ~ '^[[:print:]\t\n\r\x0b\f]+$'
      LIMIT {BLOCK_SIZE} OFFSET {offset}
    """
    block = con.execute(query).fetchall()
    
    with open(f'words/{tn}-{cn}-block-{i}.txt', 'w') as f:
      f.writelines('\n'.join(row[0] for row in block if row[0] is not None))

con.close()
print("✅ Block extraction complete.")
