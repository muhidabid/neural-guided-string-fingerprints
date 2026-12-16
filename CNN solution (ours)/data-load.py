import argparse
import subprocess
import sys
import re
import os
import utils

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', choices=('imdb', 'wikipedia'), default='imdb')
parser.add_argument('--limit', type=int, help='Wikipedia prefix size')
parser.add_argument('--title-only', action='store_true', help='Load only IMDb title.csv into a new database')
args = parser.parse_args()
if args.dataset == 'wikipedia':
  if args.title_only:
    parser.error('--title-only is only supported for IMDb')
  command = [sys.executable, 'wikipedia-preprocess.py']
  if args.limit is not None:
    command.extend(['--limit', str(args.limit)])
  subprocess.run(command, check=True)
  raise SystemExit
if args.limit is not None:
  parser.error('--limit is only supported for Wikipedia')

DATA_DIR = 'metadata/imdb/'
SCHEMA_FILE = os.path.join(DATA_DIR, 'schema.sql')
LOADER_FILE = os.path.join(DATA_DIR, 'load.sql')

# The data name.
data_name = os.path.basename(os.path.normpath(DATA_DIR))
print(f'data_name={data_name}')

# The database file.
if not os.path.isdir('dbs'):
  os.mkdir('dbs')
DB_FILE = f'dbs/{data_name}.duckdb'

if args.title_only:
  if os.path.exists(DB_FILE):
    parser.error(f'{DB_FILE} already exists')
  if not os.path.isfile('data/imdb/title.csv'):
    parser.error('Extract data/imdb/title.csv before loading IMDb')
  create = re.search(r'CREATE TABLE title\s*\(.*?\);', open(SCHEMA_FILE).read(), re.S).group()
  copy = next(line for line in open(LOADER_FILE) if line.startswith('copy title '))
  with utils.open_duckdb(db_path=DB_FILE, read_only=False, num_threads=1) as con:
    con.execute('BEGIN')
    con.execute(create)
    con.execute(copy)
    con.execute('COMMIT')
  raise SystemExit

# Remove the existing database file if it exists (just to be sure we don't use old stuff).
if os.path.isfile(DB_FILE):
  os.remove(DB_FILE)

con = utils.open_duckdb(db_path=DB_FILE, read_only=False, num_threads=os.cpu_count())

create_stmts = open(SCHEMA_FILE, 'r').read()

# Gather the stmts.
table_names = re.findall(r'CREATE TABLE\s+(\w+)', create_stmts, re.IGNORECASE)
drop_tables = '\n'.join([f'DROP TABLE IF EXISTS {table};' for table in table_names])
load_stmts = open(LOADER_FILE, 'r').read()

# And run.
import time
start_time = time.time_ns()
con.execute(drop_tables)
con.execute(create_stmts)

for command in load_stmts.split(';'):
  command = command.strip()
  if command:
    print(f'command={command}')
    con.execute(command)
end_time = time.time_ns()

print(con.execute("SHOW TABLES").fetchall())
con.close()


