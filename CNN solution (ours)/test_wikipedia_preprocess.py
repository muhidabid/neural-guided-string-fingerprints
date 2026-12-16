"""Small, isolated check of Wikipedia preprocessing and prefix ordering."""
import gzip
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import duckdb

script = Path(__file__).with_name('wikipedia-preprocess.py').resolve()
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    data = root / 'data/wikipedia'
    data.mkdir(parents=True)
    rows = ['A_title', ' a ', 'A_title', '"quoted"', 'x|y', 'École', 'bad\tword', '']
    with gzip.open(data / 'enwiki-latest-all-titles-in-ns0.gz', 'wt', encoding='utf-8') as out:
        out.write('page_title\n' + '\n'.join(rows) + '\n')
    subprocess.run([sys.executable, str(script), '--limit', '3'], cwd=root, check=True)
    expected = ['A title', ' a ', 'A title', '"quoted"', 'x|y']
    random.Random(42).shuffle(expected)
    con = duckdb.connect(str(root / 'dbs/wikipedia-3.duckdb'), read_only=True)
    assert [row[0] for row in con.execute('SELECT title FROM wikipedia ORDER BY rowid').fetchall()] == expected[:3]
    con.close()
    stats = json.loads((data / 'statistics.json').read_text())
    assert stats['original_rows'] == len(rows) and stats['filtered_rows'] == len(expected)
    assert stats['total_raw_title_bytes'] == sum(map(len, expected))
