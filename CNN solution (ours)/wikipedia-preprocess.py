#!/usr/bin/env python3
"""Download, filter and shuffle Wikipedia titles into DuckDB databases.

Run from the repository root. Use --limit N to create only the N-title prefix.
"""
import argparse
import datetime as dt
import email.utils
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import tempfile
from urllib.request import urlopen

import duckdb

URL = 'https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-all-titles-in-ns0.gz'
DATA = Path('data/wikipedia')
DUMP = DATA / 'enwiki-latest-all-titles-in-ns0.gz'
SOURCE_METADATA = DATA / 'source.json'
SEED = 42
PREFIX_SIZE = 2_370_000


def download(url):
    if DUMP.exists():
        return
    DATA.mkdir(parents=True, exist_ok=True)
    part = DUMP.with_suffix('.gz.part')
    try:
        with urlopen(url) as response, part.open('wb') as output:
            modified = response.headers.get('Last-Modified')
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        with part.open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
        part.replace(DUMP)
        SOURCE_METADATA.write_text(json.dumps({'url': url, 'last_modified': modified, 'sha256': digest}, indent=2) + '\n')
    finally:
        part.unlink(missing_ok=True)


def create_database(path, titles_file, count):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.duckdb.tmp')
    if temporary.exists():
        raise FileExistsError(f'Remove stale temporary database {temporary} before retrying')
    try:
        con = duckdb.connect(str(temporary))
        try:
            con.execute('SET threads = 1')
            con.execute('CREATE TABLE wikipedia (title VARCHAR)')
            con.execute("""
                INSERT INTO wikipedia
                SELECT title FROM read_csv(?, delim='\x1f', header=false,
                    columns={'title': 'VARCHAR'}, quote='', escape='',
                    nullstr='\x01', parallel=false)
                LIMIT ?
            """, [str(titles_file), count])
        finally:
            con.close()
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
        Path(str(temporary) + '.wal').unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, help='Create only this prefix database')
    parser.add_argument('--url', default=URL, help='Dump URL; use a dated URL to reproduce a specific snapshot')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    if duckdb.__version__ != '1.3.0':
        raise RuntimeError(f'DuckDB 1.3.0 required, found {duckdb.__version__}')
    download(args.url)
    with DUMP.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    metadata = json.loads(SOURCE_METADATA.read_text()) if SOURCE_METADATA.exists() else {}
    if metadata.get('sha256') != digest:
        metadata = {}
    modified = metadata.get('last_modified')
    dump_date = email.utils.parsedate_to_datetime(modified).astimezone(dt.timezone.utc).isoformat() if modified else None
    source_url = metadata.get('url')
    snapshot = re.search(r'/enwiki/(\d{8})/', source_url or '')
    snapshot_date = metadata.get('snapshot_date') or (dt.datetime.strptime(snapshot[1], '%Y%m%d').date().isoformat() if snapshot else None)

    titles = []
    original_rows = decompressed_bytes = original_title_bytes = total_title_bytes = 0
    with gzip.open(DUMP, 'rb') as source:
        for index, line in enumerate(source):
            decompressed_bytes += len(line)
            raw = line.removesuffix(b'\n')
            if index == 0 and raw in (b'page_title', b'page_title\r'):
                continue
            original_rows += 1
            original_title_bytes += len(raw)
            title = raw.decode('utf-8').replace('_', ' ')
            if title and title.isascii() and title.isprintable():
                titles.append(title)
                total_title_bytes += len(title)
    if args.limit is not None and args.limit > len(titles):
        parser.error(f'--limit exceeds the {len(titles)} filtered titles')
    random.Random(SEED).shuffle(titles)
    stats = {
        'source_url': source_url, 'snapshot_date': snapshot_date,
        'source_last_modified_utc': dump_date, 'sha256': digest,
        'compressed_bytes': DUMP.stat().st_size, 'decompressed_bytes': decompressed_bytes,
        'original_rows': original_rows, 'original_title_bytes': original_title_bytes,
        'filtered_rows': len(titles), 'total_raw_title_bytes': total_title_bytes,
        'average_title_length': total_title_bytes / len(titles) if titles else 0,
        'shuffle_seed': SEED, 'python_version': sys.version.split()[0],
        'duckdb_version': duckdb.__version__,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n', dir=DATA, delete=False) as output:
        title_file = Path(output.name)
        try:
            output.writelines(title + '\n' for title in titles)
        except BaseException:
            title_file.unlink(missing_ok=True)
            raise
    count = len(titles)
    del titles
    try:
        if args.limit is None:
            create_database(Path('dbs/wikipedia.duckdb'), title_file, count)
            if count >= PREFIX_SIZE:
                create_database(Path(f'dbs/wikipedia-{PREFIX_SIZE}.duckdb'), title_file, PREFIX_SIZE)
        else:
            create_database(Path(f'dbs/wikipedia-{args.limit}.duckdb'), title_file, args.limit)
    finally:
        title_file.unlink(missing_ok=True)
    (DATA / 'statistics.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
