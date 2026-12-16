# Wikipedia benchmark

Run from this directory. DuckDB 1.3.0 and the original optimizer dependencies, including Gurobi 12.0.1 and a valid license, are required. The optimizer environment files are in `optimizer/`.

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install gurobipy==12.0.1
.venv/bin/python wikipedia-preprocess.py --url https://dumps.wikimedia.org/enwiki/20261101/enwiki-20261101-all-titles-in-ns0.gz
.venv/bin/python data-gen.py --dataset wikipedia
.venv/bin/python query-gen.py --dataset wikipedia
cd optimizer
for i in 4 5 6; do
  ../.venv/bin/python run_string_fingerprint_optimization.py -config "instance-configurations/wikipedia-title/config_wikipedia-title_${i}.json"
done
cd ..
.venv/bin/python run-fpr.py --table wikipedia --column title
.venv/bin/python run-speedup.py results/wikipedia-title 0
./run-prepared.sh ~/.duckdb/cli/1.3.0/duckdb ./prepared-queries/wikipedia-title
```

Install the optimizer dependencies into the same environment before running the optimizer. `run-prepared.sh` requests sudo to clear filesystem caches; it must not be run as root. To use the 2,370,000-row prefix, append `--db-path dbs/wikipedia-2370000.duckdb` to `run-fpr.py` and `run-speedup.py`. Save or move prepared outputs and FPR caches between sizes: both sizes use the same output paths. Both databases use the same shuffled prefix, blocks, queries and partitions.

The 2.37-million-title prefix approximately matches the IMDb experiment's size; the full dataset tests the same workload and partitions at Wikipedia scale. IMDb and Wikipedia still differ in title distributions and generated queries.

The download URL points to the latest dump and therefore changes. To reproduce the snapshot used here, download [the 2026-11-01 dump](https://dumps.wikimedia.org/enwiki/20261101/enwiki-20261101-all-titles-in-ns0.gz) to `data/wikipedia/enwiki-latest-all-titles-in-ns0.gz` before running the preprocessing script. Its SHA-256 is `045c5561399d3947e02eb014f6f8889498681b3a949ba2c66248efaa1c2ace46`. The script stores source metadata and statistics under `data/wikipedia/`. An existing dump without source metadata has an unknown HTTP modification date.

The snapshot has 19,359,924 original rows and 17,801,740 printable-ASCII rows. Compressed and decompressed sizes are 109,836,374 and 425,559,877 bytes; retained titles total 366,489,469 bytes, averaging 20.5873 bytes. The full database is 249,835,520 bytes and the prefix database is 33,304,576 bytes. The dump's HTTP Last-Modified date was 2026-11-08; its snapshot date is 2026-11-01.

Preparation copies a database for each workload and intermediate solution, with optimized solutions prepared concurrently. Budget at least the number of copies times the database size, plus fingerprint columns, temporary databases, query files and memory per worker; 7.4 GB free on the original machine is not enough to assume a full preparation will fit. Gurobi looks for `gurobi.lic` in the user's home directory, or uses `GRB_LICENSE_FILE` if set. The 4-, 8-, and 16-bit partitions were generated with the 300-second limit. Speedup evaluation has not yet been run. No IMDb partitions are substituted.

## Full-table FPR results

FPR is the fraction of negative row/query pairs that pass the fingerprint filter; lower is better. Wikipedia uses 50 training titles and 20 seen queries, with 280 held-out queries. Both Wikipedia sizes use the same workload and final optimized partitions. IMDb values are from the upstream cached results and use its own data and queries.

| Dataset | Bits | Partition | Seen FPR | Unseen FPR |
|---|---:|---|---:|---:|
| IMDb | 4 | Round robin | 87.57% | 88.78% |
| IMDb | 4 | Optimized | 34.48% | 50.59% |
| IMDb | 8 | Round robin | 48.82% | 48.82% |
| IMDb | 8 | Optimized | 12.43% | 32.75% |
| IMDb | 16 | Round robin | 22.68% | 21.67% |
| IMDb | 16 | Optimized | 7.44% | 18.68% |
| Wikipedia, 2,370,000 titles | 4 | Round robin | 92.00% | 92.47% |
| Wikipedia, 2,370,000 titles | 4 | Optimized | 47.70% | 61.60% |
| Wikipedia, 2,370,000 titles | 8 | Round robin | 63.63% | 65.03% |
| Wikipedia, 2,370,000 titles | 8 | Optimized | 26.85% | 43.42% |
| Wikipedia, 2,370,000 titles | 16 | Round robin | 28.28% | 29.08% |
| Wikipedia, 2,370,000 titles | 16 | Optimized | 10.65% | 27.12% |
| Wikipedia, 17,801,740 titles | 4 | Round robin | 92.02% | 92.49% |
| Wikipedia, 17,801,740 titles | 4 | Optimized | 47.73% | 61.63% |
| Wikipedia, 17,801,740 titles | 8 | Round robin | 63.69% | 65.08% |
| Wikipedia, 17,801,740 titles | 8 | Optimized | 26.87% | 43.44% |
| Wikipedia, 17,801,740 titles | 16 | Round robin | 28.34% | 29.13% |
| Wikipedia, 17,801,740 titles | 16 | Optimized | 10.66% | 27.15% |

## Neural comparison and recorded evaluations

`results/nn-comparison/summary.csv` holds the optimized-vs-NN comparison for IMDb and both Wikipedia sizes. The NN starts from each final optimized partition and trains on the same 50 titles and 20 seen queries (`nn.py`, 300 steps, seed 7). Reproduce from this directory after the steps above:

```sh
.venv/bin/pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
mkdir -p data/imdb
curl -L https://event.cwi.nl/da/job/imdb.tgz -o data/imdb.tgz
tar -xzf data/imdb.tgz -C data/imdb title.csv
.venv/bin/python results/nn-comparison/driver.py prepare-imdb
.venv/bin/python results/nn-comparison/driver.py train
.venv/bin/python results/nn-comparison/driver.py evaluate
```

The recorded FPR runs used the serial driver, not `run-fpr.py` (which evaluates every intermediate solution concurrently). One run:

```sh
PYTHONPATH=. .venv/bin/python -u results/wikipedia-fpr/driver.py 16 optimized dbs/wikipedia.duckdb results/wikipedia-fpr
```

The paper additionally reports first-block (65,536-row) unseen FPR (`test-fpr`); the recorded runs cover the full-table series (`table-test-fpr`) only.
