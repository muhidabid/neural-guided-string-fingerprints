# Reproduce the paper’s tables and figures

From this directory on Linux x86-64 with Python 3.12:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

## Replay the published run

Replay rebuilds the published CSVs, three tables, and three timeline figures from `results/paper-experiment/measurements/`. No data downloads or Gurobi license are needed. Compile the standalone PDF with TeX Live:

```sh
python paper-width-samples.py reproduced --replay results/paper-experiment
cd reproduced
pdflatex -interaction=nonstopmode -halt-on-error tables-and-figures.tex
pdflatex -interaction=nonstopmode -halt-on-error tables-and-figures.tex
```

## Rerun the experiment

Prepare the two full-table databases from the pinned snapshots below. Both checksum checks must pass.

```sh
mkdir -p data/imdb data/wikipedia
curl -fL https://event.cwi.nl/da/job/imdb.tgz -o data/imdb.tgz
tar -xzf data/imdb.tgz -C data/imdb title.csv
echo '663c5bc45f08440cd2e09d97f22768a82ea4f1f7a049e6b9dfc17fb7b34da0f4  data/imdb/title.csv' | sha256sum -c
python data-load.py --title-only

curl -fL https://dumps.wikimedia.org/enwiki/20261101/enwiki-20261101-all-titles-in-ns0.gz \
  -o data/wikipedia/enwiki-latest-all-titles-in-ns0.gz
echo '045c5561399d3947e02eb014f6f8889498681b3a949ba2c66248efaa1c2ace46  data/wikipedia/enwiki-latest-all-titles-in-ns0.gz' | sha256sum -c
python wikipedia-preprocess.py
```

With a valid Gurobi license (`~/gurobi.lic` or `GRB_LICENSE_FILE`) and four available CPUs, rerun the frozen workload:

```sh
python paper-width-samples.py rerun
```

`results/paper-experiment/workload.json` fixes the three splits, query workload, and solver configurations. MIP uses four threads and a 300-second cap, stopping early on optimality; CNN uses one thread and 300 steps. Timelines use split 0 and single-threaded DuckDB. Reusing the output directory resumes completed fits and measurements.

FPR follows the original paper: sum false positives and divide by the number of nonmatching title–query pairs in each query group and split. The tables average the three split FPRs equally. Paired 95% CIs resample the same queries for both methods and recompute the pooled FPR on each draw.

`machine.json` records hardware and software used for the published run. Both commands generate `fpr.csv` (per split with CIs), `fpr-average.csv` (three-split averages), and `latency.csv` (milliseconds and normalized latency). FPRs and their differences are fractions. Fresh fits and timings can differ; use replay for the exact published results.