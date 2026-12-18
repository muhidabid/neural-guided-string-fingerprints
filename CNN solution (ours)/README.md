# Reproduce the paper’s tables and figures

1. From `og-string-fingerprints/` on Linux x86-64 with Python 3.12 and TeX Live:

   ```sh
   python3.12 -m venv .venv
   . .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

2. Rebuild the three tables and timeline figures from the saved split scores and timings. No dataset downloads or Gurobi license are needed.

   ```sh
   python paper-width-samples.py reproduced --replay-paper
   ```

3. Compile the standalone `reproduced/tables-and-figures.pdf`:

   ```sh
   cd reproduced
   pdflatex -interaction=nonstopmode -halt-on-error tables-and-figures.tex
   pdflatex -interaction=nonstopmode -halt-on-error tables-and-figures.tex
   ```

The three-split tables use saved single-thread MIP endpoints. The 4- and 8-bit figures use
separate single-thread seed-0 traces. Missing latency points in those figures require measurements
on the original timing host. On that host, run the following commands serially with the verified
datasets and no other benchmark jobs running:

```sh
python paper-timeline.py results/paper-timeline-4bit --archived-bits 4 --complete-latency-on-original-host
python paper-timeline.py results/paper-timeline-8bit --archived-bits 8 --single-pass-latency wikipedia --complete-latency-on-original-host
python paper-width-samples.py reproduced --replay-paper
```

The raw optimizer archives under `results/title-title` and `results/wikipedia-title`, their
historical comparisons under `results/nn-comparison` and `results/wikipedia-fpr`, and the legacy
`paper/results-timeline.pdf` are retained for provenance. The paper reproduction uses the
single-thread results and figures described above.

Blank FPR cells in the auxiliary `results/paper-fpr-rerun` CSVs mark historical partitions
whose archived scores could not be reproduced. The three-split tables and timelines use
separately verified scores.
