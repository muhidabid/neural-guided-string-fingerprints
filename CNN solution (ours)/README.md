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