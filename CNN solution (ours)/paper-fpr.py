"""Full-table title selection, pooled FPR, and paired bootstrap intervals."""
import math

import numpy as np

BITS = (4, 8, 16)
DATASETS = {'imdb': 'title', 'wikipedia': 'wikipedia'}


def select_words(con, dataset):
    table = DATASETS[dataset]
    con.execute(f"""
        CREATE TEMP TABLE words AS SELECT title AS word FROM {table}
        WHERE title ~ '^[\\x00-\\x7F]*$'
    """)
    return con.execute('SELECT count(*) FROM words').fetchone()[0]


def pooled_fpr(false_positives, negatives):
    """Fraction of nonmatching row/query pairs that pass the filter."""
    total = negatives.sum()
    return float(false_positives.sum() / total) if total else math.inf


BOOTSTRAP_RESAMPLES = 50_000
BOOTSTRAP_SEED = 42


def paired_interval(differences, *, negatives=None):
    """Paired percentile 95% CI for a mean, or pooled FPR from count differences."""
    if negatives is not None and not negatives.sum():
        return (math.nan,) * 3
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot = np.empty(BOOTSTRAP_RESAMPLES)
    for batch in boot.reshape(-1, 1000):
        indices = rng.integers(len(differences), size=(len(batch), len(differences)))
        sampled = differences[indices]
        if negatives is None:
            batch[:] = sampled.mean(axis=1)
        else:
            denominator = negatives[indices].sum(axis=1)
            valid = denominator != 0
            np.divide(sampled.sum(axis=1), denominator, out=batch, where=valid)
            batch[~valid] = np.nan  # A resample with no negative pairs has no FPR difference.
    low, high = np.nanpercentile(boot, (2.5, 97.5))
    estimate = differences.mean() if negatives is None else pooled_fpr(differences, negatives)
    return estimate, low, high
