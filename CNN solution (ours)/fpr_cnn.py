"""Small CNN-guided character-to-bit fingerprint experiment.

Requires: pip install torch
No unseen queries are used by train_infix_bins().
"""
from __future__ import annotations
from itertools import count
import random
from time import perf_counter
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F


def presence(strings, alphabet):
    """Binary rows x characters. Character presence, not positions."""
    return torch.tensor([[float(c in s) for c in alphabet] for s in strings])


def encode_rows(strings, alphabet, max_context_rows=512):
    """Existing rows only; padding token is len(alphabet)."""
    rng = random.Random(42)
    rows = list(strings)
    if len(rows) > max_context_rows:
        rows = rng.sample(rows, max_context_rows)
    lookup = {c: i for i, c in enumerate(alphabet)}
    width = max(3, max(map(len, rows), default=0))
    ids = torch.full((len(rows), width), len(alphabet), dtype=torch.long)
    for i, s in enumerate(rows):
        for j, c in enumerate(s):
            ids[i, j] = lookup[c]
    return ids


class InfixNetwork(nn.Module):
    def __init__(self, alphabet_size, num_bits, initial_bits):
        super().__init__()
        self.alphabet_size = alphabet_size
        self.embedding = nn.Embedding(alphabet_size + 1, 16, padding_idx=alphabet_size)
        self.conv = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.dense = nn.Linear(32 + 2 + num_bits, 32)
        self.output = nn.Linear(32, num_bits)
        initial = (torch.zeros(alphabet_size, num_bits) if initial_bits is None
                   else F.one_hot(initial_bits, num_bits).float())
        self.register_buffer('initial', initial)

    def forward(self, row_ids, row_frequency, seen_query_frequency, temperature=0.5):
        # [rows, length] -> [rows, length, 16] -> [rows, length, 32]
        x = self.embedding(row_ids).transpose(1, 2)
        x = F.relu(self.conv(x)).transpose(1, 2)
        # Pool embeddings of each character across its occurrences in DB rows.
        valid = row_ids != self.alphabet_size
        char_ids = row_ids[valid]
        context = torch.zeros(self.alphabet_size, 32, device=x.device)
        context = context.index_add(0, char_ids, x[valid])
        counts = torch.bincount(char_ids, minlength=self.alphabet_size).clamp_min(1)
        context = context / counts[:, None]
        features = torch.cat([
            context, row_frequency[:, None], seen_query_frequency[:, None],
            self.initial
        ], dim=1)
        logits = self.output(F.relu(self.dense(features))) + self.initial
        return F.softmax(logits / temperature, dim=1)


def soft_fingerprint(char_presence, probabilities):
    """Differentiable approximate OR: [strings,alphabet] -> [strings,bits]."""
    log_absent = torch.log1p(-probabilities.clamp(max=1 - 1e-6))
    return 1 - torch.exp(char_presence @ log_absent)


def rejection_loss(query_mask, row_mask):
    """Differentiable negative log-probability of rejecting a false match."""
    rejection = 1 - torch.prod(1 - query_mask * (1 - row_mask), dim=1)
    return -torch.log(rejection.clamp_min(1e-6)).mean()


def exact_fpr(strings, queries, mapping):
    """Exact, not differentiable. Zero false negatives by construction."""
    def mask(s):
        out = 0
        for c in set(s):
            out |= 1 << mapping[c]
        return out
    row_masks = [mask(s) for s in strings]
    negatives = false_positives = false_negatives = 0
    for q in queries:
        qm = mask(q)
        for s, sm in zip(strings, row_masks):
            accepted = (qm & sm) == qm
            if q in s:
                false_negatives += not accepted
            else:
                negatives += 1
                false_positives += accepted
    return false_positives / negatives if negatives else 0.0, false_negatives


class TrainingResult(NamedTuple):
    mapping: dict[str, int]
    steps: int
    best_step: int
    elapsed: float


def train_infix_bins(all_strings, all_queries, alphabet, num_bits,
                     character_to_bit=None, steps=300, beta=2.0, *, max_seconds=None, seed=7):
    """Train on database and seen queries only; a deadline replaces the step limit."""
    torch.set_num_threads(1)
    start = perf_counter()
    deadline = None if max_seconds is None else start + max_seconds
    torch.manual_seed(seed)
    strings, queries, alphabet = list(all_strings), list(all_queries), list(alphabet)
    assert strings and queries and num_bits in (4, 8, 16)
    assert set(''.join(strings + queries)).issubset(set(alphabet))
    A = len(alphabet)
    R, Q = presence(strings, alphabet), presence(queries, alphabet)
    row_ids = encode_rows(strings, alphabet)
    row_freq, query_freq = R.mean(dim=0), Q.mean(dim=0)
    init = (None if character_to_bit is None
            else torch.tensor([character_to_bit[c] for c in alphabet]))
    model = InfixNetwork(A, num_bits, init)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)

    # Actual nonmatching seen query/row pairs (no new queries generated).
    negatives = [(j, i) for j, q in enumerate(queries)
                 for i, s in enumerate(strings) if q not in s]
    neg = torch.tensor(negatives, dtype=torch.long).reshape(-1, 2)

    # Data-derived collision prior: penalize merging characters that distinguish rows.
    # This is a statistical regularizer, NOT proof that the CNN predicts future queries.
    difference = (R.T @ (1 - R) + (1 - R).T @ R) / len(strings)
    weight = row_freq[:, None] + row_freq[None, :]
    risk = torch.triu(difference * weight, diagonal=1)
    risk = risk / risk.sum().clamp_min(1e-6)

    def prediction():
        with torch.no_grad():
            candidate_bits = model(row_ids, row_freq, query_freq, 0.3).argmax(dim=1).tolist()
        return dict(zip(alphabet, candidate_bits))

    def hard_objective(mapping):
        seen, _ = exact_fpr(strings, queries, mapping)
        chosen = torch.tensor([mapping[c] for c in alphabet])
        collisions = (chosen[:, None] == chosen[None, :]).float()
        return seen + beta * float((risk * collisions).sum())

    best = prediction() if character_to_bit is None else dict(character_to_bit)
    best_objective = hard_objective(best)
    completed = best_step = 0
    for step in (range(steps) if deadline is None else count()):
        if deadline is not None and perf_counter() >= deadline:
            break
        optimizer.zero_grad()
        # A longer budget keeps the same annealing schedule, then holds at 0.3.
        temperature = max(0.3, 1.2 - 0.9 * step / max(steps - 1, 1))
        P = model(row_ids, row_freq, query_freq, temperature)
        row_soft = soft_fingerprint(R, P)
        query_soft = soft_fingerprint(Q, P)
        seen_loss = rejection_loss(query_soft[neg[:, 0]], row_soft[neg[:, 1]]) if negatives else 0
        collision_loss = (risk * (P @ P.T)).sum()
        loss = seen_loss + beta * collision_loss
        loss.backward()
        optimizer.step()
        completed = step + 1

        if step % 10 == 0 or completed == steps:
            candidate = prediction()
            obj = hard_objective(candidate)
            if obj < best_objective:
                best, best_objective, best_step = candidate, obj, completed
    return TrainingResult(best, completed, best_step, perf_counter() - start)


