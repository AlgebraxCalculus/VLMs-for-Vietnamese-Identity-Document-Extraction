"""Statistics for comparing runs on one test set, with the physical card as the unit.

Photos of one card share its text, its wear and its lighting, so they are not independent
observations: both the bootstrap and the paired test resample whole cards. Training seeds
are repeats of the same measurement, so scores are averaged over seeds first and the spread
between seeds is reported on its own.
"""

from __future__ import annotations

import statistics
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.utils.metrics import evaluate_pair


def card_scores(
    preds: Dict[str, dict],
    golds: Dict[str, dict],
    card_of: Dict[str, str],
    drop_fields: Sequence[str] = (),
) -> Tuple[np.ndarray, np.ndarray]:
    """(correct fields, total fields) per card, cards in sorted order."""
    cards = sorted({card_of[stem] for stem in golds})
    index = {card: i for i, card in enumerate(cards)}
    correct, total = np.zeros(len(cards)), np.zeros(len(cards))
    for stem, gold in golds.items():
        i = index[card_of[stem]]
        for key, scores in evaluate_pair(preds[stem], gold).items():
            if key not in drop_fields:
                correct[i] += scores[0]
                total[i] += 1
    return correct, total


def whole_side_scores(
    preds: Dict[str, dict],
    golds: Dict[str, dict],
    card_of: Dict[str, str],
    drop_fields: Sequence[str] = (),
) -> Tuple[np.ndarray, np.ndarray]:
    """(photos with every field right, photos) per card, cards in sorted order."""
    cards = sorted({card_of[stem] for stem in golds})
    index = {card: i for i, card in enumerate(cards)}
    correct, total = np.zeros(len(cards)), np.zeros(len(cards))
    for stem, gold in golds.items():
        i = index[card_of[stem]]
        fields = evaluate_pair(preds[stem], gold)
        correct[i] += all(scores[0] for key, scores in fields.items() if key not in drop_fields)
        total[i] += 1
    return correct, total


def seed_spread(values: Sequence[float]) -> float | None:
    """Sample standard deviation, or None when a single seed cannot show any spread."""
    return statistics.stdev(values) if len(values) > 1 else None


def card_draws(n_cards: int, n_boot: int, seed: int) -> np.ndarray:
    """How often each card is drawn in each resample. Shared by all runs, which keeps
    the difference between two runs paired."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_cards, np.full(n_cards, 1 / n_cards), size=n_boot)


def bootstrap_ci(correct: np.ndarray, total: np.ndarray, draws: np.ndarray) -> List[float]:
    """95% interval of sum(correct) / sum(total). `correct` may be a difference of two runs."""
    samples = (draws @ correct) / (draws @ total)
    return [float(x) for x in np.percentile(samples, [2.5, 97.5])]


def sign_flip_p(difference: np.ndarray, n_perm: int, seed: int) -> float:
    """Two-sided paired permutation test: if two runs are equally good, swapping their
    results on any one card changes nothing, so each card's difference may take either sign."""
    moved = difference[np.abs(difference) > 1e-12]
    if not len(moved):
        return 1.0
    signs = np.random.default_rng(seed).choice((-1.0, 1.0), size=(n_perm, len(moved)))
    extreme = np.abs(signs @ moved) >= abs(moved.sum()) - 1e-9
    return float((1 + extreme.sum()) / (1 + n_perm))


def holm(p_values: Sequence[float]) -> List[float]:
    """Holm-adjusted p-values, in the order given."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted
