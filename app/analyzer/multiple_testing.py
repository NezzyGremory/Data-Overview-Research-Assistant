"""Family-wise and false-discovery corrections for a batch of p-values.

The inferential analyzer reports one raw p-value per test. When a user saves
several tests from the same dataset, the raw values overstate evidence, so the
report applies one correction across the saved family.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

METHODS = {
    "holm": "Holm-Bonferroni (mengendalikan family-wise error)",
    "bonferroni": "Bonferroni (mengendalikan family-wise error)",
    "bh": "Benjamini-Hochberg (mengendalikan false discovery rate)",
}


def adjust_p_values(p_values: Iterable[float | None], method: str = "holm") -> list[float | None]:
    """Adjust p-values, keeping ``None`` for tests that have none."""
    if method not in METHODS:
        raise ValueError(f"Metode koreksi '{method}' tidak dikenal.")
    values = list(p_values)
    valid = [
        (index, float(value)) for index, value in enumerate(values)
        if value is not None and isinstance(value, (int, float)) and math.isfinite(value)
    ]
    adjusted: list[float | None] = [None] * len(values)
    m = len(valid)
    if m == 0:
        return adjusted

    order = sorted(valid, key=lambda item: item[1])
    if method == "bonferroni":
        for index, p in valid:
            adjusted[index] = min(1.0, p * m)
    elif method == "holm":
        running = 0.0
        for rank, (index, p) in enumerate(order):
            running = max(running, (m - rank) * p)
            adjusted[index] = min(1.0, running)
    else:  # Benjamini-Hochberg, step-up from the largest p-value
        running = 1.0
        for rank in range(m - 1, -1, -1):
            index, p = order[rank]
            running = min(running, p * m / (rank + 1))
            adjusted[index] = min(1.0, running)
    return adjusted


def annotate_results(
    results: list[dict[str, Any]], method: str = "holm", alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Return copies of inferential results with adjusted p-values added.

    Tests without a p-value (for example Anderson-Darling) stay out of the
    family. Nothing is added when fewer than two tests have a p-value.
    """
    copies = [dict(item) if isinstance(item, dict) else item for item in results]
    holders = [item for item in copies if isinstance(item, dict)]
    raw = [item.get("p_value") for item in holders]
    family = sum(
        1 for value in raw
        if isinstance(value, (int, float)) and math.isfinite(value)
    )
    if family < 2:
        return copies
    adjusted = adjust_p_values(raw, method)
    for item, value in zip(holders, adjusted):
        if value is None:
            continue
        item["p_adjusted"] = value
        item["adjustment_method"] = method
        item["family_size"] = family
        item["adjusted_decision"] = "TOLAK_H0" if value < alpha else "GAGAL_MENOLAK_H0"
    return copies
