"""Finite-population statistics with explicit nulls, denominators and estimators."""

from __future__ import annotations

import math
import operator as comparison
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from itertools import pairwise
from typing import Any

import numpy as np


def finite_values(values: Iterable[float | None]) -> tuple[np.ndarray, int]:
    """Return known finite numeric observations and the original population size."""
    raw = list(values)
    known = [float(x) for x in raw if x is not None and math.isfinite(float(x))]
    return np.asarray(known, dtype=np.float64), len(raw)


def nearest_rank(values: Sequence[float], p: float) -> float | None:
    """Right-continuous inverse ECDF, including min at p=0."""
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p must lie in [0, 1]")
    array, _ = finite_values(values)
    if len(array) == 0:
        return None
    probability = Fraction(str(p))
    rank = max(
        1,
        (probability.numerator * len(array) + probability.denominator - 1)
        // probability.denominator,
    )
    return float(np.partition(array, rank - 1)[rank - 1])


def weighted_quantile(values: Sequence[float], weights: Sequence[float], p: float) -> float | None:
    """Inverse weighted ECDF, never interpolation between adjacent values."""
    if len(values) != len(weights) or not 0 <= p <= 1:
        raise ValueError("Invalid weighted quantile inputs")
    pairs = [(float(x), float(w)) for x, w in zip(values, weights, strict=True)]
    if any(not math.isfinite(x) or not math.isfinite(w) or w < 0 for x, w in pairs):
        raise ValueError("Weighted quantile requires finite values and nonnegative weights")
    pairs = sorted((x, w) for x, w in pairs if w > 0)
    if not pairs:
        return None
    threshold = Fraction(str(p)) * sum(Fraction(str(w)) for _, w in pairs)
    cumulative = Fraction(0)
    for value, weight in pairs:
        cumulative += Fraction(str(weight))
        if cumulative >= threshold:
            return value
    return pairs[-1][0]


def ecdf(
    values: Sequence[float | None], knots: Sequence[float], *, strict: bool = False
) -> list[float] | None:
    array, _ = finite_values(values)
    if len(array) == 0:
        return None
    sorted_values = np.sort(array)
    return (
        np.searchsorted(sorted_values, knots, side="left" if strict else "right") / len(array)
    ).tolist()


def describe(
    values: Sequence[float | None], *, quantiles: Sequence[float] = (0.5, 0.9, 0.95, 0.99)
) -> dict[str, Any]:
    array, eligible = finite_values(values)
    count = len(array)
    result: dict[str, Any] = {
        "status": "available" if count else "unavailable",
        "eligible_count": eligible,
        "valid_count": count,
        "missing_count": eligible - count,
        "coverage": count / eligible if eligible else None,
        "estimator": "population_variance; nearest_rank; finite_equal_weight",
    }
    if not count:
        return {
            **result,
            "mean": None,
            "variance": None,
            "cv": None,
            "min": None,
            "max": None,
            "quantiles": {str(p): None for p in quantiles},
        }
    mean = math.fsum(array) / count
    variance = math.fsum((float(x) - mean) ** 2 for x in array) / count
    return {
        **result,
        "mean": mean,
        "variance": variance,
        "cv": math.sqrt(variance) / mean if mean != 0 else None,
        "min": float(array.min()),
        "max": float(array.max()),
        "quantiles": {str(p): nearest_rank(array, p) for p in quantiles},
    }


def distribution_distance(left: Sequence[float], right: Sequence[float]) -> dict[str, Any]:
    a, _ = finite_values(left)
    b, _ = finite_values(right)
    if not len(a) or not len(b):
        return {
            "status": "unavailable",
            "ks": None,
            "w1": None,
            "n_left": len(a),
            "n_right": len(b),
        }
    a, b = np.sort(a), np.sort(b)
    support = np.union1d(a, b)
    delta = np.abs(
        np.searchsorted(a, support, side="right") / len(a)
        - np.searchsorted(b, support, side="right") / len(b)
    )
    return {
        "status": "available",
        "ks": float(delta.max()),
        "w1": float(np.dot(delta[:-1], np.diff(support))),
        "n_left": len(a),
        "n_right": len(b),
        "estimator": "exact_empirical_right_continuous",
        "w1_units": "input_value_units",
    }


def histogram(values: Sequence[float | None], edges: Sequence[float]) -> dict[str, Any]:
    if len(edges) < 2 or any(a >= b for a, b in pairwise(edges)):
        raise ValueError("edges must be strictly increasing")
    array, eligible = finite_values(values)
    counts = np.histogram(array, bins=edges)[0]
    underflow = int(np.sum(array < edges[0]))
    overflow = int(np.sum(array > edges[-1]))
    return {
        "edges": list(edges),
        "counts": counts.tolist(),
        "probabilities": (counts / len(array)).tolist() if len(array) else None,
        "underflow": underflow,
        "overflow": overflow,
        "eligible_count": eligible,
        "valid_count": len(array),
        "coverage": len(array) / eligible if eligible else None,
        "boundary": "[left,right), final bin right-closed",
        "status": "available" if len(array) else "unavailable",
    }


def joint_histogram(
    records: Sequence[Mapping[str, Any]], features: Sequence[str], edges: Sequence[Sequence[float]]
) -> dict[str, Any]:
    if len(features) != len(edges) or not features:
        raise ValueError("features and edges dimensions must agree")
    if any(len(e) < 2 or any(a >= b for a, b in pairwise(e)) for e in edges):
        raise ValueError("edges must be strictly increasing")
    rows = [tuple(get_value(r, f) for f in features) for r in records]
    valid = [r for r in rows if all(is_number(v) for v in r)]
    shape = tuple(len(e) - 1 for e in edges)
    counts = (
        np.histogramdd(np.asarray(valid), bins=edges)[0].astype(np.int64)
        if valid
        else np.zeros(shape, dtype=np.int64)
    )
    return {
        "features": list(features),
        "edges": [list(e) for e in edges],
        "counts": counts.tolist(),
        "probabilities": (counts / len(valid)).tolist() if valid else None,
        "outside_count": len(valid) - int(counts.sum()),
        "eligible_count": len(records),
        "valid_count": len(valid),
        "coverage": len(valid) / len(records) if records else None,
        "status": "available" if valid else "unavailable",
        "boundary": "[left,right), final bin right-closed",
    }


def correlation(
    left: Sequence[float | None], right: Sequence[float | None], *, method: str = "pearson"
) -> float | None:
    if len(left) != len(right):
        raise ValueError("Paired vectors must have equal length")
    pairs = [
        (float(a), float(b))
        for a, b in zip(left, right, strict=True)
        if is_number(a) and is_number(b)
    ]
    if len(pairs) < 2:
        return None
    a, b = np.asarray(pairs).T
    if method == "spearman":
        from scipy.stats import rankdata

        a, b = rankdata(a, method="average"), rankdata(b, method="average")
    elif method != "pearson":
        raise ValueError("Unknown correlation method")
    a, b = a - a.mean(), b - b.mean()
    denominator = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b) / denominator if denominator else None


def energy_distance(
    left: Sequence[Sequence[float]],
    right: Sequence[Sequence[float]],
    *,
    max_points: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Multivariate empirical energy distance; O(max_points²), bounded working memory."""
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or max_points < 1:
        raise ValueError("Energy distance requires paired-dimensional point matrices")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Energy distance requires complete finite points")
    if not len(a) or not len(b):
        return {"status": "unavailable", "distance": None}
    original = (len(a), len(b))
    rng = np.random.default_rng(seed)
    a = a[rng.choice(len(a), min(len(a), max_points), replace=False)]
    b = b[rng.choice(len(b), min(len(b), max_points), replace=False)]

    def average_distance(x: np.ndarray, y: np.ndarray) -> float:
        from scipy.spatial.distance import cdist

        return math.fsum(float(cdist(x[i : i + 128], y).sum()) for i in range(0, len(x), 128)) / (
            len(x) * len(y)
        )

    squared = 2 * average_distance(a, b) - average_distance(a, a) - average_distance(b, b)
    return {
        "status": "available",
        "distance": math.sqrt(max(0.0, squared)),
        "estimator": "sqrt(2E|X-Y|-E|X-X'|-E|Y-Y'|); empirical_V_statistic",
        "sample_sizes": [len(a), len(b)],
        "population_sizes": list(original),
        "approximate": original != (len(a), len(b)),
        "sampling": "uniform_without_replacement",
        "seed": seed,
        "uncertainty": "descriptive_only; no confidence_interval",
    }


def diversity(weights: Sequence[float], occurrences: Sequence[str]) -> dict[str, Any]:
    array = np.asarray(weights, dtype=float)
    if np.any(~np.isfinite(array)) or np.any(array < 0):
        raise ValueError("Weights must be finite and nonnegative")
    total = float(array.sum())
    normalized = array / total if total else array
    unique = len(set(occurrences))
    return {
        "weight_ess": float(1 / (normalized @ normalized)) if total else None,
        "max_weight": float(normalized.max()) if total else None,
        "eligible_units": len(array),
        "occurrences": len(occurrences),
        "unique_source_units": unique,
        "duplicate_fraction_occurrences_beyond_first": (len(occurrences) - unique)
        / len(occurrences)
        if occurrences
        else None,
        "normalization": "weights / sum(weights)",
        "interpretation": "concentration, not independent sample size",
    }


def is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float, np.number))
        and not isinstance(value, (bool, np.bool_))
        and math.isfinite(float(value))
    )


def get_value(record: Mapping[str, Any], feature: str) -> Any:
    if feature == "source" and feature not in record:
        feature = "dataset_id"
    current: Any = record
    for key in feature.split("."):
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    if current is None and "." not in feature:
        current = record.get("metadata", {}).get(feature)
    return current


def matches(record: Mapping[str, Any], condition: Mapping[str, Any]) -> bool | None:
    """Three-valued predicate: missing labels do not become a negative category."""
    unknown = False
    for field, expected in condition.items():
        actual = get_value(record, field)
        clauses = expected if isinstance(expected, Mapping) else {"eq": expected}
        for operator, value in clauses.items():
            if operator == "exists":
                passed = (actual is not None) == bool(value)
            elif actual is None:
                unknown = True
                continue
            elif operator == "eq":
                passed = actual == value
            elif operator == "ne":
                passed = actual != value
            elif operator == "in":
                passed = actual in value
            elif operator == "not_in":
                passed = actual not in value
            elif operator in {"lt", "le", "gt", "ge"}:
                passed = {
                    "lt": comparison.lt,
                    "le": comparison.le,
                    "gt": comparison.gt,
                    "ge": comparison.ge,
                }[operator](actual, value)
            else:
                raise ValueError(f"Unsupported condition operator: {operator}")
            if not passed:
                return False
    return None if unknown else True


def provenance_state(record: Mapping[str, Any], feature: str) -> str:
    provenance = record.get("provenance", {})
    if isinstance(provenance, str):
        return provenance
    value = provenance.get(feature, provenance.get("*", provenance.get("default", {})))
    return value if isinstance(value, str) else value.get("state", "unknown")


def summarize_records(
    records: Sequence[Mapping[str, Any]],
    features: Sequence[str] = ("input_length", "output_length"),
    *,
    condition: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    states = [matches(row, condition or {}) for row in records]
    selected = [row for row, state in zip(records, states, strict=True) if state is True]
    result: dict[str, Any] = {
        "unit": "request",
        "population_count": len(records),
        "conditional_count": len(selected),
        "condition_unknown_count": states.count(None),
        "condition": dict(condition or {}),
        "features": {},
    }
    for feature in features:
        result["features"][feature] = {
            **describe([get_value(row, feature) for row in selected]),
            "provenance_counts": dict(Counter(provenance_state(row, feature) for row in selected)),
        }
    if len(features) == 2:
        result["pearson"] = correlation(
            [get_value(r, features[0]) for r in selected],
            [get_value(r, features[1]) for r in selected],
        )
    return result
