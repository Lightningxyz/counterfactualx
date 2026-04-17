from itertools import combinations
from typing import Any

import numpy as np

from utils import normalized_distance


def _numeric_candidates(current_value: float, meta, coefficient: float) -> list[float]:
    assert meta.raw_min is not None
    assert meta.raw_max is not None
    assert meta.step is not None

    direction = 1 if coefficient >= 0 else -1
    candidate_values = {
        float(meta.default),
        float(np.clip(current_value + meta.step, meta.raw_min, meta.raw_max)),
        float(np.clip(current_value - meta.step, meta.raw_min, meta.raw_max)),
        float(np.clip(current_value + (2 * meta.step * direction), meta.raw_min, meta.raw_max)),
        float(np.clip(current_value - (2 * meta.step * direction), meta.raw_min, meta.raw_max)),
        float(meta.raw_min),
        float(meta.raw_max),
    }
    return sorted(value for value in candidate_values if not np.isclose(value, current_value))


def _categorical_candidates(current_value: str, meta, coefficient: float) -> list[str]:
    categories = list(meta.categories)
    if coefficient < 0:
        categories = list(reversed(categories))
    return [value for value in categories if value != current_value]


def _candidate_values(raw_input: dict[str, Any], metadata: dict[str, Any], coefficients: np.ndarray) -> dict[str, list[Any]]:
    candidates: dict[str, list[Any]] = {}
    for index, (name, meta) in enumerate(metadata.items()):
        if not meta.mutable:
            continue

        current_value = raw_input[name]
        coefficient = float(coefficients[index])

        if meta.kind == "categorical":
            options = _categorical_candidates(str(current_value), meta, coefficient)
        else:
            options = _numeric_candidates(float(current_value), meta, coefficient)

        if options:
            candidates[name] = options

    return candidates


def _change_cost(original_value: Any, new_value: Any, meta) -> float:
    if meta.kind == "categorical":
        return 1.0
    step = meta.step or 1.0
    return abs(float(new_value) - float(original_value)) / step


def _build_candidate(
    raw_input: dict[str, Any],
    feature_names: tuple[str, ...],
    selected_features: tuple[str, ...],
    candidate_values: dict[str, list[Any]],
    metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    per_feature_values = [candidate_values[name] for name in selected_features]
    candidates: list[dict[str, Any]] = []

    for values in np.array(np.meshgrid(*per_feature_values, indexing="ij"), dtype=object).T.reshape(-1, len(selected_features)):
        updated = dict(raw_input)
        for name, value in zip(selected_features, values):
            updated[name] = value
        candidates.append(updated)

    deduplicated: list[dict[str, Any]] = []
    seen = set()
    for candidate in candidates:
        key = tuple(candidate[name] for name in feature_names)
        if key in seen:
            continue
        seen.add(key)
        deduplicated.append(candidate)

    return deduplicated


def _rank_candidates(
    original_input: dict[str, Any],
    candidates: list[dict[str, Any]],
    predictions: np.ndarray,
    probabilities: np.ndarray,
    metadata: dict[str, Any],
    target_class: int,
) -> list[tuple[float, dict[str, Any], dict[str, Any]]]:
    ranked: list[tuple[float, dict[str, Any], dict[str, Any]]] = []

    for candidate, pred, prob in zip(candidates, predictions, probabilities):
        changes = {}
        for name, meta in metadata.items():
            if meta.kind == "categorical":
                if candidate[name] != original_input[name]:
                    changes[name] = {"from": original_input[name], "to": candidate[name]}
            elif not np.isclose(float(candidate[name]), float(original_input[name])):
                changes[name] = {"from": float(original_input[name]), "to": float(candidate[name])}

        distance = normalized_distance(original_input, candidate, metadata)
        score = float(prob[target_class]) - (0.08 * len(changes)) - (0.03 * distance)

        if int(pred) == target_class:
            ranked.append((score, candidate, changes))

    ranked.sort(key=lambda item: (-item[0], len(item[2]), normalized_distance(original_input, item[1], metadata)))
    return ranked


def generate_counterfactuals(
    raw_input: dict[str, Any],
    predictor,
    metadata: dict[str, Any],
    feature_names: list[str],
    k: int = 3,
    max_changes: int = 2,
) -> list[dict[str, Any]]:
    original_pred, original_prob = predictor.predict_from_raw(raw_input)
    target_class = 1 - int(original_pred)

    estimator = predictor.model
    coefficients = estimator.coef_[0]
    candidate_values = _candidate_values(raw_input, metadata, coefficients)

    if not candidate_values:
        return []

    ordered_features = tuple(
        sorted(
            candidate_values,
            key=lambda name: abs(coefficients[feature_names.index(name)]),
            reverse=True,
        )
    )

    all_candidates: list[dict[str, Any]] = []
    for num_changes in range(1, max_changes + 1):
        for selected_features in combinations(ordered_features, num_changes):
            all_candidates.extend(
                _build_candidate(raw_input, tuple(feature_names), selected_features, candidate_values, metadata)
            )

    if not all_candidates:
        return []

    predictions, probabilities = predictor.predict_batch_from_raw(all_candidates)
    ranked = _rank_candidates(
        raw_input,
        all_candidates,
        predictions,
        probabilities,
        metadata,
        target_class,
    )

    results = []
    for _, candidate, changes in ranked[:k]:
        results.append(
            {
                "input": candidate,
                "changes": changes,
                "prediction": target_class,
                "confidence": float(predictor.predict_from_raw(candidate)[1][target_class]),
                "distance": normalized_distance(raw_input, candidate, metadata),
            }
        )

    return results
