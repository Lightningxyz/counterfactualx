import numpy as np


def l1_distance(x1, x2, weights):
    return np.sum(weights * np.abs(x1 - x2))


def normalized_distance(original_input, candidate_input, metadata):
    total = 0.0

    for name, meta in metadata.items():
        original_value = original_input[name]
        candidate_value = candidate_input[name]

        if meta.kind == "categorical":
            total += 0.0 if original_value == candidate_value else 1.0
            continue

        span = (meta.raw_max - meta.raw_min) if meta.raw_max is not None and meta.raw_min is not None else None
        if not span:
            step = meta.step or 1.0
            total += abs(float(candidate_value) - float(original_value)) / step
        else:
            total += abs(float(candidate_value) - float(original_value)) / span

    return float(total)


def is_valid(x, constraints):
    for i in range(len(x)):
        if constraints["immutable"][i]:
            if x[i] != constraints["original"][i]:
                return False

        if x[i] < constraints["min"][i] or x[i] > constraints["max"][i]:
            return False

    return True


def is_valid_batch(x_batch, constraints):
    valid_mask = np.ones(len(x_batch), dtype=bool)

    # Check bounds
    valid_mask &= np.all(x_batch >= constraints["min"], axis=1)
    valid_mask &= np.all(x_batch <= constraints["max"], axis=1)

    # Check immutable
    for i in range(len(constraints["immutable"])):
        if constraints["immutable"][i]:
            valid_mask &= (x_batch[:, i] == constraints["original"][i])

    return valid_mask
