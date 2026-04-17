import os
from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from ucimlrepo import fetch_ucirepo


CACHE_FILE = "model_cache.pkl"
DEFAULT_RANDOM_STATE = 42


@dataclass
class FeatureMetadata:
    name: str
    kind: str
    default: Any
    mutable: bool = True
    raw_min: float | None = None
    raw_max: float | None = None
    step: float | None = None
    categories: list[str] = field(default_factory=list)


@dataclass
class ModelArtifacts:
    estimator: LogisticRegression
    feature_names: list[str]
    encoders: dict[str, LabelEncoder]
    scaler: StandardScaler
    feature_metadata: dict[str, FeatureMetadata]


feature_names: list[str] = []
encoders: dict[str, LabelEncoder] = {}
feature_metadata: dict[str, FeatureMetadata] = {}
scaler = StandardScaler()
model: LogisticRegression | None = None
artifacts: ModelArtifacts | None = None


def _encode_target(y: pd.DataFrame | pd.Series) -> np.ndarray:
    if isinstance(y, pd.DataFrame) and y.shape[1] == 1:
        y = y.iloc[:, 0]

    if pd.api.types.is_numeric_dtype(y):
        unique_values = sorted(pd.Series(y).dropna().unique().tolist())
        if unique_values == [0, 1]:
            return y.to_numpy().ravel()
        if unique_values == [1, 2]:
            return y.apply(lambda value: 1 if int(value) == 1 else 0).to_numpy().ravel()
        if len(unique_values) == 2:
            positive = unique_values[0]
            return y.apply(lambda value: 1 if value == positive else 0).to_numpy().ravel()
    else:
        y = y.apply(lambda value: 1 if str(value).lower() in {"good", "1"} else 0)

    return y.to_numpy().ravel()


def _is_integer_like(series: pd.Series) -> bool:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return False
    return np.allclose(numeric, np.round(numeric))


def _compute_numeric_step(series: pd.Series) -> float:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return 1.0

    unique_values = np.sort(numeric.unique())
    if len(unique_values) > 1:
        positive_diffs = np.diff(unique_values)
        positive_diffs = positive_diffs[positive_diffs > 0]
        if len(positive_diffs) > 0:
            min_diff = float(np.min(positive_diffs))
            if _is_integer_like(series):
                return max(1.0, round(min_diff))
            return max(0.1, round(min_diff, 2))

    spread = float(numeric.std(ddof=0))
    if spread == 0:
        return 1.0
    if _is_integer_like(series):
        return max(1.0, round(spread / 4))
    return max(0.1, round(spread / 4, 2))


def _build_feature_metadata(
    raw_features: pd.DataFrame,
    encoded_features: pd.DataFrame,
    fitted_scaler: StandardScaler,
    fitted_encoders: dict[str, LabelEncoder],
) -> dict[str, FeatureMetadata]:
    metadata: dict[str, FeatureMetadata] = {}

    for column in raw_features.columns:
        if column in fitted_encoders:
            metadata[column] = FeatureMetadata(
                name=column,
                kind="categorical",
                default=str(fitted_encoders[column].classes_[0]),
                categories=[str(item) for item in fitted_encoders[column].classes_],
            )
            continue

        series = pd.to_numeric(raw_features[column], errors="coerce")
        default_value = float(series.median())
        metadata[column] = FeatureMetadata(
            name=column,
            kind="numeric",
            default=default_value,
            raw_min=float(series.min()),
            raw_max=float(series.max()),
            step=_compute_numeric_step(series),
        )

    return metadata


def _infer_metadata_from_cache(
    cached_feature_names: list[str],
    cached_encoders: dict[str, LabelEncoder],
    cached_scaler: StandardScaler,
    cached_metadata: dict[str, Any] | None = None,
) -> dict[str, FeatureMetadata]:
    if cached_metadata:
        normalized: dict[str, FeatureMetadata] = {}
        for name in cached_feature_names:
            value = cached_metadata[name]
            if isinstance(value, FeatureMetadata):
                normalized[name] = value
            else:
                normalized[name] = FeatureMetadata(**value)
        return normalized

    inferred: dict[str, FeatureMetadata] = {}
    for index, name in enumerate(cached_feature_names):
        if name in cached_encoders:
            inferred[name] = FeatureMetadata(
                name=name,
                kind="categorical",
                default=str(cached_encoders[name].classes_[0]),
                categories=[str(item) for item in cached_encoders[name].classes_],
            )
            continue

        mean = float(cached_scaler.mean_[index])
        scale = float(cached_scaler.scale_[index]) if cached_scaler.scale_[index] else 1.0
        spread = max(scale * 3, 1.0)
        inferred[name] = FeatureMetadata(
            name=name,
            kind="numeric",
            default=round(mean, 2),
            raw_min=max(0.0, round(mean - spread, 2)),
            raw_max=round(mean + spread, 2),
            step=max(0.5, round(scale / 4, 2)),
        )

    return inferred


def _set_globals(loaded_artifacts: ModelArtifacts) -> ModelArtifacts:
    global artifacts, model, scaler, feature_names, encoders, feature_metadata
    artifacts = loaded_artifacts
    model = loaded_artifacts.estimator
    scaler = loaded_artifacts.scaler
    feature_names = loaded_artifacts.feature_names
    encoders = loaded_artifacts.encoders
    feature_metadata = loaded_artifacts.feature_metadata
    return loaded_artifacts


def load_training_dataset() -> tuple[pd.DataFrame, np.ndarray]:
    data = fetch_ucirepo(id=144)
    raw_features = data.data.features.copy()
    target = _encode_target(data.data.targets.copy())
    return raw_features, target


def encode_features(raw_features: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    encoded = raw_features.copy()
    fitted_encoders: dict[str, LabelEncoder] = {}

    for column in encoded.columns:
        if not pd.api.types.is_numeric_dtype(encoded[column]):
            encoder = LabelEncoder()
            encoded[column] = encoder.fit_transform(encoded[column].astype(str))
            fitted_encoders[column] = encoder

    return encoded, fitted_encoders


def train_model(random_state: int = DEFAULT_RANDOM_STATE) -> ModelArtifacts:
    raw_features, target = load_training_dataset()
    encoded_features, fitted_encoders = encode_features(raw_features)
    fitted_scaler = StandardScaler()
    scaled_features = fitted_scaler.fit_transform(encoded_features)

    estimator = LogisticRegression(max_iter=1000, random_state=random_state)
    estimator.fit(scaled_features, target)

    metadata = _build_feature_metadata(raw_features, encoded_features, fitted_scaler, fitted_encoders)
    return ModelArtifacts(
        estimator=estimator,
        feature_names=list(raw_features.columns),
        encoders=fitted_encoders,
        scaler=fitted_scaler,
        feature_metadata=metadata,
    )


def save_artifacts(loaded_artifacts: ModelArtifacts, cache_file: str = CACHE_FILE) -> None:
    joblib.dump(
        {
            "model": loaded_artifacts.estimator,
            "feature_names": loaded_artifacts.feature_names,
            "encoders": loaded_artifacts.encoders,
            "scaler": loaded_artifacts.scaler,
            "feature_metadata": {
                name: metadata.__dict__
                for name, metadata in loaded_artifacts.feature_metadata.items()
            },
            "version": 2,
        },
        cache_file,
    )


def load_artifacts(cache_file: str = CACHE_FILE) -> ModelArtifacts:
    cached = joblib.load(cache_file)
    estimator = cached["model"]
    cached_feature_names = cached["feature_names"]
    cached_encoders = cached["encoders"]
    cached_scaler = cached["scaler"]
    metadata = _infer_metadata_from_cache(
        cached_feature_names,
        cached_encoders,
        cached_scaler,
        cached.get("feature_metadata"),
    )
    return ModelArtifacts(
        estimator=estimator,
        feature_names=cached_feature_names,
        encoders=cached_encoders,
        scaler=cached_scaler,
        feature_metadata=metadata,
    )


def init_model(cache_file: str = CACHE_FILE, force_retrain: bool = False) -> ModelArtifacts:
    if force_retrain or not os.path.exists(cache_file):
        print("Training model and saving artifacts...")
        loaded_artifacts = train_model()
        save_artifacts(loaded_artifacts, cache_file)
    else:
        print("Loading model and preprocessors from cache...")
        loaded_artifacts = load_artifacts(cache_file)

    return _set_globals(loaded_artifacts)


def train_and_save_model(
    cache_file: str = CACHE_FILE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> ModelArtifacts:
    loaded_artifacts = train_model(random_state=random_state)
    save_artifacts(loaded_artifacts, cache_file)
    return _set_globals(loaded_artifacts)


def get_feature_metadata(name: str) -> FeatureMetadata:
    return feature_metadata[name]


def build_default_input() -> dict[str, Any]:
    return {
        name: get_feature_metadata(name).default
        for name in feature_names
    }


def validate_input(input_dict: dict[str, Any]) -> dict[str, Any]:
    missing = [name for name in feature_names if name not in input_dict]
    if missing:
        missing_str = ", ".join(missing)
        raise ValueError(f"Missing required features: {missing_str}")

    normalized: dict[str, Any] = {}
    for name in feature_names:
        meta = get_feature_metadata(name)
        raw_value = input_dict[name]

        if meta.kind == "categorical":
            value = str(raw_value)
            if value not in meta.categories:
                options = ", ".join(meta.categories)
                raise ValueError(f"Invalid value for {name}: {value}. Expected one of: {options}")
            normalized[name] = value
            continue

        try:
            numeric_value = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric value for {name}: {raw_value}") from exc

        if meta.raw_min is not None:
            numeric_value = max(meta.raw_min, numeric_value)
        if meta.raw_max is not None:
            numeric_value = min(meta.raw_max, numeric_value)
        normalized[name] = numeric_value

    return normalized


def raw_input_to_frame(input_dict: dict[str, Any]) -> pd.DataFrame:
    normalized = validate_input(input_dict)
    values: dict[str, Any] = {}

    for name in feature_names:
        if name in encoders:
            values[name] = encoders[name].transform([normalized[name]])[0]
        else:
            values[name] = normalized[name]

    return pd.DataFrame([values], columns=feature_names)


def preprocess_input(input_dict: dict[str, Any]) -> np.ndarray:
    values_df = raw_input_to_frame(input_dict)
    transformed = scaler.transform(values_df)
    return transformed[0]


def predict(x: np.ndarray) -> tuple[int, np.ndarray]:
    raw_pred = model.predict([x])[0]
    raw_prob = model.predict_proba([x])[0]
    classes = list(model.classes_)

    if 1 in classes:
        good_index = classes.index(1)
        good_pred = 1 if raw_pred == 1 else 0
    else:
        good_index = int(np.argmax(classes))
        good_pred = int(np.argmax(raw_prob) == good_index)

    good_probability = float(raw_prob[good_index])
    prob = np.array([1.0 - good_probability, good_probability])
    return good_pred, prob


def predict_batch(x_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    raw_pred = model.predict(x_batch)
    raw_prob = model.predict_proba(x_batch)
    classes = list(model.classes_)

    if 1 in classes:
        good_index = classes.index(1)
        pred = np.where(raw_pred == 1, 1, 0)
    else:
        good_index = int(np.argmax(classes))
        pred = (np.argmax(raw_prob, axis=1) == good_index).astype(int)

    good_probability = raw_prob[:, good_index]
    prob = np.column_stack([1.0 - good_probability, good_probability])
    return pred, prob


def predict_from_raw(input_dict: dict[str, Any]) -> tuple[int, np.ndarray]:
    processed = preprocess_input(input_dict)
    return predict(processed)


def predict_batch_from_raw(input_batch: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    frames = [raw_input_to_frame(item) for item in input_batch]
    batch_df = pd.concat(frames, ignore_index=True)
    transformed = scaler.transform(batch_df)
    return predict_batch(transformed)


def explain_prediction(probabilities: np.ndarray) -> tuple[str, float]:
    label = "Good Credit" if int(np.argmax(probabilities)) == 1 else "Bad Credit"
    confidence = float(np.max(probabilities))
    return label, confidence


def print_feature_info() -> None:
    print("\nFeature Information:")
    for name in feature_names:
        meta = get_feature_metadata(name)
        if meta.kind == "categorical":
            options = ", ".join(meta.categories)
            print(f"- {name}: categorical ({options})")
        else:
            print(
                f"- {name}: numeric "
                f"[min={meta.raw_min}, max={meta.raw_max}, step={meta.step}, default={meta.default}]"
            )
