# CounterfactualX

A small command-line project for predicting credit risk and generating actionable counterfactual explanations. Currently uses German credit risk dataset.



## Project Layout

- [main.py](/Users/karan/Desktop/Projects/counterfactual/main.py): CLI for running predictions and counterfactual search
- [train.py](/Users/karan/Desktop/Projects/counterfactual/train.py): training entrypoint for refreshing cached artifacts
- [model.py](/Users/karan/Desktop/Projects/counterfactual/model.py): training, caching, preprocessing, validation, and prediction helpers
- [counterfactual.py](/Users/karan/Desktop/Projects/counterfactual/counterfactual.py): metadata-driven counterfactual generation
- [utils.py](/Users/karan/Desktop/Projects/counterfactual/utils.py): shared distance and validation utilities
- [tests/test_model.py](/Users/karan/Desktop/Projects/counterfactual/tests/test_model.py): model integration tests
- [tests/test_counterfactual.py](/Users/karan/Desktop/Projects/counterfactual/tests/test_counterfactual.py): counterfactual behavior tests
- [tests/test_utils.py](/Users/karan/Desktop/Projects/counterfactual/tests/test_utils.py): utility tests

## Setup

```bash
python -m venv venv
./venv/bin/pip install -r requirements.txt
```

## Run Inference

Use cached artifacts when available:

```bash
./venv/bin/python main.py
```

Useful options:

```bash
./venv/bin/python main.py --mode manual --show-features
./venv/bin/python main.py --top-k 5 --max-changes 3
./venv/bin/python main.py --retrain
```

## Train The Model

```bash
./venv/bin/python train.py
```

Training saves a local `model_cache.pkl` artifact containing the model, scaler, encoders, and feature metadata.

## Run Tests

```bash
./venv/bin/python -m unittest discover -s tests -v
```

## How Counterfactuals Are Ranked

Each candidate is scored using:

- the target-class probability
- the number of changed features
- a normalized change distance across numeric and categorical features

The search currently explores one- and two-feature changes by default, which keeps results fast and more interpretable.

## Known Limitations

- feature names come from the UCI German Credit dataset and are still generic (`Attribute1`, `Attribute2`, and so on)
- older cache files may not include full training-time metadata, so inferred numeric ranges are approximate until retrained
- the search is heuristic, not an optimizer with feasibility guarantees
- immutable/actionability rules are metadata-ready but still permissive by default for this dataset
