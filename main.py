import argparse
import sys

from counterfactual import generate_counterfactuals
import model


def safe_input(prompt: str, default: str = "") -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        return default


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CounterfactualX for German Credit decisions")
    parser.add_argument(
        "--mode",
        choices=["mock", "manual"],
        help="Choose whether to use default mock inputs or enter values interactively.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of counterfactuals to display.",
    )
    parser.add_argument(
        "--max-changes",
        type=int,
        default=2,
        help="Maximum number of feature changes allowed in a counterfactual.",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Retrain the model instead of loading cached artifacts.",
    )
    parser.add_argument(
        "--show-features",
        action="store_true",
        help="Print feature metadata before collecting input.",
    )
    return parser


def choose_mode(args: argparse.Namespace) -> str:
    if args.mode:
        return args.mode

    if not sys.stdin.isatty():
        return "mock"

    print("\nHow would you like to enter data?")
    print("1. Use default mock data")
    print("2. Enter data manually")
    choice = safe_input("Enter choice (1/2) [1]: ", "1") or "1"
    return "manual" if choice == "2" else "mock"


def prompt_for_feature(name: str):
    meta = model.get_feature_metadata(name)
    default = meta.default

    while True:
        if meta.kind == "categorical":
            options = ", ".join(meta.categories)
            prompt = f"Enter {name} [{default}] options: {options}\n> "
        else:
            prompt = (
                f"Enter {name} [{default}] "
                f"(min={meta.raw_min}, max={meta.raw_max}, step={meta.step})\n> "
            )

        raw_value = safe_input(prompt, str(default))
        if raw_value == "":
            return default

        try:
            candidate = model.validate_input({**model.build_default_input(), name: raw_value})[name]
            return candidate
        except ValueError as exc:
            print(exc)
            if not sys.stdin.isatty():
                print(f"Using default value for {name}: {default}")
                return default


def collect_input(mode: str) -> dict:
    if mode == "mock":
        print("\nUsing default mock input based on training data summaries.")
        return model.build_default_input()

    print("\nManual entry mode. Press Enter to accept defaults.")
    values = model.build_default_input()
    for name in model.feature_names:
        values[name] = prompt_for_feature(name)
    return values


def print_prediction(raw_input: dict) -> None:
    pred, probabilities = model.predict_from_raw(raw_input)
    label, confidence = model.explain_prediction(probabilities)
    print(f"\nPrediction: {label}")
    print(f"Confidence: {confidence:.3f}")
    print(f"Predicted class: {pred}")


def print_counterfactuals(raw_input: dict, args: argparse.Namespace) -> None:
    results = generate_counterfactuals(
        raw_input,
        predictor=model,
        metadata=model.feature_metadata,
        feature_names=model.feature_names,
        k=args.top_k,
        max_changes=args.max_changes,
    )

    print("\nCounterfactuals:")
    if not results:
        print("No valid counterfactuals found within the current search limits.")
        print("Try increasing --max-changes or retraining to refresh the model artifacts.")
        return

    for index, result in enumerate(results, start=1):
        print(
            f"\nCF {index}: target={'Good Credit' if result['prediction'] == 1 else 'Bad Credit'} "
            f"confidence={result['confidence']:.3f} distance={result['distance']:.3f}"
        )
        for name, change in result["changes"].items():
            print(f"  {name}: {change['from']} -> {change['to']}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    print("CounterfactualX - German Credit System")
    model.init_model(force_retrain=args.retrain)

    if args.show_features:
        model.print_feature_info()

    mode = choose_mode(args)
    raw_input = collect_input(mode)
    print_prediction(raw_input)
    print_counterfactuals(raw_input, args)


if __name__ == "__main__":
    main()
