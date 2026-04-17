import argparse

import model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and cache the German Credit model artifacts.")
    parser.add_argument(
        "--cache-file",
        default=model.CACHE_FILE,
        help="Where to save the trained artifacts.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=model.DEFAULT_RANDOM_STATE,
        help="Random seed used for reproducible training.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    artifacts = model.train_and_save_model(
        cache_file=args.cache_file,
        random_state=args.random_state,
    )
    print(f"Saved artifacts to {args.cache_file}")
    print(f"Features: {len(artifacts.feature_names)}")
    print(f"Categorical features: {len(artifacts.encoders)}")


if __name__ == "__main__":
    main()
