"""Train a classifier or run batch prediction for film genres."""

import argparse
import json
import logging
import pickle
from pathlib import Path

from .artifacts import load_pipeline, save_pipeline
from .data import load_inflation, load_movies
from .model import FEATURES, train_and_evaluate

LOGGER = logging.getLogger(__name__)


def _train(args: argparse.Namespace) -> dict:
    movies = load_movies(args.movies, load_inflation(args.inflation), labeled=True)
    inputs = (movies,)
    pipeline, metrics = train_and_evaluate(
        *inputs, model=args.model, seed=args.seed,
        test_size=args.test_size, neighbors=args.neighbors, max_depth=args.max_depth,
    )
    save_pipeline(pipeline, args.model_out)
    LOGGER.info("Saved the %s pipeline to %s", args.model, args.model_out)
    return metrics


def _predict(args: argparse.Namespace) -> dict:
    movies = load_movies(args.movies, load_inflation(args.inflation), labeled=False)
    features = movies.loc[:, list(FEATURES)]
    pipeline = load_pipeline(args.artifact)
    return {"genre": pipeline.predict(features).tolist()}


def _add_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--movies", type=Path, required=True)
    parser.add_argument("--inflation", type=Path, required=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="movie-genre", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train, evaluate, and save a classifier")
    _add_input_arguments(train)
    train.add_argument("--model", choices=("knn", "random-forest"), default="knn")
    train.add_argument("--model-out", type=Path, default=Path("artifacts/movie-genre.joblib"))
    train.add_argument("--seed", type=int, default=1)
    train.add_argument("--test-size", type=float, default=0.2)
    train.add_argument("--neighbors", type=int, default=25)
    train.add_argument("--max-depth", type=int)
    train.set_defaults(run=_train)

    predict = commands.add_parser("predict", help="Apply a trusted local joblib artifact")
    _add_input_arguments(predict)
    predict.add_argument("--artifact", type=Path, required=True)
    predict.set_defaults(run=_predict)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI with an error status for invalid input."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parser().parse_args(argv)
    try:
        result = args.run(args)
    except (OSError, ValueError, EOFError, pickle.UnpicklingError) as error:
        LOGGER.error("%s", error)
        return 1
    print(json.dumps(result, allow_nan=False, indent=2))
    return 0
