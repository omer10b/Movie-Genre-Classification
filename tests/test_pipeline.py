import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import pandas as pd

from movie_genre.data import genre_lists, load_inflation, load_movies, primary_genres
from movie_genre.model import train_and_evaluate


def write_fixture(folder: Path) -> tuple[Path, Path]:
    """Write a synthetic movie table and two annual records in reverse year order."""
    movies = pd.DataFrame([
        {
            "Series_Title": f"Example Film {i}", "Released_Year": 2000 + i % 2,
            "Certificate": "PG" if i % 2 else "R", "Director": f"Director {i % 3}",
            "Genre": "Comedy" if i % 2 else "Action",
            "IMDB_Rating": 7.0 + i / 100, "Meta_score": 60 + i % 3,
            "Gross": f"{1000 + 1500 * i:,}",
        }
        for i in range(40)
    ])
    inflation = pd.DataFrame({
        "year": [2001, 2000], "amount": [2.1, 1.8], "inflation rate": [0.03, 0.02],
    })
    movies_path, inflation_path = folder / "movies.csv", folder / "inflation.csv"
    movies.to_csv(movies_path, index=False)
    inflation.to_csv(inflation_path, index=False)
    return movies_path, inflation_path


class PipelineTests(unittest.TestCase):
    def test_gross_and_inflation_match_each_movie(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            movies, inflation = write_fixture(Path(folder))
            rows = load_movies(movies, load_inflation(inflation), labeled=True)
            self.assertEqual(rows["Gross"].iloc[:2].tolist(), [1000, 2500])
            self.assertEqual(rows["amount"].iloc[:2].tolist(), [1.8, 2.1])

    def test_genre_selection_preserves_multiword_tags_and_tie_order(self) -> None:
        candidates = genre_lists(pd.Series(["Comedy, Sci Fi", "Sci Fi, Action", "Comedy, Action"]))
        counts = Counter({"Sci Fi": 3, "Action": 1, "Comedy": 1})
        self.assertEqual(primary_genres(candidates, counts), ["Sci Fi", "Sci Fi", "Comedy"])

    def test_duplicate_inflation_years_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "inflation.csv"
            path.write_text("year,amount,inflation rate\n2000,2,0.01\n2000,2.1,0.01\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "one row per year"):
                load_inflation(path)

    def test_selected_random_forest_is_the_estimator_fitted(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            movies, inflation = write_fixture(Path(folder))
            rows = load_movies(movies, load_inflation(inflation), labeled=True)
            pipeline, report = train_and_evaluate(
                rows, model="random-forest", seed=1, test_size=0.25, neighbors=25, max_depth=3,
            )
            classifier = pipeline.named_steps["classifier"]
            self.assertEqual(classifier.max_depth, 3)
            self.assertTrue(classifier.estimators_)
            self.assertEqual(report["model"], "random-forest")

    def test_cli_handles_unseen_titles(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            movies, inflation = write_fixture(root)
            artifact, unseen = root / "model.joblib", root / "new_movies.csv"
            rows = pd.read_csv(movies).drop(columns="Genre").head(2).copy()
            rows["Series_Title"] = ["Unseen film A", "Unseen film B"]
            rows.to_csv(unseen, index=False)
            training = self.run_cli("train", "--movies", str(movies), "--inflation", str(inflation),
                                    "--model-out", str(artifact))
            self.assertEqual(training.returncode, 0, training.stderr)
            self.assertEqual(json.loads(training.stdout)["model"], "knn")
            prediction = self.run_cli("predict", "--movies", str(unseen), "--inflation", str(inflation),
                                      "--artifact", str(artifact))
            self.assertEqual(prediction.returncode, 0, prediction.stderr)
            labels = json.loads(prediction.stdout)["genre"]
            self.assertEqual(len(labels), 2)
            self.assertTrue(set(labels).issubset({"Action", "Comedy"}))

    @staticmethod
    def run_cli(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "movie_genre", *args], capture_output=True, text=True, check=False,
        )
