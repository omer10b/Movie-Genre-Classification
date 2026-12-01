"""Validate movie inputs and join annual inflation data by release year."""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORICAL = ("Series_Title", "Certificate", "Director")
MOVIE_NUMERIC = ("Released_Year", "IMDB_Rating", "Meta_score", "Gross")
INFLATION_NUMERIC = ("amount", "inflation rate")
TARGET = "Genre"


def read_csv(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    """Read a CSV and validate its required fields."""
    rows = pd.read_csv(path)
    missing = sorted(set(columns) - set(rows.columns))
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}")
    if rows.empty:
        raise ValueError(f"{path.name} has no rows")
    return rows.loc[:, list(columns)].copy()


def load_inflation(path: Path) -> pd.DataFrame:
    """Read one complete numeric row per year."""
    rates = read_csv(path, ("year", *INFLATION_NUMERIC)).apply(pd.to_numeric, errors="raise")
    if not np.isfinite(rates.to_numpy(dtype=float)).all() or not rates["year"].mod(1).eq(0).all():
        raise ValueError("Inflation needs whole-number years and finite amounts and rates")
    if rates["year"].duplicated().any():
        raise ValueError("Inflation data must have at most one row per year")
    return rates.set_index("year")


def load_movies(path: Path, inflation: pd.DataFrame, *, labeled: bool) -> pd.DataFrame:
    """Prepare a complete feature table and preserve movie order when joining."""
    text_columns = (*CATEGORICAL, TARGET) if labeled else CATEGORICAL
    movies = read_csv(path, (*text_columns, *MOVIE_NUMERIC))
    for column in text_columns:
        movies[column] = movies[column].astype("string").str.strip().replace("", pd.NA)
    movies["Gross"] = movies["Gross"].astype("string").str.replace(",", "", regex=False)
    for column in MOVIE_NUMERIC:
        movies[column] = pd.to_numeric(movies[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    movies["Released_Year"] = movies["Released_Year"].where(movies["Released_Year"].mod(1).eq(0))
    if labeled:
        movies = movies.dropna()
    elif movies.isna().any().any():
        raise ValueError("Prediction rows need complete movie features and whole-number release years")
    if movies.empty:
        raise ValueError(f"{path.name} has no complete movie rows")
    joined = movies.join(inflation, on="Released_Year", validate="many_to_one")
    unmatched = joined.loc[joined["amount"].isna(), "Released_Year"].unique()
    if len(unmatched):
        years = ", ".join(str(int(year)) for year in sorted(unmatched)[:5])
        raise ValueError(f"Inflation data is missing movie release years: {years}")
    return joined


def genre_lists(values: pd.Series) -> list[list[str]]:
    """Parse comma-separated genre tags in their listed order."""
    genres = [[tag.strip() for tag in value.split(",") if tag.strip()] for value in values]
    if any(not tags for tags in genres):
        raise ValueError("Each training movie must list at least one genre")
    return genres


def primary_genres(genres: list[list[str]], counts: Counter[str]) -> list[str]:
    """Choose the most frequent training genre for each film, breaking ties by listed order."""
    return [max(tags, key=counts.__getitem__) for tags in genres]
