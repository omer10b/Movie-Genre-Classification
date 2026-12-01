# Movie Genre Classification

This project predicts a single genre for an IMDb-listed film from title,
release year, certificate, rating, metascore, director, gross revenue, and
annual inflation data. It uses pandas for data preparation, scikit-learn
for classification, and Joblib for local model storage.

The original notebook's KNN sweep peaks at **75.52% accuracy** with 25
neighbors. The printed evaluation scores are **74.83%** and **75.42%** with
24 neighbors on different splits. [Saved results and model attribution](results/README.md)

## Data and target

The source notebook is titled `Songs genre prediction`. Its research question
and training cells concern film genres and use `imdb_top_1000.csv`. The saved
outputs show **1,000 input films** and **713 rows in the model table**.
The [data guide](data/README.md) lists the original input files and schema.

Each film can have several genre tags. The notebook picks the listed genre
with the highest frequency in the dataset. The packaged version calculates
those frequencies on the training partition and breaks ties using listed
order. The results describe a single target per film in an IMDb top-list
dataset with ratings and gross revenue already available.

## Pipeline

~~~mermaid
flowchart TD
    Movies["Movie table"] --> Join["Validate and join by release year"]
    Inflation["Annual inflation table"] --> Join
    Join --> Split["Train and test partitions"]
    Split --> Fit["Fit genre ranking, feature encoder, and classifier"]
    Split --> Score["Score test rows"]
    Fit --> Score
    Fit --> Save["Save fitted pipeline for prediction"]
~~~

The package parses each gross value separately, joins annual records by year,
and fits one-hot encoding and numeric scaling on training rows. It provides
KNN and Random Forest as local experiment options. Training outputs test
accuracy, macro F1, and a most-frequent-label baseline for that run.

## Install and run

Use Python 3.11 or 3.12.

~~~bash
git clone https://github.com/omer10b/Movie-Genre-Classification.git
cd Movie-Genre-Classification
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
~~~

On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1`. Place your movie
and inflation CSVs in `data/`. The commands show example paths.

~~~bash
movie-genre train --movies data/imdb_top_1000.csv --inflation data/inflation_data.csv --model knn --neighbors 25
movie-genre train --movies data/imdb_top_1000.csv --inflation data/inflation_data.csv --model random-forest --model-out artifacts/random-forest.joblib
movie-genre predict --movies data/new_movies.csv --inflation data/inflation_data.csv --artifact artifacts/movie-genre.joblib
~~~

Prediction returns a JSON object with a `genre` array in CSV row order. It
needs the same feature columns and the inflation records for those years.
Load artifacts you trust. A dataset-backed run requires the original CSVs.

## Repository layout

| Path | Purpose |
| --- | --- |
| [`src/movie_genre/`](src/movie_genre/) | Input preparation, training, evaluation, artifacts, and CLI |
| [`data/`](data/README.md) | Movie and inflation tables |
| [`results/`](results/README.md) | Original score record and notebook limitations |
| [`tests/`](tests/) | Automated tests with synthetic movie fixtures |
| [`.github/workflows/`](.github/workflows/) | GitHub Actions for Python 3.11 and 3.12 |

Run `python -m unittest discover -s tests -v` to check the package. Integrate
feature and documentation branches through `develop`, and merge reviewed
changes into `main`.

The repository is published without a software license.
