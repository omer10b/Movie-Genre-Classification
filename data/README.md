# Movie input data

The supplied `Songs genre prediction` notebook reads `imdb_top_1000.csv`
in cell 5 and `Copy of inflation_data.csv` in cell 19. Provide your copies
of the files to reproduce the data inputs. Cell 7 reports 1,000 rows and
16 input columns. Cell 48 shows the saved model table with 713 rows and
nine features, including two inflation fields. Cell indices are zero-based.

| Movie header | Value |
| --- | --- |
| `Series_Title` | Film name |
| `Released_Year` | Whole-number release year |
| `Certificate` | Content certificate |
| `IMDB_Rating` | Numeric IMDb rating |
| `Meta_score` | Numeric review score |
| `Director` | Director name |
| `Gross` | Numeric gross revenue with optional comma separators |
| `Genre` | Comma-separated genre labels for training |

The inflation CSV requires `year`, `amount`, and `inflation rate`, with a
single numeric record per year. Training drops incomplete movie rows.
Prediction requires complete features and matching years. The actor and
director reference lists loaded during exploration are separate from the two
inputs used by the model cells.

This synthetic row illustrates the prediction schema.

~~~csv
Series_Title,Released_Year,Certificate,IMDB_Rating,Meta_score,Director,Gross
Example Film,2000,PG,7.2,72,Example Director,"12,345"
~~~
