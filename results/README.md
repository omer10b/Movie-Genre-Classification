# Original notebook results

The source is the supplied `Songs genre prediction` notebook. The recorded
estimator comes from the object on which the notebook calls `fit` and
`predict`. Cell indices are zero-based.

| Recorded experiment | Estimator | Test fraction | Accuracy | Source |
| --- | --- | ---: | ---: | --- |
| Highest KNN sweep value | KNN, 25 neighbors | 20% | **75.52%** | Cell 53 |
| First printed evaluation | KNN, 24 neighbors | 20% | 74.83% | Cell 55 |
| Second printed evaluation | KNN, 24 neighbors | 25% | 75.42% | Cells 62–64 |

The first sweep enumerates neighbor counts from 1 to 40. Cell 55 uses the
zero-based index of the maximum as the neighbor count, so its model uses
24 neighbors. Both reported splits use `random_state=1`. The notebook
also prints micro-averaged precision, recall, and F1 in cells 56–58 and 65–67.

The second block instantiates a Random Forest as `clf`, then calls `fit`
and `predict` on the earlier KNN `model`. The requested depth changes while
the estimator stays KNN. The package provides Random Forest for local runs.

The notebook selects parameters on the test rows and calculates the genre
frequencies and encodings before splitting. Its gross conversion loop in
cell 49 assigns each successive value to the whole column. The Python
package parses individual rows and fits transformations on the training
partition. These differences affect comparability with the saved results.

[Exact saved metrics](recorded-runs.csv) · [Saved parameter sweeps](parameter-sweeps.csv)
