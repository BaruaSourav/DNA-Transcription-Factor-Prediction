# DNA Transcription Factor Prediction

A k-nearest-neighbours (kNN) model that predicts the DNA-binding preferences of
homeodomain transcription factors from their amino-acid sequence.

Each transcription factor (TF) is described by a 57-residue homeodomain sequence.
Its binding profile is a long vector of binding scores, one score per DNA 8-mer.
The model predicts the whole profile of an unseen TF from the profiles of the
TFs whose sequences are the most similar.

This project was built as a machine-learning coursework exercise.

## Data

| File | Content |
| --- | --- |
| `TF_sequences.txt` | 150 TFs: name and 57-letter homeodomain sequence, tab separated |
| `TF_output.txt` | Binding profiles: one column per TF, ~32,896 rows (one row per DNA 8-mer) |
| `X_train.txt` / `X_unseen.txt` | Sequences split into training and held-out sets |
| `Y_train.txt` / `Y_validation.txt` | Matching binding-profile columns |
| `Y_predicted.txt` | Predicted profiles of the held-out TFs |

In `TF_KNN model development/` the split is the first 120 TFs for training and
the last 30 for the held-out test. In `TF_KNN_CV/` all 150 TFs are kept together,
because the cross validation makes its own folds.

## Method

1. **Distance.** Two distance functions compare two homeodomain sequences:
   * **D1** — counts the mismatches at 15 selected residue positions
     (the positions that contact the DNA).
   * **D2** — the overlap of the two amino-acid sets
     (intersection divided by union, a Jaccard measure).
2. **Neighbours.** Sort the training TFs by distance and keep the nearest `k`.
3. **Prediction.** The predicted profile is the row-wise mean of the profiles of
   those `k` neighbours.
4. **Evaluation.** Compare the predicted profile with the true profile with the
   Spearman rank correlation.

## Model selection

`TF_KNN_CV/` runs 5-fold cross validation over `k = 7, 8, 9` with both distance
functions. The mean Spearman correlation and standard deviation
(`TF_KNN_CV/model_selection_table.txt`):

| k | D1 | D2 |
| --- | --- | --- |
| 7 | 0.7900 ± 0.5255 | 0.7597 ± 0.4979 |
| 8 | 0.7902 ± 0.5328 | 0.7613 ± 0.5031 |
| 9 | 0.7902 ± 0.5385 | 0.7627 ± 0.5078 |

The grid search selects **k = 8 with distance function D1**, which the final
model in `TF_KNN model development/` uses.

## Repository layout

```
TF_KNN model development/   Final model: k = 8, distance D1
  TF_KNN.py / .ipynb        Predicts the 30 held-out TFs -> Y_predicted.txt
TF_KNN_CV/                  Model selection
  Prepare_Training_Files.py Writes X_train.txt and Y_train.txt from the raw data
  TF_KNN_CV.py / .ipynb     5-fold cross validation + grid search
Precision_Recall_Curve/     Independent precision-recall exercise
  PRC_calculator.py/.ipynb  Precision and recall over thresholds 0.400-0.875
  PR_table.txt, PRC.png     Results and plot
Plots/                      Exported figures
```

`Precision_Recall_Curve/` is a separate exercise and does not use the kNN model.
It reads a two-column file of confidence values and true class labels
(`PR_Curve_test_data.txt`), applies every threshold from 0.400 to 0.875 in steps
of 0.025, and draws the precision-recall curve.

## Requirements

* Python 3
* pandas, numpy, scipy
* plotly and kaleido (only for the precision-recall plot)

```bash
pip install pandas numpy scipy plotly kaleido
```

## How to run

Each script reads its input file names from the command line and writes its
output into the current directory, so run it from inside its own folder.

Cross validation and model selection:

```bash
cd TF_KNN_CV
python Prepare_Training_Files.py        # optional: rebuild X_train / Y_train
python TF_KNN_CV.py X_train.txt Y_train.txt
```

Final model (writes `Y_predicted.txt`; `Y_validation.txt` must be in the folder):

```bash
cd "TF_KNN model development"
python TF_KNN.py X_train.txt Y_train.txt X_unseen.txt
```

Precision-recall curve:

```bash
cd Precision_Recall_Curve
python PRC_calculator.py PR_Curve_test_data.txt
```

## Notes

* The scripts were written for pandas 1.x. `DataFrame.append` was removed in
  pandas 2.0, so a current pandas needs `pd.concat` in its place.
* The cross-validation script is slow: it computes the distances again for every
  held-out TF in every fold.
