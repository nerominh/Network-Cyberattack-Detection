# Network Cyberattack Detection

CS-UY 4563 final project by Victoria Jiang and Minh Nguyen.

We classify each network flow in [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) as **attack** or **normal**. We compare 72 models (logistic regression, linear SVM and MLP, each with 4 feature transformations and 6 regularization values). The best model is a small MLP with two hidden layers (64, 32), which reaches 0.924 F1 on validation and 0.882 F1 on the official test set. As an extension, we also train an MLP that predicts the attack family.

## Notebooks and the order to run them

Each notebook also mentions at the top which notebooks it needs.

| Step | Notebook | What it does | Needs |
|---|---|---|---|
| 1 | [eda_preprocessing_data.ipynb](notebook/eda_preprocessing_data.ipynb) | Part 1 explores the data and makes the preprocessing decisions. Part 2 builds the shared 24,000 / 6,000 train/validation split and the test set, and saves them to `data/processed/` | The raw CSVs in `data/` |
| 2 | [lr.ipynb](notebook/lr.ipynb) | Logistic regression, 4 transformations × 6 values of `C` | Step 1 |
| 2 | [svm.ipynb](notebook/svm.ipynb) | Linear SVM, 4 transformations × 6 values of `C` | Step 1 |
| 2 | [mlp.ipynb](notebook/mlp.ipynb) | MLP, 4 architectures × 6 values of `alpha` | Step 1 |
| 3 | [ensemble.ipynb](notebook/ensemble.ipynb) | Combines all 72 runs, picks the best model and tests 3 ensembles | All three step 2 notebooks |
| 4 | [best_model_test.ipynb](notebook/best_model_test.ipynb) | Evaluates the selected model **once** on the test set, with error analysis | Step 3 |
| Extra | [mlp_multiclass.ipynb](notebook/mlp_multiclass.ipynb) | Multiclass MLP that predicts the attack family (`attack_cat`) | Step 1, and the retrain command below |

The three step 2 notebooks don't depend on each other, so they can run in any order.

The rest of the repo is organized as follows.

- [src/](src/) has the code that all notebooks share.
  - [preprocessing.py](src/preprocessing.py) loads the splits and builds the 73 features.
  - [evaluation.py](src/evaluation.py) computes the metrics and draws the plots.
  - [multiclass.py](src/multiclass.py) trains the multiclass MLP.
  - [make_report_figures.py](src/make_report_figures.py) draws the two summary sweep figures.
- [results/](results/) has one CSV per model and transformation, with the training and validation metrics of each run. [all_72_results.csv](results/all_72_results.csv) combines all 72 runs, and [ensemble.csv](results/ensemble.csv) has the ensemble scores.
- [figures/](figures/) has every plot the notebooks and scripts save.

## Getting the data

The data is not committed. We use the official training and testing partitions of UNSW-NB15 from [Kaggle](https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15). Use Python 3.14, and from the repository root run

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/download_dataset.py
```

The script downloads the two CSVs, checks their size and columns, and saves them as `data/UNSW_NB15_training_set.csv` (175,341 rows) and `data/UNSW_NB15_testing_set.csv` (82,332 rows). If Kaggle asks you to sign in, set up a Kaggle API token first.

To download them by hand instead, get `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` from the Kaggle page. Kaggle has the two names swapped, so save the **175,341-row** file as `data/UNSW_NB15_training_set.csv` and the **82,332-row** file as `data/UNSW_NB15_testing_set.csv`. Running the script afterwards checks that the files are right.

## How to run

Run the notebooks in the order of the table above, using `.venv` as the kernel and `notebook/` as the working directory (the VS Code settings in this repo already do this). Each notebook runs from top to bottom in one go, and `svm.ipynb` is the slowest at about 40 minutes.

After the ensemble notebook, the summary sweep figures can be redrawn with

```sh
.venv/bin/python src/make_report_figures.py
```

The multiclass notebook loads a saved model that isn't committed, so train it once before running the notebook (this also rewrites its files in `results/` and `figures/`).

```sh
.venv/bin/python -m src.multiclass --retrain
```

## Random seeds

Every random step uses the seed 42. It's set as `RANDOM_STATE` in [src/preprocessing.py](src/preprocessing.py) and imported by the notebooks and by `src/multiclass.py` (Part 1 of the EDA notebook sets the same value directly). This covers the train/validation split, every model's `random_state` (including PCA, K-means and the MLPs), the cross-validation folds, the bootstrap resamples and the plotting samples. Rerunning the notebooks in order gives the same splits and the same results.
