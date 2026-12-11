# Network Cyberattack Detection

CS-UY 4563 final project by Victoria Jiang and Minh Nguyen.

We classify each network flow in [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) as **attack** or **normal**. We compare 72 models: logistic regression, linear SVM and MLP, each with 4 feature transformations and 6 regularization values. The best model is a small MLP with two hidden layers (64, 32). It reaches 0.924 F1 on validation and 0.882 F1 on the official test set. As an extension, we also train an MLP that predicts the attack family.

## Where to look

Read the notebooks in this order:

| Step | Notebook | What it does |
|---|---|---|
| 1 | [eda.ipynb](notebook/eda.ipynb) | Explores the data and makes the preprocessing decisions |
| 2 | [preprocessing.ipynb](notebook/preprocessing.ipynb) | Builds the shared 24,000 / 6,000 train/validation split and the test set |
| 3 | [lr.ipynb](notebook/lr.ipynb) | Logistic regression: 4 transformations × 6 values of `C` |
| 3 | [svm.ipynb](notebook/svm.ipynb) | Linear SVM: 4 transformations × 6 values of `C` |
| 3 | [mlp.ipynb](notebook/mlp.ipynb) | MLP: 4 architectures × 6 values of `alpha` |
| 4 | [ensemble.ipynb](notebook/ensemble.ipynb) | Combines all 72 runs, picks the best model and tests 3 ensembles |
| 5 | [best_model_test.ipynb](notebook/best_model_test.ipynb) | Evaluates the selected model **once** on the test set, with error analysis |
| Extra | [mlp_multiclass.ipynb](notebook/mlp_multiclass.ipynb) | Multiclass MLP that predicts the attack family (`attack_cat`) |

The other folders:

- [src/](src/) has the code that all notebooks share:
  - [preprocessing.py](src/preprocessing.py): loads the splits and builds the 73 features;
  - [evaluation.py](src/evaluation.py): computes the metrics and draws the plots;
  - [multiclass.py](src/multiclass.py): trains the multiclass MLP;
  - [make_report_figures.py](src/make_report_figures.py): draws the two summary sweep figures.
- [results/](results/) has one CSV per model and transformation, with the training and validation metrics of each run. [all_72_results.csv](results/all_72_results.csv) combines all 72 runs, and [ensemble.csv](results/ensemble.csv) has the ensemble scores.
- [figures/](figures/) has every plot the notebooks and scripts save.

## How to run

Use Python 3.14. From the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/download_dataset.py   # puts the two UNSW-NB15 CSVs in data/
```

Then run the notebooks in the order of the table above, using `.venv` as the kernel and `notebook/` as the working directory (the VS Code settings in this repo already do this). Each notebook runs from top to bottom in one go. `svm.ipynb` is the slowest, at about 40 minutes.

To redraw the summary sweep figures after the notebooks have run:

```sh
.venv/bin/python src/make_report_figures.py
```

The `data/` folder (raw CSVs, splits and saved models) is not committed. The download script and [preprocessing.ipynb](notebook/preprocessing.ipynb) recreate it. The multiclass notebook loads a saved model, so train it first (this also rewrites its files in `results/` and `figures/`):

```sh
.venv/bin/python -m src.multiclass --retrain
```
