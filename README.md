# Network Cyberattack Detection

## Run the EDA notebook in VS Code

Use Python 3.14 and open the repository folder in VS Code with the **Python**
and **Jupyter** extensions installed.

Create the project environment from the repository root (macOS/Linux):

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Open `notebook/eda.ipynb`, click **Select Kernel** in the upper right, choose
**Python Environments**, then select **.venv**. Its interpreter is
`.venv/bin/python` inside this repository. If it is not listed, run
**Python: Select Interpreter** from the Command Palette, choose **Enter interpreter
path**, and select that file; then select it as the notebook kernel.

Run the notebook cells in order. The workspace settings use `notebook/` as the
working directory, matching the notebook's `../data` and `../figures` paths.

Download the CSVs into the ignored `data/` directory from the repository root:

```sh
.venv/bin/python scripts/download_dataset.py
```

The script downloads only the two partition CSVs from
`mrwellsdavid/unsw-nb15` on Kaggle, checks their dimensions and matching schemas,
and assigns names by row count rather than trusting Kaggle's swapped filenames.
Existing complete local files are validated and reused. Then use **Run All** in
the notebook. The resulting files are:

- `UNSW_NB15_training_set.csv`: the official training data, 175,341 rows.
- `UNSW_NB15_testing_set.csv`: the official test data, 82,332 rows.

Check row counts rather than trusting downloaded filenames; the notebook notes
that some downloads have these names swapped. The CSVs and `.venv` are not
committed. `requirements.txt` records the package versions used for this setup.

## Retained final multiclass MLP

`notebook/mlp_multiclass.ipynb` displays the sole retained MLP run. Its configuration
is **73 → 64 → 10**, original features (no ratios), ReLU/softmax, Adam, learning
rate 0.001, L2 alpha 0.001, mean-1 training-only class weights with beta 0.5,
batch size 200, seed 42 and 200 epochs. The target is `attack_cat`, including Normal
and all nine attack types. Epoch 167 is the saved maximum-validation-macro-F1
checkpoint. The test set has not been evaluated.

The notebook verifies the saved checkpoint and recomputes metrics/figures without
training. It defines an executable reproduction recipe but does not call it. Training code
is retained in `src/multiclass.py`, using the shared trainer, beta weights
and preprocessing. From the repository root:

```sh
# Show saved metrics without training
.venv/bin/python -m src.multiclass
# Explicitly retrain the chosen run, replacing its matching artifacts
.venv/bin/python -m src.multiclass --retrain
```

Retained results use prefix
`mlp_multiclass_final_none_64_a0.001_s42_e200_b200_lr0.001_balanced_beta0.5`.
The fitted pipeline and target encoder are in the matching joblib file under
ignored `data/models/`. Other MLP training notebooks/results/comparisons have
been removed; logistic-regression/SVM work and EDA/preprocessing remain.
The saved splits retain known ambiguous cross-split inputs, and validation was
used for model selection; these scores are not independent deployment estimates.

### Multiclass artifact index

Below, `<run>` means the retained prefix above. Identity is checked against
`FinalExperiment`, the checkpoint's embedded configuration, metadata hashes,
and the selected history row—not modification dates. Selected-checkpoint
accuracy is **80.28% training / 78.18% validation**, with validation macro-F1
**0.5483**. All 200 epochs remain recorded; the checkpoint is epoch 167.

| Location | Contents and dependency |
|---|---|
| `notebook/mlp_multiclass.ipynb` | Executable checkpoint checks, reports, learning curves, training/validation confusion matrices. Running normally does not train. |
| `src/multiclass.py` → `src/preprocessing.py` | Consolidated experiment/final configurations, beta weights, training, checkpoint selection, model loading and CLI; shared preprocessing stays separate. |
| `data/processed/train.csv`, `val.csv` | Authoritative saved 24,000/6,000-row splits; SHA-256 references are in metadata. Do not resample for reproduction. |
| `data/models/<run>.joblib` | Selected fitted preprocessing/MLP pipeline, target encoder and configuration; required for reporting without retraining. |
| `results/<run>_metadata.json` | Configuration, target mapping, predictor order, split/checkpoint/history hashes, library versions and selection rule. Sole metadata record. |
| `results/<run>.csv` | One unique run-level summary, identified by `<run>`; parameter values, seed, selected epoch, runtime and train/validation metrics. |
| `results/<run>_history.csv` | Complete 200-row epoch history; keep separate from run-level summaries. |
| `results/<run>_{train,val}_report.csv` | Per-class precision, recall, F1 and support; keep separate from run-level summaries. |
| `results/<run>_{counts,weights}.csv` | Train/validation class counts and training-only beta-0.5 weights normalized across training samples to mean 1. |
| `results/<run>_confusion_{raw,normalized}.csv` | Validation matrices in target-encoder order. Training matrices and directed-error tables are recomputed in the notebook. |
| `figures/history_<run>.png` | Learning curves with selected checkpoint marked. |
| `figures/confusion_mlp_multiclass_{training,validation}_{raw,normalized}.png` | Four distinct training/validation matrix figures with short names, regenerated from the selected checkpoint. Other experiments keep run-specific names to avoid replacing these figures. |
| `results/<run>_findings.md` | Retained interpretation, metrics and earlier cleanup provenance. |

Metric definitions: accuracy is fraction correct; macro-F1 averages over ten
categories equally; weighted-F1 uses class support. All recorded split metrics
are unweighted, and recorded cross-entropy excludes both L2 and training sample
weights. Training optimizes weighted cross-entropy with sklearn L2. Normal false
alarm rate is the fraction of true Normal rows predicted as any attack.

To reproduce the **reports and figures**, select `.venv/bin/python` as the notebook
kernel and run its cells in order. The training recipe is defined but not called.
To deliberately **retrain**, use the `--retrain` command above (it replaces this
run's artifacts), then rerun the notebook to recreate its full figure set.
`requirements.txt` and metadata record the software environment. The notebook imports `train_final()` as its explicit reproduction entry point;
this function also exports the training weights.
Raw datasets and `notebook/preprocessing.ipynb` remain as split provenance; the
saved split hashes are authoritative. Raw/processed data and the model bundle
are ignored local files, so a Git checkout alone does not include them.

Cleanup audit: only one multiclass run-level summary remains, with no duplicate
rows or compatible historical summaries to merge. Histories and per-class tables
were retained separately. The two audit JSONs, per-row predictions and derived
error-table exports were removed in earlier cleanup, not this pass; optional
exports remain disabled by default. No additional experiment artifacts were
confirmed redundant. Three generated `src/__pycache__/multiclass*.pyc` files were
removed; imports may regenerate them. No archive directory was created.
Unrelated LR/SVM results, EDA figures, download staging files, datasets, shared
utilities, and pre-existing working-tree changes were retained. Alternative
transformation helpers in the trainer remain source code, not disposable results.

The former `multiclass_beta.py` and `multiclass_final.py` definitions now live in
`src/multiclass.py`; imports use this single module. Run identifiers and saved
checkpoint/history/result filenames remain unchanged.
