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

## Multiclass attack-category MLP

The binary notebooks and shared preprocessing remain unchanged. The new
`notebook/mlp_multiclass.ipynb` runs a one-hidden-layer baseline and displays the
saved class counts, loss curves, classification reports and confusion matrices.
The target is `attack_cat`: **Normal plus all nine available attack categories**.

From the repository root:

```sh
.venv/bin/python -m src.multiclass
.venv/bin/python -m unittest discover -s tests -v
```

The baseline is `73 → 64 → 10`, ReLU/softmax, Adam, learning rate 0.001,
batch size 200, alpha 0.001, seed 42, and a fixed **150-epoch budget**. Each epoch
uses the full saved training split. The earliest checkpoint attaining the highest
validation macro-F1 is retained. Curves show post-epoch **unpenalized cross-entropy**
on both full splits; training also uses L2 regularization. This explicit epoch
loop preserves Adam state and avoids sklearn's accuracy-based internal early
stopping. Validation selects the checkpoint, so reported validation scores are
selection estimates, not an independent final assessment. No test file is loaded.

`load_split()` already returns `(X, binary_label, attack_cat)`. The runner uses the
third value as target, fits its label encoder on training categories only, and
checks its round trip and probability-column ordering. It rejects extra input
columns, missing data, misaligned indices, target/label disagreements and row-ID
overlap. Inputs are restricted to the 41 explicitly listed shared predictors:
`id`, `label`, `attack_cat`, `is_ftp_login` and any unexpected derived columns are
excluded/rejected. The binary label is used only for an integrity check.

Results are separate from the binary result files: `results/mlp_multiclass_*` holds
summary metrics, epoch history, train/validation class reports, counts, validation
predictions, confusion matrices and metadata (including split hashes, library
versions and overlap audit). Plots go to `figures/`. A fitted pipeline and target
encoder are saved together under ignored `data/models/`; load only trusted joblib
files. Decode its integer predictions with `target_encoder.inverse_transform()`.
See [the baseline findings](results/mlp_multiclass_baseline.md).

### Controlled comparisons

Use the same saved splits, seed, alpha, batch size, learning rate and epoch budget
for the first comparison. Each command changes only the specified factor:

```sh
# Same 73 inputs, more hidden layers
.venv/bin/python -m src.multiclass --layers 64 32
.venv/bin/python -m src.multiclass --layers 64 32 16

# Same one-layer network, alternative input representations
.venv/bin/python -m src.multiclass --transformation ratios
.venv/bin/python -m src.multiclass --transformation pca95

# Separate imbalance experiment; weights calculated from training targets only
.venv/bin/python -m src.multiclass --balanced
```

`none` uses only shared preprocessing. `ratios` appends three standardized raw-flow
measurements: destination byte share, destination packet share, and a no-return-
packet indicator (76 total inputs). `pca95` applies full-SVD PCA retaining 95% of
variance **after all 73 shared outputs**, including categorical indicators; it
may lose rare-class information and makes feature interpretation harder. It is
not numeric-only PCA. Both alternatives are implemented but not included in the
baseline run. All fitted transforms see training data only. Architecture width
and depth change parameter count, so these are architecture comparisons, not
strict equal-capacity depth experiments.

Every configuration receives one 150-epoch run and the same checkpoint-selection
rule by default. Do not give promising candidates larger tuning budgets silently.
Repeat the same candidate set at seeds 42, 43 and 44 before drawing conclusions;
select on macro-F1 with per-class recall and Normal false alarms as guardrails.
Use the same alpha grid for every candidate if regularization tuning is added.
After freezing the full selection procedure, use the test set for final reporting
in a separate, explicitly requested evaluation; the runner intentionally has no
`--test` option.

The existing splits contain ambiguous, identical feature vectors across train and
validation; the runner audits and reports them without changing shared data.
Also, the fixed category lists and skew decisions came from the EDA on the whole
original training file, including rows later assigned to validation. Reusing them
preserves project comparability but does not constitute a completely independent
preprocessing-design holdout. A stricter follow-up should group identical inputs
before splitting and derive preprocessing choices inside training folds.
