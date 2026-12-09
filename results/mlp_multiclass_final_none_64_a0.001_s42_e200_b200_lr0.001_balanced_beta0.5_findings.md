# Retained final multiclass MLP: 200-epoch run

This is the sole retained MLP training run. It uses 73 original preprocessed
features, one hidden layer `(64,)`, ReLU/ten softmax outputs, Adam, learning rate
0.001, alpha 0.001, batch size 200, seed 42 and 200 epochs. Training-only class
weights `(N/(K*n_c))**0.5` are normalized across training samples to mean 1.
The target is `attack_cat`, including Normal and nine attack categories.

All 200 epochs were trained. The earliest maximum validation macro-F1 selects
**epoch 167**, which is the saved checkpoint.

| Metric | Training | Validation |
|---|---:|---:|
| Accuracy | 80.28% | 78.18% |
| Macro-F1 | 0.6155 | 0.5483 |
| Weighted-F1 | 0.8155 | 0.7956 |

Normal false-alarm rate: 13.88%. Curves use
ordinary unweighted cross-entropy without L2; optimization uses training weights
plus L2. These are validation-selection results, not final test-set performance.
The test set has not been evaluated. The known cross-split ambiguous input vectors
and limited minority support still constrain interpretation.

Retained code: `src/multiclass.py` (trainer, final configuration and beta support)
and `src/preprocessing.py`.
`notebook/mlp_multiclass.ipynb` displays only this run, without retraining by default.

From the repository root:

```sh
# Display saved metrics; does not train
.venv/bin/python -m src.multiclass
# Explicitly retrain the same chosen configuration and replace its artifacts
.venv/bin/python -m src.multiclass --retrain
```

Summary, config metadata, counts, training weights, full history, per-class reports,
validation confusion tables and figures are preserved under `mlp_multiclass_final_none_64_a0.001_s42_e200_b200_lr0.001_balanced_beta0.5`.
The selected pipeline/encoder bundle is `data/models/mlp_multiclass_final_none_64_a0.001_s42_e200_b200_lr0.001_balanced_beta0.5.joblib`.
Load it with `load_final_model()` and decode the pipeline's integer predictions
with the bundle's `target_encoder.inverse_transform(...)`.

Other MLP notebooks, runs and comparison artifacts were moved to Trash, including
binary MLP experiments and the 300-epoch model. The chosen run's original metrics,
figures and checkpoint are unchanged. EDA/preprocessing, raw/processed datasets,
and all non-MLP work are preserved. No training took place during cleanup.

Minimal result layout: `_metadata.json` is the sole run record, including checkpoint
and history hashes. Redundant verification JSONs, per-row predictions, derived
error-table CSVs and training confusion CSVs were moved to Trash. The notebook
recomputes those tables from the unchanged checkpoint and retains their figures.
Optional test modules were removed; beta configuration support is now in `src/multiclass.py`.

Confusion figure filenames are now
`figures/confusion_mlp_multiclass_{training,validation}_{raw,normalized}.png`.
The notebook and trainer share the naming helper in `src/multiclass.py`.
The original run identifier, checkpoint, history and numeric results are unchanged.
