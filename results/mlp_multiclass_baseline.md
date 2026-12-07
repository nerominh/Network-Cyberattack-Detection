# Multiclass MLP baseline findings

## Task and repository inspection

Predict `attack_cat` for one network flow: Analysis, Backdoor, DoS, Exploits,
Fuzzers, Generic, Normal, Reconnaissance, Shellcode, or Worms. This is a ten-class,
single-label task including normal traffic, not classification conditional on a
binary detector. The binary notebooks, evaluator and shared preprocessing were
not modified.

The saved train/validation CSVs retain both targets and original columns.
`load_split()` already returns `(X, label, attack_cat)` and excludes `id`, `label`,
`attack_cat`, and duplicate measurement `is_ftp_login`. The runner enforces an
exact 41-predictor allowlist so unexpected target-derived columns cannot slip in.
The shared transform produces 73 inputs: 35 one-hot columns, 31 log1p-scaled and
seven scaled numeric features. Scalers fit on training only; the baseline adds no
transformation. Normal is checked against the binary label, which is not an input.
Target encoding is fitted on training only and inverse-encoding is checked.

Splits come from `notebook/preprocessing.ipynb`: original training file deduplicated
excluding `id`, 30,000 sampled stratified by `attack_cat`, then 24,000 / 6,000 split
with seed 42. The baseline preserves these splits and never reads the test file.
Existing binary MLPs use T0 `(64,)`, T1 polynomial expansion, T2 `(128,64,32)` and
T3 `(256,)`; their binary F1 scores do not establish multiclass performance.

## Executed baseline

Architecture `73 → 64 (ReLU) → 10 (softmax)`, Adam, learning rate 0.001,
batch 200, L2 alpha 0.001, seed 42, unweighted. Train for all 150 epochs and keep
the earliest maximum validation macro-F1 checkpoint: **epoch 143**. Validation is
used for checkpoint selection; it is not an independent final performance estimate.
Every future comparison should receive the same epoch budget and selection rule.
Post-epoch loss curves are full-split cross-entropy without L2; optimization also
includes L2. `partial_fit` preserves Adam state between epochs. Baseline training
and scoring took approximately six seconds locally; timing varies by machine.

| Metric | Training | Validation |
|---|---:|---:|
| Cross-entropy | 0.4511 | 0.5370 |
| Accuracy | 0.8134 | 0.7868 |
| Macro-F1 | 0.5839 | 0.5225 |
| Weighted-F1 | 0.8132 | 0.7850 |

Normal-traffic false alarm rate: **7.99%**. The macro/weighted gap shows that good
performance on common categories hides much weaker results for several small
classes. Accuracy alone would obscure this. Training loss declines while
validation loss largely plateaus around epochs 50–100, with a modest late rise;
additional epochs do not produce a comparable reduction in validation loss.
The checkpoint rule nevertheless follows macro-F1, not minimum loss.

## Counts and per-category validation performance

| Category | Train | Validation | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Analysis | 355 | 89 | 0.1909 | 0.4719 | 0.2718 |
| Backdoor | 342 | 85 | 0.1609 | 0.1647 | 0.1628 |
| DoS | 848 | 212 | 0.3368 | 0.1509 | 0.2085 |
| Exploits | 4421 | 1105 | 0.7867 | 0.8145 | 0.8004 |
| Fuzzers | 3598 | 899 | 0.6568 | 0.6151 | 0.6353 |
| Generic | 931 | 233 | 0.9095 | 0.7768 | 0.8380 |
| Normal | 11559 | 2890 | 0.8986 | 0.9201 | 0.9092 |
| Reconnaissance | 1675 | 419 | 0.7614 | 0.7160 | 0.7380 |
| Shellcode | 243 | 61 | 0.6667 | 0.6557 | 0.6612 |
| Worms | 28 | 7 | 0.0000 | 0.0000 | 0.0000 |

Normal versus Worms training counts differ by about 413:1. Worms has zero correct
predictions; with seven validation examples, one changes recall by 14.3 percentage
points. More seeds cannot substitute for more independent rare-class examples.

## Largest observed confusions

Rows below are directional; the percentage uses the true category's support.

| True → predicted | Count | Share of true class |
|---|---:|---:|
| Fuzzers → Normal | 242 | 26.9% |
| Normal → Fuzzers | 188 | 6.5% |
| DoS → Exploits | 96 | 45.3% |
| Exploits → Fuzzers | 49 | 4.4% |
| Reconnaissance → Exploits | 43 | 10.3% |
| Backdoor → Analysis | 32 | 37.6% |

Raw and row-normalized matrices are saved as CSV and PNG, and displayed in the
executed notebook. All directed errors are in the `*_confusions.csv` artifact.

### Evidence versus hypotheses

- **Observed:** Fuzzers/Normal is the biggest confused pair. **EDA evidence:**
  some identical input vectors have both binary labels, mostly Fuzzers/Normal.
  **Interpretation:** flow-level ambiguity is consistent with this error pattern,
  but these counts do not prove every confused row is intrinsically ambiguous.
- **Observed:** DoS is frequently called Exploits. **Hypothesis:** both may share
  protocol, timing or response characteristics; the binary EDA does not establish
  the distinguishing patterns between these two attack categories. Class-specific
  feature distributions and held-out permutation analysis are needed.
- **EDA evidence:** `dload`, `dmean` and recent destination/service counts relate
  to binary separation; TTL features have especially strong label association.
  **Hypothesis:** the MLP could use these signals. No feature attribution or TTL
  ablation was run, so learned reliance is unverified. Rare protocol/service
  attack rates could reflect laboratory traffic generation.
- **EDA evidence:** 16 highly correlated feature pairs motivate regularization
  or PCA. **Unverified:** PCA improves category classification; variance retention
  does not guarantee preservation of rare-attack signals.
- Deduplication disproportionately removed Generic (about 90%) and DoS (69%)
  records. Binary balance after deduplication does not imply attack-category balance.

## Leakage and evaluation limitations

No target or target-derived feature is admitted. Label encoding, input alignment,
finite values, train/validation row-ID separation, output count, class order and
softmax probability sums are checked. The test set is not loaded or scored.

However, **286 identical input vectors cross train/validation**, involving 450
training rows and 321 validation rows. All 286 shared vectors have multiple attack
categories. Across both splits, 690 input vectors have multiple categories (this
is a multiclass count, unlike the EDA's 229 conflicting *binary-label* vectors).
Full-record deduplication includes the targets, so it does not eliminate this
input overlap. This limits independence and can make classification ambiguous;
its precise score effect is not measured here. The split is preserved rather than
silently changing the binary experiments. A grouped-input split is a priority.

The EDA's fixed categories and skew choices were designed on the original training
file, which includes later validation rows. New scalers and optional transforms
fit only on training, but the overall preprocessing-design holdout is therefore
not pristine. A stricter follow-up must derive those choices inside training folds.

## Reproduction, artifacts and validation

Run from the repository root:

```sh
.venv/bin/python -m src.multiclass
.venv/bin/python -m unittest discover -s tests -v
```

`notebook/mlp_multiclass.ipynb` was executed successfully from beginning to end.
The baseline was also run through the CLI, producing matching selected epoch and
metrics. Four tests check target-column rejection/alignment/label consistency,
input overlap independent of targets, transformation fit statistics and dimensions,
and an end-to-end multiclass run with no test file present. They verify encoding,
softmax output, probability sums, checkpoint selection and saved confusion matrices.
Synthetic tests validate the optional transformations' plumbing, not their utility.

Artifacts use prefix
`mlp_multiclass_none_64_a0.001_s42_e150_b200_lr0.001_unweighted`.
Summary, history, reports, counts, predictions, confusion tables and metadata are
under `results/`; three plots are under `figures/`. Metadata records split hashes,
versions, feature names, target mapping, selection rule and overlap audit. The
selected pipeline and encoder are saved together under ignored `data/models/`.

## Next experiments in priority order

1. Compare training-only balanced sample weighting against this unweighted baseline,
   preserving architecture and budget. Repeat comparisons across seeds 42/43/44.
   Establish an additional grouped-input split and use more unique training rows
   to address evaluation independence and the rare-class bottleneck.
2. At `(64,)`, compare `none`, `ratios`, `pca95` using the reusable runner. Ratios
   append response byte share, packet share and a no-return flag. PCA retains 95%
   variance across all 73 processed columns (including one-hot indicators), not
   numeric-only PCA. Check rare-class recall before accepting compression.
3. Holding transformation fixed, compare `(64,)`, `(64,32)`, `(64,32,16)` with the
   same budget. Parameter counts differ, so changes cannot be attributed solely
   to depth. Give all candidates the same alpha grid if tuning is added.
4. Perform TTL ablation and class-specific held-out permutation importance before
   claiming that particular traffic measurements drive particular attack types.
5. Freeze model selection before a separate final test evaluation. None was run.
