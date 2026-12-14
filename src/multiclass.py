#Reproducible attack_cat experiments for the multiclass MLP (the binary modules are left as they are)

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
from io import StringIO
import json
from pathlib import Path
import platform
import time

import joblib
import matplotlib
matplotlib.use("Agg")  # save figures to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score, log_loss)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, LabelEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from src.preprocessing import (CAT_COLS, DATA, LOG_COLS, NOT_FEATURES,
                               RANDOM_STATE, SCALE_COLS, build_preprocessor, load_split)

# Repo root, so results and figures end up in the right folders wherever this is run from
ROOT = Path(__file__).resolve().parents[1]


# One training setup. The defaults are where we started before tuning, and the name
# property turns the settings into a file name, so every run saves to its own files.
@dataclass(frozen=True)
class Experiment:
    layers: tuple = (64,)
    transformation: str = "none"
    alpha: float = 0.001
    seed: int = RANDOM_STATE
    epochs: int = 150
    batch_size: int = 200
    learning_rate: float = 0.001
    balanced: bool = False

    # Catch impossible settings right away instead of halfway through training
    def __post_init__(self):
        if not self.layers or any(n <= 0 for n in self.layers):
            raise ValueError("At least one positive hidden-layer width is required")
        if self.epochs < 1 or self.batch_size < 1 or self.learning_rate <= 0 or self.alpha < 0:
            raise ValueError("Invalid training budget or optimizer settings")
        if self.transformation not in ("none", "pca95", "ratios"):
            raise ValueError("Unknown transformation")

    @property
    def name(self):
        layers = "x".join(map(str, self.layers))
        return (f"mlp_multiclass_{self.transformation}_{layers}_a{self.alpha:g}"
                f"_s{self.seed}_e{self.epochs}_b{self.batch_size}"
                f"_lr{self.learning_rate:g}_{'balanced' if self.balanced else 'unweighted'}")


# The class-weight study. It trains for 200 epochs and weighs each class by
# (N / (K * count)) ** beta, so beta = 0 means no weighting and beta = 1 means fully balanced.
@dataclass(frozen=True)
class BetaExperiment(Experiment):
    epochs: int = 200
    balanced: bool = True
    weight_beta: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if self.weight_beta not in (0, 0.5, 1):
            raise ValueError("This study supports beta=0, 0.5 or 1")
        # balanced has to agree with beta, otherwise the file name would be misleading
        if self.balanced != (self.weight_beta > 0):
            raise ValueError("balanced must indicate whether beta is positive")

    @property
    def name(self):
        return super().name + f"_beta{self.weight_beta:g}_weight_study"


# The run we kept (beta = 0.5). Its files are named mlp_multiclass_final_...
@dataclass(frozen=True)
class FinalExperiment(BetaExperiment):
    weight_beta: float = 0.5

    @property
    def name(self):
        return super().name.replace("mlp_multiclass_", "mlp_multiclass_final_", 1).removesuffix("_weight_study")


# The settings of the final model, used by the notebook and by --retrain
FINAL_CONFIG = FinalExperiment()


# Every table we save, and the name of its row index (None means a plain row number)
TABLE_INDEX = {
    "history": "epoch", "counts": "category", "weights": "category",
    "train_report": "category", "val_report": "category",
    "confusion_raw": "true", "confusion_normalized": "true",
    "confusions": None, "predictions": None,
}


# Save one summary row for the run, plus every detail table in one long CSV with one row
# per cell (run_id, table, row, column, value), so no number gets rounded or lost
def save_result_tables(summary, tables, results_dir, run_id):
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = summary.copy()
    summary["run_id"] = run_id
    records = []
    for name, table in tables.items():
        if name not in TABLE_INDEX or not table.index.is_unique or not table.columns.is_unique:
            raise ValueError(f"Invalid result table: {name}")
        for row in table.index:
            for column in table.columns:
                # Read the column directly, since iterrows can turn integers into floats.
                records.append((run_id, name, str(row), str(column), str(table.at[row, column])))
    details = pd.DataFrame(records, columns=["run_id", "table", "row", "column", "value"])
    summary_path = results_dir / f"{run_id}_summary.csv"
    details_path = results_dir / f"{run_id}_details.csv"
    summary.to_csv(summary_path, index=False)
    details.to_csv(details_path, index=False)
    return summary_path, details_path


# Load the two result CSVs back. We stop if they hold more than one run or if a table cell
# shows up twice, because then we couldn't trust which numbers belong to the final model.
def load_results(config=FINAL_CONFIG, results_dir=None):
    results_dir = Path(results_dir or ROOT / "results")
    summary = pd.read_csv(results_dir / f"{config.name}_summary.csv", float_precision="round_trip")
    details = pd.read_csv(results_dir / f"{config.name}_details.csv", dtype=str, keep_default_na=False)
    if (len(summary) != 1 or summary.run_id.tolist() != [config.name]
            or set(details.run_id) != {config.name}
            or details.duplicated(["table", "row", "column"]).any()):
        raise ValueError("Results must contain exactly one matching run and unique table cells")
    return summary, details


# Turn one table from the long details file back into its original wide shape, with the
# same row and column order and the same precision
def result_table(details, name):
    if name not in TABLE_INDEX:
        raise ValueError(f"Unknown result table: {name}")
    cells = details.loc[details.table == name]
    if cells.empty:
        raise ValueError(f"Missing result table: {name}")
    rows, columns = cells.row.unique(), cells.column.unique()
    if len(cells) != len(rows) * len(columns):
        raise ValueError(f"Incomplete result table: {name}")
    wide = cells.pivot(index="row", columns="column", values="value").reindex(index=rows, columns=columns)
    wide.index.name = TABLE_INDEX[name] or "row"
    wide.columns.name = None
    # The round-trip parser reads the stored floats back exactly.
    reconstructed = pd.read_csv(StringIO(wide.to_csv()), index_col=0, float_precision="round_trip")
    reconstructed.index.name = TABLE_INDEX[name]
    return reconstructed

# The final run gets short figure names (the ones in figures/), and every other experiment
# gets its run name in the file name, so it can never overwrite them
def confusion_figure_name(split, kind, run_name=None):
    split_names = {"train": "training", "val": "validation"}
    if split not in split_names or kind not in ("raw", "normalized"):
        raise ValueError("Expected train/val and raw/normalized")
    if run_name is None or run_name == FINAL_CONFIG.name:
        return f"confusion_mlp_multiclass_{split_names[split]}_{kind}.png"
    split_tag = "train_" if split == "train" else ""
    return f"confusion_{run_name}_{split_tag}{kind}.png"


# Sanity checks before training. We stop if the rows don't line up, if any column other than
# the 41 shared inputs sneaks in (a target, for example) or if a label looks wrong.
def validate_data(X, binary, target):
    expected = set(CAT_COLS + LOG_COLS + SCALE_COLS)
    if set(X.columns) != expected or X.columns.duplicated().any():
        raise ValueError("Predictors must be exactly the 41 shared, non-target columns")
    if not X.index.equals(target.index) or not X.index.equals(binary.index):
        raise ValueError("Feature/target index alignment mismatch")
    if X.empty or X.isna().any().any() or target.isna().any() or binary.isna().any():
        raise ValueError("Empty data or missing values")
    if not target.map(lambda v: isinstance(v, str) and bool(v) and v == v.strip()).all():
        raise ValueError("Expected nonempty, whitespace-normalized category strings")
    # attack_cat and label have to agree (Normal ---> 0, any attack ---> 1)
    if not binary.isin([0, 1]).all() or not np.array_equal(
            binary.to_numpy(), target.ne("Normal").astype(int).to_numpy()):
        raise ValueError("attack_cat and binary label disagree")
    # log1p needs values of 0 or more
    numeric = X[LOG_COLS + SCALE_COLS].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (X[LOG_COLS] < 0).any().any():
        raise ValueError("Nonfinite numeric features or negative log1p inputs")


# The ratio features we tried (they didn't help). They measure how much of the traffic comes
# back from the destination, plus a flag for flows with no reply at all. The +1 avoids dividing by zero.
def response_features(X):
    return np.column_stack([
        X.dbytes / (X.sbytes + X.dbytes + 1),
        X.dpkts / (X.spkts + X.dpkts + 1),
        X.dpkts.eq(0).astype(float),
    ])


# The feature pipeline for each transformation we tried. The final model uses "none",
# which is just the shared 73 features.
def build_features(transformation):
    base = build_preprocessor()
    if transformation == "none":
        return base
    if transformation == "pca95":
        # PCA sees all 73 processed columns (this was only explored, it is not the baseline).
        return make_pipeline(base, PCA(n_components=0.95, svd_solver="full"))
    if transformation == "ratios":
        return FeatureUnion([
            ("shared", base),
            ("response", make_pipeline(FunctionTransformer(response_features), StandardScaler())),
        ])
    raise ValueError("Unknown transformation")


# Count how many identical inputs show up in both train and validation (by hashing each row),
# and how many of those have different categories. No test data is read here.
def split_audit(X_train, cat_train, X_val, cat_val):
    both = pd.concat([X_train, X_val], ignore_index=True)
    hashes = pd.util.hash_pandas_object(both, index=False)
    a, b = hashes.iloc[:len(X_train)], hashes.iloc[len(X_train):]
    shared = set(a) & set(b)
    labels = pd.DataFrame({"hash": hashes, "category": pd.concat(
        [cat_train, cat_val], ignore_index=True)})
    conflicting = labels.groupby("hash")["category"].nunique().gt(1)
    return {
        "train_duplicate_feature_rows": int(a.duplicated().sum()),
        "val_duplicate_feature_rows": int(b.duplicated().sum()),
        "shared_feature_vectors": len(shared),
        "train_rows_with_shared_features": int(a.isin(shared).sum()),
        "val_rows_with_shared_features": int(b.isin(shared).sum()),
        "shared_vectors_with_multiple_categories": int(conflicting.reindex(list(shared)).sum()),
        "all_vectors_with_multiple_categories": int(conflicting.sum()),
    }


# The four numbers we track after every epoch, computed from the predicted probabilities
def score(y, probabilities, classes):
    predicted = probabilities.argmax(axis=1)
    return {
        "loss": log_loss(y, probabilities, labels=classes),
        "accuracy": accuracy_score(y, predicted),
        "macro_f1": f1_score(y, predicted, labels=classes, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, predicted, labels=classes, average="weighted", zero_division=0),
    }


# Class weights from the training counts only. Rarer classes weigh more, beta controls by how
# much, and the weights are scaled so that their average over the training rows is 1.
def training_sample_weights(y, beta):
    y = np.asarray(y)
    if (y.ndim != 1 or not len(y) or not np.issubdtype(y.dtype, np.integer)
            or not np.isfinite(beta) or beta < 0):
        raise ValueError("Expected encoded training labels and nonnegative finite beta")
    classes = np.unique(y)
    if not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("Training labels must be contiguous integers starting at zero")
    counts = np.bincount(y)
    weights = (len(y) / (len(classes) * counts[y])) ** beta
    return weights / weights.mean()


# The transformed train and validation matrices, fitted once on training and then frozen
# (read-only), so several runs can reuse them instead of rebuilding the features every time
@dataclass(frozen=True)
class PreparedFeatures:
    transformation: str
    features: object
    train_frame: pd.DataFrame
    val_frame: pd.DataFrame
    train_matrix: np.ndarray
    val_matrix: np.ndarray


# Build the features once. Every transformation here is unsupervised, and each one is
# fitted on train only.
def prepare_features(X_train, X_val, transformation="none"):
    features = build_features(transformation)
    A = features.fit_transform(X_train)
    B = features.transform(X_val)
    A.setflags(write=False)
    B.setflags(write=False)
    return PreparedFeatures(transformation, features, X_train.copy(deep=True),
                            X_val.copy(deep=True), A, B)


# Train one epoch at a time with partial_fit, which keeps Adam's state between epochs. Every
# candidate gets the same number of epochs, and we keep the earliest checkpoint with the best
# validation macro-F1. The losses we record are the cross-entropy on the full train and
# validation sets after each epoch, without the L2 penalty, so the two can be compared
# directly (MLP.loss_ can't be used for that).
def fit_epochs(X_train, y_train, X_val, y_val, config, prepared=None):
    # Labels have to be 0, 1, 2, ..., and validation can't have a class that training never saw
    classes = np.arange(len(np.unique(y_train)))
    if len(classes) < 3 or not np.array_equal(np.unique(y_train), classes):
        raise ValueError("Expected contiguous encoded multiclass training targets")
    if not np.isin(y_val, classes).all():
        raise ValueError("Validation contains an unseen target")
    # Fit the features now, or reuse cached ones if they were built for exactly this data
    if prepared is None:
        features = build_features(config.transformation)
        A = features.fit_transform(X_train, y_train)
        B = features.transform(X_val)
    else:
        if (prepared.transformation != config.transformation
                or not X_train.equals(prepared.train_frame)
                or not X_val.equals(prepared.val_frame)
                or not X_train.index.equals(prepared.train_frame.index)
                or not X_val.index.equals(prepared.val_frame.index)):
            raise ValueError("Cached features do not match the requested data/transformation")
        features = deepcopy(prepared.features)
        A, B = prepared.train_matrix, prepared.val_matrix
    if not np.isfinite(A).all() or not np.isfinite(B).all() or A.shape[1] != B.shape[1]:
        raise ValueError("Invalid transformed feature matrices")
    # early_stopping is off because we pick the best epoch ourselves
    mlp = MLPClassifier(hidden_layer_sizes=config.layers, activation="relu", solver="adam",
                        alpha=config.alpha, batch_size=config.batch_size,
                        learning_rate_init=config.learning_rate, early_stopping=False,
                        random_state=config.seed, shuffle=True)
    # Sample weights, either the beta weighting or plain balanced weights
    weights = None
    beta = getattr(config, "weight_beta", None)
    if beta is not None:
        weights = training_sample_weights(y_train, beta)
    elif config.balanced:
        counts = np.bincount(y_train)
        weights = len(y_train) / (len(classes) * counts[y_train])
    # Score both splits after every epoch and remember the best checkpoint so far
    history, best, best_epoch, best_score = [], None, None, -np.inf
    for epoch in range(1, config.epochs + 1):
        mlp.partial_fit(A, y_train, classes=classes, sample_weight=weights)
        if mlp.out_activation_ != "softmax" or mlp.n_outputs_ != len(classes):
            raise ValueError("Expected one softmax output per category")
        if not np.array_equal(mlp.classes_, classes):
            raise ValueError("Unexpected class/probability column order")
        row = {"epoch": epoch}
        for name, matrix, target in [("train", A, y_train), ("val", B, y_val)]:
            p = mlp.predict_proba(matrix)
            if not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1):
                raise ValueError("Invalid multiclass probability distribution")
            row.update({f"{name}_{k}": v for k, v in score(target, p, classes).items()})
        history.append(row)
        if row["val_macro_f1"] > best_score:
            best_score, best_epoch, best = row["val_macro_f1"], epoch, deepcopy(mlp)
        # Print progress on the first epoch, every 25 epochs and on the last one
        if epoch == 1 or epoch % 25 == 0 or epoch == config.epochs:
            print(f"epoch {epoch}: val macro-F1={row['val_macro_f1']:.4f}, "
                  f"loss={row['val_loss']:.4f}", flush=True)
    return Pipeline([("features", features), ("mlp", best)]), pd.DataFrame(history), best_epoch


# Save the learning curves (with the selected epoch marked) and the raw and normalized
# validation confusion matrices
def save_figures(history, best_epoch, cm, normalized, names, fig_dir, name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for split in ["train", "val"]:
        axes[0].plot(history.epoch, history[f"{split}_loss"], label=split)
        axes[1].plot(history.epoch, history[f"{split}_macro_f1"], label=split)
    for ax, title in zip(axes, ["Cross-entropy (no L2 penalty)", "Macro-F1"]):
        ax.axvline(best_epoch, color="black", linestyle=":", label="selected epoch")
        ax.set(xlabel="epoch", title=title)
        ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / f"history_{name}.png", dpi=150)
    plt.close(fig)
    for matrix, suffix, fmt in [(cm, "raw", "d"), (normalized, "normalized", ".2f")]:
        fig, ax = plt.subplots(figsize=(12, 10))
        ConfusionMatrixDisplay(matrix, display_labels=names).plot(
            ax=ax, cmap="Blues", values_format=fmt, xticks_rotation=60, colorbar=False)
        ax.set_title(f"Validation confusion: {suffix}")
        fig.tight_layout()
        fig.savefig(fig_dir / confusion_figure_name("val", suffix, name), dpi=150)
        plt.close(fig)


# Run one full experiment. We load and check the splits, train, score, and then save the
# result tables, the model, the metadata and the figures. save_diagnostics also keeps the
# biggest confusions and every validation prediction.
def run_experiment(config=Experiment(), results_dir=None, figures_dir=None, prepared=None,
                   save_diagnostics=False):
    results_dir = Path(results_dir or ROOT / "results")
    figures_dir = Path(figures_dir or ROOT / "figures")
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Load the saved splits (train and validation only) and make sure they're clean
    X_train, binary_train, cat_train = load_split("train")
    X_val, binary_val, cat_val = load_split("val")
    validate_data(X_train, binary_train, cat_train)
    validate_data(X_val, binary_val, cat_val)
    if not X_train.columns.equals(X_val.columns):
        raise ValueError("Train/validation predictor column order differs")
    # No row id can appear twice, or in both splits
    ids = [pd.read_csv(DATA / "processed" / f"{s}.csv", usecols=["id"])["id"]
           for s in ["train", "val"]]
    if any(x.duplicated().any() for x in ids) or set(ids[0]) & set(ids[1]):
        raise ValueError("Duplicate or overlapping row IDs in saved splits")

    # Turn the category names into numbers 0-9 (in alphabetical order)
    encoder = LabelEncoder().fit(cat_train)
    names = encoder.classes_.tolist()
    if "Normal" not in names or len(names) < 3:
        raise ValueError("Expected Normal plus attack categories")
    y_train, y_val = encoder.transform(cat_train), encoder.transform(cat_val)
    if not np.array_equal(encoder.inverse_transform(y_train), cat_train.to_numpy()):
        raise ValueError("Target encoding round trip failed")
    # How many rows each category has in each split
    counts = pd.DataFrame({"train": cat_train.value_counts(), "val": cat_val.value_counts()}).reindex(names)
    counts.index.name = "category"
    audit = split_audit(X_train, cat_train, X_val, cat_val)
    print(counts.to_string(), "\nSplit audit:", audit, flush=True)

    # Train and predict on a single CPU thread, and time it
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        pipeline, history, best_epoch = fit_epochs(X_train, y_train, X_val, y_val, config,
                                                  prepared=prepared)
        train_p, val_p = pipeline.predict_proba(X_train), pipeline.predict_proba(X_val)
    elapsed = time.perf_counter() - started

    # One summary row with the settings and the train/validation scores
    classes = np.arange(len(names))
    row = {"model": "MLP_multiclass", **asdict(config), "best_epoch": best_epoch,
           "fit_and_score_time_s": round(elapsed, 2),
           "input_features": pipeline[-1].n_features_in_, "classes": len(names)}
    for split, target, probabilities in [("train", y_train, train_p), ("val", y_val, val_p)]:
        row.update({f"{split}_{k}": v for k, v in score(target, probabilities, classes).items()})
    # Share of truly Normal validation flows that get labeled as some attack
    pred = val_p.argmax(axis=1)
    row["val_normal_false_alarm_rate"] = float(np.mean(pred[y_val == names.index("Normal")] != names.index("Normal")))

    # Per-class precision, recall and F1 for both splits
    tables = {"history": history.set_index("epoch"), "counts": counts}
    reports = {}
    for split, target, probabilities in [("train", y_train, train_p), ("val", y_val, val_p)]:
        report_dict = classification_report(target, probabilities.argmax(axis=1),
                    labels=classes, target_names=names, output_dict=True, zero_division=0)
        report_dict.pop("accuracy", None)  # Overall accuracy goes in the summary, not in a class row.
        report = pd.DataFrame(report_dict).T
        report.index.name = "category"
        tables[f"{split}_report"] = report
        reports[split] = report

    # Validation confusion matrix, as raw counts and divided by each row's total (so the diagonal is the recall)
    cm = confusion_matrix(y_val, pred, labels=classes)
    normalized = cm / cm.sum(axis=1, keepdims=True)
    for matrix, suffix in [(cm, "raw"), (normalized, "normalized")]:
        tables[f"confusion_{suffix}"] = pd.DataFrame(
            matrix, index=pd.Index(names, name="true"), columns=names)
    # The most common mistakes, as (true, predicted) pairs
    confusions = pd.DataFrame([
        {"true": names[i], "predicted": names[j], "count": int(cm[i, j]),
         "share_of_true_class": normalized[i, j]}
        for i in classes for j in classes if i != j and cm[i, j] > 0
    ], columns=["true", "predicted", "count", "share_of_true_class"]).sort_values(
        "count", ascending=False)
    if save_diagnostics:
        tables["confusions"] = confusions.reset_index(drop=True)
        tables["predictions"] = pd.DataFrame({"row_id": ids[1], "true": cat_val,
                      "predicted": encoder.inverse_transform(pred),
                      **{f"p_{name}": val_p[:, i] for i, name in enumerate(names)}})
    # Keep a record of the class weights that were used
    beta = getattr(config, "weight_beta", 1.0 if config.balanced else 0.0)
    sample_weights = training_sample_weights(y_train, beta)
    tables["weights"] = pd.DataFrame({
        "training_count": np.bincount(y_train), "beta": beta,
        "normalized_class_weight": [sample_weights[y_train == k][0] for k in classes],
    }, index=pd.Index(names, name="category"))

    # Save the results, and the model to data/models/ (which isn't committed)
    summary_path, details_path = save_result_tables(pd.DataFrame([row]), tables, results_dir, config.name)
    model_dir = DATA / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "target_encoder": encoder, "config": asdict(config)},
                model_dir / f"{config.name}.joblib")
    # Metadata so we can check later that the saved files belong together
    # (settings, library versions and a hash of each file)
    metadata = {"config": asdict(config), "target": "attack_cat", "class_mapping": dict(enumerate(names)),
                "split_audit": audit, "excluded_columns": NOT_FEATURES,
                "input_columns": X_train.columns.tolist(), "test_loaded": False,
                "selection": "earliest maximum validation macro-F1 over fixed epoch budget",
                "loss": "softmax cross-entropy; L2 during training, curves exclude L2",
                "preprocessing_caveat": "Fixed category/skew decisions came from EDA on the full original training file, including validation rows; no new transformation is fitted on validation.",
                "split_sha256": {s: hashlib.sha256((DATA / "processed" / f"{s}.csv").read_bytes()).hexdigest()
                                  for s in ["train", "val"]},
                "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                             "numpy": np.__version__, "pandas": pd.__version__},
                "training_record": {"actual_epochs_trained": len(history),
                    "selected_checkpoint_epoch": best_epoch,
                    "validation_metrics_unweighted": True},
                "checkpoint_sha256": hashlib.sha256((model_dir / f"{config.name}.joblib").read_bytes()).hexdigest(),
                "history_sha256": hashlib.sha256(history.to_csv(index=False).encode()).hexdigest(),
                "history_sha256_definition": "SHA-256 of reconstructed history.reset_index().to_csv(index=False), UTF-8",
                "artifacts": {"summary": summary_path.name, "details": details_path.name},
                "details_sha256": hashlib.sha256(details_path.read_bytes()).hexdigest()}
    if getattr(config, "weight_beta", None) is not None:
        metadata["weight_definition"] = "(N / (K * training_class_count)) ** beta; normalize training sample weights to mean 1"
        metadata["training_record"].update(
            weight_beta=config.weight_beta,
            computed_mean_training_sample_weight=float(training_sample_weights(y_train, config.weight_beta).mean()))
    (results_dir / f"{config.name}_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    save_figures(history, best_epoch, cm, normalized, names, figures_dir, config.name)
    print("\nSelected checkpoint:", json.dumps(row, indent=2))
    print("\nValidation report:\n", reports["val"].round(4).to_string())
    print("\nLargest directed confusions:\n", confusions.head(10).to_string(index=False))
    return pipeline, encoder, pd.DataFrame([row]), history



# Load the saved final model (the pipeline and the target encoder) from data/models/
def load_final_model():
    return joblib.load(DATA / "models" / f"{FINAL_CONFIG.name}.joblib")


# Retrain the final model from scratch on the saved splits. This replaces its saved files.
def train_final():
    result = run_experiment(FINAL_CONFIG)
    pipeline, encoder, summary, history = result
    assert len(history) == FINAL_CONFIG.epochs
    return result


# Run from the repo root. Without arguments it prints the saved results of the final model,
# and with --retrain it trains the final model again.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain", action="store_true",
                        help="Train fresh and replace the chosen run's artifacts")
    args = parser.parse_args()
    if args.retrain:
        train_final()
    else:
        print(load_results()[0].T.to_string(header=False))


if __name__ == "__main__":
    main()
