"""Run with: .venv/bin/python -m unittest discover -s tests -v"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

import src.multiclass as mc
import src.preprocessing as preprocessing


def fixture(n=30, offset=0):
    rng = np.random.default_rng(42 + offset)
    X = pd.DataFrame({c: rng.uniform(0, 10, n) for c in mc.LOG_COLS + mc.SCALE_COLS})
    X['proto'], X['service'], X['state'] = 'tcp', '-', 'FIN'
    cats = pd.Series(np.resize(['Normal', 'Fuzzers', 'Worms'], n), name='attack_cat')
    return X, cats.ne('Normal').astype(int).rename('label'), cats


class MulticlassTests(unittest.TestCase):
    def test_reject_targets_extra_columns_and_misalignment(self):
        X, y, cat = fixture()
        mc.validate_data(X, y, cat)
        for forbidden in ['attack_cat', 'label', 'id', 'attack_type_encoded']:
            with self.subTest(column=forbidden), self.assertRaises(ValueError):
                mc.validate_data(X.assign(**{forbidden: 0}), y, cat)
        with self.assertRaises(ValueError):
            mc.validate_data(X, y, cat.iloc[::-1])
        with self.assertRaises(ValueError):
            mc.validate_data(X, 1-y, cat)

    def test_feature_overlap_audit_ignores_targets(self):
        X, _, cat = fixture()
        val = X.iloc[:2].copy()
        changed = pd.Series(['Worms', 'Worms'], index=val.index)
        audit = mc.split_audit(X, cat, val, changed)
        self.assertEqual(audit['shared_feature_vectors'], 2)
        self.assertEqual(audit['shared_vectors_with_multiple_categories'], 2)

    def test_transformations_fit_only_training_and_keep_finite_dimensions(self):
        X, _, cat = fixture()
        V, _, _ = fixture(12, offset=100)
        V[mc.LOG_COLS + mc.SCALE_COLS] *= 100
        for kind, width in [('none', 73), ('ratios', 76), ('pca95', None)]:
            with self.subTest(kind=kind):
                features = mc.build_features(kind)
                a = features.fit_transform(X, cat)
                b = features.transform(V)
                self.assertEqual(a.shape[1], b.shape[1])
                if width:
                    self.assertEqual(a.shape[1], width)
                self.assertTrue(np.isfinite(b).all())
                base = features if kind == 'none' else (
                    features[0] if kind == 'pca95' else features.transformer_list[0][1])
                scaler = base.named_transformers_['log'][-1]
                np.testing.assert_allclose(scaler.mean_, np.log1p(X[mc.LOG_COLS]).mean())

    def test_saved_baseline_outputs_encoding_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'processed').mkdir()
            for split, n, offset in [('train', 30, 0), ('val', 12, 100)]:
                X, y, cat = fixture(n, offset)
                frame = X.assign(label=y, attack_cat=cat, id=np.arange(n)+offset)
                frame.to_csv(root/'processed'/f'{split}.csv', index=False)
            # There is deliberately no test.csv. The complete experiment must succeed.
            config = mc.Experiment(epochs=2, layers=(4,), batch_size=10)
            with patch.object(mc, 'DATA', root), patch.object(preprocessing, 'DATA', root):
                pipe, encoder, summary, history = mc.run_experiment(
                    config, root/'results', root/'figures')
                X, _, target = preprocessing.load_split('val')
            encoded = encoder.transform(target)
            self.assertEqual(pipe[-1].out_activation_, 'softmax')
            self.assertEqual(pipe[-1].n_outputs_, 3)
            self.assertEqual(summary.iloc[0].best_epoch, int(history.loc[history.val_macro_f1.idxmax(), 'epoch']))
            with threadpool_limits(limits=1):
                p = pipe.predict_proba(X)
            np.testing.assert_allclose(p.sum(axis=1), 1)
            self.assertAlmostEqual(summary.iloc[0].val_macro_f1,
                                   f1_score(encoded, p.argmax(axis=1), average='macro', zero_division=0))
            raw = pd.read_csv(root/'results'/f'{config.name}_confusion_raw.csv', index_col=0)
            norm = pd.read_csv(root/'results'/f'{config.name}_confusion_normalized.csv', index_col=0)
            self.assertEqual(raw.to_numpy().sum(), len(X))
            np.testing.assert_allclose(norm.sum(axis=1), 1)
            self.assertEqual(len(list((root/'figures').glob('*.png'))), 3)


if __name__ == '__main__':
    unittest.main()
