import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from minimvi.cli import main, STAGES
from minimvi.plots import distance_limits, read_panels
from minimvi.identifiability import decompose, template_scores


def table(root, name):
    return pd.read_csv(root / (name + ".tsv"), sep="\t", keep_default_na=False)


class IdentifiabilityTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "results"

    def test_expression_and_template_roundtrip(self):
        matrix = self.root / "counts.tsv"
        meta = self.root / "annotation.csv"
        # Unequal library sizes detect normalize-before-averaging errors.
        matrix.write_text("gene\t001\t002\t003\t004\t005\t006\n"
                          "g1\t0\t3\t3\t0\t1\t2\n"
                          "g2\t1\t0\t1\t0\t1\t1\n", encoding="utf8")
        meta.write_text("barcode,group\n003,B\n002,A\n001,A\n005,\n006,C\n007,X\n", encoding="utf8")
        main(["identifiability", "--matrix", str(matrix), "--meta", str(meta),
              "--label-column", "group", "--min-type-fraction", "0.25",
              "--output-dir", str(self.out)])
        audit = json.loads((self.out / "settings.json").read_text())
        self.assertEqual([audit[k] for k in ("n_input", "n_labeled", "n_retained",
                                              "n_missing_metadata", "n_unused_metadata")],
                         [6, 4, 4, 1, 1])
        results = table(self.out, "identifiability")
        self.assertEqual(set(results.level), {"global", "directional", "pairwise", "single_type"})
        self.assertEqual(results.loc[results.metric == "I_type", "n_cells"].tolist(), [2, 1, 1])
        expected = np.log1p(1e4 * np.array([[.75, .75, 2./3], [.25, .25, 1./3]]))
        np.testing.assert_allclose(table(self.out, "templates").iloc[:, 1:], expected)
        self.assertEqual(results.loc[results.metric == "I_min", "value"].item(), 0)
        self.assertAlmostEqual(results.loc[results.metric == "H", "value"].iloc[0], 0.)
        self.assertEqual(sorted(f.name for f in (self.out / "figures_png").glob("*.png")),
                         ["fig2d_loadings.png", "fig2e_hellinger.png"])
        self.assertFalse(list(self.out.rglob("*.pdf")))
        copy = self.root / "copy"
        main(["identifiability", "--templates", str(self.out / "templates.tsv"),
              "--output-dir", str(copy), "--no-plots"])
        self.assertFalse((copy / "cells.csv").exists())
        self.assertFalse(list(copy.rglob("*.png")))
        np.testing.assert_allclose(table(copy, "templates").iloc[:, 1:], expected)
        main(["plot", "--tables", str(copy), "--formats", "png,pdf"])
        pdfs = list(copy.rglob("*.pdf"))
        self.assertEqual(len(pdfs), 2)
        for pdf in pdfs:
            self.assertNotIn(b"/Subtype /Image", pdf.read_bytes())

    def test_spectrum_and_type_scores(self):
        b = np.array([[3., 1., 0.], [1., 4., 2.], [1., 1., 2.], [2., 0., 1.]])
        _, s, v, _ = decompose(b)
        np.testing.assert_allclose((v * s**2) @ v.T, b.T @ b, atol=1e-12)
        overall, single, pairs = template_scores(b, ["a", "b", "c"])
        self.assertAlmostEqual(overall["I_gm"], np.linalg.det(b.T @ b)**(1/6))
        for i, row in enumerate(single):
            x = np.delete(b, i, axis=1)
            y = b[:, i]
            expected = np.linalg.norm(y - x @ np.linalg.lstsq(x, y, rcond=None)[0]) / np.linalg.norm(y)
            self.assertAlmostEqual(row["I_type"], expected)
            self.assertAlmostEqual(row["weakest_share"], v[i, -1]**2)
        root = np.sqrt(b / b.sum(0))
        self.assertAlmostEqual(pairs[0]["H"], np.linalg.norm(root[:, 0] - root[:, 1])/np.sqrt(2))
        self.assertAlmostEqual(pairs[0]["H_squared"], pairs[0]["H"]**2)

    def test_invalid_templates(self):
        path = self.root / "templates.csv"
        for text in ("id,A,A\ng,1,2", "id,A,B\ng,1,-1", "id,A,B\ng,1,inf", "id,A\ng,1"):
            path.write_text(text, encoding="utf8")
            with self.assertRaises(ValueError):
                main(["identifiability", "--templates", str(path), "--output-dir", str(self.out)])
            self.assertFalse(self.out.exists())

    def test_independent_mtx(self):
        self.assertEqual(STAGES, ("prepare", "weights", "graph", "train", "evaluate"))
        sample = self.root / "test_sample"
        folder = sample / "SC_output" / "exon"
        folder.mkdir(parents=True)
        (folder / "features.tsv").write_text("f1\nf2\n", encoding="utf8")
        (folder / "barcodes.tsv").write_text("a\nb\nc\nd\n", encoding="utf8")
        import gzip
        with gzip.open(folder / "matrix.mtx.gz", "wt") as f:
            f.write("%%MatrixMarket matrix coordinate integer general\n"
                    "2 4 6\n1 1 1\n2 2 1\n1 3 1\n2 3 2\n1 4 3\n2 4 1\n")
        (sample / "test_sample_meta.csv").write_text(
            "barcode,Subtype\na,A\nb,B\nc,C\nd,D\n", encoding="utf8")
        config = self.root / "test.json"
        config.write_text(json.dumps(dict(input_root=".", meta_root="test_sample",
                                          samples=["test_sample"], output_dir="unused",
                                          min_cells_per_type=30)), encoding="utf8")
        main(["identifiability", "--config", str(config), "--view", "exon",
              "--output-dir", str(self.out), "--no-plots"])
        dest = self.out / "test_sample" / "identifiability_exon"
        frame = table(dest, "identifiability")
        self.assertEqual(int(frame.loc[frame.metric == "I_min", "n_cells"].item()), 4)
        pairs = frame.loc[frame.metric == "H", "value"].to_numpy(float)
        self.assertEqual(len(pairs), 6)
        _, _, _, _, h = read_panels(dest)
        np.testing.assert_allclose(h[np.tril_indices(3)], pairs)
        np.testing.assert_allclose(distance_limits(h), [pairs.min(), pairs.max()])
        self.assertFalse((dest.parent / "train").exists())

    def test_adaptive_color_scale(self):
        self.assertEqual(distance_limits(np.array([np.nan, .12, .28])), (.12, .28))
        self.assertEqual(distance_limits(np.array([.75, .93])), (.75, .93))
        self.assertIsNone(distance_limits(np.array([np.nan])))
        for value in (0., .5, 1.):
            lo, hi = distance_limits(np.array([value]))
            self.assertTrue(0 <= lo <= value <= hi <= 1 and lo < hi)
