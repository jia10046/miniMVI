import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from scipy.io import mmwrite
from scipy.sparse import coo_matrix
import numpy as np

from minimvi.cli import DEFAULT
from minimvi.data import VIEWS, cohort, aligned
from minimvi.graph import centered_edges
from minimvi.scores import template_scores


class CoreTests(unittest.TestCase):
    def test_alignment(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = root / "labels.csv"
            meta.write_text("barcode,Subtype\na,A\nb,B\nc,B\nd,A\n", encoding="utf8")
            views = {v: root / v for v in VIEWS}
            # One cell is absent in one view. Columns use a different order per view.
            for path, order in zip(views.values(), ("dbac", "cab", "bcda")):
                path.mkdir()
                (path / "barcodes.tsv").write_text("\n".join(order), encoding="utf8")
                (path / "features.tsv").write_text("f1\nf2\n", encoding="utf8")
                values = [[1 + "abcd".index(b) for b in order], [0] * len(order)]
                mmwrite(str(path / "matrix.mtx"), coo_matrix(values))
            _, cells = cohort(views, meta, {**DEFAULT, "min_cells_per_type": 1})
            self.assertEqual(cells.barcode.tolist(), ["a", "b", "c"])
            self.assertEqual(cells.celltype.tolist(), ["A", "B", "B"])
            for path in views.values():
                np.testing.assert_array_equal(aligned(path, cells).toarray(),
                                              [[1, 0], [2, 0], [3, 0]])

    def test_templates(self):
        b=np.diag([3.,4.])
        overall,single,pairs=template_scores(b,["a","b"],True)
        self.assertAlmostEqual(overall["I_gm"],np.sqrt(12))
        self.assertAlmostEqual(overall["I_cond"],4/3)
        self.assertEqual(overall["I_min"],3.)
        self.assertEqual(single[0]["I_type"],1.)
        self.assertAlmostEqual(pairs[0]["H_squared"],1.)

    def test_rank_deficiency_and_signed(self):
        overall,single,pairs=template_scores(np.array([[-1,2,0.]]),["a","b","c"],False)
        self.assertTrue(np.isinf(overall["I_cond"]))
        self.assertEqual((overall["rank"],overall["I_min"],overall["I_gm"]),(1,0.,0.))
        self.assertTrue(np.isnan(single[2]["I_type"]))
        self.assertFalse(pairs)

    def test_graph_includes_center_and_resolves_ties(self):
        x=np.array([[0.],[1.],[-1.]])
        edges=centered_edges(x,2)
        np.testing.assert_array_equal(edges,[[0,1],[1,0],[2,0]])


if __name__ == "__main__":
    unittest.main()
