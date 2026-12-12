import unittest
from pathlib import Path
import numpy as np

from minimvi.cli import DEFAULT
from minimvi.data import VIEWS, cohort, aligned
from minimvi.graph import centered_edges
from minimvi.scores import template_scores


class CoreTests(unittest.TestCase):
    def test_demo_alignment(self):
        root = Path(__file__).resolve().parents[1]/"examples"/"mouse_demo"
        views = {v:root/"matrices"/"DemoMouse"/"SC_output"/v for v in VIEWS}
        _, cells = cohort(views,root/"meta"/"DemoMouse_meta.csv",DEFAULT)
        self.assertEqual(cells.shape,(144,2))
        self.assertTrue(cells.barcode.is_monotonic_increasing)
        from minimvi.data import ids, matrix
        for path in views.values():
            axis = ids(path,"barcodes.tsv")
            self.assertFalse(axis.is_monotonic_increasing)
            self.assertEqual((aligned(path,cells)[0] != matrix(path)[axis.get_loc("cell_000")]).nnz,0)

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
