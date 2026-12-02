from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from recover_arrows import already_drawn
from recovery_inputs import Node


class DuplicateTests(unittest.TestCase):
    def setUp(self):
        self.existing = np.array([[24, 34], [150, 34]], dtype=float)
        self.arrow = SimpleNamespace(source="one", target="two", points=[[24, 43], [150, 43]])
        self.route = SimpleNamespace(stroke_width=2, pitch=10)
        nodes = []
        for label, x in [("one", 4), ("two", 150)]:
            contour = np.array([[x,20],[x+20,20],[x+20,54],[x,54]], dtype="float32")
            nodes.append(Node(label, (x,20,x+20,54), contour))
        self.inputs = SimpleNamespace(nodes=nodes, ink=np.zeros((80,180), dtype=bool))
        self.inputs.ink[43,24:151] = True

    def test_displaced_copy_and_parallel_arrows(self):
        self.assertTrue(already_drawn(self.arrow,self.route,self.inputs,[self.existing]))
        self.inputs.ink[34,24:151] = True
        self.assertFalse(already_drawn(self.arrow,self.route,self.inputs,[self.existing]))

    def test_opposite_direction_is_distinct(self):
        self.assertFalse(already_drawn(self.arrow,self.route,self.inputs,[self.existing[::-1]]))
