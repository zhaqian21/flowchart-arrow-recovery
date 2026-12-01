"""Regressions for dash visibility, tile seams and native-to-SVG mapping."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from recovery_inputs import load_inputs
from recovery_native import extract_native, fit_transform
from recovery_trace import _extract_dashes


class NativeResolutionTests(unittest.TestCase):
    def test_native_keeps_small_separated_dashes_and_tile_seams(self):
        with tempfile.TemporaryDirectory() as temp:
            png, svg = Path(temp) / "wide.png", Path(temp) / "empty.svg"
            image = Image.new("RGB", (8192, 512), "white")
            draw = ImageDraw.Draw(image)
            for x in range(42, 8160, 10):
                draw.line((x, 256, x + 5, 256), fill="black", width=2)
            image.save(png)
            svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024"/>')
            inputs = load_inputs(png, svg)
            resized = _extract_dashes(inputs.ink, inputs.node_mask, inputs.original_rgb, {})
            small = extract_native(png, inputs, {}, tile_size=512)
            large = extract_native(png, inputs, {}, tile_size=10000)
            self.assertEqual(len(small), len(range(42, 8160, 10)))
            self.assertLess(len(resized), len(small))
            np.testing.assert_allclose([d.center for d in small], [d.center for d in large], atol=1e-9)
            np.testing.assert_allclose([d.length for d in small], [d.length for d in large], atol=1e-9)
            # A full-resolution connected horizontal line remains one component.
            # Cutting it into tiles must not turn it into a train of dashes.
            draw.line((0, 330, 8191, 330), fill="black", width=2)
            image.save(png)
            self.assertEqual(len(extract_native(png, inputs, {}, tile_size=512)), len(small))

    def test_padding_shift_and_pixel_centers(self):
        factor, offset = fit_transform((300, 100), (600, 600), (3, -2))
        np.testing.assert_allclose(factor, [2, 2])
        np.testing.assert_allclose(offset, [3.5, 198.5])
        factor, offset = fit_transform((100, 300), (600, 600), (0, 0))
        np.testing.assert_allclose(offset, [200.5, .5])
        with self.assertRaises(ValueError):
            extract_native(Path("unused.png"), SimpleNamespace(), {}, tile_size=0)


if __name__ == "__main__":
    unittest.main()
