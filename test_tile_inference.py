"""CPU checks for the native sliding-window path. No external weights needed."""
import json
import math
import unittest

import torch

from tile_inference import tile_plan, tiled_predict


class WindowTests(unittest.TestCase):
    def test_sensor_coverage(self):
        c = dict(tile_hw=[588, 812], overlap_hw=[140, 140])
        hw = (3672, 5496)
        plan = tile_plan(hw, c)
        self.assertEqual(json.loads(json.dumps(plan)), plan)
        self.assertEqual(plan['grid_hw'], [8, 8])
        self.assertEqual(plan['padded_hw'], list(hw))
        self.assertEqual(plan['last_overlap_hw'], [192, 160])
        for starts, size, tile, stride in zip((plan['starts_y'], plan['starts_x']), hw,
                                               c['tile_hw'], (448, 672)):
            self.assertEqual(starts[0], 0)
            self.assertEqual(starts[-1] + tile, size)
            self.assertTrue(all(0 < j-i <= stride for i, j in zip(starts, starts[1:])))

    def test_crop_coordinates_and_chunking(self):
        sensor = (153, 399)
        for shape, overlap in [((19, 47), (6, 8)), ((25, 28), (0, 0)),
                               ((5, 7), (8, 9)), ((15, 1), (8, 10))]:
            with self.subTest(shape=shape, overlap=overlap):
                y, x = torch.arange(shape[0]) + 3, torch.arange(shape[1]) + 78
                expected = (1000*y[:, None] + x).float()
                calls = []

                class Echo:
                    def forward_tiles(net, parts, origins, sensor_hw):
                        self.assertEqual(sensor_hw, sensor)
                        self.assertLessEqual(len(origins), 3)
                        for roi, (row, col) in zip(parts, origins):
                            self.assertEqual(roi[0, 0].item(), 1000*row + col)
                        calls.extend(origins)
                        return parts

                c = dict(tile_hw=[9, 11], overlap_hw=overlap, inference_batch_size=3)
                actual = tiled_predict(Echo(), expected, c, (3, 78), sensor)
                self.assertEqual(actual.dtype, torch.float32)
                self.assertEqual(len(set(calls)), math.prod(tile_plan(shape, c)['grid_hw']))
                torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_cosine_at_seam_only(self):
        class Bias:
            def forward_tiles(self, parts, origins, sensor_hw):
                values = [x for _, x in origins]
                return torch.tensor(values, dtype=torch.float16)[:, None, None].expand_as(parts)

        c = dict(tile_hw=[3, 8], overlap_hw=[0, 4], inference_batch_size=2)
        actual = tiled_predict(Bias(), torch.zeros(3, 12), c, (0, 0), (3, 12))
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.all(actual[:, :4] == 0))
        self.assertTrue(torch.all(actual[:, 8:] == 4))
        ramp = 4*torch.sin((torch.arange(4)+.5) * math.pi/8).square()
        torch.testing.assert_close(actual[:, 4:8], ramp.expand(3, -1))

    def test_errors(self):
        c = dict(tile_hw=[8, 9], overlap_hw=[2, 3])
        frame = torch.ones(10, 11)
        for key, value in [('tile_hw', [0, 3]), ('tile_hw', [4, False]),
                           ('overlap_hw', [1, -1]), ('overlap_hw', [8, 0]),
                           ('inference_batch_size', 0)]:
            with self.assertRaisesRegex(ValueError, key):
                tiled_predict(None, frame, dict(c, **{key: value}), (0, 0), frame.shape)
        with self.assertRaisesRegex(ValueError, 'sensor_hw'):
            tiled_predict(None, frame, c, (0, 1), frame.shape)

        class NonFinite:
            def forward_tiles(self, parts, origins, sensor_hw):
                return parts * float('nan')

        with self.assertRaises(FloatingPointError):
            tiled_predict(NonFinite(), frame, c, (0, 0), frame.shape)


if __name__ == '__main__':
    unittest.main()
