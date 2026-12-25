"""Frozen plane/real replay with small temporary files only."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile
import torch

if __package__:
    from . import run_tile_shift as probe
else:
    import run_tile_shift as probe

from model import DepthModel
from reconstruct_real import sampling_rule
from settings import SETTINGS


class TileShiftExperiment(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        c = dict(SETTINGS, device="cpu", depth_backend="psf_lite", psf_lite_width=4,
                 sensor_hw=[84,112], spatial_mode="tiles", tile_hw=[32,48], overlap_hw=[8,16],
                 use_global_depth=False, tile_bias_strength=0., use_refiner=False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1)
            net = DepthModel(c, load_pretrained=False)
            torch.save(dict(config=c, model=net.state_dict(), rule=sampling_rule(c)), root/"trial.pt")
        self.config = dict(checkpoints={"trial":root/"trial.pt"}, device="cpu", output_root=root/"output",
                           shifts_yx=[(0,16)], plane_manifest="", save_previews=False, band_px=2,
                           sensor_hw=c["sensor_hw"])
        self.texture = np.random.default_rng(5).random(c["sensor_hw"], dtype=np.float32)

    def test_unlabelled_real_sensor_crop_and_replay(self):
        raw = (self.texture*5000 + 255).astype(np.uint16)
        path = self.root/"scene.tiff"
        tifffile.imwrite(path, raw)
        c = dict(self.config, measurement_path=path, center_crop_hw=[76,100],
                 real_black_dn=255, real_dn_per_unit=5000, save_predictions=True)
        frame = next(probe.frames(c))
        np.testing.assert_allclose(frame[4], self.texture[4:80,6:106], atol=.00021)
        self.assertEqual(frame[6], [4,6])
        out = probe.run(c)
        result = json.loads((out/"summary.json").read_text())
        self.assertEqual(len(result["per_layout"]), 2)
        self.assertIsNone(result["per_layout"][0]["mae_m"])
        self.assertEqual([s["region"] for s in result["grid_shift"]], ["all","inner"])
        self.assertEqual(len(list(out.rglob("*_m.tif"))), 2)
        self.assertFalse((out/"plane_response.csv").exists())
        np.testing.assert_array_equal(tifffile.imread(path), raw)

    def test_manifest_and_same_texture_response(self):
        m = dict(format="dh-planes-v1", sensor_hw=self.texture.shape, groups=[])
        for i, z in enumerate((5.,2.)):
            d = self.root / f"{i:04d}_global_field"
            d.mkdir()
            tifffile.imwrite(d/"measurement.tif", self.texture)
            tifffile.imwrite(d/"valid.tif", np.ones_like(self.texture, np.uint8))
            m["groups"].append(dict(id=d.name, kind="global_field", depth_m=z, hw=self.texture.shape,
                                    texture="seed5", texture_sha256="same", origin_yx=[0,0],
                                    valid_pixels=self.texture.size))
        path = self.root/"manifest.json"
        path.write_text(json.dumps(m))
        c = dict(self.config, plane_manifest=path)
        out = probe.run(c)
        result = json.loads((out/"summary.json").read_text())
        self.assertEqual(len(result["plane_response"]), 2)
        # Identical measurements given two labels. Using GT as model input would fail this test.
        for row in result["plane_response"]:
            self.assertEqual(row["expected_delta_m"], 3.)
            self.assertEqual(row["depth_response"], 0.)
        self.assertTrue((out/"plane_response.csv").exists())
        m["groups"][1]["texture_sha256"] = "different"
        path.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError, "changed across controls"):
            list(probe.frames(c))

    def test_archive_pairing_and_definitions(self):
        a = dict(model="da", experiment="basis_center", texture="seed1", layout="dy0_dx0",
                 depth_m=2., mean_m=2.5, std_m=.03)
        b = dict(a, depth_m=5., mean_m=5.5)
        rows = probe.plane_response([a, b, dict(a, texture="seed2"), dict(b, experiment="input")])
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["depth_response"], 1.)
        with self.assertRaisesRegex(ValueError, "plane_manifest"):
            probe.run(self.config)


if __name__ == "__main__":
    unittest.main()
