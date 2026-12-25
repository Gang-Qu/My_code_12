import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
import run_evaluate as probe


class ReplayTest(unittest.TestCase):
    def test_controls_shared_baseline_and_uncoded_input(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            folder = base / "0000_natural"
            folder.mkdir()
            za = np.full((12, 16), 2., np.float32)
            za[:, 8:] = 5.
            zb = 7.-za
            for key, val in dict(normal=za, normal_m=za, reverse=zb, reverse_m=zb,
                                 clear=za, valid=np.ones_like(za, np.uint8)).items():
                tifffile.imwrite(folder/(key+".tif"), val)
            manifest = base/"manifest.json"
            group = dict(id=folder.name, hw=za.shape, origin_yx=[1, 2], kind="natural",
                         valid_pixels=za.size, controls=["reverse","clear"])
            manifest.write_text(json.dumps(dict(format="dh-encoding-v1", groups=[group],
                                                depth_range_m=[.6,9.], sensor_hw=[14,20])))
            cfg = dict(manifest=manifest, output_root=base/"out", checkpoints={"test":manifest},
                       save_predictions=True, save_previews=False)
            with patch.object(probe, "load_predictor") as load:
                load.return_value.side_effect = lambda im, *_: dict(final=im, coarse=za)
                out = probe.run(cfg)
                self.assertEqual(load.return_value.call_count, 3)
                self.assertEqual(load.return_value.call_args.args[1:], ([1, 2], [14, 20]))
            stats = json.loads((out/"summary.json").read_text())
            by_key = {(r["control"], r["head"], r["region"]): r for r in stats}
            self.assertEqual(by_key["reverse","final","all"]["beta"], 1)
            self.assertEqual(by_key["reverse","coarse","all"]["unchanged_fraction"], 1)
            self.assertEqual(by_key["reverse","final","farther"]["valid_pixels"], za.size//2)
            self.assertEqual(by_key["clear","final","all"]["low_stimulus_groups"], 1)
            self.assertIsNone(by_key["clear","final","all"]["beta"])
            with (out/"summary_with_contrast.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual({r["control"] for r in csv.DictReader(f)}, {"reverse"})
            self.assertTrue((out/"test"/folder.name/"normal_final_m.tif").exists())
            with (out/"per_case.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual(len(list(csv.DictReader(f))), len(stats))

    def test_error_for_wrong_tiff_type(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            tifffile.imwrite(p/"test.tif", np.zeros((16, 32), np.uint16))
            with self.assertRaisesRegex(ValueError, "float32"):
                probe.read_frame(p, "test", (16,32))


if __name__ == "__main__":
    unittest.main()
