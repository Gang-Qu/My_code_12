import shutil
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from data import read_pair
from settings import SETTINGS
from texture_pairs import prepare_texture_pairs, read_texture_tiles
from tile_input import mapped_training_frame


class TexturePairs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for key in ('train_y', 'train_depth', 'alt_y', 'alt_depth'):
            (root/key).mkdir()
        self.row = dict(image=root/'train_y'/'scene.tiff', depth=root/'train_depth'/'scene.tiff')
        self.other = dict(image=root/'alt_y'/'scene.tif', depth=root/'alt_depth'/'scene.tiff')
        self.c = dict(SETTINGS, psf_texture_y=str(root/'alt_y'), psf_texture_depth=str(root/'alt_depth'),
                      spatial_mode='tiles', training_input='raw', tile_mmap=True, tile_read_mode='bands',
                      center_crop_hw=[33, 53], expected_hw=None, depth_scale=1., use_global_depth=False)
        rng = np.random.default_rng(99)
        self.y = rng.random((49, 63), dtype=np.float32)
        self.y[13, 28] = np.nan
        self.alt = rng.random(self.y.shape, dtype=np.float32)
        self.alt[15, 28] = np.nan
        self.z = rng.random(self.y.shape, dtype=np.float32) + 1.
        self.z[14, 28] = np.nan
        self.tags = dict(sensor_hw=[120, 205], origin_xy=[31, 17], units='linear')
        tifffile.imwrite(self.row['image'], self.y, metadata=self.tags)
        tifffile.imwrite(self.other['image'], self.alt, metadata=self.tags)
        for row in (self.row, self.other):
            tifffile.imwrite(row['depth'], self.z)

    def read(self, c, mapped=False):
        frame = (mapped_training_frame(self.row, c) if mapped else
                 read_pair(self.row['image'], self.row['depth'], c, training=True))
        meta = dict(frame[3], window_origins_yx=[(24, 35), (28, 54)], source_frame=frame)
        regions = [np.s_[0:15, 0:28], np.s_[4:19, 19:47]]
        crops = [np.stack([plane[r] for r in regions]) for plane in frame[:3]]
        return read_texture_tiles(self.row, c, *crops, meta)

    def test_mapped_and_full_match_same_sensor_windows(self):
        attached = prepare_texture_pairs([self.row], [], self.c)
        self.assertEqual(attached, [self.other])
        regions = [np.s_[8:23, 5:33], np.s_[12:27, 24:52]]
        expected = np.stack([self.alt[r] for r in regions])
        valid = np.isfinite(self.y) & np.isfinite(self.z) & np.isfinite(self.alt)
        for mode in ('bands', 'mmap', 'full'):
            c = dict(self.c, tile_mmap=mode != 'full', tile_read_mode=mode)
            if mode == 'full':
                values, joint = self.read(c)
            else:
                with patch('texture_pairs.read_pair', side_effect=AssertionError('unexpected whole image')):
                    values, joint = self.read(c, mapped=True)
            np.testing.assert_array_equal(values, np.nan_to_num(expected))
            np.testing.assert_array_equal(joint, np.stack([valid[r] for r in regions]))
        tifffile.imwrite(self.other['image'], self.alt, metadata=self.tags, compression='deflate')
        values, _ = self.read(self.c)
        np.testing.assert_array_equal(values, np.nan_to_num(expected))

    def test_different_depth_or_geometry_refused(self):
        prepare_texture_pairs([self.row], [], self.c)
        bad = self.z.copy()
        bad[11, 15] += .1
        tifffile.imwrite(self.other['depth'], bad)
        with self.assertRaisesRegex(ValueError, 'depth mismatch at sensor yx=.+27, 45'):
            self.read(self.c)
        bad[11, 15] = np.nan
        tifffile.imwrite(self.other['depth'], bad)
        with self.assertRaisesRegex(ValueError, 'depth validity'):
            self.read(self.c)
        tifffile.imwrite(self.other['image'], self.alt, metadata=dict(self.tags, origin_xy=[32, 17]))
        with self.assertRaisesRegex(ValueError, 'sensor_origin_yx'):
            self.read(self.c)

    def test_no_shared_measurements(self):
        prepare_texture_pairs([self.row], [], self.c)
        tifffile.imwrite(self.other['image'], np.full_like(self.y, np.nan), metadata=self.tags)
        with self.assertRaisesRegex(ValueError, 'jointly valid'):
            self.read(self.c)
        shutil.copyfile(self.row['image'], self.other['image'])
        with self.assertRaisesRegex(ValueError, 'duplicates'):
            self.read(self.c)

    def test_validation_and_identity_guards(self):
        with self.assertRaisesRegex(ValueError, 'validation'):
            prepare_texture_pairs([self.row], [(self.other['image'], self.other['depth'])], self.c)
        with self.assertRaisesRegex(ValueError, 'distinct'):
            prepare_texture_pairs([self.row], [], dict(self.c, psf_texture_y=self.row['image'].parent))
        with self.assertRaisesRegex(ValueError, 'mixes'):
            prepare_texture_pairs([self.row], [], dict(self.c, psf_texture_y=self.other['depth'].parent))
        c = dict(self.c, psf_texture_depth=self.row['depth'].parent)
        self.assertEqual(prepare_texture_pairs([self.row], [], c)[0]['depth'], self.row['depth'])

    def test_misconfiguration(self):
        c = dict(self.c, psf_texture_y='', psf_texture_depth='')
        self.assertEqual(prepare_texture_pairs([self.row], [], c), [])
        self.assertNotIn('texture_pair', self.row)
        with self.assertRaisesRegex(ValueError, 'both'):
            prepare_texture_pairs([self.row], [], dict(self.c, psf_texture_depth=''))
        with self.assertRaisesRegex(ValueError, 'tiles'):
            prepare_texture_pairs([self.row], [], dict(self.c, spatial_mode='phase'))
        shutil.copyfile(self.other['image'], self.other['image'].with_suffix('.tiff'))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            prepare_texture_pairs([self.row], [], self.c)


if __name__ == '__main__':
    unittest.main()
