import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import numpy as np
from PIL import Image
import tifffile
import torch

from evaluate import evaluate, standalone
from data import EXT, TIFF_EXT, configured_extensions, keep_training_frame, read_pair, train_depth_threshold
from model import DepthModel
from prepare_dataset import prepare
from reconstruct_real import inference_model, sampling_rule
from settings import SETTINGS
from train import train, training_records


class DepthFilterTests(unittest.TestCase):
    def test_native_pairs_preserve_psf_and_default_distance_limits(self):
        with TemporaryDirectory() as tmp:
            c = dict(SETTINGS, center_crop_hw=[5, 7])
            self.assertIsNone(c['expected_hw'])
            self.assertEqual((c['depth_min'], c['depth_max'], c['metric_max_depth']), (.6, 9., 20.))
            y = np.zeros((9, 13), np.float32)
            y[4, 5:8] = [.2, 1.4, .15]
            z = np.full(y.shape, 6., np.float32)
            z[3, 3:7] = [.59, .6, 9., 9.01]
            image, label = Path(tmp)/'y.tiff', Path(tmp)/'z.tiff'
            tifffile.imwrite(image, y)
            tifffile.imwrite(label, z)
            for training in (True, False):
                with self.subTest(training=training):
                    frame, gt, valid, info = read_pair(image, label, c, training=training)
                    self.assertEqual(info['resized_hw'], [9, 13])
                    self.assertEqual(info['crop_origin_yx'], [2, 3])
                    np.testing.assert_array_equal(frame, y[2:7, 3:10])
                    np.testing.assert_array_equal(valid[1, :4], [False, True, True, False])
                    np.testing.assert_array_equal(gt[valid], z[2:7, 3:10][valid])
                    self.assertEqual(info['supervised_pixels'], 33)
                    self.assertEqual(info['pixel_counts'], dict(pixels=35, above=1, below=1,
                                     invalid_measurement_in_range=0, nonfinite_or_nonpositive=0,
                                     supervised=33))
                    self.assertTrue(keep_training_frame(info, train_depth_threshold(c)))

    def test_native_pairs_reject_misaligned_gt_and_allow_explicit_resize(self):
        with TemporaryDirectory() as tmp:
            c = dict(SETTINGS, center_crop_hw=None)
            image, label = Path(tmp)/'y.tiff', Path(tmp)/'z.tiff'
            tifffile.imwrite(image, np.ones((10, 12), np.float32))
            tifffile.imwrite(label, np.full((5, 6), 6., np.float32))
            for training in (True, False):
                with self.subTest(training=training):
                    with self.assertRaisesRegex(ValueError, r'expected_hw=None.*y.tiff.*z.tiff.*depth_gt'):
                        read_pair(image, label, c, training=training)
                    explicit = dict(c, spatial_mode='phase', expected_hw=[8, 10])
                    y, gt, _, _ = read_pair(image, label, explicit, training=training)
                    self.assertEqual(y.shape, (8, 10) if training else (10, 12))
                    self.assertEqual(gt.shape, y.shape)

    def fixture(self, root):
        c = dict(SETTINGS, spatial_mode='phase', dataset_audit=True, min_train_depth_percent=0, prepared_dir=str(root/'prep'), output=str(root/'out'),
                 da_weights=str(root/'da.pt'), expected_hw=None, center_crop_hw=None, depth_min=.5, depth_max=5.,
                 device='cpu', epochs=1, freeze_da=True, use_refiner=True,
                 save_sampling_preview=False, phase_grid_xy=[4, 2])
        for split, level in [('train', 64), ('val', 96)]:
            for suffix in ('y', 'depth'):
                folder = root / (split+suffix)
                folder.mkdir()
                c[split+'_'+suffix] = str(folder)
            for name in ('empty', 'mixed'):
                image = np.full((28, 56), 0 if name == 'empty' else level, np.uint8)
                suffix = '.TIF' if split == 'train' else '.png'
                Image.fromarray(image).save(Path(c[split+'_y'])/(name+suffix))
                z = np.full(image.shape, 10., np.float32)
                if name == 'mixed':
                    z[0, :5] = [.1, .5, 2, 5, np.nan]
                tifffile.imwrite(Path(c[split+'_depth'])/(name+'.tif'), z)
        return c

    def test_train_only_pairs_tiffs_before_label_lookup_and_filters_cached_sources(self):
        with TemporaryDirectory() as tmp:
            c = self.fixture(Path(tmp))
            folder = Path(c['train_y'])
            (folder / 'mixed.png').write_bytes(b'ignored same-stem PNG')
            (folder / 'preview.png').write_bytes(b'ignored unpaired PNG')
            d = Path(c['train_depth'])
            (d/'mixed.tif').rename(d/'mixed.TIFF')
            raw, _ = training_records(c)
            self.assertEqual({r['image'].name for r in raw}, {'mixed.TIF', 'empty.TIF'})
            manifest = prepare(c)
            self.assertEqual([Path(r['source']).name for r in manifest['train']], ['mixed.TIF'])
            duplicate = dict(manifest['train'][0], source=str(folder/'mixed.png'), file='absent.npz')
            manifest['train'].insert(0, duplicate)
            (Path(c['prepared_dir'])/'manifest.json').write_text(json.dumps(manifest))
            cached, _ = training_records(dict(c, training_input='prepared'))
            self.assertEqual([Path(r['source']).name for r in cached], ['mixed.TIF'])
            (folder/'mixed.TIF').unlink()
            (folder/'empty.TIF').unlink()
            with self.assertRaisesRegex(ValueError, 'tif'):
                training_records(c)

    def test_extension_defaults_with_legacy_settings_and_runtime_overrides(self):
        with TemporaryDirectory() as tmp, patch.dict(SETTINGS):
            for key in ('train_image_extensions', 'depth_extensions',
                        'val_image_extensions', 'real_image_extensions'):
                SETTINGS.pop(key, None)
            c = self.fixture(Path(tmp))
            for key in ('train_image_extensions', 'depth_extensions'):
                self.assertEqual(configured_extensions(c, key), TIFF_EXT)
            for key in ('val_image_extensions', 'real_image_extensions'):
                self.assertEqual(configured_extensions(c, key), EXT)
            self.assertEqual(configured_extensions({'train_image_extensions': 'PNG'},
                                                   'train_image_extensions'), {'.png'})
            with self.assertRaisesRegex(ValueError, 'train_image_extensions'):
                configured_extensions({'train_image_extensions': []}, 'train_image_extensions')
            self.assertEqual(len(training_records(c)[0]), 2)
            prepare(c)
            self.assertEqual(len(training_records(dict(c, training_input='prepared'))[0]), 1)

    def test_legacy_extensions_on_checkpoint_replay(self):
        with TemporaryDirectory() as tmp, patch.dict(SETTINGS):
            for key in ('train_image_extensions', 'depth_extensions',
                        'val_image_extensions', 'real_image_extensions'):
                SETTINGS.pop(key, None)
            root = Path(tmp)
            c = dict(self.fixture(root), spatial_mode='tiles', depth_backend='psf_corr',
                     use_refiner=False, inference_checkpoint=str(root/'model.pt'))
            net = DepthModel(c, load_pretrained=False)
            torch.save(dict(model=net.state_dict(), config=c, rule=sampling_rule(c)), c['inference_checkpoint'])
            _, replay, _ = inference_model(c, root/'loaded.json')
            self.assertEqual(configured_extensions(replay, 'real_image_extensions'), EXT)
            for split, suffix in [('train', '.TIF'), ('test', '.png')]:
                with patch('evaluate.evaluate') as evaluate_mock:
                    standalone(dict(c, standalone_eval_split=split))
                    pairs = evaluate_mock.call_args.args[2]
                    self.assertEqual(len(pairs), 2)
                    self.assertTrue(all(y.suffix == suffix and z.suffix == '.tif' for y, z in pairs))

    def test_configurable_training_and_label_formats(self):
        with TemporaryDirectory() as tmp:
            c = self.fixture(Path(tmp))
            c.update(train_image_extensions='PNG', depth_extensions=['.PNG'])
            folder = Path(c['train_y'])
            Image.fromarray(np.ones((28, 56), np.uint8)).save(folder/'mixed.png')
            Image.fromarray(np.ones((28, 56), np.uint16)).save(Path(c['train_depth'])/'mixed.png')
            rows, _ = training_records(c)
            self.assertEqual([(r['image'].name, r['depth'].name) for r in rows], [('mixed.png', 'mixed.png')])
            prepare(c)
            cached, _ = training_records(dict(c, training_input='prepared'))
            self.assertEqual(Path(cached[0]['source']).name, 'mixed.png')
            with self.assertRaisesRegex(ValueError, '未缓存'):
                training_records(dict(c, training_input='prepared',
                                      train_image_extensions=['png', 'tif'], depth_extensions=['tif']))
            with self.assertRaisesRegex(ValueError, 'train_image_extensions'):
                training_records(dict(c, train_image_extensions=['.invalid']))

    def test_mixed_frames_complete_raw_and_prepared_training(self):
        torch.set_num_threads(2)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = self.fixture(root)
            torch.save(DepthModel(c, load_pretrained=False).da.state_dict(), c['da_weights'])
            for mode in ('raw', 'prepared'):
                c['training_input'] = mode
                if mode == 'prepared':
                    manifest = prepare(c)
                    self.assertEqual(len(manifest['train']), 1)
                run = train(c)
                self.assertTrue((run/'checkpoints/epoch_001.pt').is_file())
                report = json.loads((run/'depth_range_audit.json').read_text())
                for split in ('train', 'val'):
                    part = report['splits'][split]
                    self.assertEqual((part['frames'], part['retained_frames'], part['supervised_pixels']), (2, 1, 3))
                    self.assertEqual(len(part['zero_supervision_frames']), 1)
                metrics = json.loads((run/'test/epoch001/metrics.json').read_text())
                self.assertEqual(metrics['valid_pixels'], 3)
                self.assertEqual([r['source'] for r in metrics['per_image']], ['mixed.png'])
                self.assertEqual(len(metrics['skipped_frames']), 1)

    def test_depth_coverage_is_independent_of_measurement_validity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = dict(SETTINGS, expected_hw=None, center_crop_hw=None, depth_min=.5, depth_max=5.)
            tifffile.imwrite(root/'image.tif', np.array([[np.nan, 1, 1, 1, 1]], np.float32))
            tifffile.imwrite(root/'depth.tif', np.array([[.5, 5., 1., 1., 0.]], np.float32))
            _, _, valid, meta = read_pair(root/'image.tif', root/'depth.tif', c, training=True)
            self.assertEqual(meta['depth_in_range_percent'], 80)
            self.assertEqual(valid.sum(), 3)
            self.assertTrue(keep_training_frame(meta, train_depth_threshold(c)))
            self.assertFalse(keep_training_frame(meta, 81))
            for value in (-1, 101, float('nan'), True):
                with self.assertRaises(ValueError):
                    train_depth_threshold(dict(c, min_train_depth_percent=value))

    def test_percent_boundary_applies_to_train_and_test(self):
        torch.set_num_threads(2)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = self.fixture(root)
            c.update(min_train_depth_percent=80, center_crop_hw=[20, 25])
            # The full frame is mostly outside range. In the crop one image has
            # exactly 400/500 in range and its sibling only 399/500.
            for name, n in [('mixed', 400), ('below', 399)]:
                z = np.full((28, 56), 10., np.float32)
                region = np.full(500, np.nan, np.float32)
                region[:n:2] = .5
                region[1:n:2] = 5.
                z[4:24, 15:40] = region.reshape(20, 25)
                tifffile.imwrite(Path(c['train_depth'])/(name+'.tif'), z)
                if name == 'below':
                    Image.fromarray(np.full(z.shape, 173, np.uint8)).save(Path(c['train_y'])/'below.tiff')
            # A retained and a rejected test frame straddle the same threshold.
            # The rejected test measurement duplicates a retained training image.
            for name in ('mixed', 'below'):
                (Path(c['val_depth'])/(name+'.tif')).write_bytes(
                    (Path(c['train_depth'])/(name+'.tif')).read_bytes())
            (Path(c['val_y'])/'below.tiff').write_bytes((Path(c['train_y'])/'mixed.TIF').read_bytes())
            torch.save(DepthModel(c, load_pretrained=False).da.state_dict(), c['da_weights'])
            for audit in (True, False):
                c['dataset_audit'] = audit
                for mode in ('raw', 'prepared'):
                    c['training_input'] = mode
                    if mode == 'prepared':
                        self.assertEqual(len(prepare(c)['train']), 1)
                    run = train(c)
                    if audit:
                        summary = json.loads((run/'depth_range_audit.json').read_text())['splits']['train']
                        self.assertEqual(summary['retained_frames'], 1)
                        self.assertEqual(summary['supervised_pixels'], 400)
                    else:
                        self.assertEqual(len(json.loads((run/'skipped_train.json').read_text())), 2)
                    stats = json.loads((run/'test/epoch001/metrics.json').read_text())
                    self.assertEqual(stats['valid_pixels'], 400)
                    self.assertEqual([r['source'] for r in stats['per_image']], ['mixed.png'])
                    self.assertEqual({Path(p).stem for p in stats['skipped_frames']}, {'empty', 'below'})
                    self.assertEqual(sum(b['valid_pixels'] for b in stats['depth_bins']), 400)
                    self.assertEqual(stats['evaluation']['min_depth_in_range_percent'], 80)
                    if audit:
                        val = json.loads((run/'depth_range_audit.json').read_text())['splits']['val']
                        self.assertEqual(val['retained_frames'], 1)
                        self.assertEqual(set(val['skipped_frames']), set(stats['skipped_frames']))

    def test_audit_off_still_filters_raw_and_prepared(self):
        torch.set_num_threads(2)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = dict(self.fixture(root), dataset_audit=False, epochs=2, test_export_every=2,
                     train_eval_every=2, test_save_npz=False,
                     train_prefetch=True, profile_train_steps=1, batch_size=6)
            torch.save(DepthModel(c, load_pretrained=False).da.state_dict(), c['da_weights'])
            with patch('depth_audit.depth_counts', side_effect=AssertionError('audit was enabled')):
                for mode in ('raw', 'prepared'):
                    c['training_input'] = mode
                    if mode == 'prepared':
                        manifest = prepare(c)
                        self.assertEqual(len(manifest['train']), 1)
                        self.assertFalse(list((root/'prep').rglob('depth_range_audit.json')))
                    run = train(c)
                    timing, = (run/'train_timing.jsonl').read_text().splitlines()
                    profile = json.loads(timing)
                    self.assertEqual((profile['hw'], profile['parts'], profile['da_chunks']), ([28, 56], 8, 2))
                    self.assertTrue(profile['prefetch'])
                    self.assertGreater(profile['seconds']['backward'], 0)
                    epochs = [json.loads(line) for line in (run/'epoch_timing.jsonl').read_text().splitlines()]
                    self.assertEqual([t['profiled_steps'] for t in epochs], [1, 0])
                    self.assertEqual([t['validation_export'] for t in epochs], [False, True])
                    self.assertEqual([t['train_eval_frames'] for t in epochs], [0, 1])
                    self.assertEqual(epochs[0]['seconds']['train_eval'], 0)
                    self.assertGreater(epochs[1]['seconds']['train_eval'], 0)
                    for t in epochs:
                        self.assertEqual(t['spatial_mode'], 'phase')
                        self.assertEqual(t['training_host_s']['tile_prepare'], 0)
                        self.assertEqual(t['mapped_updates'], 0)
                        self.assertAlmostEqual(t['total_s'], sum(t['seconds'].values()))
                    self.assertFalse((run/'depth_range_audit.json').exists())
                    for epoch in (1, 2):
                        train_path = run/f'train/epoch{epoch:03d}'
                        self.assertTrue((train_path/'previews.jsonl').is_file())
                        self.assertEqual((train_path/'metrics.json').exists(), epoch == 2)
                        if epoch == 2:
                            tr = json.loads((train_path/'metrics.json').read_text())
                            self.assertEqual(tr['valid_pixels'], 3)
                            self.assertEqual(tr['evaluation']['eligible_train_frames'], 1)
                        stats = json.loads((run/f'test/epoch{epoch:03d}/metrics.json').read_text())
                        directory = run/f'test/epoch{epoch:03d}'
                        self.assertFalse(list(directory.glob('*.npz')))
                        self.assertTrue((directory/'depth_bins.png').is_file())
                        self.assertEqual(bool(list(directory.glob('*_depth_m.tiff'))), epoch == 2)
                        self.assertEqual(stats['valid_pixels'], 3)
                        self.assertEqual(len(stats['skipped_frames']), 1)

    def test_duplicate_valid_measurement_detected_with_audit_off(self):
        with TemporaryDirectory() as tmp:
            c = dict(self.fixture(Path(tmp)), dataset_audit=False)
            original = Path(c['train_y'])/'mixed.TIF'
            (Path(c['val_y'])/'mixed.png').unlink()
            (Path(c['val_y'])/'mixed.tiff').write_bytes(original.read_bytes())
            for mode in ('raw', 'prepared'):
                c['training_input'] = mode
                if mode == 'prepared':
                    prepare(c)
                with self.assertRaisesRegex(ValueError, 'Duplicate measurement'):
                    train(c)

    def test_standalone_empty_validation_exports_unavailable_metrics(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = self.fixture(root)
            c['min_train_depth_percent'] = 80
            pairs = [(Path(c['val_y'])/'mixed.png', Path(c['val_depth'])/'mixed.tif')]
            # Identity accepts eval(), but cannot perform a depth-model forward.
            result = evaluate(torch.nn.Identity(), c, pairs, root/'eval', 'cpu', 1)
            self.assertIsNone(result['accuracy_3pct'])
            self.assertEqual(result['valid_pixels'], 0)
            self.assertEqual(result['skipped_frames'], [str(pairs[0][1])])
            self.assertTrue((root/'eval'/'metrics.json').is_file())

    def test_all_empty_train_reports_before_loading_weights(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = self.fixture(root)
            tifffile.imwrite(Path(c['train_depth'])/'mixed.tif', np.zeros((28, 56), np.float32))
            with self.assertRaisesRegex(ValueError, '整个训练集'):
                train(c)
            audit, = (root/'out').glob('*/depth_range_audit.json')
            self.assertEqual(json.loads(audit.read_text())['splits']['train']['retained_frames'], 0)
