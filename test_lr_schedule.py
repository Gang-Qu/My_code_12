import json
import unittest

import torch

from lr_schedule import make_scheduler, update_scheduler


class PlateauTests(unittest.TestCase):
    def setUp(self):
        self.opt = torch.optim.AdamW([
            dict(params=[torch.nn.Parameter(torch.zeros(()))], lr=lr)
            for lr in (1e-6, 5e-6, 1e-5)])
        self.cfg = dict(lr_scheduler='plateau', plateau_patience=1)

    def step(self, scheduler, validation):
        record = update_scheduler(scheduler, self.opt, self.cfg, validation)
        json.dumps(record, allow_nan=False)
        return record

    def test_old_settings_leave_rates_unchanged(self):
        self.cfg = {}
        scheduler = make_scheduler(self.opt, self.cfg)
        self.assertIsNone(scheduler)
        record = self.step(scheduler, {'mae_m': 2.})
        self.assertEqual(record['skip_reason'], 'disabled')
        self.assertEqual(record['lr_after'], [1e-6, 5e-6, 1e-5])

    def test_relative_threshold_and_missing_validation_do_not_advance_counter(self):
        scheduler = make_scheduler(self.opt, self.cfg)
        self.step(scheduler, {'mae_m': 1.})
        self.assertFalse(self.step(scheduler, {'mae_m': .9995})['reduced'])
        baseline = scheduler.state_dict()
        for missing in (None, {}, {'valid_pixels': 0, 'mae_m': 0.},
                        {'valid_pixels': 10}, {'mae_m': None}, {'mae_m': float('nan')}):
            self.assertIsNotNone(self.step(scheduler, missing)['skip_reason'])
            self.assertEqual(baseline, scheduler.state_dict())
        record = self.step(scheduler, {'mae_m': .9996})
        self.assertEqual(record['lr_before'], [1e-6, 5e-6, 1e-5])
        self.assertEqual(record['lr_after'], [5e-7, 2.5e-6, 5e-6])
        self.assertTrue(record['reduced'])

    def test_metric_direction_and_rate_floors(self):
        for metric, better in [('mae_m', .4), ('loss', .4), ('accuracy_3pct', .6), ('delta1', .6)]:
            with self.subTest(metric=metric):
                for group, rate in zip(self.opt.param_groups, [1e-6, 5e-6, 1e-5]):
                    group['lr'] = rate
                self.cfg.update(plateau_metric=metric, plateau_patience=0, plateau_min_ratio=.001)
                scheduler = make_scheduler(self.opt, self.cfg)
                self.step(scheduler, {metric: .5})
                self.assertFalse(self.step(scheduler, {metric: better})['reduced'])
                for _ in range(12):
                    record = self.step(scheduler, {metric: .5})
                self.assertFalse(record['reduced'])
                self.assertEqual(record['lr_after'], [1e-9, 5e-9, 1e-8])

    def test_invalid_settings_name_the_offending_key(self):
        for name, wrong in [('lr_scheduler', 'step'), ('plateau_metric', 'unknown'),
                            ('plateau_factor', 1.), ('plateau_factor', 0.), ('plateau_patience', -1),
                            ('plateau_threshold', float('nan')), ('plateau_min_ratio', 1.1)]:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                make_scheduler(self.opt, dict(self.cfg, **{name: wrong}))
