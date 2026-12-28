from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

if __package__:
    from .panels import DEPTH, ERROR, LABELS, write_panels
else:
    from panels import DEPTH, ERROR, LABELS, write_panels
from phase_guided_tiles import panels as original


class CalibrationPanels(unittest.TestCase):
    def setUp(self):
        self.plan = dict(starts_y=[0,20],starts_x=[0,20,40],tile_hw=(32,32))
        self.c = dict(preview_width=360, depth_min=1., depth_max=6.,
                      error_max_m=5., zoom_hw=(20,20), zoom_origin_yx=None)
        y = np.linspace(0,1,52*72,dtype=np.float32).reshape(52,72)
        self.frame = dict(y=y, measurement_valid=y>=0, gt=1.+0*y, valid=y>=0)
        self.maps = {k:np.full_like(y,i+1.) for i,k in enumerate('ABCDE')}

    @staticmethod
    def center(pic, row, col):
        # Preview scale is 5.0 in these fixtures. Sample a centre pixel from the native ROI.
        return pic[77+row*(260+56)+42+130,22+col*(360+14)+180]

    def test_simulation_roles_and_scales(self):
        with TemporaryDirectory() as root:
            region = write_panels(root, self.frame, self.maps, self.plan, self.c,
                                  dict(A=dict(mae_m=.32,accuracy_3pct=.72)))
            self.assertEqual(region, (16,16,20,20))
            self.assertTrue((Path(root)/'zoom.png').is_file())
            for file, row, palette in [('comparison.png',1,DEPTH), ('error.png',0,ERROR)]:
                with Image.open(Path(root)/file) as f:
                    img = np.array(f)
                cells = [(row,0),(row,1),(row+1,0),(row+1,1),(row+1,2)]
                for i, (r,c) in enumerate(cells):
                    np.testing.assert_equal(self.center(img,r,c), palette[51*i])
        self.assertNotEqual(LABELS['A'],original.LABELS['A'])
        self.assertEqual(original.LABELS['A'],'Tiles')

    def test_real_diff_from_phase(self):
        frame = dict(self.frame, valid=None, gt=None)
        with TemporaryDirectory() as root:
            self.assertIsNone(write_panels(root, frame, self.maps, self.plan,dict(self.c,zoom_hw=None)))
            self.assertEqual({p.name for p in Path(root).iterdir()},{'comparison.png'})
            with Image.open(Path(root)/'comparison.png') as f:
                img = np.array(f)
            np.testing.assert_equal(self.center(img,0,2),np.full(3,204))  # |E-A|=4
            np.testing.assert_equal(self.center(img,0,1),np.full(3,51))   # |B-A|=1

    def test_misaligned_predictions(self):
        self.maps['B'] = self.maps['B'][1:]
        with self.assertRaisesRegex(ValueError,'same native measurement ROI'):
            write_panels(None, self.frame, self.maps, self.plan,self.c)


if __name__=='__main__':
    unittest.main()
