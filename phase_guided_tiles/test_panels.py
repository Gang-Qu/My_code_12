from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

if __package__:
    from .panels import DEPTH, ERROR, EXCLUDED, _render, write_panels, zoom_rect
else:
    from panels import DEPTH, ERROR, EXCLUDED, _render, write_panels, zoom_rect


class PanelsTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(starts_y=[0,20],starts_x=[0,20,40],tile_hw=(32,32))
        self.c = dict(preview_width=300,depth_min=.6,depth_max=9.,error_max_m=.5,
                      zoom_hw=(20,20),zoom_origin_yx=None)
        self.y = np.linspace(0.,1.,52*72,dtype=np.float32).reshape(52,72)
        self.frame = dict(y=self.y, measurement_valid=self.y>0., gt=self.y+1., valid=self.y>.1)
        self.predictions = {k:self.y+1.+i*.1 for i,k in enumerate('ABCDE')}

    def test_location(self):
        self.assertEqual(zoom_rect((52,72),self.plan,self.c),(16,16,20,20))
        self.c['zoom_origin_yx']=(1,3)
        self.assertEqual(zoom_rect((52,72),self.plan,self.c),(1,3,20,20))
        self.c['zoom_origin_yx']=(1,63)
        with self.assertRaisesRegex(ValueError,'exceeds'):
            zoom_rect((52,72),self.plan,self.c)

    def test_compare(self):
        for sim in [True,False]:
            f = self.frame if sim else dict(self.frame,gt=None,valid=None)
            with TemporaryDirectory() as root:
                write_panels(root,f,self.predictions,self.y,self.plan,self.c,
                             {'A':dict(mae_m=.1,accuracy_3pct=.81)} if sim else None)
                self.assertEqual((Path(root)/'error.png').exists(), sim)
                for p in Path(root).glob('*.png'):
                    with Image.open(p) as img:
                        self.assertEqual(img.mode,'RGB')
                        self.assertGreater(img.width, 3*250)
                        img.verify()
                self.assertTrue((Path(root)/'comparison.png').exists())
                self.assertTrue((Path(root)/'zoom.png').exists())

    def test_absolute_residual_before_reduction(self):
        values = np.array([[1.,3.],[3.,1.]],np.float32)
        ref = np.full_like(values,2.)
        z = _render(values,(1,1),(0.,1.),ERROR,subtract=ref)
        np.testing.assert_equal(np.asarray(z)[0,0], ERROR[-1])
        self.assertEqual(values[0,0],1.)
        colors = _render(ref,(2,2),(0.,2.),DEPTH,values<2.)
        np.testing.assert_equal(np.asarray(colors)[0,1], EXCLUDED)
        np.testing.assert_equal(np.asarray(colors)[0,0], DEPTH[-1])


if __name__=='__main__':
    unittest.main()
