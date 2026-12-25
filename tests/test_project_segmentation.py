import unittest
from projects.customer_segmentation.segment import run_segmentation


class TestSegmentationProject(unittest.TestCase):
    def test_silhouette(self):
        self.assertGreater(run_segmentation(), 0.5)
