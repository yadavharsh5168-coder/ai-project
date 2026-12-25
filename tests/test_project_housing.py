import unittest
from projects.house_price_predictor.predict import run_housing_pipeline


class TestHousingProject(unittest.TestCase):
    def test_r2_is_high(self):
        self.assertGreater(run_housing_pipeline(), 0.9)
