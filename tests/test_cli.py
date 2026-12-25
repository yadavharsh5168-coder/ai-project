import unittest
from ai_toolkit.cli import run_quick_demo


class TestCLI(unittest.TestCase):
    def test_demo_accuracy(self):
        acc = run_quick_demo()
        self.assertGreaterEqual(acc, 0.8)


if __name__ == "__main__":
    unittest.main()
