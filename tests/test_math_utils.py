import unittest
from ai_toolkit.math_utils import dot, norm, vec_add, vec_sub, vec_scale, transpose, matmul


class TestMathUtils(unittest.TestCase):
    def test_vectors(self):
        self.assertEqual(dot([1, 2], [3, 4]), 11)
        self.assertAlmostEqual(norm([3, 4]), 5.0)
        self.assertEqual(vec_add([1, 2], [3, 4]), [4, 6])
        self.assertEqual(vec_sub([5, 4], [1, 2]), [4, 2])
        self.assertEqual(vec_scale([2, 3], 2), [4, 6])

    def test_matrices(self):
        A = [[1, 2], [3, 4]]
        B = [[5, 6], [7, 8]]
        self.assertEqual(transpose(A), [[1, 3], [2, 4]])
        self.assertEqual(matmul(A, B), [[19, 22], [43, 50]])


if __name__ == "__main__":
    unittest.main()
