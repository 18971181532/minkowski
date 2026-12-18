import unittest

from minkowski.errors import InputError, InternalError
from minkowski.matrix import (
    column,
    determinant,
    dot,
    format_matrix,
    identity,
    inverse_unimodular,
    matmul,
    matvec,
    parse_matrix,
    parse_vector,
    rectangle,
    shape,
    transpose,
    vector_text,
)


class ParsingTests(unittest.TestCase):
    def test_parse_simple_matrix(self):
        self.assertEqual(parse_matrix("1 2 3\n4 5 6\n"), [[1, 2, 3], [4, 5, 6]])

    def test_parse_comments_and_blank_lines(self):
        text = "# header\n1 2  # trailing\n\n  3 4\n# footer\n"
        self.assertEqual(parse_matrix(text), [[1, 2], [3, 4]])

    def test_parse_signs_and_whitespace(self):
        self.assertEqual(parse_matrix("+2\t-3\n -4   +5 "), [[2, -3], [-4, 5]])

    def test_parse_crlf(self):
        self.assertEqual(parse_matrix("1 2\r\n3 4\r\n"), [[1, 2], [3, 4]])

    def test_parse_single_row_and_column(self):
        self.assertEqual(parse_matrix("7 -8 9"), [[7, -8, 9]])
        self.assertEqual(parse_matrix("7\n-8\n9\n"), [[7], [-8], [9]])

    def test_parse_rejects_empty(self):
        with self.assertRaises(InputError) as caught:
            parse_matrix("")
        self.assertIn("empty matrix", str(caught.exception))
        with self.assertRaises(InputError) as caught:
            parse_matrix("# only a comment\n\n", where="m.mat")
        self.assertIn("m.mat: empty matrix", str(caught.exception))

    def test_parse_rejects_decimal_token(self):
        with self.assertRaises(InputError) as caught:
            parse_matrix("1 2\n3 1.5\n", where="m.mat")
        self.assertEqual(
            str(caught.exception),
            "m.mat:2: expected an integer, got '1.5'",
        )

    def test_parse_rejects_word_and_comma(self):
        with self.assertRaises(InputError) as caught:
            parse_matrix("1 x\n")
        self.assertIn("expected an integer, got 'x'", str(caught.exception))
        with self.assertRaises(InputError) as caught:
            parse_matrix("1,2\n")
        self.assertIn("expected an integer, got '1,2'", str(caught.exception))

    def test_parse_rejects_ragged_rows(self):
        with self.assertRaises(InputError) as caught:
            parse_matrix("1 2 3 4\n5 6 7\n")
        self.assertEqual(
            str(caught.exception),
            "line 2: row 2 has 3 entries, row 1 had 4",
        )

    def test_location_without_where(self):
        with self.assertRaises(InputError) as caught:
            parse_matrix("\n1 2\n3 4 5\n")
        self.assertIn("line 3:", str(caught.exception))

    def test_parse_vector_across_lines_and_comments(self):
        text = "# a vector\n1 -2\n3\n\n4 # end\n"
        self.assertEqual(parse_vector(text), [1, -2, 3, 4])

    def test_parse_vector_column_text(self):
        self.assertEqual(parse_vector("1\n2\n3\n"), [1, 2, 3])

    def test_parse_vector_rejects_empty(self):
        with self.assertRaises(InputError) as caught:
            parse_vector("   \n# nothing\n", where="v.vec")
        self.assertEqual(str(caught.exception), "v.vec: empty vector")

    def test_parse_vector_rejects_bad_token(self):
        with self.assertRaises(InputError) as caught:
            parse_vector("1\n2.5\n", where="v.vec")
        self.assertEqual(
            str(caught.exception), "v.vec:2: expected an integer, got '2.5'"
        )


class FormattingTests(unittest.TestCase):
    def test_format_matrix_alignment(self):
        text = format_matrix([[1, -20], [300, 4]])
        lines = text.splitlines()
        self.assertEqual([line.split() for line in lines], [["1", "-20"], ["300", "4"]])
        self.assertEqual(len(lines[0]), len(lines[1]))
        self.assertTrue(lines[0].endswith("-20"))
        self.assertTrue(lines[1].startswith("300"))

    def test_format_matrix_single_row(self):
        self.assertEqual(format_matrix([[1, 2]]), "1  2")

    def test_vector_text(self):
        self.assertEqual(vector_text([1, -2, 3]), "[1, -2, 3]")
        self.assertEqual(vector_text([]), "[]")

    def test_shape_and_identity(self):
        self.assertEqual(shape([[1, 2, 3], [4, 5, 6]]), (2, 3))
        self.assertEqual(identity(3), [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(identity(1), [[1]])

    def test_transpose_column(self):
        matrix = [[1, 2, 3], [4, 5, 6]]
        self.assertEqual(transpose(matrix), [[1, 4], [2, 5], [3, 6]])
        self.assertEqual(transpose(transpose(matrix)), matrix)
        self.assertEqual(column(matrix, 1), [2, 5])

    def test_rectangle_accepts_and_rejects(self):
        matrix = [[1, 2], [3, 4]]
        self.assertIs(rectangle(matrix, 2, 2), matrix)
        with self.assertRaises(InputError) as caught:
            rectangle(matrix, 2, 3, "u")
        self.assertEqual(str(caught.exception), "u must be 2 x 3")


class ArithmeticTests(unittest.TestCase):
    def test_dot(self):
        self.assertEqual(dot([1, 2, 3], [4, -5, 6]), 12)
        self.assertEqual(dot([], []), 0)

    def test_dot_length_mismatch(self):
        with self.assertRaises(ValueError):
            dot([1, 2], [1])

    def test_matmul_rectangular(self):
        a = [[1, 2, 3], [4, 5, 6]]
        b = [[7, 8], [9, 10], [11, 12]]
        self.assertEqual(matmul(a, b), [[58, 64], [139, 154]])

    def test_matmul_identity(self):
        a = [[2, -1], [3, 5]]
        self.assertEqual(matmul(identity(2), a), a)
        self.assertEqual(matmul(a, identity(2)), a)

    def test_matmul_dimension_mismatch(self):
        with self.assertRaises(ValueError):
            matmul([[1, 2]], [[1, 2]])

    def test_matvec(self):
        self.assertEqual(matvec([[1, 2], [3, 4]], [5, 6]), [17, 39])

    def test_matvec_dimension_mismatch(self):
        with self.assertRaises(ValueError):
            matvec([[1, 2]], [1])


class DeterminantTests(unittest.TestCase):
    def test_det_1x1(self):
        self.assertEqual(determinant([[7]]), 7)
        self.assertEqual(determinant([[-3]]), -3)

    def test_det_2x2(self):
        self.assertEqual(determinant([[1, 2], [3, 4]]), -2)
        self.assertEqual(determinant([[2, 0], [0, -5]]), -10)

    def test_det_3x3(self):
        self.assertEqual(determinant([[2, 4, 4], [-6, 6, 12], [10, -4, -16]]), -144)

    def test_det_4x4_triangular(self):
        matrix = [[1, 2, 3, 4], [0, 2, 5, 6], [0, 0, 3, 7], [0, 0, 0, 4]]
        self.assertEqual(determinant(matrix), 24)

    def test_det_requires_row_swap(self):
        self.assertEqual(determinant([[0, 1], [1, 0]]), -1)
        self.assertEqual(determinant([[0, 2, 1], [1, 0, 3], [4, 5, 6]]), 17)
        self.assertEqual(
            determinant([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]]),
            -1,
        )

    def test_det_singular_is_zero(self):
        self.assertEqual(determinant([[1, 2], [2, 4]]), 0)
        self.assertEqual(
            determinant([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), 0
        )
        self.assertEqual(
            determinant([[0, 0, 1], [0, 0, 2], [3, 4, 5]]), 0
        )

    def test_det_zero_matrix(self):
        self.assertEqual(determinant([[0, 0], [0, 0]]), 0)
        self.assertEqual(determinant([[0]]), 0)

    def test_det_identity_and_negative_entries(self):
        self.assertEqual(determinant(identity(4)), 1)
        self.assertEqual(determinant([[-1, 2], [3, -4]]), -2)

    def test_det_multiplicative_and_transpose(self):
        a = [[1, 2], [3, 4]]
        b = [[5, 6], [7, 8]]
        self.assertEqual(determinant(matmul(a, b)), determinant(a) * determinant(b))
        self.assertEqual(determinant(transpose(a)), determinant(a))

    def test_det_rejects_non_square(self):
        with self.assertRaises(InputError) as caught:
            determinant([[1, 2, 3], [4, 5, 6]])
        self.assertEqual(str(caught.exception), "determinant needs a square matrix")


class InverseTests(unittest.TestCase):
    def test_inverse_2x2(self):
        self.assertEqual(inverse_unimodular([[1, 2], [0, 1]]), [[1, -2], [0, 1]])

    def test_inverse_3x3(self):
        matrix = [[1, 2, 3], [0, 1, 4], [0, 0, 1]]
        inverse = inverse_unimodular(matrix)
        self.assertEqual(matmul(matrix, inverse), identity(3))
        self.assertEqual(matmul(inverse, matrix), identity(3))

    def test_inverse_swap_and_sign(self):
        self.assertEqual(inverse_unimodular([[0, 1], [1, 0]]), [[0, 1], [1, 0]])
        self.assertEqual(inverse_unimodular([[-1, 0], [0, -1]]), [[-1, 0], [0, -1]])

    def test_inverse_non_unimodular_raises_internal(self):
        with self.assertRaises(InternalError) as caught:
            inverse_unimodular([[2, 0], [0, 1]])
        self.assertIn("not integral", str(caught.exception))

    def test_inverse_singular_raises_internal(self):
        with self.assertRaises(InternalError) as caught:
            inverse_unimodular([[1, 2], [2, 4]])
        self.assertIn("singular", str(caught.exception))

    def test_inverse_rejects_non_square(self):
        with self.assertRaises(InputError) as caught:
            inverse_unimodular([[1, 2, 3], [4, 5, 6]])
        self.assertEqual(str(caught.exception), "inverse needs a square matrix")


if __name__ == "__main__":
    unittest.main()
