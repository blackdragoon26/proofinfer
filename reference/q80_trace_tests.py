#!/usr/bin/env python3
"""Self-tests for the stdlib Q8_0 oracle and trace comparator."""

import contextlib
import io
import math
import struct
import tempfile
import unittest
from pathlib import Path

from q80_trace import (
    FIXTURES,
    STRICT_ABS_TOL,
    STRICT_REL_TOL,
    ActivationQuantizer,
    Matrix,
    causal_logits,
    compare_trace,
    f32,
    read_v2,
    report_trace,
    write_fixture,
)


class OracleTests(unittest.TestCase):
    def test_signed_groups_and_scale_selection(self):
        # Two 3-wide groups in each row, with a different scale at every group.
        quants = memoryview(bytes((254, 4, 0, 3, 253, 2, 1, 5, 252, 0, 1, 255))).cast("b")
        matrix = Matrix(quants, (0.5, 2.0, 0.25, 0.125), width=6, group=3)
        activation = [([3, -2, 1], 0.25), ([-1, 4, 2], 0.5)]
        # First row integer dots are -14 and -11, second row -11 and 2.
        self.assertEqual(matrix.project(activation), [-12.75, -0.5625])

    def test_fp32_reduction_order(self):
        matrix = Matrix(memoryview(b"\x01\x01\x01").cast("b"), (2.0**24, 1.0, 2.0**24), 3, 1)
        # The middle group is rounded away before the last group cancels the first.
        self.assertEqual(matrix.project([([1], 1.0), ([1], 1.0), ([-1], 1.0)]), [0.0])

    def test_fp32_applies_weight_scale_before_activation_scale(self):
        scale = f32(0.1)
        matrix = Matrix(memoryview(b"\x05").cast("b"), (scale,), 1, 1)
        # Pre-multiplying the scales would round the result one ULP higher.
        self.assertEqual(matrix.project([([1], scale)]), [f32(0.05)])

    def test_quantization_ties_and_zero_group(self):
        quantize = ActivationQuantizer(4)
        self.assertEqual(
            quantize([127.0, 2.5, -2.5, f32(0.5 - 2**-25), 0.0, -0.0, 0.0, 0.0]),
            [([127, 3, -3, 0], 1.0), ([0, 0, 0, 0], 0.0)],
        )
        self.assertEqual(quantize.rounding_distance, 0.0)

    def test_v2_fixtures_cover_layer_groups_classifier_and_causality(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.bin"
            for fixture in FIXTURES:
                with self.subTest(fixture=fixture.name):
                    tokens = write_fixture(path, fixture)
                    weights = read_v2(path)
                    shape = weights.shape
                    self.assertEqual(shape, fixture.shape)
                    self.assertEqual(len(tokens), shape.context)
                    self.assertGreater(shape.heads, shape.kv_heads)
                    self.assertGreater(shape.kv_heads, 1)
                    self.assertGreater(len(weights.layers), 1)
                    self.assertGreater(shape.dim // shape.group, 1)
                    self.assertEqual(weights.classifier is weights.embedding, shape.tied)
                    for name in ("query", "key", "value", "att_out", "gate", "down", "up"):
                        matrices = [getattr(layer, name) for layer in weights.layers]
                        self.assertTrue(all(m.scales[0] != m.scales[1] for m in matrices))
                        for group_scales in zip(*(matrix.scales for matrix in matrices)):
                            self.assertEqual(len(set(group_scales)), len(matrices))
                    full, _ = causal_logits(weights, tokens)
                    prefix, _ = causal_logits(weights, tokens[:-1])
                    self.assertEqual(len(full), shape.context)
                    self.assertEqual(full[:-1], prefix)

    def test_reader_rejects_wrong_version_truncation_and_trailing_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.bin"
            write_fixture(path, FIXTURES[1])
            valid = path.read_bytes()
            for bad, message in (
                (valid[:4] + struct.pack("<i", 1) + valid[8:], "invalid Q8_0 v2 header"),
                (valid[:-1], "truncated v2 checkpoint"),
                (valid + b"\0", "trailing bytes"),
            ):
                with self.subTest(message=message):
                    path.write_bytes(bad)
                    with self.assertRaisesRegex(ValueError, message):
                        read_v2(path)


class ComparatorTests(unittest.TestCase):
    REF = [[0.5, 2.0, -0.5], [1.0, -0.25, 0.2], [-2.0, 3.0, 0.0]]

    def compare(self, actual):
        return compare_trace(self.REF, actual, STRICT_ABS_TOL, STRICT_REL_TOL)

    def test_later_row_scaling_preserves_cosine_and_rank_but_fails(self):
        # Simulated logit corruption. The zero-position gate and the original
        # cosine/top-1 gates would accept every row.
        actual = [tuple(self.REF[0]), tuple(1.25 * x for x in self.REF[1]),
                  tuple(1.50 * x for x in self.REF[2])]
        for a, b in zip(self.REF, actual):
            cosine = math.fsum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b))
            self.assertAlmostEqual(cosine, 1.0)
            self.assertEqual(
                sorted(range(len(a)), key=a.__getitem__),
                sorted(range(len(b)), key=b.__getitem__),
            )
        rows = self.compare(actual)
        self.assertIsNone(rows[0].first_failure)
        self.assertEqual(rows[1].first_failure.index, 0)
        self.assertEqual(rows[2].first_failure.index, 0)
        self.assertTrue(all(row.ref_top1 == row.got_top1 for row in rows))

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertFalse(report_trace(rows, [1, 2, 1], require_top1=True))
        self.assertIn("first elementwise failure at position 1, logit 0", stdout.getvalue())
        self.assertIn("worst absolute error at position 2, logit 1", stdout.getvalue())

    def test_last_position_is_required(self):
        clean = [tuple(row) for row in self.REF]
        self.assertTrue(all(row.first_failure is None for row in self.compare(clean)))
        clean[-1] = (-2.0, 3.125, 0.0)
        rows = self.compare(clean)
        self.assertEqual([row.pos for row in rows if row.first_failure], [2])
        self.assertEqual(rows[-1].first_failure.index, 1)
        self.assertEqual(rows[-1].ref_margin, 3.0)
        self.assertEqual(rows[-1].got_margin, 3.125)

    def test_rejects_short_and_non_finite_traces(self):
        clean = [tuple(row) for row in self.REF]
        with self.assertRaisesRegex(ValueError, "matching nonempty shapes"):
            self.compare(clean[:-1])
        clean[-1] = (-2.0, 3.0, float("nan"))
        with self.assertRaisesRegex(ValueError, "position 2, logit 2: non-finite"):
            self.compare(clean)

    def test_mixed_tolerance_covers_zero_and_large_logits(self):
        ref = [[0.0, -100.0]]
        passed = compare_trace(ref, [(0.007, -101.0)], 0.01, 0.01)
        failed = compare_trace(ref, [(0.015, -101.0)], 0.01, 0.01)
        self.assertIsNone(passed[0].first_failure)
        self.assertEqual(failed[0].first_failure.index, 0)

    def test_near_tie_reports_margins_and_respects_the_top1_gate(self):
        rows = compare_trace([[1.0, 0.99]], [(0.99, 1.0)], 0.02, 0.0)
        self.assertAlmostEqual(rows[0].ref_margin, 0.01)
        self.assertAlmostEqual(rows[0].got_margin, 0.01)
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertTrue(report_trace(rows, [1], require_top1=False))
            self.assertFalse(report_trace(rows, [1], require_top1=True))
        self.assertIn("first top-1 mismatch at position 0, ref logit 0, got logit 1", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
