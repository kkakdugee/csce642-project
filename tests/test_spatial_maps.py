import unittest

import numpy as np

from navigation.spatial_maps import spatial_autocorrelation


class SpatialAutocorrelationTests(unittest.TestCase):
    def test_matches_direct_pearson_with_or_without_missing_bins(self):
        field = np.array([[3, 8, 1, 6], [5, -2, 4, 0], [9, 2, 7, -3]], dtype=float)
        for missing in (False, True):
            if missing:
                field[0, 1] = field[2, 2] = np.nan
            rows, cols = field.shape
            expected = np.full((2 * rows - 1, 2 * cols - 1), np.nan)
            # Group actual pairs by displacement to check lag orientation and overlap.
            pairs = {}
            occupied = np.argwhere(np.isfinite(field))
            for y, x in occupied:
                for other_y, other_x in occupied:
                    lag = (other_y - y + rows - 1, other_x - x + cols - 1)
                    pairs.setdefault(lag, []).append(
                        (field[y, x], field[other_y, other_x])
                    )
            for lag, samples in pairs.items():
                if len(samples) >= 3:
                    left, right = np.array(samples).T
                    expected[lag] = np.corrcoef(left, right)[0, 1]
            np.testing.assert_allclose(
                spatial_autocorrelation(field), expected, atol=1e-12
            )

    def test_flat_and_sparse_overlaps_are_undefined(self):
        for field in (np.ones((4, 4)), [[1, np.nan, 2]]):
            self.assertTrue(np.isnan(spatial_autocorrelation(field)).all())
        field = np.array([[4, 4, 4], [1, 2, 3]])
        sac = spatial_autocorrelation(field)
        self.assertTrue(np.isnan(sac[0, 2]))
        self.assertAlmostEqual(sac[1, 2], 1)

    def test_low_amplitude_spatial_variation_is_preserved(self):
        field = np.array([[1e-15, 2e-15, 3e-15], [1.0, 0.5, 0.0]])
        sac = spatial_autocorrelation(field)
        self.assertAlmostEqual(sac[0, 2], -1)
