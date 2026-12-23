"""Check that world-coordinate unprojection samples each pixel's own depth image."""

import numpy as np
import pytest

from robosuite.utils.camera_utils import bilinear_interpolate, transform_from_pixels_to_world


@pytest.mark.parametrize("batch_shape", [(2,), (2, 3)])
def test_unprojection_keeps_depth_images_paired(batch_shape):
    """Interior pixels from different images must use their respective affine depth maps."""
    rows, cols = np.indices((4, 6))
    offsets = np.arange(np.prod(batch_shape)).reshape(batch_shape) * 10.0
    depth_maps = (1.0 + offsets[..., None, None] + rows + 2.0 * cols)[..., None]
    pixels = np.empty(batch_shape + (2,))
    pixels[..., 0] = 1.25 + offsets / 100.0
    pixels[..., 1] = 2.5 - offsets / 100.0
    camera_to_world = np.array(
        [[0.5, 0.0, -1.0, 2.0], [0.0, 0.25, -0.5, -1.0], [0.0, 0.0, 1.0, 3.0], [0.0, 0.0, 0.0, 1.0]]
    )
    depth = 1.0 + offsets + pixels[..., 0] + 2.0 * pixels[..., 1]
    expected = np.stack(
        ((0.5 * pixels[..., 1] - 1.0) * depth + 2.0, (0.25 * pixels[..., 0] - 0.5) * depth - 1.0, depth + 3.0),
        axis=-1,
    )

    actual = transform_from_pixels_to_world(pixels, depth_maps, camera_to_world)

    assert actual.shape == batch_shape + (3,)
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("pixel", [(1.25, 2.5), (0, 0), (3, 5)])
def test_single_image_unprojection_matches_interpolator(pixel):
    """Single-image samples retain the existing interpolation semantics, including at borders."""
    rows, cols = np.indices((4, 6))
    depth_map = (1.0 + rows + 2.0 * cols)[..., None]
    row, col = pixel
    depth = bilinear_interpolate(depth_map[..., 0], x=col, y=row)
    expected = np.array([col * depth, row * depth, depth])

    actual = transform_from_pixels_to_world(np.array(pixel), depth_map, np.eye(4))

    np.testing.assert_allclose(actual, expected)


def test_unprojection_empty_batch():
    """Return correctly shaped output when there are no paired observations."""
    actual = transform_from_pixels_to_world(np.empty((0, 2)), np.empty((0, 4, 6, 1)), np.eye(4))

    assert actual.shape == (0, 3)
