import pytest
import torch

from ibnsahl.sources import collimated_beam


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_collimated_beam_fills_the_aperture_and_travels_along_the_axis(dtype):
    radius = 2.0
    rays = collimated_beam(
        radius=radius, rays_per_radius=3, wavelength=0.55, z=-1.0, dtype=dtype
    )
    x, y, z = rays.position[:, 0], rays.position[:, 1], rays.position[:, 2]
    points = set(zip(x.tolist(), y.tolist()))

    # no ray outside the aperture, one on the axis and one on the rim at each
    # end of the x and y diameters
    assert (x**2 + y**2 <= radius**2).all()
    assert (0.0, 0.0) in points
    assert {(radius, 0.0), (-radius, 0.0), (0.0, radius), (0.0, -radius)} <= points
    assert (z == -1.0).all()
    assert (rays.direction == torch.tensor([0.0, 0.0, 1.0], dtype=dtype)).all()
    for tensor in (rays.position, rays.direction, rays.wavelength, rays.opl):
        assert tensor.dtype == dtype
