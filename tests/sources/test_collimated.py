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
    fields = (rays.position, rays.direction, rays.wavelength, rays.flux, rays.opl)
    for tensor in fields:
        assert tensor.dtype == dtype


def test_collimated_beam_shares_its_power_equally_among_the_rays():
    rays = collimated_beam(radius=2.0, rays_per_radius=3, wavelength=0.55, power=0.5)

    assert (rays.flux == rays.flux[0]).all()
    assert rays.flux.sum().item() == pytest.approx(0.5, abs=1e-14)


@pytest.mark.parametrize("rays_per_radius", [0, 1])
def test_collimated_beam_needs_at_least_two_rays_per_radius(rays_per_radius):
    with pytest.raises(ValueError, match="rays_per_radius must be at least 2"):
        collimated_beam(radius=2.0, rays_per_radius=rays_per_radius, wavelength=0.55)


@pytest.mark.parametrize("rays_per_radius", [2.5, 3.0])
def test_collimated_beam_needs_an_int_for_rays_per_radius(rays_per_radius):
    with pytest.raises(TypeError, match="rays_per_radius must be an int"):
        collimated_beam(radius=2.0, rays_per_radius=rays_per_radius, wavelength=0.55)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("radius, rays_per_radius", [(0.1, 2), (0.1, 4), (3.3, 26)])
def test_collimated_beam_grid_is_exact_and_symmetric(dtype, radius, rays_per_radius):
    rays = collimated_beam(
        radius=radius, rays_per_radius=rays_per_radius, wavelength=0.55, dtype=dtype
    )
    points = set(zip(rays.position[:, 0].tolist(), rays.position[:, 1].tolist()))
    rim = torch.tensor(radius, dtype=dtype).item()

    # these radii are not exact in floating point, the grid still has to be
    assert (0.0, 0.0) in points
    assert {(rim, 0.0), (-rim, 0.0), (0.0, rim), (0.0, -rim)} <= points
    assert all((-x, y) in points and (x, -y) in points for x, y in points)
