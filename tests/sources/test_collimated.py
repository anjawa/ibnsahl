import pytest
import torch

from ibnsahl.materials import Constant
from ibnsahl.sources import collimated_beam

ANGLE_X, ANGLE_Y = 0.3, -0.2
Z_START, Z_PUPIL = -20.0, 5.0


@pytest.fixture
def tilted_beam():
    return collimated_beam(
        radius=2.0,
        rays_per_radius=3,
        wavelength=0.55,
        z=Z_START,
        angle_x=ANGLE_X,
        angle_y=ANGLE_Y,
        z_pupil=Z_PUPIL,
    )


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
    assert (rays.nindex == 1.0).all()
    assert (rays.opl == 0.0).all()
    for name in ("position", "direction", "wavelength", "nindex", "flux", "opl"):
        assert getattr(rays, name).dtype == dtype


def test_collimated_beam_shares_its_power_equally_among_the_rays():
    rays = collimated_beam(
        radius=2.0, rays_per_radius=3, wavelength=0.55, z=0.0, power=0.5
    )

    assert (rays.flux == rays.flux[0]).all()
    assert rays.flux.sum().item() == pytest.approx(0.5, abs=1e-14)


def test_collimated_beam_starts_in_the_given_medium():
    rays = collimated_beam(
        radius=2.0, rays_per_radius=3, wavelength=0.55, z=0.0, medium=Constant(1.33)
    )

    assert (rays.nindex == 1.33).all()


@pytest.mark.parametrize("rays_per_radius", [0, 1])
def test_collimated_beam_needs_at_least_two_rays_per_radius(rays_per_radius):
    with pytest.raises(ValueError, match="rays_per_radius must be at least 2"):
        collimated_beam(
            radius=2.0, rays_per_radius=rays_per_radius, wavelength=0.55, z=0.0
        )


@pytest.mark.parametrize("rays_per_radius", [2.5, 3.0])
def test_collimated_beam_needs_an_int_for_rays_per_radius(rays_per_radius):
    with pytest.raises(TypeError, match="rays_per_radius must be an int"):
        collimated_beam(
            radius=2.0, rays_per_radius=rays_per_radius, wavelength=0.55, z=0.0
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("radius, rays_per_radius", [(0.1, 2), (0.1, 4), (3.3, 26)])
def test_collimated_beam_grid_is_exact_and_symmetric(dtype, radius, rays_per_radius):
    rays = collimated_beam(
        radius=radius,
        rays_per_radius=rays_per_radius,
        wavelength=0.55,
        z=0.0,
        dtype=dtype,
    )
    points = set(zip(rays.position[:, 0].tolist(), rays.position[:, 1].tolist()))
    rim = torch.tensor(radius, dtype=dtype).item()

    # these radii are not exact in floating point, the grid still has to be
    assert (0.0, 0.0) in points
    assert {(rim, 0.0), (-rim, 0.0), (0.0, rim), (0.0, -rim)} <= points
    assert all((-x, y) in points and (x, -y) in points for x, y in points)


def test_tilted_beam_travels_at_the_field_angles(tilted_beam):
    dx, dy, dz = tilted_beam.direction.unbind(dim=-1)
    angle_x = torch.atan2(dx, dz)
    angle_y = torch.atan2(dy, dz)
    length = torch.linalg.vector_norm(tilted_beam.direction, dim=-1)

    assert angle_x.tolist() == pytest.approx([ANGLE_X] * len(angle_x), abs=1e-14)
    assert angle_y.tolist() == pytest.approx([ANGLE_Y] * len(angle_y), abs=1e-14)
    assert torch.allclose(length, torch.ones_like(length), rtol=0, atol=1e-14)


def test_tilted_beam_fills_the_pupil(tilted_beam):
    pupil = collimated_beam(radius=2.0, rays_per_radius=3, wavelength=0.55, z=Z_PUPIL)

    distance = (Z_PUPIL - tilted_beam.position[:, 2]) / tilted_beam.direction[:, 2]
    rays = tilted_beam.propagate(distance)

    assert torch.allclose(rays.position, pupil.position, rtol=0, atol=1e-13)


def test_tilted_beam_starts_on_a_plane_wavefront(tilted_beam):
    along_beam = torch.linalg.vecdot(tilted_beam.position, tilted_beam.direction)

    assert torch.allclose(along_beam, along_beam[0], rtol=0, atol=1e-13)
    assert (tilted_beam.opl == 0.0).all()


def test_middle_ray_of_a_tilted_beam_starts_at_z(tilted_beam):
    middle = len(tilted_beam.position) // 2

    assert tilted_beam.position[middle, 2].item() == Z_START
