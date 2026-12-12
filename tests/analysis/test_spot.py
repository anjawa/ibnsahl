import pytest
import torch

from ibnsahl.analysis import mean_square_spot_radius, rms_spot_radius
from ibnsahl.geometry import Sphere
from ibnsahl.materials import AIR, Constant
from ibnsahl.rays import Rays
from ibnsahl.sources import collimated_beam
from ibnsahl.tracer import Surface, trace


def rays_at(
    xy: torch.Tensor, valid: list[bool], flux: list[float] | None = None
) -> Rays:
    """Rays at the given points of the plane z = 0, travelling along +z."""
    zeros = torch.zeros_like(xy[:, 0])
    if flux is None:
        flux = [1.0] * len(valid)
    return Rays(
        position=torch.cat([xy, zeros.unsqueeze(-1)], dim=-1),
        direction=torch.stack([zeros, zeros, torch.ones_like(zeros)], dim=-1),
        wavelength=torch.full_like(zeros, 0.55),
        flux=torch.tensor(flux, dtype=xy.dtype),
        opl=zeros,
        valid=torch.tensor(valid),
    )


def lens_spot(front, back, image, nindex=1.5, thickness=5.0):
    """Mean square spot radius of a collimated beam behind a lens."""
    beam = collimated_beam(radius=5.0, rays_per_radius=4, wavelength=0.55)
    surfaces = [
        Surface(Sphere(z_vertex=0.0, curvature=front), Constant(nindex)),
        Surface(Sphere(z_vertex=thickness, curvature=back), AIR),
        Surface(Sphere(z_vertex=image, curvature=0.0), AIR),
    ]
    return mean_square_spot_radius(trace(beam, surfaces)[-1])


def test_rays_on_a_circle_have_its_radius_as_rms_spot_radius():
    # four rays on a circle of radius 2 around (1, -2), the ray in its centre
    # is invalid
    xy = torch.tensor(
        [[1.0, -2.0], [3.0, -2.0], [-1.0, -2.0], [1.0, 0.0], [1.0, -4.0]],
        dtype=torch.float64,
    )
    rays = rays_at(xy, [False, True, True, True, True])

    assert rms_spot_radius(rays).item() == pytest.approx(2.0, abs=1e-14)
    assert mean_square_spot_radius(rays).item() == pytest.approx(4.0, abs=1e-14)


def test_spot_radius_is_weighted_with_the_flux():
    # centroid at x = 1, the distant ray carries no flux
    xy = torch.tensor([[0.0, 0.0], [4.0, 0.0], [50.0, 50.0]], dtype=torch.float64)
    rays = rays_at(xy, [True, True, True], flux=[3.0, 1.0, 0.0])

    assert mean_square_spot_radius(rays).item() == pytest.approx(3.0, abs=1e-14)


def test_rms_spot_radius_carries_no_gradient():
    xy = torch.tensor([[0.0, 0.0], [3.0, 4.0]], dtype=torch.float64, requires_grad=True)

    assert not rms_spot_radius(rays_at(xy, [True, True])).requires_grad


def test_no_valid_ray_gives_nan():
    xy = torch.tensor([[0.0, 0.0], [1.0, -2.0]], dtype=torch.float64)

    assert torch.isnan(rms_spot_radius(rays_at(xy, [False, False])))


def test_gradient_of_the_mean_square_matches_finite_differences():
    # biconvex lens with the image plane near its focus, then its refractive
    # index and thickness
    parameters = tuple(
        torch.tensor(value, dtype=torch.float64, requires_grad=True)
        for value in (0.02, -0.01, 70.0, 1.5, 5.0)
    )

    assert torch.autograd.gradcheck(lens_spot, parameters)


def test_gradient_of_the_mean_square_exists_at_zero_spot_size():
    # the two valid rays meet in one point, the third ray is invalid
    xy = torch.tensor(
        [[1.0, -2.0], [1.0, -2.0], [3.0, 4.0]], dtype=torch.float64, requires_grad=True
    )

    def merit(points):
        return mean_square_spot_radius(rays_at(points, [True, True, False]))

    assert merit(xy).item() == 0.0
    assert torch.autograd.gradcheck(merit, xy)


def test_vmap_over_image_distances_matches_a_loop():
    front, back = torch.tensor([0.02, -0.01], dtype=torch.float64)
    images = torch.tensor([60.0, 70.0, 80.0], dtype=torch.float64)

    batched = torch.func.vmap(lambda image: lens_spot(front, back, image))(images)
    looped = torch.stack([lens_spot(front, back, image) for image in images])

    assert torch.allclose(batched, looped, rtol=0, atol=1e-14)
