import math

import pytest
import torch

from ibnsahl.geometry import Sphere


def xz(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Vectors (x, 0, z), shape (N, 3)."""
    return torch.stack([x, torch.zeros_like(x), z], dim=-1)


def directions(degrees: torch.Tensor) -> torch.Tensor:
    """Unit vectors in the xz-plane at the given angles to the +z axis."""
    theta = torch.deg2rad(degrees)
    return xz(torch.sin(theta), torch.cos(theta))


def test_curvature_zero_is_a_plane():
    plane = Sphere(z_vertex=5.0, curvature=0.0)
    position = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 2.0, -3.0], [-2.0, 1.0, 4.0]], dtype=torch.float64
    )
    direction = directions(torch.tensor([0.0, 20.0, 40.0], dtype=torch.float64))

    distance, hit = plane.intersect(position, direction)
    points = position + distance.unsqueeze(-1) * direction

    assert hit.all()
    assert torch.allclose(
        points[:, 2], torch.full((3,), 5.0, dtype=torch.float64), rtol=0, atol=1e-14
    )
    assert torch.equal(
        plane.normal(points),
        torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64).expand(3, 3),
    )


@pytest.mark.parametrize("curvature", [0.1, -0.1])
def test_rays_parallel_to_the_axis_meet_the_sphere_at_the_sag(curvature):
    radius = 1.0 / curvature
    h = torch.tensor([0.0, 2.0, 5.0, 9.0], dtype=torch.float64)
    sag = radius - math.copysign(1.0, radius) * torch.sqrt(radius**2 - h**2)

    distance, _ = Sphere(z_vertex=0.0, curvature=curvature).intersect(
        xz(h, torch.full_like(h, -20.0)), directions(torch.zeros_like(h))
    )

    assert torch.allclose(distance, 20.0 + sag, rtol=0, atol=1e-13)


@pytest.mark.parametrize("curvature", [0.1, -0.1])
def test_rays_through_the_centre_of_curvature_meet_the_sphere_normally(curvature):
    radius = 1.0 / curvature
    centre = torch.tensor([0.0, 0.0, radius], dtype=torch.float64)
    direction = directions(torch.tensor([0.0, 15.0, 30.0], dtype=torch.float64))
    position = centre - 30.0 * direction
    sphere = Sphere(z_vertex=0.0, curvature=curvature)

    distance, hit = sphere.intersect(position, direction)
    normal = sphere.normal(position + distance.unsqueeze(-1) * direction)

    assert hit.all()
    # the half around the vertex lies at centre - R * direction for both signs
    assert torch.allclose(
        distance,
        torch.full((3,), 30.0 - radius, dtype=torch.float64),
        rtol=0,
        atol=1e-13,
    )
    assert torch.allclose(normal, -direction, rtol=0, atol=1e-13)


def test_missed_ray_is_marked_and_the_gradient_stays_finite():
    # R = 10, so the ray at height 20 passes the sphere
    curvature = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    position = xz(
        torch.tensor([5.0, 20.0], dtype=torch.float64),
        torch.full((2,), -1.0, dtype=torch.float64),
    )

    distance, hit = Sphere(z_vertex=0.0, curvature=curvature).intersect(
        position, directions(torch.zeros(2, dtype=torch.float64))
    )
    torch.where(hit, distance, 0.0).sum().backward()

    assert hit.tolist() == [True, False]
    assert torch.isfinite(curvature.grad)


def test_distance_is_differentiable_at_curvature_zero():
    # d(sag)/dc = h**2 / 2 at c = 0
    h = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)
    position = xz(h, torch.full_like(h, -1.0))
    direction = directions(torch.zeros_like(h))

    def distance(curvature):
        sphere = Sphere(z_vertex=0.0, curvature=curvature)
        return sphere.intersect(position, direction)[0]

    gradient = torch.autograd.functional.jacobian(
        distance, torch.tensor(0.0, dtype=torch.float64)
    )

    assert torch.allclose(gradient, h**2 / 2, rtol=0, atol=1e-14)
