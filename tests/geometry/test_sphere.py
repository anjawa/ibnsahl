import math

import pytest
import torch

from ibnsahl.geometry import Sphere


def xz(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Vectors (x, 0, z) turned about the z axis, shape (N, 3).

    The turn to (0.6 x, 0.8 x, z) makes the tests check x and y.
    """
    return torch.stack([0.6 * x, 0.8 * x, z], dim=-1)


def directions(degrees: list[float]) -> torch.Tensor:
    """Unit vectors in that plane at the given angles to the +z axis."""
    theta = torch.deg2rad(torch.tensor(degrees, dtype=torch.float64))
    return xz(torch.sin(theta), torch.cos(theta))


def test_curvature_zero_is_a_plane():
    plane = Sphere(z_vertex=5.0, curvature=0.0)
    position = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 2.0, -3.0], [-2.0, 1.0, 4.0]], dtype=torch.float64
    )
    direction = directions([0.0, 20.0, 40.0])

    distance, hit = plane.intersect(position, direction)
    points = position + distance.unsqueeze(-1) * direction

    assert hit.all()
    assert points[:, 2].tolist() == pytest.approx([5.0] * 3, abs=1e-14)
    assert plane.normal(points).tolist() == [[0.0, 0.0, -1.0]] * 3


@pytest.mark.parametrize("curvature", [0.1, -0.1])
def test_rays_parallel_to_the_axis_meet_the_sphere_at_the_sag(curvature):
    radius = 1.0 / curvature
    h = torch.tensor([0.0, 2.0, 5.0, 9.0], dtype=torch.float64)
    sag = radius - math.copysign(1.0, radius) * torch.sqrt(radius**2 - h**2)

    distance, _ = Sphere(z_vertex=0.0, curvature=curvature).intersect(
        xz(h, torch.full_like(h, -20.0)), directions([0.0] * 4)
    )

    assert torch.allclose(distance, 20.0 + sag, rtol=0, atol=1e-13)


@pytest.mark.parametrize("curvature", [0.1, -0.1])
def test_rays_through_the_centre_of_curvature_meet_the_sphere_normally(curvature):
    radius = 1.0 / curvature
    centre = torch.tensor([0.0, 0.0, radius], dtype=torch.float64)
    direction = directions([0.0, 15.0, 30.0])
    position = centre - 30.0 * direction
    sphere = Sphere(z_vertex=0.0, curvature=curvature)

    distance, hit = sphere.intersect(position, direction)
    normal = sphere.normal(position + distance.unsqueeze(-1) * direction)

    assert hit.all()
    # the half around the vertex lies at centre - R * direction for both signs
    assert distance.tolist() == pytest.approx([30.0 - radius] * 3, abs=1e-13)
    assert torch.allclose(normal, -direction, rtol=0, atol=1e-13)


def test_missed_ray_is_marked_and_the_gradient_stays_finite():
    # R = 10, so the ray at height 20 passes the sphere
    curvature = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    h = torch.tensor([5.0, 20.0], dtype=torch.float64)

    distance, hit = Sphere(z_vertex=0.0, curvature=curvature).intersect(
        xz(h, torch.full_like(h, -1.0)), directions([0.0] * 2)
    )
    torch.where(hit, distance, 0.0).sum().backward()

    assert hit.tolist() == [True, False]
    assert torch.isfinite(curvature.grad)


def test_distance_is_differentiable_at_curvature_zero():
    # d(sag)/dc = h**2 / 2 at c = 0
    h = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)
    position = xz(h, torch.full_like(h, -1.0))
    direction = directions([0.0] * 3)

    def distance(curvature):
        sphere = Sphere(z_vertex=0.0, curvature=curvature)
        return sphere.intersect(position, direction)[0]

    gradient = torch.autograd.functional.jacobian(
        distance, torch.tensor(0.0, dtype=torch.float64)
    )

    assert torch.allclose(gradient, h**2 / 2, rtol=0, atol=1e-14)


@pytest.mark.parametrize("curvature", [0.0, 0.1, -0.1])
def test_reversed_rays_meet_the_surface_at_the_same_point(curvature):
    position = torch.tensor(
        [[0.0, 0.0, -20.0], [2.0, 1.0, -20.0], [-5.0, 0.0, -20.0]], dtype=torch.float64
    )
    direction = directions([0.0, 5.0, 12.0])

    def both_distances(c):
        sphere = Sphere(z_vertex=1.0, curvature=c)
        forward, _ = sphere.intersect(position, direction)
        # the same lines from their other end, 50 mm away, towards -z
        backward, _ = sphere.intersect(position + 50.0 * direction, -direction)
        return forward + backward

    c = torch.tensor(curvature, dtype=torch.float64)
    gradient = torch.autograd.functional.jacobian(both_distances, c)

    # both rays stop at the same point, so the distances add up to 50 mm
    assert both_distances(c).tolist() == pytest.approx([50.0] * 3, abs=1e-13)
    assert gradient.tolist() == pytest.approx([0.0] * 3, abs=1e-13)


@pytest.mark.parametrize("dz", [0.0, -0.0])
@pytest.mark.parametrize(
    "curvature, expected", [(0.0, [0.0, 0.0]), (0.1, [30.0 - math.sqrt(75.0), 0.0])]
)
def test_rays_perpendicular_to_the_axis(curvature, expected, dz):
    # perpendicular to the axis at z = 5 and z = -1: both miss the plane, the
    # first one enters the sphere (R = 10) sqrt(75) mm before the axis
    c = torch.tensor(curvature, dtype=torch.float64, requires_grad=True)
    z = torch.tensor([5.0, -1.0], dtype=torch.float64)
    position = xz(torch.full_like(z, -30.0), z)
    # the sign of the zero must not matter
    direction = xz(torch.ones_like(z), torch.full_like(z, dz))

    distance, hit = Sphere(z_vertex=0.0, curvature=c).intersect(position, direction)
    distance = torch.where(hit, distance, 0.0)
    distance.sum().backward()

    assert distance.tolist() == pytest.approx(expected, abs=1e-13)
    assert torch.isfinite(c.grad)


@pytest.mark.parametrize("curvature", [0.1, -0.1])
def test_gradient_of_the_distance_matches_finite_differences(curvature):
    h = torch.tensor([0.0, 2.0, -5.0], dtype=torch.float64)
    position = xz(h, torch.full_like(h, -20.0))
    direction = directions([0.0, 5.0, 12.0])

    def distance(c):
        return Sphere(z_vertex=1.0, curvature=c).intersect(position, direction)[0]

    c = torch.tensor(curvature, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(distance, c)


@pytest.mark.parametrize("curvature", [0.1, -0.1])
def test_hit_beyond_the_centre_of_curvature_counts_as_missed(curvature):
    # perpendicular to the axis, half a radius before and behind the centre
    z = torch.tensor([0.5, 1.5], dtype=torch.float64) / curvature
    position = xz(torch.full_like(z, -30.0), z)
    direction = xz(torch.ones_like(z), torch.zeros_like(z))

    _, hit = Sphere(z_vertex=0.0, curvature=curvature).intersect(position, direction)

    assert hit.tolist() == [True, False]
