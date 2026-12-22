import pytest
import torch

from ibnsahl.geometry import Sphere
from ibnsahl.materials import AIR, Constant
from ibnsahl.tracer import Surface, trace

# plano-convex lens with focal length f = R / (n - 1) = 100 mm
RADIUS, THICKNESS, NINDEX = 50.0, 5.0, 1.5
FOCAL_LENGTH = RADIUS / (NINDEX - 1)


class Plane:
    """Plane z = 0 with nothing but the two methods of a Form."""

    def intersect(self, position, direction):
        distance = -position[:, 2] / direction[:, 2]
        return distance, torch.ones_like(distance, dtype=torch.bool)

    def normal(self, position):
        return torch.tensor([0.0, 0.0, -1.0], dtype=position.dtype).expand_as(position)


def lens(front: float, back: float) -> list[Surface]:
    """Lens with the given curvatures and its first vertex at z = 0."""
    return [
        Surface(Sphere(z_vertex=0.0, curvature=front), Constant(NINDEX)),
        Surface(Sphere(z_vertex=THICKNESS, curvature=back), AIR),
    ]


@pytest.mark.parametrize(
    "front, back, back_focus",
    [
        # curved side first: thick-lens back focus f - t / n
        (1 / RADIUS, 0.0, FOCAL_LENGTH - THICKNESS / NINDEX),
        # plane side first: back principal plane on the curved side
        (0.0, -1 / RADIUS, FOCAL_LENGTH),
    ],
)
def test_paraxial_focus_of_a_plano_convex_lens(front, back, back_focus, rays_at):
    height = torch.tensor([1e-3], dtype=torch.float64)

    rays = trace(rays_at(height, z=-10.0), lens(front, back))[-1]
    x, z = rays.position[:, 0], rays.position[:, 2]
    dx, dz = rays.direction[:, 0], rays.direction[:, 2]

    # the paraxial approximation crosses the axis in the focus
    focus = z - x * dz / dx
    assert focus.item() == pytest.approx(THICKNESS + back_focus, abs=1e-6)


def test_optical_path_along_the_axis(rays_at):
    image = Surface(Sphere(z_vertex=20.0, curvature=0.0), AIR)
    height = torch.zeros(1, dtype=torch.float64)

    rays = trace(rays_at(height, z=-10.0), [*lens(1 / RADIUS, 0.0), image])[-1]

    # from z = -10 to the lens, through the glass, on to the plane at z = 20
    expected = 10.0 + NINDEX * THICKNESS + (20.0 - THICKNESS)
    assert rays.opl.item() == pytest.approx(expected, abs=1e-12)


def test_ray_that_starts_in_glass_passes_a_glass_surface_undeflected(rays_at):
    sphere = Surface(Sphere(z_vertex=0.0, curvature=1 / RADIUS), Constant(NINDEX))
    height = torch.tensor([10.0], dtype=torch.float64)

    rays = trace(rays_at(height, z=-10.0, nindex=NINDEX), [sphere])[-1]

    assert rays.direction[0, 0].item() == pytest.approx(0.0, abs=1e-14)


def test_ray_outside_the_aperture_becomes_invalid_and_stops(rays_at):
    stop = Surface(Sphere(z_vertex=0.0, curvature=0.0), AIR, semi_diameter=2.0)
    image = Surface(Sphere(z_vertex=10.0, curvature=0.0), AIR)
    height = torch.tensor([1.0, 3.0], dtype=torch.float64)

    rays = trace(rays_at(height, z=-10.0), [stop, image])[-1]

    # the outer ray is blocked at the stop in z = 0 and does not move on
    assert rays.valid.tolist() == [True, False]
    assert rays.position[:, 2].tolist() == [10.0, 0.0]


def test_focus_moves_with_the_refractive_index(rays_at):
    nindex = torch.tensor(NINDEX, dtype=torch.float64, requires_grad=True)
    surfaces = [
        Surface(Sphere(z_vertex=0.0, curvature=0.0), Constant(nindex)),
        Surface(Sphere(z_vertex=THICKNESS, curvature=-1 / RADIUS), AIR),
    ]
    height = torch.tensor([1e-3], dtype=torch.float64)

    rays = trace(rays_at(height, z=-10.0), surfaces)[-1]
    x, z = rays.position[:, 0], rays.position[:, 2]
    dx, dz = rays.direction[:, 0], rays.direction[:, 2]
    (z - x * dz / dx).sum().backward()

    # plane side first: f = R / (n - 1), so df/dn = -R / (n - 1)**2
    assert nindex.grad.item() == pytest.approx(-RADIUS / (NINDEX - 1) ** 2, abs=1e-6)


def test_ray_cannot_travel_backwards_to_a_surface(rays_at):
    # the plane lies 5 mm behind the start of the rays at z = -10
    plane = Surface(Sphere(z_vertex=-15.0, curvature=0.0), AIR)
    height = torch.tensor([0.0, 1.0], dtype=torch.float64)

    rays = trace(rays_at(height, z=-10.0), [plane])[-1]

    assert not rays.valid.any()
    assert rays.opl.tolist() == [0.0, 0.0]


def test_ray_on_a_curved_surface_stays_valid(rays_at):
    # the second surface lies on the first, so the distance is rounding noise
    surface = Surface(Sphere(z_vertex=0.0, curvature=0.02), AIR)
    height = torch.linspace(-9.0, 9.0, 19, dtype=torch.float64)

    rays = trace(rays_at(height, z=-10.0), [surface, surface])[-1]

    assert rays.valid.all()


def test_stop_blocks_the_rays_outside_its_semi_diameter(random_rays):
    stop = Surface(Sphere(z_vertex=0.0, curvature=0.0), AIR, semi_diameter=3.0)

    rays = trace(random_rays, [stop])[-1]
    radius = torch.linalg.vector_norm(rays.position[:, :2], dim=-1)

    assert rays.valid.tolist() == (radius <= 3.0).tolist()


def test_ray_that_misses_the_sphere_becomes_invalid_and_keeps_its_direction(rays_at):
    # R = 10, so the ray at height 20 passes the sphere
    sphere = Surface(Sphere(z_vertex=0.0, curvature=0.1), Constant(NINDEX))
    height = torch.tensor([5.0, 20.0], dtype=torch.float64)

    rays = trace(rays_at(height, z=-10.0), [sphere])[-1]

    assert rays.valid.tolist() == [True, False]
    assert rays.direction[1].tolist() == [0.0, 0.0, 1.0]


def test_totally_reflected_ray_becomes_invalid_and_stays_in_the_glass(rays_at):
    # half-ball lens with R = 10, plane side first. Rays above the height
    # R / n = 6.67 meet the sphere beyond the critical angle
    ball = [
        Surface(Sphere(z_vertex=0.0, curvature=0.0), Constant(NINDEX)),
        Surface(Sphere(z_vertex=10.0, curvature=-0.1), AIR),
    ]
    height = torch.tensor([6.0, 8.0], dtype=torch.float64)

    rays = trace(rays_at(height, z=-10.0), ball)[-1]

    assert rays.valid.tolist() == [True, False]
    assert rays.nindex.tolist() == [1.0, NINDEX]


def test_trace_only_needs_intersect_and_normal_of_a_form(rays_at):
    height = torch.tensor([0.0, 1.0], dtype=torch.float64)

    rays = trace(rays_at(height, z=-10.0), [Surface(Plane(), AIR)])[-1]

    # the rays arrive on the plane
    assert rays.position[:, 2].tolist() == [0.0, 0.0]
