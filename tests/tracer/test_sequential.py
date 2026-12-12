import pytest
import torch

from ibnsahl.geometry import Sphere
from ibnsahl.materials import AIR, Constant
from ibnsahl.rays import Rays
from ibnsahl.tracer import Surface, trace

# plano-convex lens with focal length f = R / (n - 1) = 100 mm
RADIUS, THICKNESS, NINDEX = 50.0, 5.0, 1.5
FOCAL_LENGTH = RADIUS / (NINDEX - 1)


def parallel_rays(height: torch.Tensor) -> Rays:
    """Rays at the given x in the xz-plane, starting at z = -10 along +z."""
    zeros = torch.zeros_like(height)
    return Rays(
        position=torch.stack([height, zeros, torch.full_like(height, -10.0)], dim=-1),
        direction=torch.stack([zeros, zeros, torch.ones_like(height)], dim=-1),
        wavelength=torch.full_like(height, 0.55),
        flux=torch.ones_like(height),
        opl=zeros,
        valid=torch.ones_like(height, dtype=torch.bool),
    )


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
def test_paraxial_focus_of_a_plano_convex_lens(front, back, back_focus):
    height = torch.tensor([1e-3], dtype=torch.float64)

    rays = trace(parallel_rays(height), lens(front, back))[-1]
    x, z = rays.position[:, 0], rays.position[:, 2]
    dx, dz = rays.direction[:, 0], rays.direction[:, 2]

    # the paraxial approximation crosses the axis in the focus
    focus = z - x * dz / dx
    assert focus.item() == pytest.approx(THICKNESS + back_focus, abs=1e-6)


def test_optical_path_along_the_axis():
    image = Surface(Sphere(z_vertex=20.0, curvature=0.0), AIR)
    height = torch.zeros(1, dtype=torch.float64)

    rays = trace(parallel_rays(height), [*lens(1 / RADIUS, 0.0), image])[-1]

    # from z = -10 to the lens, through the glass, on to the plane at z = 20
    expected = 10.0 + NINDEX * THICKNESS + (20.0 - THICKNESS)
    assert rays.opl.item() == pytest.approx(expected, abs=1e-12)


def test_ray_outside_the_aperture_becomes_invalid_and_stops():
    stop = Surface(Sphere(z_vertex=0.0, curvature=0.0), AIR, semi_diameter=2.0)
    image = Surface(Sphere(z_vertex=10.0, curvature=0.0), AIR)
    height = torch.tensor([1.0, 3.0], dtype=torch.float64)

    rays = trace(parallel_rays(height), [stop, image])[-1]

    # the outer ray is blocked at the stop in z = 0 and does not move on
    assert rays.valid.tolist() == [True, False]
    assert rays.position[:, 2].tolist() == [10.0, 0.0]


def test_focus_moves_with_the_refractive_index():
    nindex = torch.tensor(NINDEX, dtype=torch.float64, requires_grad=True)
    surfaces = [
        Surface(Sphere(z_vertex=0.0, curvature=0.0), Constant(nindex)),
        Surface(Sphere(z_vertex=THICKNESS, curvature=-1 / RADIUS), AIR),
    ]
    height = torch.tensor([1e-3], dtype=torch.float64)

    rays = trace(parallel_rays(height), surfaces)[-1]
    x, z = rays.position[:, 0], rays.position[:, 2]
    dx, dz = rays.direction[:, 0], rays.direction[:, 2]
    (z - x * dz / dx).sum().backward()

    # plane side first: f = R / (n - 1), so df/dn = -R / (n - 1)**2
    assert nindex.grad.item() == pytest.approx(-RADIUS / (NINDEX - 1) ** 2, abs=1e-6)


def test_ray_cannot_travel_backwards_to_a_surface():
    # the plane lies 5 mm behind the start of the rays at z = -10
    plane = Surface(Sphere(z_vertex=-15.0, curvature=0.0), AIR)
    height = torch.tensor([0.0, 1.0], dtype=torch.float64)

    rays = trace(parallel_rays(height), [plane])[-1]

    assert not rays.valid.any()
    assert rays.opl.tolist() == [0.0, 0.0]


def test_ray_on_a_curved_surface_stays_valid():
    # the second surface lies on the first, so the distance is rounding noise
    surface = Surface(Sphere(z_vertex=0.0, curvature=0.02), AIR)
    height = torch.linspace(-9.0, 9.0, 19, dtype=torch.float64)

    rays = trace(parallel_rays(height), [surface, surface])[-1]

    assert rays.valid.all()
