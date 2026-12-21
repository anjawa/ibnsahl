import torch

from ibnsahl.analysis import transmitted_fraction
from ibnsahl.geometry import Sphere
from ibnsahl.materials import AIR
from ibnsahl.rays import Rays
from ibnsahl.tracer import Surface, trace


def rays_at(x: list[float], flux: list[float]) -> Rays:
    """Rays at the given x of the plane z = 0, travelling along +z."""
    height = torch.tensor(x, dtype=torch.float64)
    zeros = torch.zeros_like(height)
    return Rays(
        position=torch.stack([height, zeros, zeros], dim=-1),
        direction=torch.stack([zeros, zeros, torch.ones_like(zeros)], dim=-1),
        wavelength=torch.full_like(zeros, 0.55),
        flux=torch.tensor(flux, dtype=torch.float64),
        opl=zeros,
        valid=torch.ones_like(zeros, dtype=torch.bool),
    )


def test_transmitted_fraction_is_the_flux_that_passes_a_stop():
    # rays at x = 0, 1 and 3 mm carry 3, 4 and 1 W, the stop blocks the outer one
    beam = rays_at(x=[0.0, 1.0, 3.0], flux=[3.0, 4.0, 1.0])
    stop = Surface(Sphere(z_vertex=1.0, curvature=0.0), AIR, semi_diameter=2.0)

    rays = trace(beam, [stop])[-1]

    assert transmitted_fraction(rays).item() == 0.875
