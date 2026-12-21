from ibnsahl.analysis import transmitted_fraction
from ibnsahl.geometry import Sphere
from ibnsahl.materials import AIR
from ibnsahl.tracer import Surface, trace


def test_transmitted_fraction_is_the_flux_that_passes_a_stop(rays_at):
    # rays at x = 0, 1 and 3 mm carry 3, 4 and 1 W, the stop blocks the outer one
    beam = rays_at(x=[0.0, 1.0, 3.0], flux=[3.0, 4.0, 1.0])
    stop = Surface(Sphere(z_vertex=1.0, curvature=0.0), AIR, semi_diameter=2.0)

    rays = trace(beam, [stop])[-1]

    assert transmitted_fraction(rays).item() == 0.875
