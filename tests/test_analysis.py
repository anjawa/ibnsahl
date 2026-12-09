import dataclasses

import pytest
import torch

from ibnsahl.analysis import rms_spot_radius
from ibnsahl.geometry import Sphere
from ibnsahl.materials import AIR, Constant
from ibnsahl.sources import collimated_beam
from ibnsahl.tracer import Surface, trace


def test_rays_on_a_circle_have_its_radius_as_rms_spot_radius():
    # four rays on a circle of radius 2 around (1, -2), the ray in its centre
    # is invalid
    beam = collimated_beam(radius=2.0, rays_per_radius=2, wavelength=0.55)
    rays = dataclasses.replace(
        beam,
        position=beam.position + torch.tensor([1.0, -2.0, 0.0], dtype=torch.float64),
        valid=(beam.position[:, :2] != 0).any(dim=-1),
    )

    assert rms_spot_radius(rays).item() == pytest.approx(2.0, abs=1e-14)


def test_gradient_of_the_merit_function_matches_finite_differences():
    beam = collimated_beam(radius=5.0, rays_per_radius=4, wavelength=0.55)

    def merit(front, back, image):
        surfaces = [
            Surface(Sphere(z_vertex=0.0, curvature=front), Constant(1.5)),
            Surface(Sphere(z_vertex=5.0, curvature=back), AIR),
            Surface(Sphere(z_vertex=image, curvature=0.0), AIR),
        ]
        return rms_spot_radius(trace(beam, surfaces)[-1])

    # biconvex lens with the image plane near its focus
    parameters = tuple(
        torch.tensor(value, dtype=torch.float64, requires_grad=True)
        for value in (0.02, -0.01, 70.0)
    )
    assert torch.autograd.gradcheck(merit, parameters)
