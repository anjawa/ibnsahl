import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from ibnsahl.geometry import Form
from ibnsahl.interactions import refract
from ibnsahl.materials import Material
from ibnsahl.rays import Rays


@dataclass(frozen=True)
class Surface:
    """Refracting surface of a sequential system.

    Parameters
    ----------
    form : Form
        Form of the surface.
    material : Material
        Medium behind the surface.
    semi_diameter : torch.Tensor or float
        Radius of the clear aperture in mm, shape (). Rays outside become
        invalid.
    """

    form: Form
    material: Material
    semi_diameter: torch.Tensor | float = math.inf


def trace(rays: Rays, surfaces: Sequence[Surface]) -> list[Rays]:
    """Trace rays through the surfaces sequentially.

    Parameters
    ----------
    rays : Rays
        Rays in front of the first surface.
    surfaces : sequence of Surface
        Surfaces in the order the rays meet them.

    Returns
    -------
    list of Rays
        The bundle at the start and after every surface. Rays that become
        invalid stay where they are.
    """
    bundles = [rays]
    for surface in surfaces:
        distance, hit = surface.form.intersect(rays.position, rays.direction)
        # a ray on the surface has a distance of rounding size
        forwards = distance > -(torch.finfo(distance.dtype).eps ** 0.5)
        hit = hit & forwards & rays.valid
        rays = rays.propagate(torch.where(hit, distance, 0.0))

        x, y = rays.position[:, 0], rays.position[:, 1]
        semi_diameter = torch.as_tensor(
            surface.semi_diameter, dtype=x.dtype, device=x.device
        )
        inside = x**2 + y**2 <= semi_diameter**2
        nindex = surface.material(rays.wavelength)
        normal = surface.form.normal(rays.position)
        direction, transmitted = refract(rays.direction, normal, rays.nindex, nindex)

        valid = hit & inside & transmitted
        direction = torch.where(valid.unsqueeze(-1), direction, rays.direction)
        nindex = torch.where(valid, nindex, rays.nindex)
        rays = rays.redirect(direction, nindex, valid)
        bundles.append(rays)
    return bundles
