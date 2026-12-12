import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from ibnsahl.geometry import Sphere
from ibnsahl.interactions import refract
from ibnsahl.materials import AIR, Material
from ibnsahl.rays import Rays


@dataclass(frozen=True)
class Surface:
    """Refracting surface of a sequential system.

    Parameters
    ----------
    form : Sphere
        Form of the surface.
    material : Material
        Medium behind the surface.
    semi_diameter : torch.Tensor or float
        Radius of the clear aperture in mm, shape (). Rays outside become
        invalid.
    """

    form: Sphere
    material: Material
    semi_diameter: torch.Tensor | float = math.inf


def trace(
    rays: Rays, surfaces: Sequence[Surface], medium: Material = AIR
) -> list[Rays]:
    """Trace rays through the surfaces sequentially.

    Parameters
    ----------
    rays : Rays
        Rays in front of the first surface.
    surfaces : sequence of Surface
        Surfaces in the order the rays meet them.
    medium : Material
        Medium in front of the first surface.

    Returns
    -------
    list of Rays
        The bundle at the start and after every surface. Rays that become
        invalid stay where they are.
    """
    bundles = [rays]
    nindex1 = medium(rays.wavelength)
    for surface in surfaces:
        distance, hit = surface.form.intersect(rays.position, rays.direction)
        # a ray on the surface has a distance of rounding size
        forwards = distance > -(torch.finfo(distance.dtype).eps ** 0.5)
        hit = hit & forwards & rays.valid
        rays = rays.propagate(torch.where(hit, distance, 0.0), nindex1)

        x, y = rays.position[:, 0], rays.position[:, 1]
        semi_diameter = torch.as_tensor(
            surface.semi_diameter, dtype=x.dtype, device=x.device
        )
        inside = x**2 + y**2 <= semi_diameter**2
        nindex2 = surface.material(rays.wavelength)
        normal = surface.form.normal(rays.position)
        direction, transmitted = refract(rays.direction, normal, nindex1, nindex2)

        valid = hit & inside & transmitted
        direction = torch.where(valid.unsqueeze(-1), direction, rays.direction)
        rays = rays.redirect(direction, valid)
        bundles.append(rays)
        nindex1 = nindex2
    return bundles
