from math import pi, tan

import torch

from ibnsahl.materials import AIR, Material
from ibnsahl.rays import Rays


def collimated_beam(
    radius: float,
    rays_per_radius: int,
    wavelength: float,
    z: float,
    power: float = 1.0,
    angle_x: float = 0.0,
    angle_y: float = 0.0,
    z_pupil: float = 0.0,
    medium: Material = AIR,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> Rays:
    """Return a beam of parallel rays that fills the entrance pupil.

    The rays form a square grid in the pupil, clipped to a circle, so that every
    ray stands for the same area. They start on a plane wavefront.

    Parameters
    ----------
    radius : float
        Radius of the beam in the plane of the pupil in mm.
    rays_per_radius : int
        Number of grid points from the axis to the rim, both included, at
        least 2. The grid has ``2 * rays_per_radius - 1`` points across the
        diameter.
    wavelength : float
        Vacuum wavelength in µm.
    z : float
        Start of the middle ray in mm. The others start up to half a radius
        before or behind it.
    power : float
        Radiant flux of the beam in W, uniformly distributed among the rays.
    angle_x, angle_y : float
        Field angles in radians.
    z_pupil : float
        Position of the entrance pupil in mm.
    medium : Material
        Medium the rays start in.
    dtype : torch.dtype
        Floating point type of the tensors.
    device : torch.device or str, optional
        Device of the tensors.

    Returns
    -------
    Rays
        Rays of a plane wave.
    """
    if not isinstance(rays_per_radius, int):
        raise TypeError(
            f"rays_per_radius must be an int, got {type(rays_per_radius).__name__}"
        )
    if rays_per_radius < 2:
        raise ValueError(f"rays_per_radius must be at least 2, got {rays_per_radius}")
    if max(abs(angle_x), abs(angle_y)) >= pi / 2:
        raise ValueError(
            "angle_x and angle_y must be in radians, between -pi/2 and pi/2, "
            f"got {angle_x} and {angle_y}"
        )
    steps = rays_per_radius - 1
    index = torch.arange(-steps, steps + 1, device=device)
    inside = index.unsqueeze(-1) ** 2 + index**2 <= steps**2
    line = radius * (index.to(dtype) / steps)
    x, y = torch.meshgrid(line, line, indexing="ij")
    x, y = x[inside], y[inside]

    travel = torch.tensor([tan(angle_x), tan(angle_y), 1.0], dtype=dtype, device=device)
    direction = travel / torch.linalg.vector_norm(travel)
    x_start = x + travel[0] * (z - z_pupil)
    y_start = y + travel[1] * (z - z_pupil)
    position = torch.stack([x_start, y_start, torch.full_like(x, z)], dim=-1)
    distance = x * direction[0] + y * direction[1]
    wavelength = torch.full_like(x, wavelength)
    return Rays(
        position=position - distance.unsqueeze(-1) * direction,
        direction=direction.repeat(x.numel(), 1),
        wavelength=wavelength,
        nindex=medium(wavelength),
        flux=torch.full_like(x, power / x.numel()),
        opl=torch.zeros_like(x),
        valid=torch.ones_like(x, dtype=torch.bool),
    )
