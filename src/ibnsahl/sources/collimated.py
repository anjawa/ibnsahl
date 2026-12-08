import torch

from ibnsahl.rays import Rays


def collimated_beam(
    radius: float,
    rays_across: int,
    wavelength: float,
    z: float = 0.0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> Rays:
    """Return a beam parallel to the optical axis.

    The rays start on a square grid in the plane at z, clipped to a circle, so
    that every ray stands for the same area.

    Parameters
    ----------
    radius : float
        Radius of the beam in mm.
    rays_across : int
        Number of grid points across the diameter, edges included, at least 2.
        An odd number puts a ray on the axis.
    wavelength : float
        Vacuum wavelength in µm.
    z : float
        Position of the start plane on the optical axis in mm.
    dtype : torch.dtype
        Floating point type of the tensors.
    device : torch.device or str, optional
        Device of the tensors.

    Returns
    -------
    Rays
        Rays travelling towards +z with optical path length 0.
    """
    line = torch.linspace(-radius, radius, rays_across, dtype=dtype, device=device)
    x, y = torch.meshgrid(line, line, indexing="ij")
    inside = x**2 + y**2 <= radius**2
    x, y = x[inside], y[inside]
    zeros = torch.zeros_like(x)
    return Rays(
        position=torch.stack([x, y, torch.full_like(x, z)], dim=-1),
        direction=torch.stack([zeros, zeros, torch.ones_like(x)], dim=-1),
        wavelength=torch.full_like(x, wavelength),
        opl=torch.zeros_like(x),
        valid=torch.ones_like(x, dtype=torch.bool),
    )
