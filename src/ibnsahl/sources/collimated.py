import torch

from ibnsahl.rays import Rays


def collimated_beam(
    radius: float,
    rays_per_radius: int,
    wavelength: float,
    z: float = 0.0,
    power: float = 1.0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> Rays:
    """Return a beam parallel to the optical axis.

    The rays start on a square grid in the plane at z, clipped to a circle, so
    that every ray stands for the same area. The grid is symmetric about the
    axis and has one ray exactly on it.

    Parameters
    ----------
    radius : float
        Radius of the beam in mm.
    rays_per_radius : int
        Number of grid points from the axis to the rim, both included, at
        least 2. The grid has ``2 * rays_per_radius - 1`` points across the
        diameter.
    wavelength : float
        Vacuum wavelength in µm.
    z : float
        Position of the start plane on the optical axis in mm.
    power : float
        Radiant flux of the beam in W, uniformly distributed among the rays.
    dtype : torch.dtype
        Floating point type of the tensors.
    device : torch.device or str, optional
        Device of the tensors.

    Returns
    -------
    Rays
        Rays travelling towards +z with optical path length 0.
    """
    if not isinstance(rays_per_radius, int):
        raise TypeError(
            f"rays_per_radius must be an int, got {type(rays_per_radius).__name__}"
        )
    if rays_per_radius < 2:
        raise ValueError(f"rays_per_radius must be at least 2, got {rays_per_radius}")
    steps = rays_per_radius - 1
    index = torch.arange(-steps, steps + 1, device=device)
    inside = index.unsqueeze(-1) ** 2 + index**2 <= steps**2
    line = radius * (index.to(dtype) / steps)
    x, y = torch.meshgrid(line, line, indexing="ij")
    x, y = x[inside], y[inside]
    zeros = torch.zeros_like(x)
    return Rays(
        position=torch.stack([x, y, torch.full_like(x, z)], dim=-1),
        direction=torch.stack([zeros, zeros, torch.ones_like(x)], dim=-1),
        wavelength=torch.full_like(x, wavelength),
        flux=torch.full_like(x, power / x.numel()),
        opl=torch.zeros_like(x),
        valid=torch.ones_like(x, dtype=torch.bool),
    )
