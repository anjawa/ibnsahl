from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Sphere:
    """Spherical surface with its vertex on the optical axis.

    Parameters
    ----------
    z_vertex : torch.Tensor or float
        Position of the vertex on the optical axis in mm, shape ().
    curvature : torch.Tensor or float
        Curvature 1/R in 1/mm, shape (). Positive if the centre of curvature
        lies at +z from the vertex. Zero gives a plane.
    """

    z_vertex: torch.Tensor | float
    curvature: torch.Tensor | float

    def intersect(
        self, position: torch.Tensor, direction: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the distance along each ray to the surface.

        The intersection near the vertex is returned. A ray perpendicular to the
        optical axis is treated like one tilted slightly towards +z.

        Parameters
        ----------
        position : torch.Tensor
            Start points of the rays in mm, shape (N, 3).
        direction : torch.Tensor
            Unit direction vectors, shape (N, 3).

        Returns
        -------
        distance : torch.Tensor
            Distance from the start point to the surface in mm, shape (N,).
        hit : torch.Tensor
            Bool, shape (N,). False for rays that miss the sphere or meet it
            beyond the centre of curvature.
        """
        dtype, device = position.dtype, position.device
        c = torch.as_tensor(self.curvature, dtype=dtype, device=device)
        z_vertex = torch.as_tensor(self.z_vertex, dtype=dtype, device=device)
        x0, y0, z0 = position[:, 0], position[:, 1], position[:, 2] - z_vertex
        dx, dy, dz = direction[:, 0], direction[:, 1], direction[:, 2]

        # for numerics, move to the point of the ray closest to the vertex
        t0 = -(x0 * dx + y0 * dy + z0 * dz)
        x = x0 + t0 * dx
        y = y0 + t0 * dy
        z = z0 + t0 * dz

        # remaining distance delta solves c delta**2 - 2 dz delta + f = 0
        f = c * (x**2 + y**2 + z**2) - 2 * z
        discriminant = dz**2 - c * f
        hit = discriminant > 0
        # Mask before sqrt because of NaN gradients
        root = torch.sqrt(torch.where(hit, discriminant, 1.0))
        # for numerics (c = 0), delta = (dz -+ root) / c is rewritten
        delta = f / (dz + torch.where(dz < 0, -root, root))
        # a hit beyond the centre of curvature is not on the surface
        hit = hit & (c * (z + delta * dz) < 1)
        return t0 + delta, hit

    def normal(self, position: torch.Tensor) -> torch.Tensor:
        """Return unit surface normals, pointing to -z at the vertex.

        Parameters
        ----------
        position : torch.Tensor
            Points on the surface in mm, shape (N, 3).

        Returns
        -------
        torch.Tensor
            Unit normals, shape (N, 3).
        """
        dtype, device = position.dtype, position.device
        c = torch.as_tensor(self.curvature, dtype=dtype, device=device)
        z_vertex = torch.as_tensor(self.z_vertex, dtype=dtype, device=device)
        x, y, z = position[:, 0], position[:, 1], position[:, 2]
        # for numerics (c = 0), (position - centre) / R rewritten
        return torch.stack([c * x, c * y, c * (z - z_vertex) - 1], dim=-1)
