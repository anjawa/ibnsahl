from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Sphere:
    """Spherical surface with its vertex on the optical axis.

    Parameters
    ----------
    z_vertex : torch.Tensor
        Position of the vertex on the optical axis in mm, shape ().
    curvature : torch.Tensor
        Curvature 1/R in 1/mm, shape (). Positive if the centre of curvature
        lies at +z from the vertex. Zero gives a plane.
    """

    z_vertex: torch.Tensor
    curvature: torch.Tensor

    def intersect(
        self, position: torch.Tensor, direction: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the distance along each ray to the surface.

        The intersection near the vertex is returned.

        Parameters
        ----------
        position : torch.Tensor
            Start points of the rays in mm, shape (N, 3).
        direction : torch.Tensor
            Unit direction vectors with positive z-component, shape (N, 3).

        Returns
        -------
        distance : torch.Tensor
            Distance from the start point to the surface in mm, shape (N,).
        hit : torch.Tensor
            Bool, shape (N,). False for rays that miss the sphere; their
            distance is meaningless.
        """
        c = self.curvature
        x0, y0, z0 = position[:, 0], position[:, 1], position[:, 2]
        dx, dy, dz = direction[:, 0], direction[:, 1], direction[:, 2]

        # for numerics, move to the vertex plane
        # TODO: handle dz <= 0
        t0 = (self.z_vertex - z0) / dz
        x = x0 + t0 * dx
        y = y0 + t0 * dy

        # remaining distance delta solves c delta**2 - 2 g delta + f = 0
        f = c * (x**2 + y**2)
        g = dz - c * (x * dx + y * dy)
        discriminant = g**2 - c * f
        hit = discriminant > 0
        # Mask before sqrt because of NaN gradients
        # sqrt(g**2 + 1) > abs(g) keeps g + root positive for missed rays
        # TODO: better masking than g**2 + 1
        root = torch.sqrt(torch.where(hit, discriminant, g**2 + 1))
        # for numerics (c = 0), delta = (g - root) / c is rewritten
        delta = f / (g + root)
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
        c = self.curvature
        x, y, z = position[:, 0], position[:, 1], position[:, 2]
        # for numerics (c = 0), (position - centre) / R rewritten
        return torch.stack([c * x, c * y, c * (z - self.z_vertex) - 1], dim=-1)
