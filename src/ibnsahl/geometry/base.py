from typing import Protocol

import torch


class Form(Protocol):
    """Interface of the form of a surface."""

    def intersect(
        self, position: torch.Tensor, direction: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the distance along each ray to the surface.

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
            Bool, shape (N,). False for rays that miss the surface.
        """
        ...

    def normal(self, position: torch.Tensor) -> torch.Tensor:
        """Return unit surface normals of either orientation.

        Parameters
        ----------
        position : torch.Tensor
            Points on the surface in mm, shape (N, 3).

        Returns
        -------
        torch.Tensor
            Unit normals, shape (N, 3).
        """
        ...
