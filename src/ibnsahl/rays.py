from dataclasses import dataclass, replace

import torch


@dataclass(frozen=True, eq=False)
class Rays:
    """A batch of N rays.

    Adjust rays with ``propagate`` and ``redirect``.

    Parameters
    ----------
    position : torch.Tensor
        Positions in mm, shape (N, 3).
    direction : torch.Tensor
        Unit direction vectors, shape (N, 3).
    wavelength : torch.Tensor
        Vacuum wavelengths in µm, shape (N,).
    nindex : torch.Tensor
        Refractive index of the medium each ray is in, shape (N,).
    flux : torch.Tensor
        Radiant flux carried by each ray in W, shape (N,).
    opl : torch.Tensor
        Optical path length accumulated so far in mm, shape (N,).
    valid : torch.Tensor
        Bool, shape (N,). False for rays that missed an aperture or were
        totally reflected.
    """

    position: torch.Tensor
    direction: torch.Tensor
    wavelength: torch.Tensor
    nindex: torch.Tensor
    flux: torch.Tensor
    opl: torch.Tensor
    valid: torch.Tensor

    def __post_init__(self) -> None:
        if self.position.ndim != 2 or self.position.shape[1] != 3:
            raise ValueError(
                f"position must have shape (N, 3), got {tuple(self.position.shape)}"
            )
        n = self.position.shape[0]
        if self.direction.shape != (n, 3):
            raise ValueError(
                f"direction must have shape ({n}, 3), got {tuple(self.direction.shape)}"
            )
        for name in ("wavelength", "nindex", "flux", "opl", "valid"):
            shape = getattr(self, name).shape
            if shape != (n,):
                raise ValueError(f"{name} must have shape ({n},), got {tuple(shape)}")
        if self.valid.dtype != torch.bool:
            raise ValueError(f"valid must be bool, got {self.valid.dtype}")

    def propagate(self, distance: torch.Tensor) -> "Rays":
        """Move the rays along their directions.

        Parameters
        ----------
        distance : torch.Tensor
            Geometric distance in mm, shape (N,). Rays with distance 0 stay.

        Returns
        -------
        Rays
            New bundle with moved positions and the optical path length
            increased by ``nindex * distance``.
        """
        return replace(
            self,
            position=self.position + distance.unsqueeze(-1) * self.direction,
            opl=self.opl + self.nindex * distance,
        )

    def redirect(
        self, direction: torch.Tensor, nindex: torch.Tensor, valid: torch.Tensor
    ) -> "Rays":
        """Give the rays new directions and media at their current positions.

        Parameters
        ----------
        direction : torch.Tensor
            New unit direction vectors, shape (N, 3).
        nindex : torch.Tensor
            New refractive indices, shape (N,).
        valid : torch.Tensor
            New validity flags, bool, shape (N,).

        Returns
        -------
        Rays
            New bundle with the same positions and optical path lengths.
        """
        return replace(self, direction=direction, nindex=nindex, valid=valid)
