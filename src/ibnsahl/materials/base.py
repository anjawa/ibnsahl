from typing import Protocol

import torch


class Material(Protocol):
    """Interface of a medium."""

    def __call__(self, wavelength: torch.Tensor) -> torch.Tensor:
        """Return the refractive index for vacuum wavelengths in µm"""
        ...
