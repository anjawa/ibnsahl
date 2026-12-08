from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Constant:
    """Medium whose refractive index does not depend on the wavelength."""

    nindex: float

    def __call__(self, wavelength: torch.Tensor) -> torch.Tensor:
        return torch.full_like(wavelength, self.nindex)


AIR = Constant(1.0)
