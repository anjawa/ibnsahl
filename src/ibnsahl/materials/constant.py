from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Constant:
    """Medium whose refractive index does not depend on the wavelength.

    Parameters
    ----------
    nindex : torch.Tensor or float
        Refractive index, shape ().
    """

    nindex: torch.Tensor | float

    def __call__(self, wavelength: torch.Tensor) -> torch.Tensor:
        nindex = torch.as_tensor(
            self.nindex, dtype=wavelength.dtype, device=wavelength.device
        )
        return nindex.expand_as(wavelength)


AIR = Constant(1.0)
