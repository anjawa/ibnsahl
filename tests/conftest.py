from collections.abc import Callable

import pytest
import torch

from ibnsahl.rays import Rays


@pytest.fixture
def rays_at() -> Callable[..., Rays]:
    """Function that makes rays at the given points, travelling along +z."""

    def build(x, y=0.0, z=0.0, nindex=1.0, flux=1.0, valid=True) -> Rays:
        x, y, z, nindex, flux = (
            torch.as_tensor(value, dtype=torch.float64)
            for value in (x, y, z, nindex, flux)
        )
        zeros, ones = torch.zeros_like(x), torch.ones_like(x)
        return Rays(
            position=torch.stack([x, y * ones, z * ones], dim=-1),
            direction=torch.stack([zeros, zeros, ones], dim=-1),
            wavelength=0.55 * ones,
            nindex=nindex * ones,
            flux=flux * ones,
            opl=zeros,
            valid=torch.as_tensor(valid) & torch.ones_like(x, dtype=torch.bool),
        )

    return build


@pytest.fixture
def random_rays() -> Rays:
    """Twenty skew rays from random points, close to +z."""
    generator = torch.Generator().manual_seed(0)
    uniform = torch.rand(2, 20, 3, generator=generator, dtype=torch.float64)
    position, tilt = uniform - 0.5
    axis = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    zeros = torch.zeros(20, dtype=torch.float64)
    return Rays(
        position=8.0 * position - 15.0 * axis,
        direction=torch.nn.functional.normalize(axis + 0.2 * tilt, dim=-1),
        wavelength=torch.full_like(zeros, 0.55),
        nindex=torch.ones_like(zeros),
        flux=torch.ones_like(zeros),
        opl=zeros,
        valid=torch.ones_like(zeros, dtype=torch.bool),
    )
