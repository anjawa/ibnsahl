import dataclasses

import pytest
import torch

from ibnsahl.rays import Rays


def make_rays(n: int = 4) -> Rays:
    """N rays that start in the plane z = 0 and travel along +z."""
    return Rays(
        position=torch.zeros(n, 3, dtype=torch.float64),
        direction=torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64).repeat(n, 1),
        wavelength=torch.full((n,), 0.55, dtype=torch.float64),
        flux=torch.ones(n, dtype=torch.float64),
        opl=torch.zeros(n, dtype=torch.float64),
        valid=torch.ones(n, dtype=torch.bool),
    )


def test_rays_are_frozen():
    rays = make_rays()
    with pytest.raises(dataclasses.FrozenInstanceError):
        rays.opl = rays.opl + 1.0


@pytest.mark.parametrize(
    "field, value",
    [
        ("position", torch.zeros(4, 2, dtype=torch.float64)),
        ("position", torch.zeros(4, dtype=torch.float64)),
        ("direction", torch.zeros(3, 3, dtype=torch.float64)),
        ("wavelength", torch.zeros(5, dtype=torch.float64)),
        ("flux", torch.ones(3, dtype=torch.float64)),
        ("opl", torch.zeros(4, 1, dtype=torch.float64)),
        ("valid", torch.ones(3, dtype=torch.bool)),
        ("valid", torch.ones(4, dtype=torch.float64)),
    ],
)
def test_inconsistent_fields_are_rejected(field, value):
    with pytest.raises(ValueError, match=field):
        dataclasses.replace(make_rays(4), **{field: value})


def test_propagate_moves_along_the_direction_and_counts_the_optical_path():
    generator = torch.Generator().manual_seed(0)
    position, direction = torch.rand(2, 5, 3, generator=generator, dtype=torch.float64)
    opl, distance, nindex = torch.rand(3, 5, generator=generator, dtype=torch.float64)
    direction = torch.nn.functional.normalize(direction - 0.5, dim=-1)
    rays = dataclasses.replace(
        make_rays(5), position=position, direction=direction, opl=opl
    )

    moved = rays.propagate(distance, nindex)
    step = moved.position - position
    length = torch.linalg.vector_norm(step, dim=-1)

    # the step has the given length and points along the direction; the
    # optical path grows by nindex times that length
    assert torch.allclose(length, distance, rtol=0, atol=1e-14)
    assert torch.allclose(
        torch.linalg.vecdot(step, direction), distance, rtol=0, atol=1e-14
    )
    assert torch.allclose(moved.opl - opl, nindex * length, rtol=0, atol=1e-14)
