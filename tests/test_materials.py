import pytest
import torch

from ibnsahl.materials import Constant


def test_constant_index_does_not_depend_on_wavelength():
    glass = Constant(1.5)
    wavelength = torch.tensor([0.45, 0.55, 0.65], dtype=torch.float64)
    assert torch.equal(glass(wavelength), torch.full((3,), 1.5, dtype=torch.float64))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_index_follows_shape_and_dtype_of_wavelength(dtype):
    wavelength = torch.full((2, 5), 0.55, dtype=dtype)
    nindex = Constant(1.5)(wavelength)
    assert nindex.shape == wavelength.shape
    assert nindex.dtype == dtype


def test_index_as_a_tensor_keeps_the_gradient():
    nindex = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    wavelength = torch.tensor([0.45, 0.55, 0.65], dtype=torch.float32)

    index = Constant(nindex)(wavelength)
    index.sum().backward()

    assert index.dtype == torch.float32
    assert nindex.grad.item() == 3.0
