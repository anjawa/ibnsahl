import pytest
import torch

from ibnsahl.interactions import refract


def unit_vectors(theta: torch.Tensor) -> torch.Tensor:
    """Unit vectors in the xz-plane at the angles theta to the +z axis."""
    return torch.stack(
        [torch.sin(theta), torch.zeros_like(theta), torch.cos(theta)], dim=-1
    )


def plane_normals(n: int, normal_z: float = -1.0) -> torch.Tensor:
    """Normals of the plane z = const, pointing to -z or to +z."""
    return torch.tensor([0.0, 0.0, normal_z], dtype=torch.float64).expand(n, 3)


def index(n: int, value: float) -> torch.Tensor:
    return torch.full((n,), value, dtype=torch.float64)


@pytest.mark.parametrize(
    "nindex1, nindex2, normal_z",
    [(1.0, 1.5, -1.0), (1.0, 1.5, 1.0), (1.5, 1.0, -1.0)],
)
def test_law_of_refraction_at_a_plane(nindex1, nindex2, normal_z):
    # degrees below critical angle for 3rd test case
    degrees = torch.tensor([0.0, 10.0, 20.0, 30.0, 40.0], dtype=torch.float64)
    theta_1 = torch.deg2rad(degrees)
    theta_2 = torch.asin(nindex1 / nindex2 * torch.sin(theta_1))

    refracted, transmitted = refract(
        unit_vectors(theta_1),
        plane_normals(5, normal_z),
        index(5, nindex1),
        index(5, nindex2),
    )

    assert transmitted.all()
    assert torch.allclose(refracted, unit_vectors(theta_2), rtol=0, atol=1e-14)


def test_total_reflection_marks_the_ray_and_keeps_its_direction():
    # critical angle is asin(1 / 1.5) = 41.8 degrees (glass -> air)
    theta = torch.deg2rad(torch.tensor([30.0, 60.0], dtype=torch.float64))
    incident = unit_vectors(theta)

    refracted, transmitted = refract(
        incident, plane_normals(2), index(2, 1.5), index(2, 1.0)
    )

    assert transmitted.tolist() == [True, False]
    assert torch.equal(refracted[1], incident[1])


def test_gradient_stays_finite_next_to_a_totally_reflected_ray():
    degrees = torch.tensor([30.0, 60.0], dtype=torch.float64)
    theta = torch.deg2rad(degrees).requires_grad_()

    refracted, _ = refract(
        unit_vectors(theta), plane_normals(2), index(2, 1.5), index(2, 1.0)
    )
    refracted.sum().backward()

    assert torch.isfinite(theta.grad).all()
