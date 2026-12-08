import torch


def refract(
    direction: torch.Tensor,
    normal: torch.Tensor,
    nindex1: torch.Tensor,
    nindex2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Refract rays at an interface.

    Uses the vector form of the law of refraction (Snell's law).

    Parameters
    ----------
    direction : torch.Tensor
        Unit direction vectors of the rays, shape (N, 3).
    normal : torch.Tensor
        Unit surface normals, orientation independent, shape (N, 3).
    nindex1 : torch.Tensor
        Refractive index in front of the interface, shape (N,).
    nindex2 : torch.Tensor
        Refractive index behind the interface, shape (N,).

    Returns
    -------
    refracted : torch.Tensor
        Refracted unit direction vectors, shape (N, 3). Totally reflected rays
        keep their incident direction.
    transmitted : torch.Tensor
        Bool, shape (N,). False for totally reflected rays.
    """
    cos_i = -torch.linalg.vecdot(direction, normal, dim=-1)
    # fix normal orientation against rays
    normal = torch.where((cos_i < 0).unsqueeze(-1), -normal, normal)
    cos_i = cos_i.abs()

    mu = nindex1 / nindex2
    cos_t_sq = 1.0 - mu**2 * (1.0 - cos_i**2)
    transmitted = cos_t_sq > 0
    # Mask before sqrt because of NaN gradients
    cos_t = torch.sqrt(torch.where(transmitted, cos_t_sq, torch.ones_like(cos_t_sq)))

    refracted = (
        mu.unsqueeze(-1) * direction + (mu * cos_i - cos_t).unsqueeze(-1) * normal
    )
    refracted = torch.where(transmitted.unsqueeze(-1), refracted, direction)
    return refracted, transmitted
