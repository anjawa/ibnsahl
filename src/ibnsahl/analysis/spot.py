import torch

from ibnsahl.rays import Rays


def mean_square_spot_radius(rays: Rays) -> torch.Tensor:
    """Return the mean squared distance of the valid rays from their centroid.

    Every ray is weighted with its flux.

    Parameters
    ----------
    rays : Rays
        Rays on the image surface.

    Returns
    -------
    torch.Tensor
        Mean squared spot radius in mm^2, measured in x and y, shape (). NaN if
        the valid rays carry no flux.
    """
    xy = rays.position[:, :2]
    weight = torch.where(rays.valid, rays.flux, 0.0)
    total = weight.sum()
    centroid = (weight.unsqueeze(-1) * xy).sum(dim=0) / total
    return (weight * ((xy - centroid) ** 2).sum(dim=-1)).sum() / total


def rms_spot_radius(rays: Rays) -> torch.Tensor:
    """Return the RMS distance of the valid rays from their centroid.

    Every ray is weighted with its flux.

    No gradient computed here, for reporting only. When gradient required,
    use ``mean_square_spot_radius``.

    Parameters
    ----------
    rays : Rays
        Rays on the image surface.

    Returns
    -------
    torch.Tensor
        RMS spot radius in mm, measured in x and y, shape (). NaN if the valid
        rays carry no flux.
    """
    with torch.no_grad():
        return torch.sqrt(mean_square_spot_radius(rays))
