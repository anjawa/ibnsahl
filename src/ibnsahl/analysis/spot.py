import torch

from ibnsahl.rays import Rays


def rms_spot_radius(rays: Rays) -> torch.Tensor:
    """Return the RMS distance of the valid rays from their centroid.

    Parameters
    ----------
    rays : Rays
        Rays on the image surface.

    Returns
    -------
    torch.Tensor
        RMS spot radius in mm, measured in x and y, shape ().
    """
    xy = rays.position[rays.valid, :2]
    deviation = xy - xy.mean(dim=0)
    return torch.sqrt((deviation**2).sum(dim=-1).mean())
