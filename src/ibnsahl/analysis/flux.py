import torch

from ibnsahl.rays import Rays


def transmitted_fraction(rays: Rays) -> torch.Tensor:
    """Return the fraction of the flux that the valid rays carry.

    The spot metrics ignore invalid rays. A ray counts fully or not at all, so
    the fraction only changes in jumps. Between them its gradient with respect
    to the surfaces is zero.

    Parameters
    ----------
    rays : Rays
        Rays after the trace.

    Returns
    -------
    torch.Tensor
        Flux of the valid rays divided by the flux of all rays, shape (). NaN
        if the rays carry no flux.
    """
    transmitted = torch.where(rays.valid, rays.flux, 0.0)
    return transmitted.sum() / rays.flux.sum()
