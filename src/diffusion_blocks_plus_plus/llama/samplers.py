import itertools
import math
from collections.abc import Callable, Sequence

import torch
from tqdm import tqdm


def sample(
    initial_embeddings: torch.Tensor,
    lambdas: Sequence[float],
    data_prediction: Callable[[torch.Tensor, float], torch.Tensor],
    sampler: str = "karras_euler",
) -> torch.Tensor:
    """Integrate embeddings over a sequence of lambdas."""
    if sampler in {"dpmpp_2m", "dpmpp_2s"}:
        return sample_dpmpp(initial_embeddings, lambdas, data_prediction, sampler)

    if sampler in {"karras_euler", "karras_heun", "karras_midpoint"}:
        return sample_karras(initial_embeddings, lambdas, data_prediction, sampler)

    raise ValueError(f"Unknown sampler: {sampler}")


def sample_karras(
    initial_embeddings: torch.Tensor,
    lambdas: Sequence[float],
    data_prediction: Callable[[torch.Tensor, float], torch.Tensor],
    sampler: str,
) -> torch.Tensor:
    """Integrators for the EDM (Karras) formulation, stepping in sigma.

    The Karras formulation uses x = y / alpha (unit signal scale), so the
    state is converted from the constant variance form on entry and back on
    exit.
    """

    def alpha(lam: float) -> float:
        """Signal scale of the constant variance form at log-SNR lambda."""
        return 1 / math.sqrt(math.exp(-2 * lam) + 1)

    def ode(x: torch.Tensor, lam: float) -> torch.Tensor:
        """dx/dsigma_karras, where sigma_karras = exp(-lambda)."""
        y = x * alpha(lam)
        return (x - data_prediction(y, lam)) / math.exp(-lam)

    x = initial_embeddings / alpha(lambdas[0])
    for lam, next_lam in tqdm(
        list(itertools.pairwise(lambdas)),
        desc="Denoise Step",
        leave=False,
    ):
        d_stdev = math.exp(-next_lam) - math.exp(-lam)
        slope = ode(x, lam)
        if sampler == "karras_euler":
            x = x + slope * d_stdev
        elif sampler == "karras_heun":
            predictor = x + slope * d_stdev
            endpoint_slope = ode(predictor, next_lam)
            x = x + (slope + endpoint_slope) * (d_stdev / 2)
        elif sampler == "karras_midpoint":
            midpoint = x + slope * (d_stdev / 2)
            midpoint_slope = ode(midpoint, -math.log(math.exp(-lam) + d_stdev / 2))
            x = x + midpoint_slope * d_stdev
        else:
            raise ValueError(f"Unknown sampler: {sampler}")
    return x * alpha(lambdas[-1])


def sample_dpmpp(
    initial_embeddings: torch.Tensor,
    lambdas: Sequence[float],
    data_prediction: Callable[[torch.Tensor, float], torch.Tensor],
    sampler: str,
) -> torch.Tensor:
    """See https://arxiv.org/pdf/2211.01095"""

    def alpha(lam: float) -> float:
        return 1 / math.sqrt(math.exp(-2 * lam) + 1)

    def sigma(lam: float) -> float:
        return math.exp(-lam) * alpha(lam)

    x = initial_embeddings
    prev_data_pred: torch.Tensor | None = None
    prev_h: float | None = None

    for lam_prev, lam_i in tqdm(
        list(itertools.pairwise(lambdas)),
        desc="Denoise Step",
        leave=False,
    ):
        h = lam_i - lam_prev
        data_pred = data_prediction(x, lam_prev)

        if sampler == "dpmpp_2s":
            r = 0.5
            lam_s = lam_prev + r * h
            h_s = lam_s - lam_prev
            u = (sigma(lam_s) / sigma(lam_prev)) * x - alpha(lam_s) * (
                math.exp(-h_s) - 1
            ) * data_pred
            data_pred_s = data_prediction(u, lam_s)
            D = (1 - 1 / (2 * r)) * data_pred + (1 / (2 * r)) * data_pred_s
            x = (sigma(lam_i) / sigma(lam_prev)) * x - alpha(lam_i) * (
                math.exp(-h) - 1
            ) * D
        elif sampler == "dpmpp_2m":
            if prev_data_pred is None or prev_h is None:
                D = data_pred
            else:
                r = prev_h / h
                D = (1 + 1 / (2 * r)) * data_pred - (1 / (2 * r)) * prev_data_pred
            prev_data_pred, prev_h = data_pred, h
            x = (sigma(lam_i) / sigma(lam_prev)) * x - alpha(lam_i) * (
                math.exp(-h) - 1
            ) * D
        else:
            raise ValueError(f"Unknown sampler: {sampler}")
    return x
