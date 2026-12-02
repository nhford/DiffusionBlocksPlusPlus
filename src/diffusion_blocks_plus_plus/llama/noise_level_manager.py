import math

import numpy as np
import torch
from scipy.stats import norm


class NoiseLevelDistribution:
    """Defines a target noise distribution for a DiffusionBlocks model.

    This class specifically describes a log-normal noise distribution.

    Args:
        p_mean: The mean log noise level.
        p_std: The standard deviation of the log noise level.
        gamma: The margin by which log noise levels are expanded in train.
        stdev_min: The hard lower cutoff for noise levels.
        stdev_max: The hard upper cutoff for noise levels.
    """

    def __init__(
        self,
        p_mean=-1.2,
        p_std=1.2,
        gamma=0.05,
        stdev_min=0.002,
        stdev_max=80.0,
    ):
        self.p_mean = p_mean
        self.p_std = p_std
        self.gamma = gamma
        self.stdev_min = stdev_min
        self.stdev_max = stdev_max

    def get_training_lambdas(
        self,
        num_batches: int,
        block_lambda_min: float,
        block_lambda_max: float,
        device,
    ):
        """Get a batch of randomly sampled log-SNRs (lambdas) for a block
        during training.

        Args:
            num_batches: The number of samples to take.
            block_lambda_min: The minimum lambda assigned to the block at test
                time.
            block_lambda_max: The maximum lambda assigned to the block at test
                time.
            device: The device to place the output in.

        Returns:
            A tensor of shape `(num_batches,)` with the sampled lambdas.

        Adapted from the DiffusionBlocks repository.
        """
        lambda_range = block_lambda_max - block_lambda_min

        # Expand the range as per the DiffusionBlocks paper.
        block_lambda_min -= lambda_range * self.gamma
        block_lambda_max += lambda_range * self.gamma

        # lambda = -log(stdev) is normally distributed with mean -p_mean.
        z_min = (block_lambda_min + self.p_mean) / self.p_std
        z_max = (block_lambda_max + self.p_mean) / self.p_std

        percentile_min = norm.cdf(z_min).item()
        percentile_max = norm.cdf(z_max).item()

        percentile = (
            torch.rand((num_batches,), device=device)
            * (percentile_max - percentile_min)
            + percentile_min
        )

        z = math.sqrt(2) * torch.erfinv(percentile * 2 - 1)
        return -self.p_mean + self.p_std * z

    def get_block_lambdas(
        self,
        num_layers: int,
    ) -> list[float]:
        """Get boundaries of the log-SNRs handled by each block"""
        cdf_min = norm.cdf((np.log(self.stdev_min) - self.p_mean) / self.p_std)
        cdf_max = norm.cdf((np.log(self.stdev_max) - self.p_mean) / self.p_std)
        block_lambdas = []
        for i in reversed(range(num_layers + 1)):
            p = cdf_min + (cdf_max - cdf_min) * (i / num_layers)
            block_lambdas.append(float(-(self.p_mean + self.p_std * norm.ppf(p))))
        return block_lambdas

    def get_discrete_lambdas(
        self,
        num_steps: int,
    ) -> list[float]:
        """From src/diffusion_blocks_plus_plus/vit/dblock_modules.py"""
        if num_steps < 1:
            raise ValueError(
                "At least one noise level is required for logit prediction"
            )
        log_stdev_min = np.log(self.stdev_min)
        log_stdev_max = np.log(self.stdev_max)
        cdf_min = norm.cdf((log_stdev_min - self.p_mean) / self.p_std)
        cdf_max = norm.cdf((log_stdev_max - self.p_mean) / self.p_std)
        cdf_points = np.linspace(cdf_max, cdf_min, num_steps)
        log_stdevs = self.p_mean + self.p_std * norm.ppf(cdf_points)
        return (-log_stdevs).astype(np.float32).tolist()


def edm_loss_weight(lambdas: torch.Tensor, sigma_data: float = 0.5) -> torch.Tensor:
    """Loss weighting in the style of Appendix C of DiffusionBlocks.

    Args:
        lambdas: A tensor containing log-SNR values.
        sigma_data: The data standard deviation.

    Returns:
        A tensor with the same shape as `lambdas` containing the weights.
    """
    sigma = torch.exp(-lambdas.float())
    return (sigma**2 + sigma_data**2) / (sigma * sigma_data) ** 2
