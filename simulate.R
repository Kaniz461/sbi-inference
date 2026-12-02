"""Extrapolation example: train flows on synthetic Gaussian-frequency data.

This example creates simple Gaussian 'frequency' data where the parameter
theta controls the mean. It trains an ensemble of normalizing-flow density
estimators (NSF) to learn p(theta | x) and periodically measures pairwise KL
divergences between ensemble members as a simple diagnostic of ensemble spread.

The script is intentionally small and documented with short comments explaining
the configuration options and the main steps (dataset, model, training loop,
KL evaluation and saving outputs).
"""

import os
import time

import numpy as np
import torch
from sbi.inference.posteriors import DirectPosterior
from sbi.neural_nets.net_builders import build_nsf
from torch.optim import AdamW


# Local
import sbi_ensemble_diagnostics.utils as ut


# ================== Settings / defaults ======================================
# Number of frequency samples per data point (controls input dimensionality)
n_freq_samples = 10
# Measurement noise standard deviation used when simulating data
obs_std = 0.01

# Ensemble and training settings
n_networks = 3
def_batch_size = 100
def_shuffle = True

num_epochs = 1000
check_every = 10
update_scheduler_every = 15
# List of training dataset sizes to run (can run multiple experiments in loop)
n_train_data = [500]
# Validation sizes (here simply double the train size)
n_val_data = [2 * v for v in n_train_data]
# Number of posterior samples used when estimating KL
n_samples = 10_000

# KL estimation tolerances and stop criteria
KL_tol = 1e-3
KL_stop = 1e-3
# Learning rates and scheduler multipliers (per-network lists)
lrs = [1e-2 for _ in range(n_networks)]
decreases = [0.9 for _ in range(n_networks)]


# Dataloader behaviour and output path
which_dataloader = "resample"  # alternatives: 'fixed', 'regenerate'
outpath = "extrapolation_data/"
# Simple uniform prior over theta in [-1, 1]
uniform_prior = torch.distributions.Uniform(-1, 1)


combinations = []
for i in range(n_networks):
    for j in range(i + 1, n_networks):
        combinations.append((i, j))
        combinations.append((j, i))

n_combinations = len(combinations)


# Create the output directory if missing
if not os.path.isdir(outpath):
    os.mkdir(outpath)


def get_estimates(data):
    """
    Get estimates from the data.

    Parameters:
    data (torch.Tensor): Input data.

    Returns:
    torch.Tensor: Estimates.
    """
    return torch.mean(data, dim=0), obs_std / np.sqrt(n_freq_samples)


def generate_gaussian_data(mean, std=obs_std):
    """
    Generate Gaussian data for testing.

    Parameters:
    mean (float): Mean of the Gaussian distribution.
    std (float): Standard deviation of the Gaussian distribution.
    n_samples (int): Number of samples to generate.

    Returns:
    torch.Tensor: Generated Gaussian data.
    """

    return torch.normal(mean, torch.full_like(mean, std))


def simulator(theta, std=obs_std, n_samples=n_freq_samples):
    """
    Simulates data with the correct shape for the density estimator.

    Parameters:
    theta (torch.Tensor): Input parameters.
    std (float): Standard deviation of the Gaussian noise.
    n_samples (int): Number of frequency samples.

    Returns:
    torch.Tensor: Simulated data with shape (batch_size, n_freq_samples).
    """

    mean_to_use = theta.unsqueeze(1).expand(
        -1, n_samples
    )  # Shape: (batch_size, n_samples)
    data = generate_gaussian_data(
        mean_to_use, std=std
    )  # Shape: (batch_size, n_samples)
    return data.squeeze()


def density_estimator_extrapolation(
    num_samples, prior, simulator, which_dataloader=which_dataloader
):
    dummy_data = NNPEData(
        num_samples=num_samples,
        prior=prior,
        simulator=simulator,
        which_dataloader=which_dataloader,
    )

    density_estimator = build_nsf(
        batch_x=dummy_data.theta,
        batch_y=dummy_data.x,
        input_dim=n_freq_samples,
        out_dim=1,
    )

    return density_estimator


class NNPEData(ut.NPEData):
    def _resample_getitem(self, index: int):
        # Resample behavior: resample x for the same theta
        theta = torch.atleast_1d(self.theta[index])  #
        x = self.simulator(theta)
        return theta, x


def my_KLval(posterior_i, posterior_j, tol, n_samples, observation=None):
    """
    Estimate KL(posterior_i || posterior_j) by Monte Carlo averaging.

    The KL is estimated by sampling from posterior_i and computing the
    expectation of log p_i - log p_j. To reduce estimator variance we perform
    repeated batches and average the running estimate until it stabilises within
    `tol` (or until at least one batch is collected).

    Parameters
    ----------
    posterior_i, posterior_j : sbi posterior-like objects
        Objects implementing .sample(...) and .log_prob(...).
    tol : float
        Convergence tolerance for the running average of the KL estimate.
    n_samples : int
        Number of samples to draw for each Monte Carlo batch.
    observation : array-like or torch.Tensor, optional
        Conditioning observation passed to the posterior methods.

    Returns
    -------
    float
        Estimated KL divergence.
    """

    KL_update, KL_old = 0.0, 0.0
    n_loops = 0

    # Repeat sampling until the running average changes by less than `tol`.
    while np.abs(KL_update - KL_old) > tol or n_loops == 0:
        n_loops += 1
        samples = posterior_i.sample(
            (n_samples,), x=observation, show_progress_bars=False
        )

        # Ensure samples have shape (n_samples, 1) expected by log_prob
        samples = samples.view(n_samples, 1)

        log_ratio = posterior_i.log_prob(samples, x=observation) - posterior_j.log_prob(
            samples, x=observation
        )
        KL_old = KL_update
        # Running average update to stabilise the estimate across batches
        KL_update = (log_ratio.mean() + KL_old * (n_loops - 1)) / n_loops

    return KL_update


observation_theta = uniform_prior.sample((1,))
observation_data = simulator(observation_theta)


def run_inference(
    n_networks=n_networks,
    n_train_data=n_train_data,
    n_val_data=n_val_data,
    num_epochs=num_epochs,
    which_dataloader=which_dataloader,
    save_path=outpath,
):
    """Run training for the extrapolation example.

    Contract / behaviour:
    - Inputs are lightweight integers/lists controlling dataset sizes and
      training behaviour. ``n_train_data`` and ``n_val_data`` may be scalars
      (int) or small lists; the top-level script calls this function for each
      requested train-set size.
    - Model training updates every network in the ensemble on each batch.
    - KL divergences are computed periodically using ``my_KLval`` and the
      maximum absolute KL is used as a simple convergence metric.
    - On KeyboardInterrupt (or at the end of training) the function saves
      network weights and numpy archives containing diagnostics and posterior
      samples.

    Notes on shapes and types
    -------------------------
    - ``theta`` tensors have shape ``(batch_size,)`` or ``(batch_size, 1)``
      depending on the dataset/dataloader behaviour. The density estimators
      expect ``x`` to have shape ``(batch_size, n_freq_samples)`` and produce
      samples of shape ``(n_samples, 1)`` when drawing posterior samples.

    Returns
    -------
    train_losses, val_losses, divergence
        Lists containing per-network training and validation loss histories
        and the KL divergence traces recorded at each check-point.
    """

    # Ensure output directory exists
    if not os.path.isdir(save_path):
        os.mkdir(save_path)

    # Quick summary of chosen configuration
    print("Save path: ", save_path, "\n")
    print(f"Will use {n_networks} networks")
    print(f"Will use {n_train_data} training data")
    print(f"Will use {n_val_data} validation data\n")

    # --- Prepare datasets ---------------------------------------------------
    print("Generating training and validation data...", end=" ")

    train_data = NNPEData(
        num_samples=n_train_data,
        prior=uniform_prior,
        simulator=simulator,
        which_dataloader=which_dataloader,
    )

    val_data = NNPEData(
        num_samples=n_val_data,
        prior=uniform_prior,
        simulator=simulator,
        which_dataloader=which_dataloader,
    )
    print(" done")

    # --- DataLoader wrappers -----------------------------------------------
    print("Defining dataloaders...", end=" ")
    train_dataloader = torch.utils.data.DataLoader(
        train_data, batch_size=def_batch_size, shuffle=def_shuffle
    )
    val_dataloader = torch.utils.data.DataLoader(
        val_data, batch_size=def_batch_size, shuffle=def_shuffle
    )
    print(" done")

    # --- Model construction -------------------------------------------------
    print("Defining density estimators...", end=" ")
    density_estimators = [
        density_estimator_extrapolation(
            num_samples=def_batch_size,
            prior=uniform_prior,
            simulator=simulator,
            which_dataloader=which_dataloader,
        )
        for _ in range(n_networks)
    ]
    print(" done")

    # --- Optimizers & schedulers -------------------------------------------
    print("Defining optimizers and schedulers...", end=" ")
    optimizers = [
        AdamW(density_estimator.parameters(), lr=lrs[i])
        for i, density_estimator in enumerate(density_estimators)
    ]

    schedulers = [
        ut.setup_scheduler(optimizers[i], step_size=check_every, gamma=decreases[i])
        for i in range(len(lrs))
    ]
    print(" done")

    # Containers for diagnostics
    train_losses = [[] for _ in range(n_networks)]
    val_losses = [[] for _ in range(n_networks)]
    divergence = []

    t0 = time.perf_counter()

    epoch = 0
    dd = 10

    # --- Training loop -----------------------------------------------------
    print("\nStarting training...")
    try:

        while dd > KL_stop and epoch < num_epochs:

            # Training step for each batch: update all networks in the ensemble
            for density_estimator in density_estimators:
                density_estimator.train()

            for theta, x in train_dataloader:
                network_id = 0
                for density_estimator, optimizer in zip(density_estimators, optimizers):
                    loss = density_estimator.loss(theta, x).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    train_losses[network_id].append(loss.item())
                    network_id += 1

            # Validation pass: compute mean validation loss per network
            for density_estimator in density_estimators:
                density_estimator.eval()

            epoch_val_loss = [0.0 for _ in range(n_networks)]

            with torch.no_grad():
                for theta, x in val_dataloader:
                    network_id = 0
                    for density_estimator in density_estimators:
                        epoch_val_loss[network_id] += (
                            density_estimator.loss(theta, x).mean().item()
                        )
                        network_id += 1

            # Step schedulers and record validation losses
            for network_id, scheduler in zip(range(n_networks), schedulers):
                epoch_val_loss[network_id] /= len(val_dataloader)
                val_losses[network_id].append(epoch_val_loss[network_id])
                scheduler.step()

            # Periodically evaluate KL divergences between ensemble members
            if (epoch % check_every == 0 and epoch > 1) or epoch == num_epochs - 1:

                print(
                    "Now at epoch = %d, total time = %.2fs"
                    % (epoch, time.perf_counter() - t0),
                )
                posteriors = []
                KL_vals = np.zeros((n_combinations))

                for i in range(n_networks):
                    posteriors.append(
                        DirectPosterior(density_estimators[i], uniform_prior)
                    )

                for k in range(len(combinations)):
                    i, j = combinations[k]
                    KL_vals[k] = my_KLval(
                        posteriors[i],
                        posteriors[j],
                        KL_tol,
                        n_samples,
                        observation=observation_data,
                    )

                divergence.append(KL_vals)

                KL_max = np.max(np.abs(divergence[-1]))
                KL_mean = np.mean(divergence[-1])
                KL_std = np.std(divergence[-1])

                print("KL divergence values:\n", divergence[-1])
                print(
                    "max KL = %.3f, mean KL = %.3f, std KL = %.3f\n"
                    % (KL_max, KL_mean, KL_std)
                )

            epoch += 1
        # raise an error to enter the except part
        raise KeyboardInterrupt

    except KeyboardInterrupt:
        # Save models and diagnostic outputs when interrupted
        print("\nEntering the storing part")
        # Ensure a subdirectory for network states exists (keeps outputs tidy)
        states_dir = os.path.join(save_path, "network_states")
        if not os.path.isdir(states_dir):
            os.mkdir(states_dir)

        for i in range(n_networks):
            torch.save(
                density_estimators[i].state_dict(),
                os.path.join(states_dir, f"network_{i}_{epoch}_{check_every}.pth"),
            )

        p_samples = np.zeros((n_networks, n_samples))
        for i in range(n_networks):
            p_samples[i] = np.array(
                posteriors[i].sample(
                    (n_samples,), x=observation_data, show_progress_bars=False
                )
            )

        np.savez(
            save_path + f"_{epoch}_{check_every}.npz",
            train=train_losses,
            val=val_losses,
            KL=np.array(divergence),
            post_samples=p_samples,
        )

        return train_losses, val_losses, divergence


if __name__ == "__main__":

    for i in range(len(n_train_data)):
        save_path = outpath + str(n_train_data[i]) + "/"

        if not os.path.isdir(save_path):
            os.mkdir(save_path)
            os.mkdir(save_path + "network_states/")

        res = run_inference(
            n_train_data=n_train_data[i],
            n_val_data=n_val_data[i],
            n_networks=n_networks,
            num_epochs=num_epochs,
            save_path=save_path,
            which_dataloader=which_dataloader,
        )





import numpy as np
import matplotlib.pyplot as plt
import sbi_ensemble_diagnostics.utils as ut

data = np.load("extrapolation_data/500/_1000_10.npz")

fig, ax = plt.subplots(figsize=(9, 5))

ut.plot_losses(
    data["train"],
    data["val"],
    check_every=10,
    ax=ax
)

ax.set(
    xlabel="Epoch",
    ylabel="Loss",
    title="Training and validation losses"
)

plt.tight_layout()
plt.show()


"""Reproduce Figure 1 from Alvey, Contaldi, and Pieroni (2026).

The figure compares the exact KL divergence between two one-dimensional
Normal distributions with the small-perturbation approximation in Eq. (5).

Run:
    python figure1_kl_divergence.py

Use the values printed in the paper's final legend instead of the values
visually plotted for the orange curve:
    python figure1_kl_divergence.py --corrected
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm


def kl_exact(gamma: np.ndarray, epsilon: np.ndarray) -> np.ndarray:
    """KL[N(0,1) || N(gamma, 1 + epsilon)], from Eq. (4)."""
    sigma_2 = 1.0 + epsilon
    return np.log(sigma_2) + (1.0 + gamma**2) / (2.0 * sigma_2**2) - 0.5


def kl_approx(gamma: np.ndarray, epsilon: np.ndarray) -> np.ndarray:
    """Third-order perturbative approximation from Eq. (5)."""
    return 0.5 * gamma**2 + epsilon**2 - gamma**2 * epsilon


def make_figure(corrected: bool = False) -> tuple[plt.Figure, str]:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 11,
            "axes.linewidth": 1.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
        }
    )

    gamma = np.linspace(-1.0, 1.0, 601)
    epsilon = np.linspace(-0.9, 0.9, 601)
    gamma_grid, epsilon_grid = np.meshgrid(gamma, epsilon)

    exact = kl_exact(gamma_grid, epsilon_grid)
    approximation = kl_approx(gamma_grid, epsilon_grid)
    levels = np.logspace(-3.0, 0.5, 20)
    approximation_levels = levels[levels <= 0.07]

    colors = [
        "#0B4F6C",
        "#35558A",
        "#65559B",
        "#A452A0",
        "#D84D88",
        "#FF5F69",
        "#FF7A3D",
    ]

    # The final orange curve in the published graphic visually corresponds to
    # about N(-0.2, 0.8), although its legend reads N(-0.5, 1.5). The default
    # below matches the published visual. Pass --corrected to make the final
    # curve, star, and legend mathematically consistent with N(-0.5, 1.5).
    final_mu, final_sigma = (-0.5, 1.5) if corrected else (-0.2, 0.8)
    distributions = [
        (0.0, 1.0, r"$\mathcal{N}(0,1)$"),
        (0.0, 1.0, r"$\mathcal{N}(0,1)$"),
        (0.1, 1.0, r"$\mathcal{N}(0.1,1)$"),
        (0.0, 1.1, r"$\mathcal{N}(0,1.1)$"),
        (0.1, 1.1, r"$\mathcal{N}(0.1,1.1)$"),
        (0.5, 1.5, r"$\mathcal{N}(0.5,1.5)$"),
        (
            final_mu,
            final_sigma,
            r"$\mathcal{N}(-0.5,1.5)$" if not corrected else r"$\mathcal{N}(-0.5,1.5)$",
        ),
    ]

    fig, (ax_left, ax_right) = plt.subplots(
        1,
        2,
        figsize=(12.2, 4.8),
        gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.16},
    )

    contours = ax_left.contour(
        gamma_grid,
        epsilon_grid,
        exact,
        levels=levels,
        colors="black",
        linewidths=0.9,
    )
    ax_left.clabel(contours, inline=True, fontsize=7, fmt=lambda value: f"{value:.2f}")
    ax_left.contour(
        gamma_grid,
        epsilon_grid,
        approximation,
        levels=approximation_levels,
        colors="#FF5364",
        linestyles=":",
        linewidths=1.5,
    )

    for (mu, sigma, _), color in zip(distributions[1:], colors[1:]):
        ax_left.scatter(
            mu,
            sigma - 1.0,
            marker="*",
            s=145,
            facecolor=color,
            edgecolor="black",
            linewidth=0.45,
            zorder=5,
        )

    ax_left.set_xlim(-1.0, 1.0)
    ax_left.set_ylim(-0.9, 0.9)
    ax_left.set_xlabel(r"$\gamma$")
    ax_left.set_ylabel(r"$\epsilon$")
    ax_left.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax_left.set_yticks([-0.5, 0.0, 0.5])
    ax_left.minorticks_on()
    ax_left.grid(which="both", linestyle=(0, (2, 3)), linewidth=0.45, color="0.45", alpha=0.85)

    x = np.linspace(-8.0, 8.0, 1500)
    handles = []
    for (mu, sigma, label), color in zip(distributions, colors):
        line, = ax_right.plot(x, norm.pdf(x, loc=mu, scale=sigma), color=color, linewidth=1.8, label=label)
        handles.append(line)

    ax_right.set_xlim(-8.0, 8.0)
    ax_right.set_ylim(0.0, 0.5)
    ax_right.set_xlabel(r"$x$")
    ax_right.set_ylabel("Normalized pdf")
    ax_right.set_xticks(np.arange(-8, 9, 2))
    ax_right.minorticks_on()

    fig.legend(
        handles=handles,
        labels=[item[2] for item in distributions],
        loc="lower center",
        ncol=7,
        frameon=False,
        bbox_to_anchor=(0.5, -0.005),
        columnspacing=1.5,
        handlelength=2.0,
        fontsize=10,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.97, bottom=0.22)
    suffix = "corrected" if corrected else "paper_matched"
    return fig, suffix


# Create and display Figure 1 without saving
fig, _ = make_figure(corrected=False)
plt.show()




import sys
import subprocess
import importlib

subprocess.run(
    [sys.executable, "-m", "pip", "install",
     "--no-deps", "sbibm==1.0.6"],
    check=True
)

importlib.invalidate_caches()
import sbibm

print("sbibm loaded successfully:", sbibm.__version__)



  """Example script: train an ensemble and compute KL divergences.

This script is a runnable example used in development and for small-scale
experiments. It trains an ensemble of normalizing-flow density estimators on a
chosen sbibm benchmark, periodically computes pairwise Kullback-Leibler (KL)
divergences between the learned posteriors, and saves losses, KL traces and
posterior samples to disk.

The file is intentionally lightweight and documented with short comments that
explain the configuration options and the main steps taken in the training loop.
"""

# Global imports
import os
import time

import numpy as np
import sbibm
import torch
from sbi.inference.posteriors import DirectPosterior
from torch.optim import AdamW


# Local utilities from this package
import sbi_ensemble_diagnostics.utils as ut

example_name = "gaussian_mixture"
# Base output path where results will be stored; the train-set size is appended
outpath = "KL_data/"
# Number of networks in the ensemble
n_networks = 3
# Training batch size
def_batch_size = 64
# Shuffle training/validation data
def_shuffle = True
# Dataloader behavior: 'fixed' uses a fixed dataset, 'resample' resamples x for
# the same theta on every access, 'regenerate' draws new theta,x pairs each access.
which_dataloader = "resample"
# Maximum training epochs
num_epochs = 1000
# How often (in epochs) we compute KL divergences and print progress
check_every = 10
# Initial learning rate
learning_rate_initial = 1e-2
# Multiplicative decay factor for the LR scheduler
gamma = 0.9
# LR scheduler step size (epochs)
update_scheduler_every = 10
# List of training dataset sizes to run (can run multiple experiments in loop)
n_train_data = [10000, 20000]
n_val_data = [2 * v for v in n_train_data]

# Number of samples to draw when estimating KL between two posteriors
n_samples = 10_000
# Tolerance and stop criteria for iterative KL estimation
KL_tol = 1e-3
KL_stop = 1e-3


# ================ Derived / run-time defaults ==================================== #
# Which observation index to target for the training run (sbibm examples have
# multiple possible observations; these are 1-indexed in sbibm)
num_observation = 1
# Per-network initial learning rates (can be customised per network if needed)
lrs = [learning_rate_initial for _ in range(n_networks)]
# Scheduler step sizes for each network
step_sizes = [update_scheduler_every for _ in range(n_networks)]
# Scheduler gammas for each network
gammas = [gamma for _ in range(n_networks)]

# Build a list of ordered pair combinations between networks for KL checks.
# We include both (i,j) and (j,i) to compute KL(p_i||p_j) and KL(p_j||p_i).
combinations = []
for i in range(n_networks):
    for j in range(i + 1, n_networks):
        combinations.append((i, j))

n_combinations = len(combinations)

# Create the output directory if missing
if not os.path.isdir(outpath):
    os.mkdir(outpath)


# ========================== Main training loop ====================================== #
def run_inference(
    n_networks=n_networks,
    n_train_data=n_train_data,
    n_val_data=n_val_data,
    num_epochs=num_epochs,
    example_name="gaussian_mixture",
    num_observation=num_observation,
    which_dataloader=which_dataloader,
    save_path=outpath,
):
    """
    Train an ensemble of density estimators and periodically compute pairwise KL
    divergences between the learned posteriors.

    Parameters
    ----------
    n_networks : int
        Number of models in the ensemble.
    n_train_data, n_val_data : int
        Number of samples for training/validation datasets.
    num_epochs : int
        Maximum number of training epochs.
    example_name : str
        sbibm benchmark name.
    num_observation : int
        Which sbibm observation index to use (1-indexed).
    which_dataloader : str
        Controls how dataset __getitem__ behaves (see utils.NPEData).
    save_path : str
        Directory where outputs will be written.

    Returns
    -------
    train_losses, val_losses, divergence
        Recorded training/validation losses and KL divergence history.
    """

    # --- Setup sbibm task and simulator/prior ---------------------------------
    task = sbibm.get_task(example_name)
    prior = task.get_prior_dist()
    simulator = task.get_simulator()
    # Load a single observation used for conditional inference during KL checks
    observation = task.get_observation(num_observation=num_observation)

    # --- Construct datasets and dataloaders ----------------------------------
    train_data = ut.NPEData(
        num_samples=n_train_data,
        prior=prior,
        simulator=simulator,
        which_dataloader=which_dataloader,
    )
    val_data = ut.NPEData(
        num_samples=n_val_data,
        prior=prior,
        simulator=simulator,
        which_dataloader=which_dataloader,
    )

    train_dataloader = torch.utils.data.DataLoader(
        train_data, batch_size=def_batch_size, shuffle=def_shuffle
    )
    val_dataloader = torch.utils.data.DataLoader(
        val_data, batch_size=def_batch_size, shuffle=def_shuffle
    )

    # --- Build ensemble density estimators and optimizers --------------------
    density_estimators = [
        ut.build_density_estimator(
            num_samples=def_batch_size,
            prior=prior,
            simulator=simulator,
            which_dataloader=which_dataloader,
        )
        for _ in range(n_networks)
    ]

    # One optimizer per network (AdamW here)
    optimizers = [
        AdamW(density_estimator.parameters(), lr=lrs[i])
        for i, density_estimator in enumerate(density_estimators)
    ]

    # Learning-rate schedulers for each network
    schedulers = [
        ut.setup_scheduler(optimizers[i], step_size=step_sizes[i], gamma=gammas[i])
        for i in range(len(lrs))
    ]

    # Containers to record losses and KL values
    train_losses = [[] for _ in range(n_networks)]
    val_losses = [[] for _ in range(n_networks)]
    divergence = []

    # Initialize counters and a large starting KL
    epoch = 0
    dd = 10
    t0 = time.perf_counter()

    try:
        # --- Training loop -------------------------------------------------------
        # Loop until KL converges below KL_stop or until num_epochs
        while dd > KL_stop and epoch < num_epochs:
            # Set networks into training mode
            for density_estimator in density_estimators:
                density_estimator.train()

            # Iterate over training batches and update each network in the ensemble
            for theta, x in train_dataloader:
                network_id = 0
                for density_estimator, optimizer in zip(density_estimators, optimizers):
                    loss = density_estimator.loss(theta, x).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    train_losses[network_id].append(loss.item())
                    network_id += 1

            # Evaluation mode for validation
            for density_estimator in density_estimators:
                density_estimator.eval()

            # Compute mean validation loss per network for this epoch
            epoch_val_loss = [0.0 for _ in range(n_networks)]
            with torch.no_grad():
                for theta, x in val_dataloader:
                    network_id = 0
                    for density_estimator in density_estimators:
                        epoch_val_loss[network_id] += (
                            density_estimator.loss(theta, x).mean().item()
                        )
                        network_id += 1

            # Average validation losses and step schedulers
            for network_id, scheduler in zip(range(n_networks), schedulers):
                epoch_val_loss[network_id] /= len(val_dataloader)
                val_losses[network_id].append(epoch_val_loss[network_id])
                scheduler.step()

            # Periodically compute KL divergences between ensemble members
            if (epoch % check_every == 0 and epoch > 1) or epoch == num_epochs - 1:
                print(f"Now at epoch = {epoch},", end=" ")
                posteriors = []
                KL_vals = np.zeros((n_combinations))

                # Wrap the trained density estimators as sbi DirectPosterior objects
                for i in range(n_networks):
                    posteriors.append(DirectPosterior(density_estimators[i], prior))

                # Compute pairwise KLs using the utility function KLval
                for k in range(len(combinations)):
                    i, j = combinations[k]
                    KL_vals[k] = ut.KLval(
                        posteriors[i],
                        posteriors[j],
                        KL_tol,
                        n_samples,
                        observation=observation,
                    )

                divergence.append(KL_vals)
                # Use the maximum observed KL (absolute) as the convergence metric
                dd = np.abs(np.max(divergence[-1]))

                print(
                    "Max KL divergence = %.3f, total time = %.2f"
                    % (dd, time.perf_counter() - t0)
                )

            epoch += 1

        # raise an error to enter the except part
        raise KeyboardInterrupt

    except KeyboardInterrupt:
        print("\nEntering the storing part")
        # --- After training: save the network weights and draw posterior samples for
        # all benchmark observations ----
        for i in range(n_networks):
            torch.save(
                density_estimators[i].state_dict(),
                save_path + f"network_states/network_{i}_{epoch}_{check_every}.pth",
            )

        # sbibm provides 10 observations/benchmarks for each task; allocate arrays
        p_samples = np.zeros((10, n_networks, n_samples, observation.shape[-1]))
        # Reference posterior samples provided by sbibm (10k samples each)
        reference_samples = np.zeros((10, 10_000, observation.shape[-1]))

        for i in range(10):
            # Load reference posterior samples and corresponding observation
            reference_samples[i] = task.get_reference_posterior_samples(
                num_observation=i + 1
            )
            observation = task.get_observation(num_observation=i + 1)

            # Draw samples from each trained posterior for this observation
            for j in range(n_networks):
                p_samples[i, j] = np.array(
                    posteriors[j].sample(
                        (n_samples,), x=observation, show_progress_bars=False
                    )
                )

        # Save outputs (loss histories, KL traces, posterior samples and references)
        outname = save_path + example_name + f"_{epoch}_{check_every}.npz"
        print("I will store the output in: ", outname)

        np.savez(
            outname,
            train=train_losses,
            val=val_losses,
            KL=np.array(divergence),
            posterior_samples=p_samples,
            reference_samples=reference_samples,
        )

        return train_losses, val_losses, divergence


# A main function: run experiments for each requested training size
if __name__ == "__main__":

    for i in range(len(n_train_data)):
        # Append the train-set size to the base output path
        save_path = outpath + str(n_train_data[i]) + "/"

        # Create the output directory if missing
        if not os.path.isdir(save_path):
            os.mkdir(save_path)
            os.mkdir(save_path + "network_states/")

        # Run the experiment and get recorded results
        res = run_inference(
            n_train_data=n_train_data[i],
            n_val_data=n_val_data[i],
            n_networks=n_networks,
            num_epochs=num_epochs,
            example_name=example_name,
            save_path=save_path,
            which_dataloader=which_dataloader,
        )


   from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

results_folder = Path("/content/drive/MyDrive/KL_data")

# Find saved runs; use the most recently saved run for each dataset size.
files_by_size = {}

for path in results_folder.glob("*/gaussian_mixture_*.npz"):
    size = int(path.parent.name)
    if (size not in files_by_size or
            path.stat().st_mtime > files_by_size[size].stat().st_mtime):
        files_by_size[size] = path

if not files_by_size:
    raise FileNotFoundError(
        "No results found in KL_data/. Check the output path printed "
        "at the end of your training run."
    )

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(files_by_size)))

def positive(values):
    # Logarithmic axes cannot display non-positive KL estimates.
    values = np.asarray(values)
    return np.where(values > 0, values, np.nan)

for color, (size, path) in zip(colors, sorted(files_by_size.items())):

    with np.load(path) as data:
        kl = np.asarray(data["KL"], dtype=float)
        val = np.asarray(data["val"], dtype=float)

    n_networks, n_epochs = val.shape
    check_every = int(path.stem.split("_")[-1])

    # Reconstruct the original script's KL-check epochs.
    checkpoints = np.arange(check_every, n_epochs, check_every)
    checkpoints = np.unique(np.append(checkpoints, n_epochs - 1))
    epochs = checkpoints + 1

    if len(epochs) != len(kl):
        raise ValueError(f"Unexpected KL checkpoint count in {path}")

    # Original GitHub code saves both directions for each network pair.
    # Retain one direction per pair, matching the paper's convention.
    n_pairs = n_networks * (n_networks - 1) // 2

    if kl.shape[1] == 2 * n_pairs:
        kl = kl[:, ::2]
    elif kl.shape[1] != n_pairs:
        raise ValueError(f"Unexpected number of KL pairs in {path}")

    # LEFT: mean pairwise KL throughout training
    mean_kl = kl.mean(axis=1)
    axes[0].plot(
        epochs, positive(mean_kl),
        color=color, label=f"{size:,}"
    )

    # MIDDLE: each pair's KL, averaged over checks in the last 30 epochs
    final_kl = kl[epochs > n_epochs - 30].mean(axis=0)
    axes[1].scatter(
        np.full(n_pairs, size), positive(final_kl),
        color=color, marker="+", s=90
    )

    # RIGHT: final validation loss of each network
    axes[2].scatter(
        np.full(n_networks, size), val[:, -1],
        color=color, marker="+", s=90
    )

    print(f"Loaded: training size = {size:,}, epochs = {n_epochs}")
    if np.any(mean_kl <= 0) or np.any(final_kl <= 0):
        print("  Non-positive KL estimates omitted from log-scale plots.")

axes[0].set(
    title="Mean pairwise KL divergence",
    xlabel="Epoch",
    ylabel="Mean KL divergence",
    yscale="log"
)
axes[0].legend(title="Training-set size")

axes[1].set(
    title="Final KL vs training-set size",
    xlabel="Training-set size",
    ylabel="KL averaged over last 30 epochs",
    xscale="log",
    yscale="log"
)

axes[2].set(
    title="Final validation loss",
    xlabel="Training-set size",
    ylabel="Validation loss",
    xscale="log"
)

for ax in axes:
    ax.grid(True, alpha=0.2)

plt.tight_layout()
plt.savefig("figure2_my_results.png", dpi=300, bbox_inches="tight")
plt.show()

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter

results_folder = Path("/content/drive/MyDrive/KL_data")
observation_index = 0   # First benchmark observation, as in your KL checks

# Find the most recently saved run for each training-set size.
files_by_size = {}

for path in results_folder.glob("*/gaussian_mixture_*.npz"):
    size = int(path.parent.name)
    if (size not in files_by_size or
            path.stat().st_mtime > files_by_size[size].stat().st_mtime):
        files_by_size[size] = path

if not files_by_size:
    raise FileNotFoundError("No saved results found inside KL_data/.")

# Load posterior samples: networks and benchmark reference.
runs = []

for size, path in sorted(files_by_size.items()):
    with np.load(path) as data:
        posterior = data["posterior_samples"][observation_index].copy()
        reference = data["reference_samples"][observation_index].copy()
        epochs = data["val"].shape[1]

    if posterior.shape[-1] != 2 or reference.shape[-1] != 2:
        raise ValueError("This code expects the 2D Gaussian-mixture task.")

    runs.append((size, posterior, reference, epochs))
    print(f"Loaded size {size:,}: {epochs} epochs, "
          f"{posterior.shape[0]} networks")

# Use identical plotting limits and histogram bins in every panel.
all_samples = np.concatenate([
    samples
    for _, posterior, reference, _ in runs
    for samples in (posterior.reshape(-1, 2), reference)
])

low, high = np.quantile(all_samples, [0.001, 0.999], axis=0)
padding = 0.1 * (high - low)
low, high = low - padding, high + padding

edges = [
    np.linspace(low[d], high[d], 81)
    for d in range(2)
]
centers = [
    (edge[:-1] + edge[1:]) / 2
    for edge in edges
]

def draw_distribution(samples, axes, color, style="-", linewidth=1.1):
    """Draw two marginal histograms and approximate 68%/95% contours."""
    ax_top, ax_joint, ax_right = axes

    for dimension, ax in enumerate([ax_top, ax_right]):
        density, _ = np.histogram(
            samples[:, dimension],
            bins=edges[dimension],
            density=True
        )
        ax.stairs(
            density, edges[dimension],
            color=color, linestyle=style, linewidth=linewidth
        )

    # Smooth the 2D histogram for contour display only.
    counts, _, _ = np.histogram2d(
        samples[:, 0], samples[:, 1], bins=edges
    )
    density_2d = gaussian_filter(counts, sigma=1.5)

    ordered = np.sort(density_2d.ravel())[::-1]
    cumulative = np.cumsum(ordered) / ordered.sum()

    thresholds = [
        ordered[min(np.searchsorted(cumulative, mass), len(ordered) - 1)]
        for mass in (0.68, 0.95)
    ]
    levels = np.unique(thresholds)
    levels = levels[levels > 0]

    ax_joint.contour(
        centers[0], centers[1], density_2d.T,
        levels=levels,
        colors=[color],
        linestyles=style,
        linewidths=linewidth
    )

# One corner plot per training-set size.
ncols = min(3, len(runs))
nrows = int(np.ceil(len(runs) / ncols))

fig = plt.figure(figsize=(5 * ncols, 4.5 * nrows))
outer = fig.add_gridspec(
    nrows, ncols,
    left=0.07, right=0.98, bottom=0.10, top=0.90,
    wspace=0.35, hspace=0.35
)

colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(runs)))
styles = ["-", "--", ":"]

for k, ((size, posterior, reference, epochs), color) in enumerate(
        zip(runs, colors)):

    inner = outer[k // ncols, k % ncols].subgridspec(
        2, 2, wspace=0.06, hspace=0.06
    )

    ax_top = fig.add_subplot(inner[0, 0])
    ax_joint = fig.add_subplot(inner[1, 0], sharex=ax_top)
    ax_right = fig.add_subplot(inner[1, 1])
    ax_info = fig.add_subplot(inner[0, 1])
    ax_info.axis("off")

    axes = (ax_top, ax_joint, ax_right)

    for network, samples in enumerate(posterior):
        draw_distribution(
            samples, axes, color,
            style=styles[network % len(styles)]
        )

        # A subset of points provides a light scatter background.
        indices = np.linspace(
            0, len(samples) - 1, min(1000, len(samples)), dtype=int
        )


    # Draw the benchmark reference last so it remains visible.
    draw_distribution(
        reference, axes, "black", linewidth=1.5
    )

    ax_info.text(
        0.05, 0.75,
        f"Training size: {size:,}\nEpochs: {epochs}",
        transform=ax_info.transAxes, fontsize=10
    )

    ax_top.set_xlim(low[0], high[0])
    ax_joint.set_ylim(low[1], high[1])
    ax_right.set_xlim(low[1], high[1])

    ax_top.set_ylabel("Density")
    ax_joint.set_xlabel(r"$\theta_1$")
    ax_joint.set_ylabel(r"$\theta_2$")
    ax_right.set_xlabel(r"$\theta_2$")

    ax_top.tick_params(labelbottom=False)
    ax_right.set_yticks([])

    for ax in axes:
        ax.tick_params(labelsize=8)

legend_handles = [
    Line2D([0], [0], color="black", lw=1.5,
           label="Benchmark reference"),
    *[
        Line2D([0], [0], color="gray", linestyle=style,
               label=f"Network {i + 1}")
        for i, style in enumerate(styles)
    ]
]

fig.legend(
    handles=legend_handles,
    loc="lower center", ncol=4, frameon=False
)
fig.suptitle(
    "Figure 3: posterior comparison by training-set size",
    fontsize=14, y=0.98
)

plt.savefig("figure3_my_results.png", dpi=300, bbox_inches="tight")
plt.show()



from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

results_folder = Path("/content/drive/MyDrive/KL_data")

# Most recently saved run for each training-set size
files_by_size = {}

for path in results_folder.glob("*/gaussian_mixture_*.npz"):
    size = int(path.parent.name)
    if (size not in files_by_size or
            path.stat().st_mtime > files_by_size[size].stat().st_mtime):
        files_by_size[size] = path

if not files_by_size:
    raise FileNotFoundError("No saved results found in KL_data/.")

sizes = []
maximum_kl = []
average_kl = []
minimum_kl = []
epoch_counts = []

for size, path in sorted(files_by_size.items()):

    with np.load(path) as data:
        kl = np.asarray(data["KL"], dtype=float)
        n_networks, n_epochs = data["val"].shape

    check_every = int(path.stem.split("_")[-1])

    # Reconstruct the original script's KL checkpoint schedule.
    checkpoints = np.arange(check_every, n_epochs, check_every)
    checkpoints = np.unique(np.append(checkpoints, n_epochs - 1))
    epochs = checkpoints + 1

    if len(epochs) != len(kl):
        raise ValueError(f"Unexpected KL checkpoint count in {path}")

    # Keep one direction per network pair, as in the paper.
    n_pairs = n_networks * (n_networks - 1) // 2

    if kl.shape[1] == 2 * n_pairs:
        kl = kl[:, ::2]
    elif kl.shape[1] != n_pairs:
        raise ValueError(f"Unexpected number of KL pairs in {path}")

    # Average each pair over checkpoints in the last 30 epochs.
    final_pairs = kl[epochs > n_epochs - 30].mean(axis=0)

    sizes.append(size)
    maximum_kl.append(final_pairs.max())
    average_kl.append(final_pairs.mean())
    minimum_kl.append(final_pairs.min())
    epoch_counts.append(n_epochs)

    print(
        f"Size {size:5d} | Epochs {n_epochs:3d} | "
        f"Max {final_pairs.max():.4f} | "
        f"Mean {final_pairs.mean():.4f} | "
        f"Min {final_pairs.min():.4f}"
    )

if len(set(epoch_counts)) > 1:
    print("Note: these runs have different training durations.")

fig, ax = plt.subplots(figsize=(7, 5))

ax.plot(
    sizes, maximum_kl,
    color="orange", marker="o", linewidth=2, label="Max KL"
)
ax.plot(
    sizes, average_kl,
    color="#ff5577", marker="o", linewidth=2, label="Mean KL"
)
ax.plot(
    sizes, minimum_kl,
    color="#a050a0", marker="o", linewidth=2, label="Min KL"
)

ax.set_xscale("log")
ax.set_xlabel("Training-set size")
ax.set_ylabel("KL divergence")
ax.set_title("Figure 8: KL divergence vs training-set size")

# Show your actual training sizes on the horizontal axis.
ax.set_xticks(sizes)
ax.set_xticklabels([f"{size:,}" for size in sizes])
ax.minorticks_off()

# Keep negative Monte Carlo estimates visible if any occur.
if min(minimum_kl) >= 0:
    ax.set_ylim(bottom=0)
else:
    ax.axhline(0, color="gray", linewidth=0.8)

ax.legend(frameon=False)
ax.grid(True, alpha=0.2)

fig.tight_layout()
fig.savefig("figure8_my_results.png", dpi=300, bbox_inches="tight")
plt.show()



from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

results_folder = Path("/content/drive/MyDrive/KL_data")

# Select the most recently saved run for each training-set size.
files_by_size = {}

for path in results_folder.glob("*/gaussian_mixture_*.npz"):
    size = int(path.parent.name)
    if (size not in files_by_size or
            path.stat().st_mtime > files_by_size[size].stat().st_mtime):
        files_by_size[size] = path

if not files_by_size:
    raise FileNotFoundError("No saved results found in KL_data/.")

ncols = min(3, len(files_by_size))
nrows = int(np.ceil(len(files_by_size) / ncols))

fig, axes = plt.subplots(
    nrows, ncols,
    figsize=(5 * ncols, 3.8 * nrows),
    squeeze=False
)

network_colors = ["tab:red", "tab:green", "tab:blue"]
max_networks = 0

for ax, (size, path) in zip(
        axes.flat, sorted(files_by_size.items())):

    with np.load(path) as data:
        train = np.asarray(data["train"], dtype=float)
        val = np.asarray(data["val"], dtype=float)

    n_networks, n_epochs = val.shape
    max_networks = max(max_networks, n_networks)

    # Training losses were saved after every minibatch.
    # Validation losses were saved once per epoch.
    if train.shape[0] != n_networks:
        raise ValueError(f"Network counts do not match in {path}")

    batches_per_epoch, remainder = divmod(train.shape[1], n_epochs)

    if remainder or batches_per_epoch == 0:
        raise ValueError(
            f"{path}: incomplete epoch or unexpected training-loss shape."
        )

    # Place each minibatch within its corresponding epoch.
    train_epochs = (
        np.arange(1, train.shape[1] + 1) / batches_per_epoch
    )
    val_epochs = np.arange(1, n_epochs + 1)

    for network in range(n_networks):
        color = network_colors[network % len(network_colors)]

        # Light lines: raw minibatch training losses
        ax.plot(
            train_epochs, train[network],
            color=color, alpha=0.20, linewidth=0.6
        )

        # Dark lines: validation loss at each epoch
        ax.plot(
            val_epochs, val[network],
            color=color, alpha=0.95, linewidth=1.0
        )

    ax.set_title(f"Training size = {size:,}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Negative log-likelihood loss")
    ax.set_xlim(0, n_epochs)
    ax.grid(True, alpha=0.2)

    print(
        f"Loaded size {size:,}: {n_epochs} epochs, "
        f"{batches_per_epoch} training batches per epoch"
    )

# Hide unused panels.
for ax in list(axes.flat)[len(files_by_size):]:
    ax.set_visible(False)

handles = [
    Line2D(
        [0], [0],
        color=network_colors[i % len(network_colors)],
        label=f"Network {i + 1}"
    )
    for i in range(max_networks)
]

handles += [
    Line2D([0], [0], color="gray", alpha=0.25, lw=2,
           label="Training (light)"),
    Line2D([0], [0], color="gray", lw=2,
           label="Validation (dark)")
]

fig.suptitle("Figure 6: training and validation losses", fontsize=14)
fig.legend(
    handles=handles, loc="lower center",
    ncol=len(handles), frameon=False
)

fig.tight_layout(rect=[0, 0.07, 1, 0.95])
fig.savefig("figure6_my_results.png", dpi=300, bbox_inches="tight")
plt.show()


from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

folder = Path("/content/drive/MyDrive/extrapolation_data/10000")
file = folder / "extrapolation_1000_10.npz"

with np.load(file, allow_pickle=False) as data:
    train = np.asarray(data["train"], dtype=float)
    val = np.asarray(data["val"], dtype=float)
    KL = np.asarray(data["KL"], dtype=float)

n_networks, n_epochs = val.shape
check_every = 10

# The script records KL after these completed epochs.
kl_epochs = np.array([
    epoch + 1
    for epoch in range(n_epochs)
    if (epoch % check_every == 0 and epoch > 1)
    or epoch == n_epochs - 1
])

pairs = [
    (i, j)
    for i in range(n_networks)
    for j in range(i + 1, n_networks)
]

# Your script stores both directions; plot i < j, as in the paper.
if KL.shape[1] == n_networks * (n_networks - 1):
    KL = KL[:, ::2]

assert KL.shape == (len(kl_epochs), len(pairs)), (
    f"Unexpected KL shape: {KL.shape}"
)

batches_per_epoch, remainder = divmod(train.shape[1], n_epochs)
assert remainder == 0 and batches_per_epoch > 0, (
    "Training history does not contain complete epochs."
)

train_epochs = (
    np.arange(1, train.shape[1] + 1) / batches_per_epoch
)
val_epochs = np.arange(1, n_epochs + 1)

colors = plt.cm.tab10(np.arange(n_networks))
fig, axes = plt.subplots(
    1, 2, figsize=(14, 5), constrained_layout=True
)

# Left: training and validation losses.
for i in range(n_networks):
    axes[0].plot(
        train_epochs, train[i],
        color=colors[i], alpha=0.18, linewidth=0.5
    )
    axes[0].plot(
        val_epochs, val[i],
        color=colors[i], linewidth=1.2,
        label=f"Network {i}"
    )

axes[0].set(
    xlabel="Completed epoch",
    ylabel="Negative log likelihood",
    title="Training (faint) and validation losses"
)
axes[0].legend()

# Right: pairwise KL history.
for column, (i, j) in enumerate(pairs):
    values = KL[:, column]
    # Non-positive Monte Carlo estimates cannot appear on a log axis.
    axes[1].plot(
        kl_epochs,
        np.where(values > 0, values, np.nan),
        linewidth=1,
        label=f"{i} → {j}"
    )

axes[1].set(
    xlabel="Completed epoch",
    ylabel="KL divergence",
    yscale="log",
    title="Pairwise KL during training"
)
axes[1].legend(ncol=2, fontsize=8)

for ax in axes:
    ax.grid(alpha=0.2)

fig.savefig(folder / "figure7.png", dpi=300, bbox_inches="tight")
fig.savefig(folder / "figure7.pdf", bbox_inches="tight")
plt.show()

print("Saved Figure 7 in:", folder)
                    
                

                              
