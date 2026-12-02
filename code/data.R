"""
Simulation study for function-on-scalar regression (FoSR) with Gaussian-process priors.

Model (same as your R `fosr` model, but Bayesian):

    y_i(t) = sum_j x_ij * beta_j(t) + e_i(t),      i = 1..27 plots, t = 1..300

Steps (your steps 1-5):
    1. X is fixed: the 27 x 14 design matrix from fuel_design_27plots.csv.
    2. e_i(t) ~ GP(0, sf2 * K) + white noise N(0, tau2)   (correlated over t)
    3. beta_j(t) ~ GP(m_j(t), s_j^2 * K)                  (prior)
    4. y = X beta(t) + e(t)
    5. pi(beta | y): exact Gaussian posterior (everything is Gaussian and linear),
       computed with an eigen-decomposition of K, so no MCMC is needed.

Noise level and kernel length-scale are calibrated from your real log-FRP curves
(frp_curves_27plots.csv) so the simulated curves look like your data.

Outputs (in ./sim_output/):
    simulated_vs_real_curves.png   real curves next to one simulated data set
    posterior_beta.png             true beta_j(t) vs posterior mean and 95% band
    coverage.csv / printout        frequentist check that the posterior is correct
    simulated_dataset.csv          one simulated data set, same layout as your FRP file
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from google.colab import files
from google.colab import drive
drive.mount("/content/drive")

DESIGN_CSV = "/content/drive/MyDrive/fuel_design_27plots.csv"
CURVES_CSV = "/content/drive/MyDrive/frp_curves_27plots.csv"
OUT = Path("sim_output")
OUT.mkdir(exist_ok=True)

SEED = 2026
N_REPS = 500             # repeated simulations for the coverage check
NUGGET_FRACTION = 0.01   # white-noise sd as a fraction of the total noise sd (your curves are pre-smoothed)
rng = np.random.default_rng(SEED)

# ====================== STEP 1: fixed X (and real curves) ====================
design = pd.read_csv(DESIGN_CSV)
curves = pd.read_csv(CURVES_CSV)
assert (design["plot"] == curves["plot"]).all(), "plots must be in the same order"

X = design.drop(columns="plot").to_numpy(float)          # 27 x 14 (incl. Intercept)
names = list(design.columns[1:])
Y_real = curves.drop(columns="plot").to_numpy(float)     # 27 x 300 (log FRP)
n, p = X.shape
T = Y_real.shape[1]
t = np.linspace(0, 1, T)                                  # time rescaled to [0, 1]
print(f"X: {n} plots x {p} columns, rank {np.linalg.matrix_rank(X)}; curves: {T} time points")


def se_kernel(t, lengthscale):
    """Squared-exponential correlation: smooth curves, like your smoothed log FRP."""
    d = t[:, None] - t[None, :]
    return np.exp(-0.5 * (d / lengthscale) ** 2)


# ---- Calibrate noise from the real data (pointwise OLS = fosr method="OLS") ----
B_ols = np.linalg.lstsq(X, Y_real, rcond=None)[0]          # 14 x 300
R = Y_real - X @ B_ols                                    # residual curves
df_resid = n - np.linalg.matrix_rank(X)
noise_var = (R ** 2).sum() / (df_resid * T)               # total e(t) variance
C_emp = (R.T @ R) / df_resid / noise_var                  # empirical correlation over t

grid = np.linspace(0.02, 1.5, 149)  # length-scale search on t in [0, 1]
lengthscale = grid[np.argmin([np.linalg.norm(C_emp - se_kernel(t, l)) for l in grid])]
tau2 = (NUGGET_FRACTION ** 2) * noise_var                 # white measurement noise
sf2 = noise_var - tau2                                    # smooth GP part of e(t)
print(f"noise sd = {np.sqrt(noise_var):.3f}, kernel length-scale = {lengthscale:.3f} "
      f"(= {lengthscale * (T - 1):.0f} time steps)")

# ---- Prior for beta_j(t) ---------------------------------------------------------
# Covariates have very different scales (PN sd ~ 48, binaries sd ~ 0.4), so the
# prior sd of beta_j is scaled by 1/sd(x_j): each covariate then contributes a
# similar amount of variation to X beta(t).
total_var = ((Y_real - Y_real.mean(0)) ** 2).mean()
signal_sd = np.sqrt(max(total_var - noise_var, 0.25 * total_var))
x_sd = X.std(axis=0)
s = np.where(x_sd > 0, signal_sd / (np.maximum(x_sd, 1e-12) * np.sqrt(p - 1)), signal_sd)
M0 = np.zeros((p, T))
M0[names.index("Intercept")] = Y_real.mean(axis=0)        # intercept centred on mean curve

# Eigen-decomposition of K: used for sampling and for the exact posterior.
K = se_kernel(t, lengthscale)
lam, U = np.linalg.eigh(K)
lam = np.clip(lam, 0, None)                                # remove tiny negative round-off
sqrtK = U * np.sqrt(lam)                                   # K = sqrtK @ sqrtK.T


# ================= STEPS 2-4: the simulator ===================================
def sample_beta(rng):
    """STEP 3: beta_j(t) ~ GP(m_j, s_j^2 K), returned as a p x T matrix."""
    return M0 + s[:, None] * (rng.standard_normal((p, T)) @ sqrtK.T)


def sample_noise(rng):
    """STEP 2: e_i(t) = smooth GP + white noise, returned as n x T."""
    smooth = np.sqrt(sf2) * (rng.standard_normal((n, T)) @ sqrtK.T)
    white = np.sqrt(tau2) * rng.standard_normal((n, T))
    return smooth + white


def simulate(rng):
    """STEP 4: y = X beta(t) + e(t). Returns (beta, Y)."""
    beta = sample_beta(rng)
    return beta, X @ beta + sample_noise(rng)


# ================= STEP 5: exact posterior pi(beta | y) =======================
def posterior(Y):
    """Exact Gaussian posterior of beta given Y (all hyper-parameters known).

    Rotating time with K's eigenvectors makes every eigen-component k independent:
        y*_k = X b*_k + e*_k,   e*_k ~ N(0, (sf2 lam_k + tau2) I),
        b*_k ~ N(m*_k, lam_k diag(s^2)),
    i.e. T small Bayesian linear regressions with p = 14 unknowns each.

    Returns
    -------
    mean : p x T posterior mean of beta_j(t)
    sd   : p x T pointwise posterior sd of beta_j(t)
    cov_star : T x p x p posterior covariances in the rotated basis (for sampling)
    """
    Ystar, Mstar = Y @ U, M0 @ U
    mean_star = np.empty((p, T))
    cov_star = np.empty((T, p, p))
    for k in range(T):
        A = lam[k] * np.diag(s ** 2)                        # prior covariance
        S = X @ A @ X.T + (sf2 * lam[k] + tau2) * np.eye(n)  # covariance of y*_k
        G = np.linalg.solve(S, X @ A).T                     # gain = A X' S^-1
        mean_star[:, k] = Mstar[:, k] + G @ (Ystar[:, k] - X @ Mstar[:, k])
        cov_star[k] = A - G @ X @ A
    mean = mean_star @ U.T
    var = np.einsum("tk,kjj->jt", U ** 2, cov_star)         # pointwise variances
    return mean, np.sqrt(np.clip(var, 0, None)), cov_star


def posterior_samples(mean, cov_star, n_draws, rng):
    """Draw curves beta^(m)(t) ~ pi(beta | y); shape n_draws x p x T."""
    L = np.linalg.cholesky(cov_star + 1e-12 * np.eye(p))     # T x p x p
    z = rng.standard_normal((n_draws, T, p))
    dev_star = np.einsum("kij,mkj->mik", L, z)               # n_draws x p x T (rotated)
    return mean[None] + dev_star @ U.T


# ====================== Run: one simulated data set ===========================
beta_true, Y_sim = simulate(rng)
post_mean, post_sd, cov_star = posterior(Y_sim)
draws = posterior_samples(post_mean, cov_star, 1000, rng)
beta_ols = np.linalg.lstsq(X, Y_sim, rcond=None)[0]

pd.DataFrame(Y_sim, columns=curves.columns[1:]).assign(plot=design["plot"]) \
  .set_index("plot").to_csv(OUT / "simulated_dataset.csv")

# Real vs simulated curves (realism check)
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
axes[0].plot(np.arange(1, T + 1), Y_real.T, lw=0.8)
axes[0].set(title="Real log-FRP curves (27 plots)", xlabel="t", ylabel="log FRP")
axes[1].plot(np.arange(1, T + 1), Y_sim.T, lw=0.8)
axes[1].set(title="One simulated data set (same X)", xlabel="t")
fig.tight_layout()
fig.savefig(OUT / "simulated_vs_real_curves.png", dpi=200)

# True beta vs posterior
ncols = 4
nrows = int(np.ceil(p / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.2 * nrows), squeeze=False)
tt = np.arange(1, T + 1)
for j, ax in enumerate(axes.flat):
    if j >= p:
        ax.set_visible(False)
        continue
    lo, hi = np.percentile(draws[:, j], [2.5, 97.5], axis=0)
    ax.fill_between(tt, lo, hi, color="tab:blue", alpha=0.25, label="95% posterior band")
    ax.plot(tt, post_mean[j], color="tab:blue", lw=1.5, label="posterior mean")
    ax.plot(tt, beta_ols[j], color="grey", lw=0.8, ls=":", label="OLS (fosr-type) estimate")
    ax.plot(tt, beta_true[j], color="black", lw=1.2, ls="--", label="true beta")
    ax.set_title(names[j], fontsize=10)
    ax.tick_params(labelsize=8)
axes[0, 0].legend(fontsize=7, loc="best")
fig.suptitle(r"True $\beta_j(t)$ vs posterior $\pi(\beta \mid y)$ for one simulated data set")
fig.tight_layout()
fig.savefig(OUT / "posterior_beta.png", dpi=200)

# ===================== Check: is the posterior correct? =======================
# If beta is drawn from the prior and the posterior is exact, the 95% pointwise
# bands must contain the true beta_j(t) 95% of the time (on average).
inside = np.zeros((N_REPS, p))
rmse_post = np.zeros((N_REPS, p))
rmse_ols = np.zeros((N_REPS, p))
for r in range(N_REPS):
    b, Y = simulate(rng)
    m, sd, _ = posterior(Y)
    inside[r] = (np.abs(b - m) <= 1.96 * sd).mean(axis=1)
    rmse_post[r] = np.sqrt(((m - b) ** 2).mean(axis=1))
    rmse_ols[r] = np.sqrt(((np.linalg.lstsq(X, Y, rcond=None)[0] - b) ** 2).mean(axis=1))

summary = pd.DataFrame({
    "coefficient": names,
    "prior_sd": s,
    "coverage_95": inside.mean(axis=0),
    "rmse_posterior_mean": rmse_post.mean(axis=0),
    "rmse_ols": rmse_ols.mean(axis=0),
})
summary.to_csv(OUT / "coverage.csv", index=False)
print("\nCoverage of 95% pointwise posterior bands over", N_REPS, "simulations:")
print(summary.round(4).to_string(index=False))
print(f"\nOverall coverage = {inside.mean():.3f} (should be close to 0.95)")
plt.show()



"""
Replicated deep-ensemble SBI study for your function-on-scalar regression (FoSR) model.

    y_i(t) = sum_j x_ij beta_j(t) + e_i(t),   27 plots, 14 coefficient functions, 300 times

Design (your professor's suggestion)
------------------------------------
Repeat the WHOLE experiment N_REPS times:
    new simulations -> train a new ensemble -> KL checks on N_TEST_OBS simulated
    observations and on your real data -> average over the test observations.
Then average those run-level results over the N_REPS runs (mean +/- sd), so every
number comes with its run-to-run variability. Optionally repeat for several
TRAIN_SIZES ("then do the same thing" for each size).

Changes from fosr_sbi_ensemble.py
---------------------------------
1. Simulator fitted at every time scale. Curves are described with a cosine basis
   (component k = k-th smooth cosine shape). For each component the noise variance
   and the signal variance are estimated from your real curves (OLS residuals),
   instead of assuming one very smooth kernel. Your real data then look like typical
   simulated data in size at every time scale (the printed variance ratios are ~1).
   The model is still Gaussian, so the exact posterior is still available.
2. Training fixes: DATALOADER = "regenerate" (fresh simulations every epoch, so the
   networks cannot memorise), NUM_EPOCHS = 60, and each network keeps the weights
   of its best validation epoch.

Parameters theta: beta_j(t) on the first N_COMPONENTS cosine shapes (14 x 3 = 42).
Data x: each curve on the first N_DATA_COMPONENTS shapes (27 x 10 = 270 numbers;
99.7% of the between-plot variation in your curves).

In Google Colab
---------------
    Runtime -> Change runtime type -> T4 GPU   (strongly recommended)
    !pip install sbi==0.27.0
    mount Drive or upload the two CSV files, set the paths below, run.
    Results are saved after EVERY run in OUT; if Colab disconnects, run the script
    again and it continues where it stopped.

Outputs in OUT: runs/*.npz (one per run), runs_summary.csv (one row per run),
summary_by_size.csv (mean and sd over runs), fig1..fig6 *.png
"""

!pip install sbi==0.27.0
# %% Settings
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch.optim import AdamW
from sbi.neural_nets.net_builders import build_nsf

from google.colab import drive
drive.mount("/content/drive")

DESIGN_CSV = "/content/drive/MyDrive/fuel_design_27plots.csv"
CURVES_CSV = "/content/drive/MyDrive/frp_curves_27plots.csv"
OUT = Path("sbi_replications")          # on Colab, a Drive folder is safer
(OUT / "runs").mkdir(parents=True, exist_ok=True)

# Replication design
N_REPS = 10                  # how many times the whole experiment is repeated
TRAIN_SIZES = [10_000]       # e.g. [2_000, 5_000, 10_000, 20_000] for a size study

# Simulator
N_COMPONENTS = 3             # cosine shapes per beta_j(t) in theta (14 x 3 = 42)
N_DATA_COMPONENTS = 10       # cosine shapes per curve in the data x (27 x 10 = 270)
MIN_SIGNAL_SHARE = 0.10      # lower bound for the signal share of each component

# Training (one ensemble per run)
DATALOADER = "regenerate"    # "regenerate": new (theta, x) every epoch, size = sims/epoch
                             # "resample": fixed theta, new noise; "fixed": fixed data
N_SIM_VAL = 5_000
N_NETWORKS = 3
BATCH_SIZE = 512
NUM_EPOCHS = 60
CHECK_EVERY = 10             # epochs between KL checks during training
LEARNING_RATE = 1e-3
LR_STEP, LR_GAMMA = 15, 0.9
HIDDEN_FEATURES = 64
NUM_TRANSFORMS = 5

# KL estimation
N_KL_SAMPLES = 3_000         # Monte Carlo samples per KL estimate
N_TEST_OBS = 30              # simulated observations per run for the final checks

SEED = 2026
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)


# %% The model: data, cosine basis, per-component variances, exact posterior
design = pd.read_csv(DESIGN_CSV)
curves = pd.read_csv(CURVES_CSV)
assert (design["plot"] == curves["plot"]).all(), "plots must be in the same order"
X = design.drop(columns="plot").to_numpy(float)                 # 27 x 14
names = list(design.columns[1:])
Y_real = curves.drop(columns="plot").to_numpy(float)            # 27 x 300
n, p = X.shape
T = Y_real.shape[1]
r, r_x = N_COMPONENTS, max(N_DATA_COMPONENTS, N_COMPONENTS)

# Orthonormal cosine basis: column k is the k-th smooth cosine shape over t = 1..T
k_idx, t_idx = np.arange(r_x), np.arange(T)
U_x = np.sqrt(2 / T) * np.cos(np.pi * k_idx[None, :] * (t_idx[:, None] + 0.5) / T)
U_x[:, 0] /= np.sqrt(2)
U_r = U_x[:, :r]

# Real curves in the basis, and per-component variances estimated from them
Y_star = Y_real @ U_x                                           # (n, r_x)
df_resid = n - np.linalg.matrix_rank(X)
resid = Y_star - X @ np.linalg.lstsq(X, Y_star, rcond=None)[0]
v_all = (resid ** 2).sum(axis=0) / df_resid                     # noise variance per component
total = Y_star.var(axis=0, ddof=1)                              # between-plot variance

# Prior of b*_kj (coefficient j on shape k): sd D_kj = g_k / sd(x_j), intercept g_k.
# g_k is chosen so that the average model variance of a plot equals the observed
# between-plot variance of that component (moment matching).
x_sd = X.std(axis=0)
inv_sd = np.where(x_sd > 0, 1 / np.maximum(x_sd, 1e-12), 1.0)
c_X = np.mean((X ** 2) @ (inv_sd ** 2))
signal = np.maximum(total - v_all, MIN_SIGNAL_SHARE * total)
g = np.sqrt(signal / c_X)
D_all = g[:, None] * inv_sd[None, :]                            # (r_x, p)
Mstar_all = np.zeros((r_x, p))
Mstar_all[:, names.index("Intercept")] = Y_star.mean(axis=0)    # centred on the mean curve
M0 = np.zeros((p, T))
M0[names.index("Intercept")] = Y_real.mean(axis=0)
D, Mstar, v = D_all[:r], Mstar_all[:r], v_all[:r]
dim_theta, dim_x = r * p, n * r_x

model_var = (X ** 2) @ (D_all ** 2).T + v_all                   # (n, r_x)
ratio = ((Y_star - X @ Mstar_all.T) ** 2 / model_var).mean(axis=0)
print("real / model variance per data component (about 1 = consistent):")
print("  " + "  ".join(f"k{k + 1}: {q:.2f}" for k, q in enumerate(ratio)))
print(f"theta: {dim_theta} numbers, data x: {dim_x} numbers")


def simulate_x(z, rng):
    """Data for standardised parameters z (N, r, p) -> x (N, n*r_x)."""
    nuisance = rng.standard_normal((len(z), r_x - r, p))       # shapes not inferred
    b = Mstar_all[None] + np.concatenate([z, nuisance], axis=1) * D_all[None]
    y = np.einsum("ij,Nkj->Nik", X, b)
    y = y + rng.standard_normal(y.shape) * np.sqrt(v_all)
    return y.reshape(len(z), -1)


def simulate(N, rng):
    z = rng.standard_normal((N, r, p))                          # prior: z ~ N(0, I)
    return z, simulate_x(z, rng)


def to_beta(z):
    """Parameters (N, r*p) -> coefficient curves beta (N, p, T)."""
    z = np.asarray(z).reshape(-1, r, p)
    return M0[None] + np.einsum("Nkj,tk->Njt", z * D[None], U_r)


# Exact posterior (block-diagonal over shapes; covariance does not depend on x)
post_cov = np.zeros((dim_theta, dim_theta))
gains = []
for k in range(r):
    A = X * D[k]
    C = np.linalg.inv(np.eye(p) + A.T @ A / v[k])
    post_cov[k * p:(k + 1) * p, k * p:(k + 1) * p] = C
    gains.append(C @ A.T / v[k])
post_chol = torch.linalg.cholesky(torch.tensor(post_cov, device=device))


def exact_mean(x):
    y = np.asarray(x).reshape(-1, n, r_x)[:, :, :r]
    resid_ = y - np.einsum("ij,kj->ik", X, Mstar)[None]
    return np.concatenate([resid_[:, :, k] @ gains[k].T for k in range(r)], axis=1)


def exact_dist(x):
    loc = torch.tensor(exact_mean(x), device=device)
    return torch.distributions.MultivariateNormal(loc, scale_tril=post_chol)


to_t = lambda a: torch.tensor(np.asarray(a).reshape(len(a), -1), dtype=torch.float32, device=device)
x_real_np = (Y_star).reshape(1, -1)
pair_idx = [(i, j) for i in range(N_NETWORKS) for j in range(i + 1, N_NETWORKS)]


@torch.no_grad()
def kl_at(estimators, x):
    """K[i, j] = KL(q_i || q_j) and KL(q_i || exact) at one observation x (torch, 1-D)."""
    cond = x.reshape(1, -1)
    exact = exact_dist(x.cpu().numpy().reshape(1, -1))
    K = np.zeros((N_NETWORKS, N_NETWORKS))
    K_exact = np.zeros(N_NETWORKS)
    for i, est_i in enumerate(estimators):
        s_i = est_i.sample((N_KL_SAMPLES,), condition=cond)
        lp_i = est_i.log_prob(s_i, condition=cond).squeeze(1)
        for j, est_j in enumerate(estimators):
            if j != i:
                K[i, j] = (lp_i - est_j.log_prob(s_i, condition=cond).squeeze(1)).mean().item()
        K_exact[i] = (lp_i.double() - exact.log_prob(s_i.squeeze(1).double())).mean().item()
    return K, K_exact


def max_pair(K):
    return max(K[i, j] for i, j in pair_idx)


# %% One run = new simulations + new ensemble + all KL checks
def run_once(size, rep):
    seed = SEED + 1000 * rep + size
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    z_tr, x_tr = simulate(size, rng)
    theta_train, x_train = to_t(z_tr), to_t(x_tr)
    z_val, x_val_np = simulate(N_SIM_VAL, rng)
    theta_val, x_val = to_t(z_val), to_t(x_val_np)
    with torch.no_grad():
        exact_val_loss = -exact_dist(x_val_np).log_prob(theta_val.double()).mean().item()
    _, x_check_np = simulate(1, rng)
    x_check = to_t(x_check_np)[0]

    estimators, optimizers, schedulers = [], [], []
    for i in range(N_NETWORKS):
        torch.manual_seed(seed + 100 * i)                       # members differ by init
        est = build_nsf(batch_x=theta_train, batch_y=x_train,
                        hidden_features=HIDDEN_FEATURES, num_transforms=NUM_TRANSFORMS).to(device)
        opt = AdamW(est.parameters(), lr=LEARNING_RATE)
        estimators.append(est)
        optimizers.append(opt)
        schedulers.append(torch.optim.lr_scheduler.StepLR(opt, step_size=LR_STEP, gamma=LR_GAMMA))

    val_hist = np.zeros((N_NETWORKS, NUM_EPOCHS))
    best_val = np.full(N_NETWORKS, np.inf)
    best_state = [None] * N_NETWORKS
    best_epoch = np.zeros(N_NETWORKS, dtype=int)
    kl_epochs, kl_pair_hist, kl_exact_hist = [], [], []

    for epoch in range(NUM_EPOCHS):
        if epoch > 0 and DATALOADER == "regenerate":
            z_tr, x_tr = simulate(size, rng)
            theta_train, x_train = to_t(z_tr), to_t(x_tr)
        elif epoch > 0 and DATALOADER == "resample":
            x_train = to_t(simulate_x(z_tr, rng))

        for est in estimators:
            est.train()
        perm = torch.randperm(size, device=device)
        for start in range(0, size, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            for est, opt in zip(estimators, optimizers):    # same batch for every member
                loss = est.loss(theta_train[idx], x_train[idx]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

        for est in estimators:
            est.eval()
        with torch.no_grad():
            for i, est in enumerate(estimators):
                val_hist[i, epoch] = np.mean([
                    est.loss(theta_val[a:a + 4096], x_val[a:a + 4096]).mean().item()
                    for a in range(0, N_SIM_VAL, 4096)])
                if val_hist[i, epoch] < best_val[i]:            # keep the best epoch
                    best_val[i] = val_hist[i, epoch]
                    best_epoch[i] = epoch + 1
                    best_state[i] = copy.deepcopy(est.state_dict())
        for sch in schedulers:
            sch.step()

        if (epoch + 1) % CHECK_EVERY == 0 or epoch == NUM_EPOCHS - 1:
            K, K_exact = kl_at(estimators, x_check)
            kl_epochs.append(epoch + 1)
            kl_pair_hist.append([K[i, j] for i, j in pair_idx])
            kl_exact_hist.append(K_exact)
            print(f"    epoch {epoch + 1:3d}  val gap {val_hist[:, epoch].mean() - exact_val_loss:.3f}"
                  f"  max pairwise KL {max_pair(K):.3f}  KL to exact {K_exact.round(3)}"
                  f"  [{time.perf_counter() - t0:.0f}s]")

    for est, state in zip(estimators, best_state):               # restore best epochs
        est.load_state_dict(state)

    # Final checks: many simulated observations + your real data
    _, x_test_np = simulate(N_TEST_OBS, rng)
    x_test = to_t(x_test_np)
    test_K = np.zeros((N_TEST_OBS, N_NETWORKS, N_NETWORKS))
    test_K_exact = np.zeros((N_TEST_OBS, N_NETWORKS))
    for m in range(N_TEST_OBS):
        test_K[m], test_K_exact[m] = kl_at(estimators, x_test[m])
    x_real = to_t(x_real_np)
    real_K, real_K_exact = kl_at(estimators, x_real[0])

    with torch.no_grad():                                        # real-data beta(t) per network
        real_beta_mean = np.stack([
            to_beta(est.sample((2000,), condition=x_real).squeeze(1).cpu().numpy()).mean(0)
            for est in estimators])                              # (N_NETWORKS, p, T)

    test_max = np.array([max_pair(K) for K in test_K])
    real_max = max_pair(real_K)
    result = dict(
        size=size, rep=rep, seconds=time.perf_counter() - t0,
        exact_val_loss=exact_val_loss, best_val_gap=float(best_val.mean() - exact_val_loss),
        mean_best_epoch=float(best_epoch.mean()),
        test_mean_pairwise_KL=float(np.mean([[K[i, j] for i, j in pair_idx] for K in test_K])),
        test_max_pairwise_KL=float(test_max.mean()),
        test_mean_KL_to_exact=float(test_K_exact.mean()),
        test_max_KL_to_exact=float(test_K_exact.max(axis=1).mean()),
        real_max_pairwise_KL=float(real_max),
        real_max_KL_to_exact=float(real_K_exact.max()),
        delta=float(real_max - np.median(test_max)),
        real_percentile=float((test_max < real_max).mean() * 100),
    )
    np.savez(OUT / "runs" / f"size{size}_rep{rep:02d}.npz",
             val_hist=val_hist,
             kl_epochs=np.array(kl_epochs), kl_pair_hist=np.array(kl_pair_hist),
             kl_exact_hist=np.array(kl_exact_hist), test_K=test_K, test_K_exact=test_K_exact,
             real_K=real_K, real_K_exact=real_K_exact, real_beta_mean=real_beta_mean,
             **{key: value for key, value in result.items()})
    return result


# %% Run all replications (skips runs that are already saved)
summary_path = OUT / "runs_summary.csv"
done = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
for size in TRAIN_SIZES:
    for rep in range(N_REPS):
        if len(done) and ((done["size"] == size) & (done["rep"] == rep)).any():
            print(f"size {size}, run {rep + 1}: already done, skipped")
            continue
        print(f"size {size:,}, run {rep + 1}/{N_REPS}")
        result = run_once(size, rep)
        done = pd.concat([done, pd.DataFrame([result])], ignore_index=True)
        done.to_csv(summary_path, index=False)                   # saved after every run
        print(f"  -> test KL pairwise {result['test_mean_pairwise_KL']:.3f}, "
              f"to exact {result['test_mean_KL_to_exact']:.3f}, real max pairwise "
              f"{result['real_max_pairwise_KL']:.3f} (Delta {result['delta']:+.3f}), "
              f"{result['seconds'] / 60:.1f} min")


# %% Average over the runs: mean and sd for each training size
done = pd.read_csv(summary_path)
done = done[done["size"].isin(TRAIN_SIZES)]
metrics = ["best_val_gap", "test_mean_pairwise_KL", "test_mean_KL_to_exact",
           "test_max_pairwise_KL", "test_max_KL_to_exact", "real_max_pairwise_KL",
           "delta", "real_percentile", "mean_best_epoch"]
by_size = done.groupby("size")[metrics].agg(["mean", "std", "count"])
by_size.to_csv(OUT / "summary_by_size.csv")
pd.set_option("display.width", 200)
print("\nAveraged over runs (mean, sd, number of runs):")
print(by_size.round(4).T.to_string())

runs = {s: [np.load(f) for f in sorted((OUT / "runs").glob(f"size{s}_rep*.npz"))]
        for s in TRAIN_SIZES}
size_colors = dict(zip(TRAIN_SIZES, plt.cm.plasma(np.linspace(0.1, 0.8, len(TRAIN_SIZES)))))


def band(ax, x, arrays, color, label):
    """Mean line with a +/- 1 sd band over runs."""
    a = np.array(arrays)
    m, s = a.mean(0), a.std(0)
    ax.plot(x, m, color=color, lw=1.8, label=label)
    ax.fill_between(x, np.maximum(m - s, 1e-6), m + s, color=color, alpha=0.2)


# %% Figure 1: validation loss gap to the exact posterior (mean +/- sd over runs)
fig, ax = plt.subplots(figsize=(7.5, 4.5))
for s, rl in runs.items():
    gaps = [r_["val_hist"].mean(0) - r_["exact_val_loss"] for r_ in rl]
    band(ax, np.arange(1, NUM_EPOCHS + 1), gaps, size_colors[s], f"{s:,} sims")
ax.set(yscale="log", xlabel="Epoch", ylabel="validation loss - exact posterior loss",
       title=f"Training: gap to the best possible loss (mean ± sd over {N_REPS} runs)")
ax.legend(title="Training size")
ax.grid(alpha=0.2, which="both")
fig.tight_layout()
fig.savefig(OUT / "fig1_val_gap.png", dpi=200)
plt.show()


# %% Figure 2: KL during training (mean +/- sd over runs)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
for s, rl in runs.items():
    ep = rl[0]["kl_epochs"]
    band(axes[0], ep, [r_["kl_pair_hist"].mean(1) for r_ in rl], size_colors[s], f"{s:,}")
    band(axes[1], ep, [r_["kl_exact_hist"].mean(1) for r_ in rl], size_colors[s], f"{s:,}")
axes[0].set(title="Mean pairwise KL between members", xlabel="Epoch",
            ylabel="KL divergence", yscale="log")
axes[1].set(title="Mean KL of a member to the exact posterior", xlabel="Epoch")
for ax in axes:
    ax.legend(title="Training size", fontsize=8)
    ax.grid(alpha=0.2, which="both")
fig.suptitle(f"KL during training, mean ± sd over {N_REPS} runs")
fig.tight_layout()
fig.savefig(OUT / "fig2_kl_training.png", dpi=200)
plt.show()


# %% Figure 3: ensemble disagreement vs true error, every test observation of every run
fig, ax = plt.subplots(figsize=(6.5, 5.5))
for s, rl in runs.items():
    xs = np.concatenate([[max_pair(K) for K in r_["test_K"]] for r_ in rl])
    ys = np.concatenate([r_["test_K_exact"].max(1) for r_ in rl])
    ax.scatter(xs, ys, s=10, alpha=0.5, color=size_colors[s], label=f"simulated, {s:,} sims")
    ax.scatter([max_pair(r_["real_K"]) for r_ in rl], [r_["real_K_exact"].max() for r_ in rl],
               s=110, marker="*", color=size_colors[s], edgecolor="black", zorder=5,
               label=f"real data (one star per run), {s:,}")
lo, hi = ax.get_xlim()[0], max(ax.get_xlim()[1], ax.get_ylim()[1])
lo = min(lo, ax.get_ylim()[0])
ax.plot([lo, hi], [lo, hi], color="grey", ls="--", lw=1, label="y = x")
ax.set(xscale="log", yscale="log", xlabel="max pairwise KL in the ensemble",
       ylabel="max KL of a member to the exact posterior",
       title="Does ensemble disagreement track the true error?")
ax.legend(fontsize=7)
ax.grid(alpha=0.2, which="both")
fig.tight_layout()
fig.savefig(OUT / "fig3_kl_vs_exact.png", dpi=200)
plt.show()


# %% Figure 4: misspecification test in every run
fig, ax = plt.subplots(figsize=(max(6, 0.6 * N_REPS * len(TRAIN_SIZES) + 2), 4.5))
pos, labels = 0, []
for s, rl in runs.items():
    for k_run, r_ in enumerate(rl):
        sim = [max_pair(K) for K in r_["test_K"]]
        ax.boxplot(sim, positions=[pos], widths=0.6, showfliers=False,
                   medianprops={"color": size_colors[s]})
        ax.scatter(pos, max_pair(r_["real_K"]), marker="*", s=140, color="tab:orange",
                   edgecolor="black", zorder=5)
        labels.append(f"{k_run + 1}" if len(TRAIN_SIZES) == 1 else f"{s // 1000}k-{k_run + 1}")
        pos += 1
ax.set_xticks(range(pos), labels, fontsize=8)
ax.scatter([], [], marker="*", s=140, color="tab:orange", edgecolor="black", label="real data")
ax.set(yscale="log", xlabel="run", ylabel="max pairwise KL",
       title="Misspecification test per run\nreal data (star) vs simulated observations (box)")
ax.legend()
ax.grid(alpha=0.2, which="both")
fig.tight_layout()
fig.savefig(OUT / "fig4_misspecification.png", dpi=200)
plt.show()


# %% Figure 5: final KL vs training size (only for a size study)
if len(TRAIN_SIZES) > 1:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for col, label, c in [("test_mean_pairwise_KL", "mean pairwise KL", "tab:blue"),
                          ("test_mean_KL_to_exact", "mean KL to exact", "tab:red"),
                          ("real_max_pairwise_KL", "real data, max pairwise KL", "tab:orange")]:
        ax.errorbar(by_size.index, by_size[(col, "mean")], yerr=by_size[(col, "std")],
                    marker="o", capsize=4, color=c, label=label)
    ax.set(xscale="log", yscale="log", xlabel="training size", ylabel="KL divergence",
           title=f"Final KL vs training size (mean ± sd over {N_REPS} runs)")
    ax.legend()
    ax.grid(alpha=0.2, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "fig5_kl_vs_size.png", dpi=200)
    plt.show()


# %% Figure 6: posterior of beta_j(t) for your real data: exact vs every network of every run
exact_beta = to_beta(exact_dist(x_real_np).sample((4000,)).squeeze(1).cpu().numpy())
tt = np.arange(1, T + 1)
s_last = TRAIN_SIZES[-1]
ncols = 4
nrows = int(np.ceil(p / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.2 * nrows), squeeze=False)
for j, ax in enumerate(axes.flat):
    if j >= p:
        ax.set_visible(False)
        continue
    lo_, hi_ = np.percentile(exact_beta[:, j], [2.5, 97.5], axis=0)
    ax.fill_between(tt, lo_, hi_, color="grey", alpha=0.3, label="exact 95% band")
    for k_run, r_ in enumerate(runs[s_last]):
        for i in range(N_NETWORKS):
            ax.plot(tt, r_["real_beta_mean"][i, j], color="tab:blue", lw=0.6, alpha=0.5,
                    label="network means (all runs)" if (k_run == 0 and i == 0) else None)
    ax.plot(tt, exact_beta[:, j].mean(0), color="black", lw=1.6, label="exact mean")
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_title(names[j], fontsize=10)
    ax.tick_params(labelsize=8)
axes[0, 0].legend(fontsize=7)
fig.suptitle(rf"Real data: posterior mean of $\beta_j(t)$ from every network of every run "
             f"({s_last:,} sims) vs exact")
fig.tight_layout()
fig.savefig(OUT / "fig6_real_posteriors.png", dpi=200)
plt.show()
print("All outputs saved in", OUT.resolve())
                              
