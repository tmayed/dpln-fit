import jax
import jax.numpy as jnp
from jax.scipy.stats import norm
from jax.scipy.special import logsumexp
from jax.example_libraries import optimizers
import numpy as np

from dpln_fit import INPUT_DIR, OUTPUT_DIR

opt_init, opt_update, get_params = optimizers.adam(1e-2)

# ----------------------------
# Main
# ----------------------------
def main():

    # Synthetic data (replace with your real data)
    x = np.random.lognormal(mean=1.0, sigma=0.6, size=5000)

    result = fit_dpln(x, num_steps=1500)

    print("\nFitted parameters:")
    for k, v in result.items():
        print(f"{k}: {v}")

# ----------------------------
# Fit function
# ----------------------------
def fit_dpln(x, num_steps=1500):

    x = jnp.asarray(x)
    x = x[x > 0]  # ensure positivity
    x_mean = jnp.mean(x)

    # Initial guess (important!)
    init_params = jnp.array([
        0.0,   # alpha ~ 2
        0.0,   # beta ~ 1
        -1.0   # sigma ~ 0.37
    ])

    opt_state = opt_init(init_params)

    for i in range(num_steps):
        opt_state = step(i, opt_state, x, x_mean)

    params = get_params(opt_state)
    mu, sigma, alpha, beta = unpack_params(params, x_mean)

    return {
        "params_raw": params,
        "mu": mu,
        "sigma": sigma,
        "alpha": alpha,
        "beta": beta
    }

# ----------------------------
# Optimizer setup
# ----------------------------

@jax.jit
def step(i, opt_state, x, x_mean):
    params = get_params(opt_state)
    grads = jax.grad(loss_fn)(params, x, x_mean)
    return opt_update(i, grads, opt_state)

# ----------------------------
# Loss function with regularization
# ----------------------------
def loss_fn(params, x, x_mean):

    mu, sigma, alpha, beta = unpack_params(params, x_mean)

    # log-likelihood
    ll = jnp.sum(dpln_logpdf(x, mu, sigma, alpha, beta))

    # Regularization: keep alpha away from 1
    penalty_alpha = 1e-3 * (1.0 / (alpha - 1.0))

    return -ll + penalty_alpha

# ----------------------------
# Parameter unpacking
# ----------------------------
def unpack_params(params, x_mean):
    a, b, s = params

    # Enforce constraints
    alpha = 1.0 + 1e-3 + jnp.exp(a)   # alpha > 1 (buffered)
    beta = jnp.exp(b)                 # beta > 0
    sigma = jnp.exp(s)                # sigma > 0

    # Solve for mu using mean constraint
    mu = jnp.log(
        x_mean * ((alpha - 1.0) * (alpha + beta)) / (alpha * beta)
    ) - 0.5 * sigma**2

    return mu, sigma, alpha, beta


# ----------------------------
# Exact DPLN log-pdf
# ----------------------------
def dpln_logpdf(x, mu, sigma, alpha, beta):
    logx = jnp.log(x)

    # Standardized terms
    z = (logx - mu) / sigma

    # Terms for Gaussian CDFs
    z_alpha = z - alpha * sigma
    z_beta = z + beta * sigma

    # log Φ terms (stable via logcdf)
    log_Phi_alpha = norm.logcdf(z_alpha)
    log_Phi_beta = norm.logcdf(-z_beta)

    # Core components
    term1 = (
        jnp.log(alpha)
        - logx
        + alpha * mu
        + 0.5 * (alpha * sigma) ** 2
        - alpha * logx
        + log_Phi_alpha
    )

    term2 = (
        jnp.log(beta)
        - logx
        - beta * mu
        + 0.5 * (beta * sigma) ** 2
        + beta * logx
        + log_Phi_beta
    )

    # Combine safely
    log_pdf = logsumexp(jnp.stack([term1, term2]), axis=0)

    return log_pdf

# ----------------------------
# Example usage
# ----------------------------
if __name__ == "__main__":
    main()