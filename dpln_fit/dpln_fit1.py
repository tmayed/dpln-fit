import jax
import jax.numpy as jnp
from jax.scipy.stats import norm
from jax.scipy.special import logsumexp
from jax.example_libraries import optimizers
import matplotlib.pyplot as plt
import numpy as np

# from dpln_fit import INPUT_DIR, OUTPUT_DIR

# ----------------------------
# Optimizer
# ----------------------------
opt_init, opt_update, get_params = optimizers.adam(1e-2)

# ----------------------------
# Main
# ----------------------------
def main():

    x = np.random.lognormal(mean=1.0, sigma=0.6, size=5000)

    result = fit_dpln(x)

    print("\nFitted parameters:")
    for k, v in result.items():
        print(f"{k}: {v}")

    plot_dpln_cdf(
        x, 
        result['mu'], 
        result['sigma'], 
        result['alpha'], 
        result['beta'], 
        output_path="dpln_cdf_plot.png"
    )

# ----------------------------
# Parameter unpacking
# ----------------------------
def unpack_params(params, x_mean):
    a, b, s = params

    alpha = 1.0 + 1e-3 + jnp.exp(a)   # alpha > 1
    beta = jnp.exp(b)                 # beta > 0
    sigma = jnp.exp(s)                # sigma > 0

    mu = jnp.log(
        x_mean * ((alpha - 1.0) * (alpha + beta)) / (alpha * beta)
    ) - 0.5 * sigma**2

    return mu, sigma, alpha, beta

# ----------------------------
# DPLN log-pdf
# ----------------------------
def dpln_logpdf(x, mu, sigma, alpha, beta):
    logx = jnp.log(x)
    z = (logx - mu) / sigma

    z_alpha = z - alpha * sigma
    z_beta = z + beta * sigma

    log_Phi_alpha = norm.logcdf(z_alpha)
    log_Phi_beta = norm.logcdf(-z_beta)

    # Optional mild clipping for extreme tails
    log_Phi_alpha = jnp.clip(log_Phi_alpha, -1e10, 0.0)
    log_Phi_beta  = jnp.clip(log_Phi_beta, -1e10, 0.0)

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

    return logsumexp(jnp.stack([term1, term2]), axis=0)


# ----------------------------
# Loss
# ----------------------------
def loss_fn(params, x, x_mean):
    mu, sigma, alpha, beta = unpack_params(params, x_mean)
    ll = jnp.sum(dpln_logpdf(x, mu, sigma, alpha, beta))
    return -ll


# JIT + grad together (best practice)
loss_and_grad = jax.jit(jax.value_and_grad(loss_fn))


# ----------------------------
# One optimization step
# ----------------------------
def step(i, opt_state, x, x_mean):
    params = get_params(opt_state)
    loss, grads = loss_and_grad(params, x, x_mean)
    opt_state = opt_update(i, grads, opt_state)
    return opt_state


# ----------------------------
# Full optimization loop (JAX compiled)
# ----------------------------
@jax.jit
def run_optimization(opt_state, x, x_mean, num_steps):

    def body(i, state):
        return step(i, state, x, x_mean)

    return jax.lax.fori_loop(0, num_steps, body, opt_state)


# ----------------------------
# Fit function
# ----------------------------
def fit_dpln(x, num_steps=1500):

    # Preprocess OUTSIDE JAX-traced code
    x = x[x > 0]
    x = jnp.asarray(x)

    x_mean = jnp.mean(x)

    # Better initialization from data
    logx = jnp.log(x)
    init_sigma = jnp.std(logx)

    init_params = jnp.array([
        0.0,                      # alpha
        0.0,                      # beta
        jnp.log(init_sigma + 1e-6)
    ])

    opt_state = opt_init(init_params)

    opt_state = run_optimization(opt_state, x, x_mean, num_steps)

    params = get_params(opt_state)
    mu, sigma, alpha, beta = unpack_params(params, x_mean)

    return {
        "params_raw": params,
        "mu": mu,
        "sigma": sigma,
        "alpha": alpha,
        "beta": beta
    }


def plot_dpln_cdf(x, mu, sigma, alpha, beta, output_path="dpln_cdf_plot.png"):

    # Ensure numpy array for plotting
    x = np.array(x)
    x = x[x > 0]

    # Empirical CDF
    x_sorted = np.sort(x)
    ecdf = np.arange(1, len(x_sorted) + 1) / len(x_sorted)

    # Model PDF → CDF (numerical approximation)
    logpdf_vals = np.array(dpln_logpdf(x_sorted, mu, sigma, alpha, beta))
    pdf_vals = np.exp(logpdf_vals)

    cdf_model = np.cumsum(pdf_vals)
    cdf_model = cdf_model / cdf_model[-1]

    # Means
    empirical_mean = np.mean(x_sorted)

    model_mean = float(
        jnp.exp(mu + 0.5 * sigma**2)
        * (alpha * beta)
        / ((alpha - 1.0) * (alpha + beta))
    )

    # Plot
    plt.figure()

    plt.plot(x_sorted, ecdf, label="Empirical CDF")
    plt.plot(x_sorted, cdf_model, linestyle='--', label="Fitted DPLN CDF")

    # Vertical lines
    plt.axvline(empirical_mean, linestyle='-', color='tab:green', label="Empirical Mean")
    plt.axvline(model_mean, linestyle='--', color='tab:red', label="Model Mean")

    plt.xscale('log')
    plt.xlabel("x")
    plt.ylabel("CDF")
    plt.title("Empirical vs Fitted DPLN CDF")
    plt.legend()

    # Save
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Plot saved to: {output_path}")

if __name__ == "__main__":
    main()