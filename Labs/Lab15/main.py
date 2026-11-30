import numpy as np
from scipy.special import digamma, gamma, polygamma

SEED = 42
N_SAMPLES = 5000


def newton(grad, hess, theta0, tol=1e-12, max_iter=100):
    theta = np.array(theta0, dtype=float)
    for _ in range(max_iter):
        step = np.linalg.solve(hess(theta), -grad(theta))
        theta += step
        if np.linalg.norm(step) < tol * (1.0 + np.linalg.norm(theta)):
            return theta, True
    return theta, False


def report(label, names, theta, converged, hess, extra=""):
    values = (
        ", ".join(f"{name} = {value:.6f}" for name, value in zip(names, theta)) + extra
    )
    is_max = bool(np.all(np.linalg.eigvalsh(hess(theta)) < 0))
    line = f"{label}: {values} | maximum: {'YES' if is_max else 'NO'}"
    if not converged:
        line += " | NOT CONVERGED"
    print(line)


def task6_weibull(rng):
    k_true, lam_true = 1.8, 2.5
    x = lam_true * rng.weibull(k_true, N_SAMPLES)
    n = x.size
    ln_x = np.log(x)
    sum_ln = ln_x.sum()

    def grad(theta):
        k, lam = theta
        u = (x / lam) ** k
        r = ln_x - np.log(lam)
        return np.array(
            [
                n / k - n * np.log(lam) + sum_ln - np.sum(u * r),
                -n * k / lam + k * u.sum() / lam,
            ]
        )

    def hess(theta):
        k, lam = theta
        u = (x / lam) ** k
        r = ln_x - np.log(lam)
        h_kk = -n / k**2 - np.sum(u * r**2)
        h_kl = -n / lam + u.sum() / lam + k * np.sum(u * r) / lam
        h_ll = n * k / lam**2 - k * (k + 1.0) * u.sum() / lam**2
        return np.array([[h_kk, h_kl], [h_kl, h_ll]])

    k0 = (x.std(ddof=1) / x.mean()) ** (-1.086)
    lam0 = x.mean() / gamma(1.0 + 1.0 / k0)
    theta, converged = newton(grad, hess, [k0, lam0])
    report("Task 6. Weibull(k, lambda)", ["k", "lambda"], theta, converged, hess)


def task7_gamma(rng):
    alpha_true, lam_true = 3.5, 2.0
    x = rng.gamma(alpha_true, 1.0 / lam_true, N_SAMPLES)
    n = x.size
    sum_x = x.sum()
    sum_ln = np.log(x).sum()

    def grad(theta):
        a, lam = theta
        return np.array(
            [
                n * np.log(lam) - n * digamma(a) + sum_ln,
                n * a / lam - sum_x,
            ]
        )

    def hess(theta):
        a, lam = theta
        return np.array(
            [
                [-n * polygamma(1, a), n / lam],
                [n / lam, -n * a / lam**2],
            ]
        )

    var = x.var(ddof=1)
    alpha0 = x.mean() ** 2 / var
    lam0 = x.mean() / var
    theta, converged = newton(grad, hess, [alpha0, lam0])
    report("Task 7. Gamma(alpha, lambda)", ["alpha", "lambda"], theta, converged, hess)


def task11_truncated_geometric(rng):
    theta_true, m_true = 0.7, 10
    ks = np.arange(1, m_true + 1)
    probs = (1.0 - theta_true) * theta_true ** (ks - 1) / (1.0 - theta_true**m_true)
    x = rng.choice(ks, size=N_SAMPLES, p=probs)
    n = x.size
    sum_x = x.sum()
    m = int(x.max())

    def grad(theta):
        t = theta[0]
        return np.array(
            [-n / (1.0 - t) + (sum_x - n) / t + n * m * t ** (m - 1) / (1.0 - t**m)]
        )

    def hess(theta):
        t = theta[0]
        tm = t**m
        extra = m * t ** (m - 2) * ((m - 1.0) + tm) / (1.0 - tm) ** 2
        return np.array([[-n / (1.0 - t) ** 2 - (sum_x - n) / t**2 + n * extra]])

    theta0 = float(np.clip(1.0 - 1.0 / x.mean(), 0.05, 0.95))
    theta, converged = newton(grad, hess, [theta0])
    report(
        "Task 11. Truncated geometric Geom_m(theta)",
        ["theta"],
        theta,
        converged,
        hess,
        extra=f", m = {m}",
    )


def task13_cubic_family(rng):
    q_true = 0.6
    ks = np.arange(1, 3001)
    logp = 3.0 * np.log(ks) + ks * np.log(q_true)
    probs = np.exp(logp - logp.max())
    probs /= probs.sum()
    x = rng.choice(ks, size=N_SAMPLES, p=probs)
    n = x.size
    mean_x = x.mean()
    sum_x = x.sum()

    def grad(theta):
        q = theta[0]
        d = 1.0 + 4.0 * q + q * q
        return np.array(
            [n * (-4.0 / (1.0 - q) - 1.0 / q - (4.0 + 2.0 * q) / d) + sum_x / q]
        )

    def hess(theta):
        q = theta[0]
        d = 1.0 + 4.0 * q + q * q
        return np.array(
            [
                [
                    n
                    * (
                        -4.0 / (1.0 - q) ** 2
                        + 1.0 / q**2
                        + (14.0 + 8.0 * q + 2.0 * q * q) / d**2
                    )
                    - sum_x / q**2
                ]
            ]
        )

    q0 = float(np.clip(1.0 - 1.0 / mean_x, 0.05, 0.95))
    theta, converged = newton(grad, hess, [q0])
    report("Task 13. P(X=k) = C(q) k^3 q^k", ["q"], theta, converged, hess)


def task14_zero_truncated_poisson(rng):
    lam_true = 2.0
    x = rng.poisson(lam_true, 4 * N_SAMPLES)
    x = x[x > 0][:N_SAMPLES]
    n = x.size
    mean_x = x.mean()
    sum_x = x.sum()

    def grad(theta):
        lam = theta[0]
        return np.array([sum_x / lam - n / (1.0 - np.exp(-lam))])

    def hess(theta):
        lam = theta[0]
        e = np.exp(-lam)
        return np.array([[-sum_x / lam**2 + n * e / (1.0 - e) ** 2]])

    lam0 = mean_x
    theta, converged = newton(grad, hess, [lam0])
    report("Task 14. Zero-truncated Poisson", ["lambda"], theta, converged, hess)


def task16_logistic(rng):
    mu_true, s_true = 1.5, 2.0
    x = rng.logistic(mu_true, s_true, N_SAMPLES)

    def grad(theta):
        mu, s = theta
        z = (x - mu) / s
        t = np.tanh(z / 2.0)
        return np.array([t.sum() / s, (z * t - 1.0).sum() / s])

    def hess(theta):
        mu, s = theta
        z = (x - mu) / s
        t = np.tanh(z / 2.0)
        dt = 0.5 * (1.0 - t**2)
        h_mm = -dt.sum() / s**2
        h_ms = -(t + z * dt).sum() / s**2
        h_ss = -(2.0 * z * t - 1.0 + z**2 * dt).sum() / s**2
        return np.array([[h_mm, h_ms], [h_ms, h_ss]])

    mu0 = x.mean()
    s0 = x.std(ddof=1) * np.sqrt(3.0) / np.pi
    theta, converged = newton(grad, hess, [mu0, s0])
    report("Task 16. Logistic(mu, s)", ["mu", "s"], theta, converged, hess)


def main():
    rng = np.random.default_rng(SEED)
    task6_weibull(rng)
    task7_gamma(rng)
    task11_truncated_geometric(rng)
    task13_cubic_family(rng)
    task14_zero_truncated_poisson(rng)
    task16_logistic(rng)


if __name__ == "__main__":
    main()
