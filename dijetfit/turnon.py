"""Trigger turn-on: fit of the online-filter efficiency and its use in the background model.

Some selections sculpt the m_jj spectrum at low mass, e.g. an online filter based on other
objects than those of the analysis. Its efficiency eps(m) = numerator / denominator is measured
per category from two histograms (events passing the filter among all events) and fitted with
an erf turn-on (function "erf"):

    eps(m) = plateau * 0.5 * (1 + erf((m - mu) / sigma)) = plateau * Phi(a + b u),
    u = (m - m0) / scale,   b = sqrt(2) scale / sigma,   a = sqrt(2) (m0 - mu) / sigma,

with Phi the standard normal cumulative distribution, scale the half-width of the efficiency fit
range and m0 a reference mass (constants): the fit uses the centre of the range, the result is
quoted at the m0 where a and b are uncorrelated (the same curve). The fit uses (plateau, a, b): (mu, sigma) are almost
degenerate when only the tail of the turn-on lies in the fit range (Minuit's covariance of
(mu, sigma) is then unreliable), while a and b are well-conditioned (a + b u is linear in them).
The fit is a binomial maximum-likelihood fit by Newton's method with the exact derivatives; its
covariance is the inverse of the exact Hessian. mu and sigma (with errors from the covariance)
are reported for reading.

The background model of the category then becomes

    turn-on(m) x f(m),   turn-on = Phi(a + b (m - m0) / scale)  (plateau 1),

where f is any of the background functions: the plateau is a constant factor, absorbed by the
background yield. In the background fits (and the F-tests) a and b are fixed to the values of
the efficiency fit. In the workspace they depend on two nuisance parameters per category,
theta_1 and theta_2 (the workspace variables turnon_CAT_e1 and turnon_CAT_e2; unit Gaussian
constraints in the datacards, uncorrelated across categories),
along the eigenvectors of the covariance of (a, b) from the efficiency fit (plateau profiled):

    (a, b) = (a0, b0) + sum_j sqrt(lambda_j) v_j theta_j,

so that theta = 0 is the efficiency fit and the Gaussian constraints reproduce its covariance.
"""
import math

import numpy as np

FUNCTIONS = ("erf",)  # efficiency functions (the same for every category of a case)
HIST_NUM = "turnon_numerator"    # names of the histograms in CAT/ of the prepared inputs
HIST_DEN = "turnon_denominator"
FIT_PARAMS = ("plateau", "a", "b")
SHAPE_PARAMS = ("a", "b")         # the parameters of the turn-on in the background model
CONSTANTS = ("m0", "scale")       # constants of the turn-on in the background model
# "plateau inside (0, 1)": a fitted plateau outside (PLATEAU_MIN, PLATEAU_MAX) is at a limit
PLATEAU_MIN, PLATEAU_MAX = 1e-3, 1.0 - 1e-6
# above the turn-on fit range the turn-on is extrapolated: a warning if its shape (eff / plateau)
# at the upper edge of that range is further than this from 1 (not on its plateau yet)
PLATEAU_TOLERANCE = 1e-3
MAX_ITER = 200                    # Newton iterations
EDM_TOLERANCE = 1e-9              # convergence: estimated distance to the maximum of ln L
START_A = (-2.0, 0.0, 2.0)        # further starting points if the first one does not converge
START_B = (0.5, 2.0, 5.0)
LNL_TOLERANCE = 0.01              # fits within this of the highest ln L are at the same maximum
NUISANCE_RANGE = 7.0              # range of the nuisance parameters theta_j in the workspace
_SQRT1_2 = 1.0 / math.sqrt(2.0)
_ERF = np.vectorize(math.erf)


def phi_cdf(z):
    return 0.5 * (1.0 + _ERF(np.asarray(z, float) * _SQRT1_2))


def phi_pdf(z):
    z = np.asarray(z, float)
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def shape_expr(var, a, b, m0, scale):
    """RooFit/TFormula expression of the turn-on shape (plateau 1); all arguments are
    expressions (e.g. '@0', '@5')."""
    return f"(0.5*(1.0+TMath::Erf(({a}+{b}*(({var}-{m0})/{scale}))*{_SQRT1_2!r})))"


def shape(m, a, b, m0, scale):
    """Turn-on shape (plateau 1), numpy."""
    return phi_cdf(a + b * (np.asarray(m, float) - m0) / scale)


def efficiency(m, plateau, a, b, m0, scale):
    return plateau * shape(m, a, b, m0, scale)


def mu_sigma(a, b, m0, scale, cov_ab=None):
    """(mu, sigma) of 0.5 (1 + erf((m - mu) / sigma)) for given (a, b); with cov_ab, also their
    errors and correlation (linear propagation)."""
    sigma = math.sqrt(2.0) * scale / b
    mu = m0 - a * scale / b
    if cov_ab is None:
        return mu, sigma
    J = np.array([[-scale / b, a * scale / b ** 2], [0.0, -math.sqrt(2.0) * scale / b ** 2]])
    C = J @ np.asarray(cov_ab, float) @ J.T
    return mu, sigma, math.sqrt(C[0, 0]), math.sqrt(C[1, 1]), C[0, 1] / math.sqrt(C[0, 0] * C[1, 1])


def nuisance_basis(cov2):
    """Columns sqrt(lambda_j) v_j of a 2x2 covariance: x = x0 + B theta with unit-Gaussian theta
    reproduces cov2 = B B^T."""
    cov2 = np.asarray(cov2, float)
    lam, V = np.linalg.eigh(0.5 * (cov2 + cov2.T))
    if lam[0] <= 0:
        raise ValueError(f"covariance not positive definite (eigenvalues {lam})")
    return V * np.sqrt(lam)


def nuisance_names(cat):
    return [f"turnon_{cat}_e{j}" for j in (1, 2)]


def param_names(cat):
    return {k: f"turnon_{cat}_{k}" for k in SHAPE_PARAMS + CONSTANTS}


def param_formulas(cat, result):
    """For build_workspace: {a|b: (name, expression of @0 = theta_1, @1 = theta_2)}."""
    x0 = [float(result["params"][k]["value"]) for k in SHAPE_PARAMS]
    B = np.asarray(result["nuisance_basis"], float)
    return {k: (param_names(cat)[k], f"{x0[i]!r}+({float(B[i, 0])!r})*@0+({float(B[i, 1])!r})*@1")
            for i, k in enumerate(SHAPE_PARAMS)}


def background_turnon(result):
    """The turn-on of the background fits: a, b (fixed) and the constants m0, scale."""
    return dict(a=float(result["params"]["a"]["value"]), b=float(result["params"]["b"]["value"]),
                m0=float(result["m0"]), scale=float(result["scale"]))


def start_values(m, eff, n, m0, scale):
    """Starting values (plateau, a, b) from the binned efficiency: plateau = the mean efficiency
    in the upper quarter of the range; a, b from where eff / plateau crosses 16%, 50% and 84%
    (a turn-on whose crossings are below the range starts as a slow rise)."""
    m, eff, n = (np.asarray(v, float) for v in (m, eff, n))
    ok = n > 0
    m, eff, n = m[ok], eff[ok], n[ok]
    top = m >= m[0] + 0.75 * (m[-1] - m[0])
    plateau = float(np.clip(np.average(eff[top], weights=n[top]), PLATEAU_MIN, PLATEAU_MAX))

    def crossing(level):
        r = eff / plateau
        idx = np.nonzero(r >= level)[0]
        if len(idx) and idx[0] > 0:
            i = idx[0]
            return float(m[i - 1] + (level - r[i - 1]) * (m[i] - m[i - 1]) / max(r[i] - r[i - 1], 1e-12))
        return None

    m16, m50, m84 = crossing(0.16), crossing(0.5), crossing(0.84)
    if m16 is not None and m84 is not None and m84 > m16:
        sigma = (m84 - m16) / math.sqrt(2.0)
        mu = m50 if m50 is not None else 0.5 * (m16 + m84)
        return plateau, math.sqrt(2.0) * (m0 - mu) / sigma, math.sqrt(2.0) * scale / sigma
    return plateau, 1.5, 1.0


def binomial_deviance(k, n, eff):
    """Likelihood-ratio chi2 of a binomial model (efficiency eff per bin) against the saturated
    model, summed over the bins with n > 0."""
    k, n, eff = (np.asarray(v, float) for v in (k, n, eff))
    ok = n > 0
    k, n, eff = k[ok], n[ok], np.clip(eff[ok], 1e-300, 1 - 1e-16)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(k > 0, k * np.log(k / (n * eff)), 0.0)
        b = np.where(n - k > 0, (n - k) * np.log((n - k) / (n * (1 - eff))), 0.0)
    return float(2.0 * (a + b).sum())


def lnl_derivatives(theta, u, k, n):
    """ln L of the binomial model eff = p Phi(a + b u), its gradient and Hessian in (p, a, b);
    ln L = -inf outside 0 < eff < 1."""
    p, a, b = theta
    z = a + b * u
    F, f = phi_cdf(z), phi_pdf(z)
    eff = p * F
    if p <= 0 or np.any(eff <= 0) or np.any(eff >= 1):
        return -np.inf, None, None
    lnl = float(np.sum(k * np.log(eff) + (n - k) * np.log1p(-eff)))
    g1 = k / eff - (n - k) / (1 - eff)                    # d lnL / d eff
    g2 = -k / eff ** 2 - (n - k) / (1 - eff) ** 2         # d2 lnL / d eff2
    J = np.column_stack([F, p * f, p * f * u])            # d eff / d theta
    grad = J.T @ g1
    H = (J * g2[:, None]).T @ J
    # second derivatives of eff: d2/dp da = f, d2/dp db = f u, d2/da2 = -p z f, d2/da db = -p z f u,
    # d2/db2 = -p z f u^2
    H2 = np.zeros((3, 3))
    H2[0, 1] = H2[1, 0] = np.sum(g1 * f)
    H2[0, 2] = H2[2, 0] = np.sum(g1 * f * u)
    H2[1, 1] = np.sum(g1 * -p * z * f)
    H2[1, 2] = H2[2, 1] = np.sum(g1 * -p * z * f * u)
    H2[2, 2] = np.sum(g1 * -p * z * f * u * u)
    return lnl, grad, H + H2


def newton(theta, u, k, n):
    """Maximise ln L from theta (Newton steps, damped Levenberg-Marquardt style when the Hessian
    is not negative definite, with step halving). Returns (theta, lnL, converged, covariance or
    None, iterations)."""
    theta = np.asarray(theta, float)
    lnl, g, H = lnl_derivatives(theta, u, k, n)
    if not np.isfinite(lnl):
        return theta, lnl, False, None, 0
    lam = 0.0
    for it in range(1, MAX_ITER + 1):
        A = -H + lam * np.diag(np.maximum(np.abs(np.diag(H)), 1e-12))
        try:
            np.linalg.cholesky(A)
        except np.linalg.LinAlgError:
            lam = max(10 * lam, 1e-3)
            continue
        step = np.linalg.solve(A, g)
        edm = 0.5 * float(g @ step)
        if lam == 0.0 and edm < EDM_TOLERANCE:
            break
        t = 1.0
        while t > 1e-10:
            new = theta + t * step
            lnl_new, g_new, H_new = lnl_derivatives(new, u, k, n)
            if np.isfinite(lnl_new) and lnl_new >= lnl - 1e-12:
                break
            t *= 0.5
        else:
            lam = max(10 * lam, 1e-3)
            continue
        theta, lnl, g, H = new, lnl_new, g_new, H_new
        lam = 0.1 * lam if lam > 1e-6 else 0.0
    else:
        return theta, lnl, False, None, MAX_ITER
    try:
        np.linalg.cholesky(-H)
        cov = np.linalg.inv(-H)
    except np.linalg.LinAlgError:
        return theta, lnl, False, None, it
    return theta, lnl, True, cov, it


def fit_efficiency(ROOT, num, den, xmin, xmax, tag, function="erf"):
    """Binomial maximum-likelihood fit of num/den in [xmin, xmax] with `function`. Returns a dict
    with the parameters (plateau, a, b; and the derived mu, sigma), the covariance, the fit
    quality and the per-bin values for the plot. The fit is acceptable (fit_ok) if it converged
    (status 0) with a positive-definite Hessian (covariance status 3, full and accurate), the
    plateau not at 0 or 1, and b > 0 (a rising turn-on)."""
    if function not in FUNCTIONS:
        raise ValueError(f"unknown turn-on function '{function}' (known: {', '.join(FUNCTIONS)})")
    ax = den.GetXaxis()
    b0, b1 = ax.FindFixBin(xmin + 1e-6), ax.FindFixBin(xmax - 1e-6)
    if abs(ax.GetBinLowEdge(b0) - xmin) > 1e-6 or abs(ax.GetBinUpEdge(b1) - xmax) > 1e-6:
        raise ValueError(f"the efficiency fit range [{xmin:g}, {xmax:g}] is not on bin edges of "
                         f"the histograms")
    bins = list(range(b0, b1 + 1))
    m = np.array([ax.GetBinCenter(i) for i in bins])
    lo = np.array([ax.GetBinLowEdge(i) for i in bins])
    hi = np.array([ax.GetBinUpEdge(i) for i in bins])
    k = np.array([num.GetBinContent(i) for i in bins])
    n = np.array([den.GetBinContent(i) for i in bins])
    if np.any(k > n + 1e-9) or np.any(k < 0):
        raise ValueError("numerator larger than denominator (or negative) in some bin")
    if np.sum(n > 0) < 5:
        raise ValueError("fewer than 5 filled bins in the efficiency fit range")
    m0, scale = 0.5 * (xmin + xmax), 0.5 * (xmax - xmin)
    ok = n > 0
    u = (m[ok] - m0) / scale
    with np.errstate(divide="ignore", invalid="ignore"):
        eff = np.where(n > 0, k / np.where(n > 0, n, 1.0), 0.0)
    start = start_values(m, eff, n, m0, scale)
    # from the estimate; if that does not converge, from a grid of starting points: the result
    # is the converged fit with the highest likelihood
    starts = [start] + [(start[0], a, b) for a in START_A for b in START_B]
    attempts = []
    for s in starts:
        th, lnl, conv, cov, its = newton(s, u, k[ok], n[ok])
        attempts.append(dict(start=list(map(float, s)), theta=th, lnl=lnl, converged=conv, cov=cov,
                             iterations=its))
        if conv and len(attempts) == 1:
            break
    finite = [a for a in attempts if np.isfinite(a["lnl"])]
    if not finite:
        raise RuntimeError("no valid starting point for the efficiency fit")
    best = max(a["lnl"] for a in finite)
    good = [a for a in finite if a["converged"] and a["lnl"] >= best - LNL_TOLERANCE]
    chosen = good[0] if good else max(finite, key=lambda a: a["lnl"])
    th, cov = np.array(chosen["theta"], float), chosen["cov"]
    status, cov_status = (0, 3) if chosen["converged"] else (1, 0)
    if cov is not None and cov[2, 2] > 0:
        # reference mass at which a and b are uncorrelated (the same curve: a' = a + c b,
        # m0' = m0 + c scale, c = -cov(a, b) / var(b)); typically near the lower edge, where the
        # turn-on is measured
        c = -cov[1, 2] / cov[2, 2]
        Jt = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, c], [0.0, 0.0, 1.0]])
        th = Jt @ th
        cov = Jt @ cov @ Jt.T
        m0 = m0 + c * scale
    errs = np.sqrt(np.diag(cov)) if cov is not None else np.full(3, float("nan"))
    params = {nm: dict(value=float(v), error=float(e)) for nm, v, e in zip(FIT_PARAMS, th, errs)}
    params_at_limit = []
    if not PLATEAU_MIN < th[0] < PLATEAU_MAX:
        params_at_limit.append("plateau")
    if th[2] <= 0:
        params_at_limit.append("b")
    fitted = efficiency(m, th[0], th[1], th[2], m0, scale)
    chi2 = binomial_deviance(k, n, fitted)
    ndf = int(np.sum(ok)) - 3
    pvalue = float(ROOT.TMath.Prob(chi2, ndf)) if ndf > 0 else 0.0
    out = dict(function=function, fit_range=[xmin, xmax], m0=m0, scale=scale,
               formula="plateau * Phi(a + b (m - m0) / scale)", status=status, cov_status=cov_status,
               params=params, cov=None if cov is None else cov.tolist(),
               params_at_limit=params_at_limit, chi2=chi2, ndf=ndf, pvalue=pvalue,
               lnl=float(chosen["lnl"]), start=dict(zip(FIT_PARAMS, chosen["start"])),
               iterations=chosen["iterations"], n_starts=len(attempts),
               bins=dict(lo=lo.tolist(), hi=hi.tolist(), numerator=k.tolist(), denominator=n.tolist(),
                         fitted=fitted.tolist()))
    out["ok"] = fit_ok(out)
    if cov is not None and th[2] > 0:
        cov2 = cov[1:, 1:]
        mu, sigma, emu, esigma, rho = mu_sigma(th[1], th[2], m0, scale, cov2)
        out["derived"] = dict(mu=dict(value=mu, error=emu), sigma=dict(value=sigma, error=esigma),
                              correlation_mu_sigma=rho)
        out["cov_shape"] = cov2.tolist()
        out["correlation_a_b"] = float(cov2[0, 1] / math.sqrt(cov2[0, 0] * cov2[1, 1]))
        if out["ok"]:
            out["nuisance_basis"] = nuisance_basis(cov2).tolist()
    return out


def fit_ok(result):
    return result["status"] == 0 and result["cov_status"] == 3 and not result["params_at_limit"]


def efficiency_errors(k, n, fitted):
    """Binomial error of the measured efficiency per bin, sqrt(e (1 - e) / n), with the measured
    e; with the fitted efficiency where the measured one is 0 or 1 (the error would vanish);
    0 for empty bins."""
    k, n, fitted = (np.asarray(v, float) for v in (k, n, fitted))
    out = np.zeros(len(n))
    ok = n > 0
    e = np.where(ok, k / np.where(ok, n, 1.0), 0.0)
    e = np.where((e <= 0) | (e >= 1), fitted, e)
    out[ok] = np.sqrt(np.clip(e[ok] * (1 - e[ok]), 0, None) / n[ok])
    return out


def find_numerator(names, denominator, tag):
    """The numerator histogram of `denominator`: the name containing `tag` that equals the
    denominator's name once the tag is removed (e.g. CATPassFilter_J1J2_mass for CAT_J1J2_mass
    with tag PassFilter). Exactly one such name must exist."""
    found = [nm for nm in names if tag in nm and nm.replace(tag, "", 1) == denominator]
    if len(found) != 1:
        raise ValueError(f"{len(found)} numerator histograms for {denominator} with tag {tag}"
                         + (f": {found}" if found else ""))
    return found[0]
