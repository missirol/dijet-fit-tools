"""Unit tests for the trigger turn-on (dijetfit/turnon.py) and its use in the background fits,
the workspace formulas and the datacards."""
import json
import math
import subprocess
import sys

import numpy as np
import pytest

import synthetic as syn
from conftest import REPO, make_th1
from dijetfit import background as B
from dijetfit import combine as C
from dijetfit import turnon as T

TRUE = dict(plateau=0.9, mu=140.0, sigma=30.0)


def ab_of(mu, sigma, m0, scale):
    return math.sqrt(2) * (m0 - mu) / sigma, math.sqrt(2) * scale / sigma


def efficiency_hists(ROOT, rng, n_den=2.0e7, lo=100.0, hi=600.0, truth=TRUE, name="t"):
    """Denominator: a falling dijet4 spectrum (Poisson); numerator: binomial with the true
    efficiency (the synthetic trigger of tests/synthetic.py)."""
    edges = np.arange(lo, hi + 0.5, 1.0)
    shape = syn.bin_integrals(lambda m: syn.dijet4(m, 10.0, 13.0, 1.0), edges)
    den = rng.poisson(n_den * shape / shape.sum())
    num = rng.binomial(den, syn.trigger_efficiency(0.5 * (edges[:-1] + edges[1:]), truth))
    return (make_th1(ROOT, f"num_{name}", edges, num), make_th1(ROOT, f"den_{name}", edges, den))


def test_find_numerator():
    names = ["A_J1J2_mass", "APass_J1J2_mass", "B_J1J2_mass", "BPass_J1J2_mass", "AB_J1J2_mass"]
    assert T.find_numerator(names, "A_J1J2_mass", "Pass") == "APass_J1J2_mass"
    assert T.find_numerator(names, "B_J1J2_mass", "Pass") == "BPass_J1J2_mass"
    with pytest.raises(ValueError):
        T.find_numerator(names, "AB_J1J2_mass", "Pass")  # none
    with pytest.raises(ValueError):
        T.find_numerator(names + ["A_J1J2Pass_mass"], "A_J1J2_mass", "Pass")  # two


def test_shape_is_the_erf_turnon_and_agrees_with_the_formula(ROOT):
    """Phi(a + b (m - m0) / scale) = 0.5 (1 + erf((m - mu) / sigma)) (also the synthetic truth),
    in numpy and in the RooFit expression; mu_sigma inverts the mapping."""
    m0, scale = 315.0, 185.0
    a, b = ab_of(140.0, 30.0, m0, scale)
    ms = np.array([100.0, 130.0, 140.0, 200.0, 600.0])
    want = np.array([0.5 * (1 + math.erf((m - 140.0) / 30.0)) for m in ms])
    assert T.shape(ms, a, b, m0, scale) == pytest.approx(want, rel=1e-12)
    assert syn.trigger_efficiency(ms, TRUE) == pytest.approx(0.9 * want, rel=1e-12)
    assert T.mu_sigma(a, b, m0, scale) == pytest.approx((140.0, 30.0))
    x = ROOT.RooRealVar("x_t", "", 100, 600)
    args = [ROOT.RooRealVar(f"t{i}", "", v) for i, v in enumerate((a, b, m0, scale))]
    fv = ROOT.RooFormulaVar("fv_t", T.shape_expr("@0", "@1", "@2", "@3", "@4"), ROOT.RooArgList(x, *args))
    for m, w in zip(ms, want):
        x.setVal(m)
        assert fv.getVal() == pytest.approx(w, rel=1e-12)


def test_mu_sigma_errors():
    """Linear propagation of the covariance of (a, b) to (mu, sigma), against finite differences."""
    a, b, m0, scale = 1.6, 4.0, 133.0, 185.0
    cov = np.array([[0.02 ** 2, 0.0], [0.0, 0.4 ** 2]])
    mu, sg, emu, esg, rho = T.mu_sigma(a, b, m0, scale, cov)
    rng = np.random.default_rng(3)
    s = rng.multivariate_normal([a, b], cov * 1e-4, size=20000)
    ms = np.array([T.mu_sigma(x, y, m0, scale) for x, y in s])
    assert np.std(ms[:, 0]) * 100 == pytest.approx(emu, rel=0.03)
    assert np.std(ms[:, 1]) * 100 == pytest.approx(esg, rel=0.03)
    assert np.corrcoef(ms.T)[0, 1] == pytest.approx(rho, abs=0.02)


def test_nuisance_basis_reproduces_the_covariance():
    cov = np.array([[64.0, -50.0], [-50.0, 49.0]])
    Bm = np.asarray(T.nuisance_basis(cov))
    assert Bm @ Bm.T == pytest.approx(cov)
    with pytest.raises(ValueError):
        T.nuisance_basis([[1.0, 2.0], [2.0, 1.0]])  # not positive definite


def test_param_formulas_in_roofit(ROOT):
    """(a, b)(theta) of the workspace: the fit values at theta = 0, and the linear map with the
    basis columns (so unit Gaussian theta give the fitted covariance)."""
    cov = np.array([[0.0004, 0.0001], [0.0001, 0.16]])
    res = dict(params=dict(a=dict(value=1.6), b=dict(value=4.0)),
               nuisance_basis=T.nuisance_basis(cov).tolist())
    forms = T.param_formulas("CAT", res)
    t1, t2 = ROOT.RooRealVar("t1", "", 0, -7, 7), ROOT.RooRealVar("t2", "", 0, -7, 7)
    args = ROOT.RooArgList(t1, t2)
    fv = {k: ROOT.RooFormulaVar(forms[k][0], "", forms[k][1], args) for k in T.SHAPE_PARAMS}
    assert forms["a"][0] == "turnon_CAT_a" and forms["b"][0] == "turnon_CAT_b"
    assert fv["a"].getVal() == pytest.approx(1.6) and fv["b"].getVal() == pytest.approx(4.0)
    Bm = np.asarray(res["nuisance_basis"])
    t1.setVal(1.5)
    t2.setVal(-0.5)
    want = np.array([1.6, 4.0]) + Bm @ np.array([1.5, -0.5])
    assert [fv["a"].getVal(), fv["b"].getVal()] == pytest.approx(want.tolist())
    assert T.nuisance_names("CAT") == ["turnon_CAT_e1", "turnon_CAT_e2"]


def test_lnl_derivatives_against_finite_differences():
    rng = np.random.default_rng(4)
    u = np.linspace(-1, 1, 50)
    n = rng.integers(100, 1000, 50).astype(float)
    k = np.floor(n * 0.8 * T.phi_cdf(1.0 + 2.0 * u))
    th = np.array([0.85, 1.1, 1.9])
    lnl, g, H = T.lnl_derivatives(th, u, k, n)
    eps = 1e-6
    for i in range(3):
        d = np.zeros(3)
        d[i] = eps
        lp, gp, _ = T.lnl_derivatives(th + d, u, k, n)
        lm, gm, _ = T.lnl_derivatives(th - d, u, k, n)
        assert g[i] == pytest.approx((lp - lm) / (2 * eps), rel=1e-5, abs=1e-3)
        assert H[:, i] == pytest.approx((gp - gm) / (2 * eps), rel=1e-5, abs=1e-2)


def test_efficiency_fit_returns_the_truth(ROOT):
    rng = np.random.default_rng(1)
    num, den = efficiency_hists(ROOT, rng)
    r = T.fit_efficiency(ROOT, num, den, 120.0, 500.0, "fit1")
    assert r["ok"] and r["status"] == 0 and r["cov_status"] == 3 and not r["params_at_limit"]
    a_t, b_t = ab_of(TRUE["mu"], TRUE["sigma"], r["m0"], r["scale"])
    for k, v in dict(plateau=TRUE["plateau"], a=a_t, b=b_t).items():
        assert abs(r["params"][k]["value"] - v) < 4 * r["params"][k]["error"], (k, r["params"][k], v)
    for k in ("mu", "sigma"):
        d = r["derived"][k]
        assert abs(d["value"] - TRUE[k]) < 4 * d["error"], (k, d)
    # quoted at the reference mass where a and b are uncorrelated
    assert r["correlation_a_b"] == pytest.approx(0.0, abs=1e-9) and 120.0 <= r["m0"] <= 500.0
    assert r["scale"] == 190.0
    assert r["ndf"] == 380 - 3 and r["pvalue"] > 1e-4
    cov2 = np.asarray(r["cov_shape"])
    Bm = np.asarray(r["nuisance_basis"])
    assert Bm @ Bm.T == pytest.approx(cov2)
    assert r["params"]["a"]["error"] == pytest.approx(np.sqrt(cov2[0, 0]), rel=1e-9)
    # the fitted efficiency per bin, for the plot and the pulls: the same curve
    pv = [r["params"][k]["value"] for k in T.FIT_PARAMS]
    assert r["bins"]["fitted"][0] == pytest.approx(float(T.efficiency(120.5, *pv, r["m0"], r["scale"])))


def test_efficiency_fit_of_a_tail(ROOT):
    """Only the slow tail of a turn-on in the fit range (mu, sigma almost degenerate): the fit
    converges, with a positive-definite covariance."""
    truth = dict(plateau=0.91, mu=-200.0, sigma=250.0)
    num, den = efficiency_hists(ROOT, np.random.default_rng(5), n_den=1.0e6, truth=truth, name="tail")
    r = T.fit_efficiency(ROOT, num, den, 130.0, 500.0, "tail")
    assert r["ok"], (r["status"], r["params_at_limit"])
    assert np.all(np.linalg.eigvalsh(np.asarray(r["cov"])) > 0)


def test_a_falling_efficiency_fails(ROOT):
    """b <= 0 (a falling efficiency) is not a turn-on: the fit fails."""
    edges = np.arange(130.0, 500.5, 1.0)
    mc = 0.5 * (edges[:-1] + edges[1:])
    den = np.full(len(mc), 1.0e4)
    num = np.round(den * (0.9 - 0.3 * (mc - 130.0) / 370.0))
    r = T.fit_efficiency(ROOT, make_th1(ROOT, "num_f", edges, num), make_th1(ROOT, "den_f", edges, den),
                         130.0, 500.0, "falling")
    assert not r["ok"] and "b" in r["params_at_limit"]


def test_an_efficiency_at_its_maximum_fails(ROOT):
    """An efficiency of 1 (plateau at its upper limit) is not an acceptable fit."""
    edges = np.arange(130.0, 500.5, 1.0)
    den = np.full(len(edges) - 1, 1.0e4)
    r = T.fit_efficiency(ROOT, make_th1(ROOT, "num_one", edges, den), make_th1(ROOT, "den_one", edges, den),
                         130.0, 500.0, "one")
    assert not r["ok"] and "plateau" in r["params_at_limit"]


def test_turnon_fit_ok_criteria():
    """Each criterion of an acceptable turn-on fit on its own: status 0, covariance status 3, no
    parameter at a limit (plateau inside its bounds, b > 0)."""
    good = dict(status=0, cov_status=3, params_at_limit=[])
    assert T.fit_ok(good)
    assert not T.fit_ok(dict(good, status=1))
    assert not T.fit_ok(dict(good, cov_status=2))
    assert not T.fit_ok(dict(good, params_at_limit=["plateau"]))
    assert not T.fit_ok(dict(good, params_at_limit=["b"]))
    assert (T.PLATEAU_MIN, T.PLATEAU_MAX) == (1e-3, 1.0 - 1e-6)


def _turnon_inputs(ROOT, path, cats, data):
    """An inputs file as written by prepare_inputs.py --turnon-data: per category data_obs (data)
    and the turn-on histograms; cats = {name: (numerator, denominator)}, all arrays on 1 GeV
    bins 100-600."""
    edges = np.arange(100.0, 600.5, 1.0)
    f = ROOT.TFile(str(path), "RECREATE")
    for c, (num, den) in cats.items():
        d = f.mkdir(c)
        d.cd()
        for name, arr in (("data_obs", data), (T.HIST_NUM, num), (T.HIST_DEN, den)):
            h = make_th1(ROOT, f"{name}_{c}", edges, arr)
            h.SetName(name)
            h.Write()
    f.Close()


def test_a_failed_turnon_fit_fails_the_case(ROOT, tmp_path):
    """fit_turnon.py: a category whose fit fails (falling efficiency) or cannot be done (too few
    filled bins) makes the script stop with an error (the analysis case fails), after writing the
    outputs with the reason; fit_background.py refuses such a turn-on, and a turn-on fit range
    that starts above the background fit range."""
    rng = np.random.default_rng(11)
    mc = np.arange(100.0, 600.0) + 0.5
    den = rng.poisson(2.0e4 * np.exp(-(mc - 100.0) / 80.0)).astype(float)
    good = rng.binomial(den.astype(int), syn.trigger_efficiency(mc, TRUE)).astype(float)
    falling = np.round(den * np.clip(0.9 - 0.3 * (mc - 130.0) / 370.0, 0, 1))
    sparse = np.where(mc < 133.0, den, 0.0)
    _turnon_inputs(ROOT, tmp_path / "in.root", dict(good=(good, den), falling=(falling, den),
                                                     sparse=(sparse * 0.5, sparse)), data=den)
    cmd = [sys.executable, str(REPO / "scripts" / "fit_turnon.py"), str(tmp_path / "in.root"),
           "-o", str(tmp_path / "turnon"), "--xmin", "130", "--xmax", "500", "--formats", "png"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert p.returncode != 0 and "the analysis case fails" in p.stderr, p.stderr[-2000:]
    assert "falling" in p.stderr and "sparse" in p.stderr
    out = json.loads((tmp_path / "turnon" / "turnon_fits.json").read_text())
    cats = out["categories"]
    assert cats["good"]["ok"] and not cats["falling"]["ok"] and not cats["sparse"]["ok"]
    assert "fewer than 5 filled bins" in cats["sparse"]["error"]
    assert "FAIL" in (tmp_path / "turnon" / "turnon_summary.md").read_text()
    assert (tmp_path / "turnon" / "plots" / "turnon_good.png").exists()
    bkg = [sys.executable, str(REPO / "scripts" / "fit_background.py"), str(tmp_path / "in.root"),
           "-o", str(tmp_path / "bkg"), "--xmax", "500", "--functions", "dijet3", "--formats", "png"]
    p = subprocess.run(bkg + ["--xmin", "150", "--turnon", str(tmp_path / "turnon" / "turnon_fits.json")],
                       capture_output=True, text=True)
    assert p.returncode != 0 and "no acceptable turn-on fit" in p.stderr, p.stderr[-2000:]
    out["fit_range"] = [160.0, 500.0]  # starts above the background fit range
    (tmp_path / "late.json").write_text(json.dumps(out))
    p = subprocess.run(bkg + ["--xmin", "150", "--turnon", str(tmp_path / "late.json")],
                       capture_output=True, text=True)
    assert p.returncode != 0 and "starts above the lower edge" in p.stderr, p.stderr[-2000:]


def test_efficiency_fit_range_must_be_on_bin_edges(ROOT):
    num, den = efficiency_hists(ROOT, np.random.default_rng(2), n_den=1e5, name="edges")
    with pytest.raises(ValueError):
        T.fit_efficiency(ROOT, num, den, 120.5, 500.0, "bad")


def test_efficiency_errors():
    err = T.efficiency_errors([0, 50, 100, 0], [100, 100, 100, 0], [0.1, 0.5, 0.9, 0.5])
    assert err[0] == pytest.approx(np.sqrt(0.1 * 0.9 / 100))   # e = 0: fitted efficiency
    assert err[1] == pytest.approx(0.05)
    assert err[2] == pytest.approx(np.sqrt(0.9 * 0.1 / 100))   # e = 1: fitted efficiency
    assert err[3] == 0.0                                        # empty bin


def test_binomial_deviance_is_zero_at_the_saturated_model():
    k, n = np.array([10.0, 0.0, 30.0]), np.array([20.0, 5.0, 30.0])
    assert T.binomial_deviance(k, n, k / n) == pytest.approx(0.0, abs=1e-9)
    assert T.binomial_deviance(k, n, [0.4, 0.1, 0.9]) > 0


@pytest.mark.parametrize("func", ["dijet4", "modexp4"])
def test_background_fit_with_a_fixed_turnon(ROOT, fit_range, func):
    """Asimov data = dijet4 x turn-on: the fit with the turn-on (fixed at the truth) reproduces
    the data (chi2 ~ 0 for dijet4) and returns the dijet4 parameters; the turn-on parameters are
    stored with the fit and are not floating."""
    xmin, xmax = fit_range
    m0, scale = xmin, 0.5 * (xmax - xmin)
    a, b = ab_of(xmin - 10.0, 25.0, m0, scale)  # 0.65 at the lower edge
    turnon = dict(a=a, b=b, m0=m0, scale=scale)
    edges = np.arange(xmin, xmax + 0.5, 1.0)
    mc = 0.5 * (edges[:-1] + edges[1:])
    dens = syn.dijet4(mc, 10.0, 13.0, 1.0) * T.shape(mc, **turnon)
    h = make_th1(ROOT, f"asimov_ton_{func}", edges, 2.0e7 * dens / dens.sum())
    r = B.fit_function(ROOT, func, h, f"ton_{func}", turnon=turnon)
    assert r["turnon"] == turnon and r["status"] == 0 and r["cov_qual"] == 3
    assert r["ndf"] == len(mc) - r["npar"]  # the turn-on parameters are not floating
    if func == "dijet4":
        assert r["chi2"] < 1e-3
        p = [r["params_original"][f"p{k}"]["value"] for k in (1, 2, 3)]
        terms = np.array([10.0, -(13.0 + 2 * 1.0 * np.log(r["basis"]["m0"] / syn.SQRTS)), -1.0])
        assert p == pytest.approx(terms.tolist(), rel=1e-3, abs=1e-3)
    # without the turn-on the same data are described much worse
    r0 = B.fit_function(ROOT, func, h, f"noton_{func}")
    assert r0["chi2"] > 100 * max(r["chi2"], 1.0)


def test_with_turnon_formula_indices():
    f = B.with_turnon("exp(@1*@0)", 3)
    assert f.startswith("(0.5*(1.0+TMath::Erf((@3+@4*((@0-@5)/@6))*") and f.endswith(")))*exp(@1*@0)")


def test_datacard_with_gaussian_params():
    card = C.datacard_text("CAT_A", "w.root", gaussian_params=["turnon_CAT_A_e1", "turnon_CAT_A_e2"])
    lines = [ln.split() for ln in card.splitlines()]
    assert ["turnon_CAT_A_e1", "param", "0", "1"] in lines
    assert ["turnon_CAT_A_e2", "param", "0", "1"] in lines
