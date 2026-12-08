"""End-to-end closure tests on synthetic inputs with a known truth (tests/synthetic.py).

* Main test: the complete workflow (run_all.sh) runs with the configured fit range (pytest
  --fit-xmin/--fit-xmax, default 150-600 GeV) on a background without turn-on; the range must
  stay as configured, and every step must give back the truth.
* Scan test: a background with a turn-on just above the configured lower edge; the background
  step with --scan must raise the lower edge past the turn-on.
* Trigger test: data sculpted by an online filter whose efficiency is measured separately; the
  workflow with TURNON_DATA must model the turn-on (efficiency fit, background x turn-on,
  nuisance parameters in the workspace and datacards).

The workflow runs once per test module (a few minutes); select or skip these tests with
`pytest -m closure` / `pytest -m "not closure"`. Pass `--basetemp DIR` to keep the outputs.
"""
import json
import math
import os
import re
import subprocess
import sys

import numpy as np
import pytest

import synthetic as syn
from conftest import REPO, run_all_config
from dijetfit import background as B
from dijetfit import interp
from dijetfit import combine as C
from dijetfit.histtools import window_hist

pytestmark = pytest.mark.closure
MAX_PULL = 4.0


@pytest.fixture(scope="module")
def run(tmp_path_factory, fit_range):
    base = tmp_path_factory.mktemp("closure")
    truth = syn.generate(base / "inputs", seed=12345)
    out = base / "output"
    env = dict(os.environ, OUT=str(out), **syn.workflow_config(*fit_range))
    proc = subprocess.run([str(REPO / "run_all.sh"), truth["files"]["data"], *truth["files"]["signal"]],
                          env=env, capture_output=True, text=True, cwd=base)
    (base / "run_all.log").write_text(proc.stdout + proc.stderr)
    assert proc.returncode == 0, f"run_all.sh failed, see {base / 'run_all.log'}"
    load = lambda p: json.loads((out / p).read_text())  # noqa: E731
    return dict(base=base, out=out, truth=truth, fit_range=fit_range, bkg=load("background/background_fits.json"),
                sig=load("signal/signal_fits.json"), param=load("signal_param/signal_parametrisation.json"),
                ws=load("workspace/dijet_workspace.json"))


def cat_name(cat):
    return syn.CATEGORY_PREFIX + cat


DEFAULTS = run_all_config()  # the defaults of run_all.sh, for the scripts called directly


def natural_spline(xs, ys, x):
    """Natural cubic spline through (xs, ys) at x in [xs[0], xs[-1]], written independently of
    dijetfit.interp: second derivatives from the tridiagonal system, zero at both ends."""
    n = len(xs)
    h = np.diff(xs)
    M = np.zeros(n)
    if n > 2:
        A = np.zeros((n - 2, n - 2))
        r = np.zeros(n - 2)
        for i in range(1, n - 1):
            A[i - 1, i - 1] = 2 * (h[i - 1] + h[i])
            if i > 1:
                A[i - 1, i - 2] = h[i - 1]
            if i < n - 2:
                A[i - 1, i] = h[i]
            r[i - 1] = 6 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1])
        M[1:-1] = np.linalg.solve(A, r)
    i = min(int(np.searchsorted(xs, x, side="right")) - 1, n - 2)
    t0, t1 = xs[i + 1] - x, x - xs[i]
    return (M[i] * t0 ** 3 / (6 * h[i]) + M[i + 1] * t1 ** 3 / (6 * h[i])
            + (ys[i] / h[i] - M[i] * h[i] / 6) * t0 + (ys[i + 1] / h[i] - M[i + 1] * h[i] / 6) * t1)


def expected_masses(fit_range, min_distance=None):
    """Signal masses the workflow should use: those at least min_distance (default: MIN_DISTANCE
    of run_all.sh) inside both edges of the fit range."""
    min_distance = float(DEFAULTS["MIN_DISTANCE"]) if min_distance is None else min_distance
    xmin, xmax = fit_range
    return [m for m in syn.FIT_MASSES if xmin + min_distance <= m <= xmax - min_distance]


# ---- step 1 -------------------------------------------------------------------------------------
def test_inputs_categories_and_normalisation(ROOT, run):
    """Only the selected categories are written (inclusive excluded, unrelated histogram ignored),
    the data are copied unchanged and the signal is scaled by lumi / N_processed. The signal
    description given to run_all.sh (SIGNAL_LABEL) is stored and used by the signal fits."""
    from dijetfit.common import signal_label
    f = ROOT.TFile.Open(str(run["out"] / "inputs.root"))
    assert signal_label(f) == syn.SIGNAL_LABEL
    assert run["sig"]["signal_label"] == syn.SIGNAL_LABEL
    dirs = sorted(k.GetName() for k in f.GetListOfKeys() if k.GetClassName().startswith("TDirectory"))
    assert dirs == sorted(cat_name(c) for c in syn.CATEGORIES)
    scale = syn.LUMI / syn.N_GENERATED
    for cat, t in run["truth"]["categories"].items():
        assert f.Get(f"{cat_name(cat)}/data_obs").Integral() == t["n_data"]
        for m in syn.FIT_MASSES:  # step 1 copies all masses; masses are dropped in step 3
            h = f.Get(f"{cat_name(cat)}/ZprimeQQ_{m}")
            n_sel = run["truth"]["signal"][str(m)]["categories"][cat]["n_selected"]
            assert h.Integral() == pytest.approx(n_sel * scale, rel=1e-12)
            b = h.GetMaximumBin()  # a well-populated bin: weight^2 x counts = scale x content
            assert h.GetBinError(b) ** 2 == pytest.approx(scale * h.GetBinContent(b), rel=1e-9)


# ---- step 2 -------------------------------------------------------------------------------------
def test_fit_range_is_the_configured_one(run):
    """Without a turn-on, the fits pass at the configured lower edge: although the scan may
    raise it (up to XMIN + 60 GeV), the fit range must stay exactly the configured one."""
    assert float(syn.workflow_config(*run["fit_range"])["SCAN_MAX"]) > run["fit_range"][0]
    assert run["bkg"]["fit_range"] == list(run["fit_range"])
    assert all(c["rebin"] == 1 for c in run["bkg"]["categories"].values())


def expected_counts_of_fit(ROOT, fit, edges, tag):
    x = ROOT.RooRealVar(f"x_{tag}", "", edges[0], edges[-1])
    al = ROOT.RooArgList(x)
    keep = []
    for k in range(1, fit["npar"]):
        v = ROOT.RooRealVar(f"q{k}_{tag}", "", fit["params"][f"p{k}"]["value"])
        al.add(v)
        keep.append(v)
    keep += B.add_constants(ROOT, al, fit.get("constants"), "c", tag)  # the per-fit constants
    if fit.get("turnon"):  # the fixed trigger turn-on, after the constants
        keep += B.add_constants(ROOT, al, [fit["turnon"][k] for k in ("a", "b", "m0", "scale")], "t", tag)
    lo, hi = np.array(edges[:-1]), np.array(edges[1:])
    pdf = B.make_pdf(ROOT, f"pdf_{tag}", fit["name"], al, fit["formula"], B.bin_sum_nbins(lo, hi))
    return B.expected_counts(ROOT, x, pdf, fit["norm"]["value"], lo, hi, B.needs_bin_integration(lo, hi))


def test_background_closure(ROOT, run):
    """The fit of the generating function (dijet4) reproduces the true expected spectrum in the
    fit range within the statistical precision, in every category; and the selection never
    rejects it for its fit quality or goodness of fit. The RooMultiPdf follows the F-test
    selection: a default (the family maximum with the largest p-value) and up to 5 alternates,
    one per other family first, none above its family's F-test maximum.

    Other functions are only required to describe the data, which is what the selection tests:
    a passing function may still differ from the truth by more than the statistics. That is the
    modelling uncertainty the RooMultiPdf / discrete profiling is meant to cover. The distances
    from the truth of all passing functions are printed for information."""
    xmin, xmax = run["bkg"]["fit_range"]
    e = syn.edges()
    sel = (e[:-1] >= xmin - 1e-9) & (e[1:] <= xmax + 1e-9)
    for cat in syn.CATEGORIES:
        cb = run["bkg"]["categories"][cat_name(cat)]
        # the log-linear families (dijet4 generates the data) always converge; a non-linear function
        # that does not (it may sit in an almost flat valley on these data) must be failed by the
        # selection and not be used
        bad = {n: (f["status"], f["n_errors"], f["messages"][:2]) for n, f in cb["fits"].items()
               if B.is_loglinear(n) and not (f["n_errors"] == 0 and f["status"] == 0)}
        assert not bad, (cat, bad)
        # the acceptance rules, spelled out here (not with the package's own check): status 0,
        # covQual 3, no parameter at a limit, p > the threshold of the run
        thr = run["bkg"]["pvalue_threshold"]
        for n, f in cb["fits"].items():
            good = (f["status"] == 0 and f["cov_qual"] == 3 and not f["params_at_limit"]
                    and f["pvalue"] is not None and f["pvalue"] > thr)
            if not good:
                assert f["verdict"].startswith("fail") and n not in cb["passing"], (cat, n, f["verdict"])
            if n in cb["passing"]:
                assert good, (cat, n)
        assert cb["passing"], cat
        gen = cb["fits"]["dijet4"]
        assert not gen["verdict"].startswith("fail"), (cat, gen["verdict"])
        # RooMultiPdf: default + at most 5 alternates; default = the family maximum with the largest
        # p-value; then the other family maxima (every family represented), then the lower orders,
        # each group ordered by p-value; nothing above a family's F-test maximum
        assert 1 <= len(cb["passing"]) <= 6 and cb["default"] == cb["passing"][0]
        maxima = {cb["fits"][f]["ftest_max"] for f in cb["fits"]} - {None}
        assert cb["default"] in maxima
        assert cb["fits"][cb["default"]]["pvalue"] == max(cb["fits"][f]["pvalue"] for f in maxima)
        n_top = len(maxima) - 1
        assert set(cb["passing"][1:1 + n_top]) == maxima - {cb["default"]}
        for group in (cb["passing"][1:1 + n_top], cb["passing"][1 + n_top:]):
            alt_p = [cb["fits"][f]["pvalue"] for f in group]
            assert alt_p == sorted(alt_p, reverse=True)
        for f in cb["passing"]:
            top = cb["fits"][f]["ftest_max"]
            assert cb["fits"][f]["npar"] <= cb["fits"][top]["npar"], (f, top)
        nu_true = syn.background_expected(cat)[sel]
        for name in sorted(set(cb["passing"]) | {"dijet4"}):
            fit = cb["fits"][name]
            nu_fit = expected_counts_of_fit(ROOT, fit, cb["bin_edges"], f"{cat}_{name}")
            # distance between the fitted and the true expectation in units of the statistical
            # precision: for an unbiased fit, chi2-distributed with ~npar degrees of freedom
            dist = float(np.sum((nu_fit - nu_true) ** 2 / nu_true))
            pull = (fit["norm"]["value"] - nu_true.sum()) / fit["norm"]["error"]
            print(f"{cat} {name} ({fit['verdict']}): distance from truth {dist:.1f} (npar {fit['npar']}), "
                  f"yield pull {pull:+.2f}")
            if name == "dijet4":
                assert dist < 3 * fit["npar"], (cat, name, dist)
                assert abs(pull) < MAX_PULL, (cat, name, pull)


# ---- step 3 -------------------------------------------------------------------------------------
def true_yield_in_range(run, cat, mass, xmin, xmax):
    e = syn.edges()
    sel = (e[:-1] >= xmin - 1e-9) & (e[1:] <= xmax + 1e-9)
    frac = syn.signal_probabilities(mass)[sel].sum()
    n_sel = run["truth"]["signal"][str(mass)]["categories"][cat]["n_selected"]
    return n_sel * frac * syn.LUMI / syn.N_GENERATED


def fitted_signal_counts(fit, edges, scale):
    """Expected MC counts per bin from a signal fit (bin-centre density x width, normalised to
    the fitted yield in the fit range), in units of generated events."""
    p = {k: fit["params"][k]["value"] for k in ("mean", "sigma", "alphaL", "nL", "alphaR", "nR")}
    lo, hi = np.array(edges[:-1]), np.array(edges[1:])
    dens = syn.crystal_ball(0.5 * (lo + hi), **p) * (hi - lo)
    return fit["params"]["norm"]["value"] / scale * dens / dens.sum()


def test_signal_closure(ROOT, run):
    """Each signal fit converges and closes on the generating model, judged with the likelihood
    ratio between the fitted and the true expectation for the MC template:
        dchi2 = chi2(truth) - chi2(fit)   (Poisson likelihood-ratio chi2 on the MC counts)
    The fit must be at least as good as the truth (dchi2 >= 0 up to numerical precision: else
    the minimisation failed), and the truth must be compatible with the fit (dchi2 below the
    chi2 quantile at p = 1e-4 for the number of floating parameters). This accounts for the
    strong correlations between the tail parameters (e.g. alphaR and nR), whose individual
    pulls are not standard-normal. The peak position and the yield are also checked directly."""
    xmin, xmax = run["sig"]["fit_range"]
    assert run["sig"]["weights"] == "sumw2"
    scale = syn.LUMI / syn.N_GENERATED
    e = syn.edges()
    sel = (e[:-1] >= xmin - 1e-9) & (e[1:] <= xmax + 1e-9)
    f = ROOT.TFile.Open(str(run["out"] / "inputs.root"))
    for cat in syn.CATEGORIES:
        cs = run["sig"]["categories"][cat_name(cat)]
        assert cs["masses"] == expected_masses((xmin, xmax))
        edges = run["bkg"]["categories"][cat_name(cat)]["bin_edges"]
        for m in cs["masses"]:
            fit = cs["fits"][str(m)]
            assert fit["status"] == 0 and fit["cov_qual"] == 3 and fit["n_errors"] == 0
            # the physical limits of mean and sigma contain the truth; the final working ranges
            # contain the fitted values; a widened range stays inside the limits
            for k in ("mean", "sigma"):
                lo, hi = fit["limits"][k]
                assert lo < syn.signal_params(m)[k] < hi, (cat, m, k)
                assert fit["ranges"][k][0] < fit["params"][k]["value"] < fit["ranges"][k][1], (cat, m, k)
            for wd in fit["ranges_widened"]:
                lo, hi = fit["limits"][wd["param"]]
                assert lo <= wd["new"] <= hi, (cat, m, wd)
            h = window_hist(ROOT, f.Get(f"{cat_name(cat)}/ZprimeQQ_{m}"), xmin, xmax,
                            run["bkg"]["categories"][cat_name(cat)]["rebin"], name=f"sc_{cat}_{m}")
            n = np.array([h.GetBinContent(i) for i in range(1, h.GetNbinsX() + 1)]) / scale
            n_sel = run["truth"]["signal"][str(m)]["categories"][cat]["n_selected"]
            nu_true = n_sel * syn.signal_probabilities(m)[sel]
            nu_fit = fitted_signal_counts(fit, edges, scale)
            nfloat = sum(not v["constant"] for v in fit["params"].values())
            dchi2 = B.baker_cousins(n, nu_true) - B.baker_cousins(n, nu_fit)
            limit = ROOT.Math.chisquared_quantile_c(1e-4, nfloat)
            pm = (fit["params"]["mean"]["value"] - syn.signal_params(m)["mean"]) / fit["params"]["mean"]["error"]
            ty = true_yield_in_range(run, cat, m, xmin, xmax)
            nn = fit["params"]["norm"]
            print(f"{cat} M{m}: chi2(truth) - chi2(fit) = {dchi2:.1f} (limit {limit:.1f}, {nfloat} floating "
                  f"parameters), mean pull {pm:+.2f}, yield {nn['value']:.4g} vs {ty:.4g}")
            assert dchi2 > -0.5, (cat, m, dchi2)
            assert dchi2 < limit, (cat, m, dchi2, limit)
            assert abs(pm) < MAX_PULL, (cat, m, pm)
            # the template's own fluctuation is part of the truth here (fixed n_selected), so the
            # fitted yield must reproduce the expected yield in range closely
            assert abs(nn["value"] - ty) < MAX_PULL * nn["error"], (cat, m, nn, ty)


# ---- steps 4-5 ----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def workspace(ROOT, run):
    assert ROOT.gSystem.Load("libHiggsAnalysisCombinedLimit") >= 0
    f = ROOT.TFile.Open(str(run["out"] / "workspace" / "dijet_workspace.root"))
    yield f.Get("w")
    f.Close()


def test_workspace_content(run, workspace):
    w = workspace
    mh = w.var("MH")
    assert mh and mh.isConstant()
    masses = expected_masses(run["fit_range"])
    assert (mh.getMin(), mh.getMax()) == (min(masses), max(masses))
    for cat in syn.CATEGORIES:
        c = cat_name(cat)
        for name in (f"data_obs_{c}", f"ZprimeQQ_{c}", f"ZprimeQQ_{c}_norm", f"bkg_{c}", f"bkg_{c}_norm",
                     f"pdfindex_{c}", f"mjj_{c}"):
            assert w.obj(name), name
        assert w.pdf(f"bkg_{c}").getNumPdfs() == len(run["bkg"]["categories"][c]["passing"])
    # the functions that are not log-linear reach the workspace, with their constant arguments
    nl = [(c, f) for c, v in run["bkg"]["categories"].items() for f in v["passing"] if not B.is_loglinear(f)]
    assert nl, "no non-linear background function in any RooMultiPdf of the synthetic inputs"
    for c, f in nl:
        assert w.pdf(f"bkg_{c}_{f}") and w.obj(f"{f}_c0_{c}"), (c, f)
    # each parameter is interpolated through the masses where it was floating in the signal fit
    # (if >= 2, else through all), and held constant beyond them: checked against the signal
    # fits and a natural cubic spline computed here, not against the record of the step
    for c, cd in run["param"]["categories"].items():
        fits = run["sig"]["categories"][c]["fits"]
        for k, md in cd["models"].items():
            ms = cd["masses"]
            vals = [fits[str(m)]["params"][k]["value"] for m in ms]
            floating = [i for i, m in enumerate(ms) if not fits[str(m)]["params"][k].get("constant")]
            use = floating if len(floating) >= 2 else list(range(len(ms)))
            assert md["points"]["used_for_interpolation"] == [ms[i] for i in use], (c, k)
            if md["kind"] != "spline":
                continue
            xs, ys = [float(ms[i]) for i in use], [vals[i] for i in use]
            probe = sorted(set(np.linspace(ms[0] - 20, ms[-1] + 20, 61)) | set(map(float, ms)))
            want = [natural_spline(xs, ys, min(max(x, xs[0]), xs[-1])) for x in probe]
            got = [interp.evaluate(md, x) for x in probe]
            assert got == pytest.approx(want, rel=1e-9, abs=1e-9), (c, k)
    checks = run["ws"]["checks"]
    assert checks["max_rel_diff_signal_workspace_vs_parametrisation"] < 1e-9
    assert checks["max_abs_diff_bkg_chi2"] < 1e-6


def test_workspace_pdfs_sum_to_one_over_the_bin_centres(ROOT, run, workspace):
    """Every pdf in the workspace (signal at several masses, every background function) is
    normalised by its sum over the bin centres: Combine's per-bin predictions N x pdf(centre) x
    width then add up exactly to the yield. A mismatch of only ~1e-6 (the signal pdf with its
    analytical integral) biased r by 0.2-0.3 sigma at the lowest mass with ~1e7 background events."""
    w = workspace
    mh = w.var("MH")
    for c in (cat_name(cat) for cat in syn.CATEGORIES):
        x = w.var(f"mjj_{c}")
        ns = ROOT.RooArgSet(x)
        edges = run["bkg"]["categories"][c]["bin_edges"]
        centres = [0.5 * (a + b) for a, b in zip(edges[:-1], edges[1:])]
        width = edges[1] - edges[0]

        def bin_sum(pdf):
            tot = 0.0
            for xc in centres:
                x.setVal(xc)
                tot += pdf.getVal(ns) * width
            return tot

        for m in (mh.getMin(), 0.5 * (mh.getMin() + mh.getMax()), mh.getMax()):
            mh.setVal(m)
            assert bin_sum(w.pdf(f"ZprimeQQ_{c}")) == pytest.approx(1.0, abs=1e-12), (c, m)
        for func in run["bkg"]["categories"][c]["passing"]:
            assert bin_sum(w.pdf(f"bkg_{c}_{func}")) == pytest.approx(1.0, abs=1e-12), (c, func)


def test_signal_model_at_a_mass_not_used_in_the_fits(ROOT, run, workspace):
    """The interpolated signal model at M = 350 GeV (not given to the workflow) describes the
    independently generated M = 350 GeV template: shape (goodness of fit) and yield."""
    w = workspace
    xmin, xmax = run["bkg"]["fit_range"]
    fval = ROOT.TFile.Open(run["truth"]["files"]["validation"][0])
    scale = syn.LUMI / syn.N_GENERATED
    masses = expected_masses((xmin, xmax))
    validation = [m for m in syn.VALIDATION_MASSES if masses and masses[0] < m < masses[-1]]
    if not validation:
        pytest.skip("no validation mass inside the interpolation range for this fit range")
    for m in validation:
        w.var("MH").setVal(m)
        for cat in syn.CATEGORIES:
            c = cat_name(cat)
            h = fval.Get(syn.category_names()[cat])
            x = w.var(f"mjj_{c}")
            nset = ROOT.RooArgSet(x)
            edges = run["bkg"]["categories"][c]["bin_edges"]
            lo, hi = np.array(edges[:-1]), np.array(edges[1:])
            hw = window_hist(ROOT, h, xmin, xmax, run["bkg"]["categories"][c]["rebin"], name=f"val_{cat}_{m}")
            counts = np.array([hw.GetBinContent(i) for i in range(1, hw.GetNbinsX() + 1)])
            norm = w.function(f"ZprimeQQ_{c}_norm").getVal() / scale  # in MC counts
            dens = []
            for a, b in zip(lo, hi):
                x.setVal(0.5 * (a + b))
                dens.append(w.pdf(f"ZprimeQQ_{c}").getVal(nset))
            nu = norm * np.array(dens) * (hi - lo)
            chi2 = B.baker_cousins(counts, nu)
            pval = float(ROOT.TMath.Prob(chi2, len(counts)))
            assert pval > 1e-3, (cat, m, chi2, len(counts))
            ty = true_yield_in_range(run, cat, m, xmin, xmax) / scale
            assert abs(norm - ty) < MAX_PULL * np.sqrt(ty) + 0.02 * ty, (cat, m, norm, ty)


def test_every_fit_has_a_plot(run):
    out = run["out"]
    nbkg = sum(len(c["fits"]) for c in run["bkg"]["categories"].values())
    nsig = sum(len(c["fits"]) for c in run["sig"]["categories"].values())
    assert len(list((out / "background" / "plots").glob("bkg_*.png"))) == nbkg
    assert len(list((out / "signal" / "plots").glob("sig_*.png"))) == nsig
    ncat = len(run["param"]["categories"])
    assert len(list((out / "signal_param" / "plots").glob("param_*.png"))) == 7 * ncat
    assert len(list((out / "signal_param" / "plots").glob("model_*.png"))) == ncat


# ---- steps 6-7 and the bias test (CMS Combine) -------------------------------------------------------
def combine_cmd(run, *args):
    return subprocess.run(["combine", *map(str, args)], cwd=run["out"] / "datacards",
                          capture_output=True, text=True)


def best_fit_r(run, mass, mu, rrange, tag, *extra):
    """r of a Combine fit (MultiDimFit, best fit only) to the Asimov data set for mu."""
    p = combine_cmd(run, "-M", "MultiDimFit", "datacard_combined.root", "-m", mass, "-t", -1,
                    "--expectSignal", mu, "--toysNoSystematics", "--rMin", rrange[0],
                    "--rMax", rrange[1],
                    "--algo", "none", *C.DISCRETE_PROFILING_OPTIONS, "-n", tag, *extra)
    assert p.returncode == 0 and "MultiDimFit failed" not in p.stdout, p.stdout[-3000:]
    found = re.search(r"best fit parameter values:\s*\n\s*r :\s*([-+0-9.eE]+)", p.stdout)
    assert found, p.stdout[-2000:]
    return float(found.group(1))


def test_datacards(run):
    """One datacard per category, taking everything from the workspace; the combined card and
    workspace exist (make_datacards.py also checks the expected yields in the latter)."""
    d = run["out"] / "datacards"
    meta = json.loads((d / "datacards.json").read_text())
    assert sorted(meta["categories"]) == sorted(run["ws"]["categories"])
    for c in meta["categories"]:
        card = (d / meta["cards"][c]).read_text()
        assert f"w:bkg_{c}" in card and f"w:ZprimeQQ_{c}" in card and f"w:data_obs_{c}" in card
        assert f"pdfindex_{c}" in card
    combined = (d / "datacard_combined.txt").read_text()
    assert re.search(rf"imax {len(meta['categories'])}\b", combined)
    assert (d / "datacard_combined.root").exists()


def sigma_r_estimate(ROOT, run, mass):
    """Lower bound on the uncertainty of r (background fixed): 1 / sqrt(sum s_i^2 / b_i), with
    s_i the signal (sigma = 1 nb) and b_i the data in each bin of every category."""
    f = ROOT.TFile.Open(str(run["out"] / "workspace" / "dijet_workspace.root"))
    w = f.Get("w")
    w.var("MH").setVal(mass)
    info = 0.0
    for c in run["ws"]["categories"]:
        x, d = w.var(f"mjj_{c}"), w.data(f"data_obs_{c}")
        pdf, norm = w.pdf(f"ZprimeQQ_{c}"), w.function(f"ZprimeQQ_{c}_norm").getVal()
        for i in range(d.numEntries()):
            x.setVal(d.get(i).getRealValue(x.GetName()))
            s = norm * pdf.getVal(ROOT.RooArgSet(x)) * 1.0
            info += s * s / max(d.weight(), 1.0)
    return 1.0 / math.sqrt(info)


def test_combine_asimov_fit_returns_the_injected_signal(ROOT, run):
    """Regression test for the normalisation of the background pdfs: a Combine fit to its own
    Asimov data set, with the generating background function, must return the injected signal
    strength (within 2% of its uncertainty). With the pdfs normalised by their integral instead
    of the sum over the bin centres, the expected counts per bin do not add up to the yield, and
    with ~10^7 events per category the fitted r was off by up to one standard deviation."""
    masses = expected_masses(run["fit_range"])
    meta = json.loads((run["out"] / "datacards" / "datacards.json").read_text())
    idx = [v["index"] for v in meta["categories"].values()]
    fix = ["--setParameters", ",".join(f"{v['index']}={v['default_index']}"
                                       for v in meta["categories"].values()),
           "--freezeParameters", ",".join(idx)]
    for m in (masses[0], masses[-1]):
        sigma = sigma_r_estimate(ROOT, run, m)
        for mu in (0.0, 3.0 * sigma):
            r = best_fit_r(run, m, mu, (mu - 20 * sigma, mu + 20 * sigma), f".asimov{m}_{mu:g}", *fix)
            assert abs(r - mu) < 0.02 * sigma, (m, mu, r, sigma)


def test_combine_mass_is_set_by_m(run):
    """Regression test: -m sets the signal mass (MH must be a constant parameter, otherwise
    Combine fits it and -m has no effect)."""
    masses = expected_masses(run["fit_range"])
    if len(masses) < 2:
        pytest.skip("fewer than two signal masses for this fit range")
    limits = {}
    for m in (masses[0], masses[-1]):
        p = combine_cmd(run, "-M", "AsymptoticLimits", "datacard_combined.root", "-m", m,
                        "--run", "blind", "--cminDefaultMinimizerStrategy", "0", "-n", f".m{m}")
        found = re.search(r"Expected 50\.0%: r < ([0-9.eE+-]+)", p.stdout)
        assert found, p.stdout[-2000:]
        limits[m] = float(found.group(1))
    assert abs(limits[masses[0]] / limits[masses[-1]] - 1) > 0.1, limits


def test_expected_limits(ROOT, run):
    """Step 7 of run_all.sh: an expected limit at every mass of the grid (every LIMIT_STEP GeV
    over the signal mass range), with the five quantiles positive and ordered, and the plot.
    Closure: for the background-only Asimov data set the median expected asymptotic CLs limit is
    1.96 sigma_r (CL_b = 0.5 there, so CL_s+b = 0.025), with sigma_r the uncertainty on r of the
    Asimov fit; it is compared with sigma_r from FitDiagnostics --robustFit (envelope, mu = 0,
    upper error), allowing for the asymmetry of the likelihood between r = 0 and the limit."""
    sys.path.insert(0, str(REPO / "scripts"))
    import expected_limits as EL
    lim = json.loads((run["out"] / "limits" / "limits.json").read_text())
    masses = expected_masses(run["fit_range"])
    assert lim["masses"] == EL.mass_grid(masses[0], masses[-1], syn.LIMIT_STEP)
    assert lim["failed_masses"] == []
    assert (run["out"] / "limits" / "expected_limits.png").exists()
    assert (run["out"] / "limits" / "limits_summary.md").exists()
    for m in lim["masses"]:
        e = lim["limits"][str(m)]
        assert e["rc"] == 0 and EL.is_complete(e["expected"]), (m, e)
    for m in (masses[0], masses[-1]):
        sig = max(20.0, 50.0 * sigma_r_estimate(ROOT, run, m))
        p = combine_cmd(run, "-M", "FitDiagnostics", "datacard_combined.root", "-m", m, "-t", -1,
                        "--expectSignal", 0, "--toysNoSystematics", "--rMin", -sig, "--rMax", sig,
                        "--robustFit", 1, "--skipBOnlyFit", *C.DISCRETE_PROFILING_OPTIONS,
                        "-n", f".limcheck{m}")
        found = re.findall(r"Best fit r: ([-0-9.eE+]+)\s+-([0-9.eE+]+)/\+([0-9.eE+]+)", p.stdout)
        assert p.returncode == 0 and found, p.stdout[-3000:]
        r, _lo, hi = map(float, found[-1])
        ratio = lim["limits"][str(m)]["expected"]["0.5"] / (1.96 * hi)
        print(f"M{m}: median expected limit / (1.96 sigma_r) = {ratio:.3f} (r = {r:.3g}, sigma_r = {hi:.3g})")
        # the envelope may pick another function than the generating one on the Asimov data set,
        # which shifts r by a fraction of sigma_r (0.11 sigma_r at 200 GeV with seed 12345); the
        # alternates also flatten the profiled likelihood towards large r, so the limit exceeds
        # 1.96 sigma_r (ratio 1.16 at 200 GeV with a 5-function envelope, 1.22 with 6 functions)
        assert abs(r) < 0.25 * hi and 0.85 < ratio < 1.3, (m, r, hi, ratio)


def test_expected_limits_report_a_failed_mass(run, tmp_path, monkeypatch):
    """A mass point whose Combine job fails is listed in failed_masses, the outputs are still
    written, and the script exits with an error."""
    sys.path.insert(0, str(REPO / "scripts"))
    import expected_limits as EL
    real = EL.combine_command
    m_bad = expected_masses(run["fit_range"])[-1]
    monkeypatch.setattr(EL, "combine_command",
                        lambda ws, m: real(ws, m) + (["--no-such-option"] if m == m_bad else []))
    monkeypatch.setattr(sys, "argv", ["expected_limits.py", str(run["out"] / "datacards" / "datacards.json"),
                                      "-o", str(tmp_path / "lim"), "--masses", str(m_bad - 50), str(m_bad),
                                      "--formats", "png", "--jobs", "2"])
    with pytest.raises(SystemExit) as e:
        EL.main()
    assert "failed" in str(e.value)
    lim = json.loads((tmp_path / "lim" / "limits.json").read_text())
    assert lim["failed_masses"] == [m_bad]
    assert EL.is_complete(lim["limits"][str(m_bad - 50)]["expected"])


def test_fit_background_refuses_a_lower_edge_below_the_filled_bins(ROOT, run, tmp_path):
    """If the data histogram of a category is empty at the lower edge of the fit range (a cut on
    m_jj above XMIN in the inputs), fit_background.py stops with an error naming the category
    and the first filled bin, instead of fitting the empty bins as a drop of the spectrum."""
    xmin, xmax = run["fit_range"]
    c = first_category()
    src = ROOT.TFile.Open(str(run["out"] / "inputs.root"))
    dst = ROOT.TFile.Open(str(tmp_path / "inputs.root"), "RECREATE")
    for k in src.GetListOfKeys():
        if not k.GetClassName().startswith("TDirectory"):  # metadata (TNamed) objects
            dst.cd()
            k.ReadObj().Write(k.GetName())
            continue
        d = dst.mkdir(k.GetName())
        d.cd()
        for kk in src.Get(k.GetName()).GetListOfKeys():
            h = kk.ReadObj()
            if k.GetName() == c and kk.GetName() == "data_obs":
                for i in range(1, h.GetNbinsX() + 1):
                    if h.GetBinLowEdge(i) < xmin + 10:
                        h.SetBinContent(i, 0.0)
                        h.SetBinError(i, 0.0)
            h.Write()
    dst.Close()
    p = script("fit_background.py", tmp_path / "inputs.root", "--xmin", xmin, "--xmax", xmax,
               "--functions", "dijet4", "--formats", "png", "-o", tmp_path / "a")
    assert p.returncode != 0
    assert "no data at the lower edge" in p.stderr and c in p.stderr and f"{xmin + 10:g} GeV" in p.stderr


def test_bias_test_script(run):
    """bias_test.py end to end on a small configuration (10 toys in 3 jobs, two generators):
    every toy is fitted and counted in the Combine log, the seeds are unique, the pull toys are
    taken from several jobs, the per-toy function indices are saved, and the fixed-function fits
    close (mean r compatible with the injected mu)."""
    masses = expected_masses(run["fit_range"])
    meta = json.loads((run["out"] / "datacards" / "datacards.json").read_text())
    # a family that is an alternate (not the default) in at least one category
    fams = {re.sub(r"\d+$", "", f) for v in meta["categories"].values()
            for i, f in v["index_to_function"].items() if int(i) != v["default_index"]}
    gen2 = f"family-{sorted(fams)[0]}"
    out = run["base"] / "bias"
    mu = 1.0
    p = subprocess.run([sys.executable, str(REPO / "scripts" / "bias_test.py"),
                        run["out"] / "datacards" / "datacards.json", "-o", out, "--masses",
                        str(masses[-1]), "--mu", f"{mu:g}", "--ntoys", "10", "--toys-per-job", "4",
                        "--generate", "default", gen2, "--pull-toys", "6", "--jobs", "3", "--seed", "2000",
                        "--bias-threshold", "0", "--formats", "png"],
                       capture_output=True, text=True)
    (run["base"] / "bias_test.log").write_text(p.stdout + p.stderr)
    assert p.returncode == 0, p.stderr[-3000:]
    # no warning other than about the size of the bias (10 toys: the bias can be large)
    assert all(ln.startswith("  WARNING (bias)") for ln in p.stdout.splitlines() if "WARNING" in ln), \
        p.stdout[-3000:]
    res = json.loads((out / "bias_results.json").read_text())
    assert res["asimov"][str(masses[-1])]["sigma"] > 0 and res["failed_jobs"] == []
    assert res["categories"] == list(meta["categories"])
    assert {pt["generate"] for pt in res["points"]} == {"default", gen2}
    for point in res["points"]:
        for mode in ("envelope", "fixed"):
            s = point["summary"][mode]
            assert s["n"] == 10 and s["n_failed"] == 0 and s["n_reported_ok"] == 10
            assert s["n_failed_fit"] == 0 and s["n_failed_unexplained"] == 0
            assert (out / "plots" / f"rfit_{point['generate']}_{mode}_M{masses[-1]}_mu1.png").exists()
        idx = point["toys"]["envelope_index"]
        assert len(idx) == 10 and all(len(i) == len(meta["categories"]) for i in idx)
        assert len(point["toys"]["pull_fits"]) == 6  # 4 from the first job, 2 from the second
        fixed = point["summary"]["fixed"]
        assert abs(fixed["mean"] - mu) < 4 * fixed["std"] / math.sqrt(fixed["n"])
    seeds = [int(re.search(r"\.(\d+)\.root$", f.name).group(1))
             for f in (out / "work").glob("*/job*/higgsCombine.gen.GenerateOnly.*.root")]
    assert len(seeds) == 6 and len(set(seeds)) == 6
    assert (out / "plots" / "bias_summary_default.png").exists()
    # points above the bias threshold: flagged, listed and warned about, but not a failure
    # (threshold 0 here, so that every point has a warning and that path is always exercised)
    thr = res["bias_threshold"]
    assert thr == 0.0
    above = {(f["generate"], f["fit"]) for f in res["points_above_threshold"]}
    assert len(above) == 4, above  # 2 generators x (envelope, fixed)
    for point in res["points"]:
        for mode in ("envelope", "fixed"):
            s = point["summary"][mode]
            assert s["above_threshold"] == (abs(s["bias_over_sigma"]) > thr)
            assert ((point["generate"], mode) in above) == s["above_threshold"]
            warned = f"WARNING (bias): {point['generate']} M{point['mass']} mu 1 {mode}:" in p.stdout
            assert warned == s["above_threshold"]
    assert f"## Points with |bias| > {thr} sigma (warnings)" in (out / "bias_summary.md").read_text()


def test_bias_test_survives_a_failing_job_and_resumes(run, tmp_path, monkeypatch):
    """A Combine job that fails is recorded (failed_jobs, its toys counted as failed); the other
    jobs are analysed, the outputs are written and the script exits with an error (incomplete
    bias test). --resume then reruns only the failed job."""
    sys.path.insert(0, str(REPO / "scripts"))
    import bias_test as BT
    masses = expected_masses(run["fit_range"])
    original = BT.Runner.job

    def job(self, gen, mass, mu, j, *a):
        if j == 1:
            raise RuntimeError("simulated failure")
        return original(self, gen, mass, mu, j, *a)

    monkeypatch.setattr(BT.Runner, "job", job)
    monkeypatch.setattr(sys, "argv", ["bias_test.py", str(run["out"] / "datacards" / "datacards.json"),
                                      "-o", str(tmp_path), "--masses", str(masses[-1]), "--mu", "0",
                                      "--ntoys", "6", "--toys-per-job", "3", "--fits", "fixed",
                                      "--generate", "default", "--seed", "2000",
                                      "--jobs", "2", "--formats", "png"])
    with pytest.raises(SystemExit, match="bias test is incomplete"):
        BT.main()
    res = json.loads((tmp_path / "bias_results.json").read_text())
    assert len(res["failed_jobs"]) == 1 and "simulated failure" in res["failed_jobs"][0]["error"]
    assert res["incomplete"] == ["1 Combine job(s) failed"]
    s = res["points"][0]["summary"]["fixed"]
    assert s["n"] == 3 and s["n_failed"] == 3 and s["n_lost_in_failed_jobs"] == 3
    assert s["n_failed_unexplained"] == 0
    assert "1 Combine job(s) failed" in (tmp_path / "bias_summary.md").read_text()

    # --resume with the same arguments: only the failed job runs again, the finished job and the
    # Asimov fit are reused, and the result is complete
    first = res["points"][0]["toys"]["fixed"]  # r of the toys of job 0
    monkeypatch.setattr(BT.Runner, "job", original)
    calls = []
    monkeypatch.setattr(BT.C, "run", lambda cmd, *a, _run=BT.C.run: (calls.append(cmd[2]), _run(cmd, *a)))
    monkeypatch.setattr(sys, "argv", sys.argv + ["--resume"])
    BT.main()
    res2 = json.loads((tmp_path / "bias_results.json").read_text())
    assert res2["failed_jobs"] == [] and res2["incomplete"] == []
    assert res2["resumed"] == {"asimov": 1, "toys": 1}
    assert calls == ["GenerateOnly", "MultiDimFit"]  # one job, one fit mode; no Asimov fit
    s = res2["points"][0]["summary"]["fixed"]
    assert s["n"] == 6 and s["n_failed"] == 0 and s["n_failed_unexplained"] == 0
    assert res2["points"][0]["toys"]["fixed"][:3] == first  # job 0 taken from the first run

    # different settings (another seed): nothing is reused
    calls.clear()
    monkeypatch.setattr(sys, "argv", sys.argv + ["--seed", "777"])
    BT.main()
    assert json.loads((tmp_path / "bias_results.json").read_text())["resumed"] == {"asimov": 1, "toys": 0}
    assert calls.count("GenerateOnly") == 2

    # same arguments, but other Combine options: nothing is reused (the commands are part of the
    # settings), not even the Asimov fit
    calls.clear()
    monkeypatch.setattr(BT.C, "DISCRETE_PROFILING_OPTIONS",
                        BT.C.DISCRETE_PROFILING_OPTIONS + ["--X-rtd", "MINIMIZER_freezeDisassociatedParams"])
    BT.main()
    assert json.loads((tmp_path / "bias_results.json").read_text())["resumed"] == {"asimov": 0, "toys": 0}
    assert calls.count("GenerateOnly") == 2 and calls.count("MultiDimFit") == 3  # 2 jobs (fixed fit) + the Asimov fit


def test_bias_test_asimov_fit_retries_a_narrower_range(run, tmp_path, monkeypatch):
    """An Asimov fit that fails in the widest r range (simulated) is repeated in the next range of
    ASIMOV_R_RANGES; its result is used, and the range is recorded."""
    sys.path.insert(0, str(REPO / "scripts"))
    import bias_test as BT
    m = expected_masses(run["fit_range"])[-1]
    calls = []

    def fake_run(cmd, cwd, log, _run=BT.C.run):
        calls.append(list(map(str, cmd)))
        if "-t" in cmd and str(cmd[cmd.index("-t") + 1]) == "-1" and \
                str(cmd[cmd.index("--rMin") + 1]) == str(BT.ASIMOV_R_RANGES[0][0]):
            with open(log, "a") as f:
                f.write("Doing initial fit: \n WARNING: MultiDimFit failed\n")
            return
        return _run(cmd, cwd, log)

    monkeypatch.setattr(BT.C, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["bias_test.py", str(run["out"] / "datacards" / "datacards.json"),
                                      "-o", str(tmp_path), "--masses", str(m), "--mu", "1",
                                      "--ntoys", "2", "--toys-per-job", "2", "--fits", "fixed",
                                      "--generate", "default", "--seed", "2000", "--jobs", "1", "--formats", "png"])
    BT.main()
    res = json.loads((tmp_path / "bias_results.json").read_text())
    a = res["asimov"][str(m)]
    assert a["r_range"] == list(BT.ASIMOV_R_RANGES[1]) and a["sigma"] > 0 and res["failed_jobs"] == []
    asimov_calls = [c for c in calls if "-1" in c and "--algo" in c and "singles" in c]
    assert len(asimov_calls) == 2
    assert "no fit result" not in (tmp_path / "bias_summary.md").read_text()


def test_bias_test_survives_a_failed_asimov_fit(run, tmp_path, monkeypatch):
    """A failed Asimov fit leaves its mass out (listed in failed_jobs, the script exits with an
    error after writing its outputs); the other masses keep the seeds they have without the
    failure (reproducible, compatible with --resume)."""
    sys.path.insert(0, str(REPO / "scripts"))
    import bias_test as BT
    masses = expected_masses(run["fit_range"])
    first, last = masses[0], masses[-1]
    original = BT.Runner.asimov_sigma

    def asimov(self, mass):
        if mass == first:
            raise RuntimeError("simulated Asimov failure")
        return original(self, mass)

    monkeypatch.setattr(BT.Runner, "asimov_sigma", asimov)
    monkeypatch.setattr(sys, "argv", ["bias_test.py", str(run["out"] / "datacards" / "datacards.json"),
                                      "-o", str(tmp_path), "--masses", str(first), str(last), "--mu", "0",
                                      "--ntoys", "2", "--toys-per-job", "2", "--fits", "fixed",
                                      "--generate", "default", "--seed", "500", "--jobs", "1", "--formats", "png"])
    with pytest.raises(SystemExit, match="bias test is incomplete"):
        BT.main()
    res = json.loads((tmp_path / "bias_results.json").read_text())
    assert res["incomplete"] == [f"M{first}: Asimov fit failed, mass left out"]
    assert res["masses"] == [last] and [p["mass"] for p in res["points"]] == [last]
    assert [f["generate"] for f in res["failed_jobs"]] == ["asimov"] and res["failed_jobs"][0]["mass"] == first
    assert res["points"][0]["summary"]["fixed"]["n"] == 2
    # seeds 500 (first mass, skipped) and 501 (last mass), as without the failure
    assert [f.name for f in (tmp_path / "work").glob("*/job0/higgsCombine.gen.*.root")] == \
        [f"higgsCombine.gen.GenerateOnly.mH{last}.501.root"]
    assert f"Asimov fit failed at M = [{first}] GeV" in (tmp_path / "bias_summary.md").read_text()


def test_bias_test_refuses_duplicate_values(run, tmp_path, monkeypatch):
    """Duplicate values (e.g. --mu 1 1.0) would make two jobs share a directory."""
    sys.path.insert(0, str(REPO / "scripts"))
    import bias_test as BT
    monkeypatch.setattr(sys, "argv", ["bias_test.py", str(run["out"] / "datacards" / "datacards.json"),
                                      "-o", str(tmp_path), "--mu", "1", "1.0", "--ntoys", "2",
                                      "--toys-per-job", "2", "--generate", "default", "--seed", "2000"])
    with pytest.raises(SystemExit, match="duplicate values in --mu"):
        BT.main()


def test_run_case_driver_resumes_and_keeps_its_configuration(run, tmp_path):
    """studies/run_case.sh: with the workflow marked as done (a copy of this run's outputs), it
    runs only the short bias test and marks it done; a rerun skips both parts; a rerun with
    another configuration in the same directory (other settings, or a changed input file) is
    refused. The recorded configuration includes the code version and the run_all.sh settings."""
    import shutil
    out = tmp_path / "case"
    shutil.copytree(run["out"], out)
    (out / ".run_case").mkdir()
    (out / ".run_case" / "workflow").touch()
    m = expected_masses(run["fit_range"])[-1]
    env = dict(os.environ, **syn.workflow_config(*run["fit_range"]), BIAS_MASSES=str(m),
               BIAS_NTOYS="4", BIAS_TOYS_PER_JOB="2", BIAS_JOBS="2")
    data = tmp_path / os.path.basename(run["truth"]["files"]["data"])  # a copy, modified below
    shutil.copy2(run["truth"]["files"]["data"], data)
    cmd = [str(REPO / "studies" / "run_case.sh"), str(out), str(data), *run["truth"]["files"]["signal"]]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "workflow (steps 1-7): done before, skipped" in p.stdout
    assert "bias test (step 8): running" in p.stdout and (out / ".run_case" / "bias").exists()
    res = json.loads((out / "bias" / "bias_results.json").read_text())
    assert [pt["mass"] for pt in res["points"]] == [m] and res["failed_jobs"] == []
    assert all(pt["summary"][f]["n"] == 4 for pt in res["points"] for f in ("envelope", "fixed"))
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert p.returncode == 0 and "bias test (step 8): done before, skipped" in p.stdout, p.stdout + p.stderr
    p = subprocess.run(cmd, env=dict(env, BIAS_NTOYS="6"), capture_output=True, text=True)
    assert p.returncode != 0 and "another configuration" in p.stderr and "BIAS_NTOYS" in p.stderr
    config = (out / "case_config.txt").read_text().splitlines()
    assert config[0].startswith("code: ") and f"XMIN={run['fit_range'][0]:g}" in config
    assert any(line.startswith("SCAN_STEP=") for line in config)
    st = data.stat()
    os.utime(data, (st.st_atime, st.st_mtime + 10))  # the same file name with other contents
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert p.returncode != 0 and "another configuration" in p.stderr and "input:" in p.stderr


def test_make_datacards_detects_a_shape_mismatch(ROOT, run):
    """The shape check of make_datacards.py passes on the combined workspace and fails when a
    background shape parameter or the signal differs from the source workspace."""
    sys.path.insert(0, str(REPO / "scripts"))
    import make_datacards as MD
    summary = run["ws"]
    src_f = ROOT.TFile.Open(str(run["out"] / "workspace" / "dijet_workspace.root"))
    src = src_f.Get("w")
    f = ROOT.TFile.Open(str(run["out"] / "datacards" / "datacard_combined.root"))
    w = f.Get("w")
    c = next(iter(summary["categories"]))
    masses = summary["categories"][c]["signal"]["masses"]
    mh, mh_src = w.var(summary["mass_variable"]), src.var(summary["mass_variable"])
    assert MD.check_shapes(ROOT, w, src, summary, c, mh, mh_src, masses) == []
    # signal: the source signal held at another mass (its MH is not the one set by the check)
    frozen = ROOT.RooRealVar("mh_frozen", "", masses[0])
    mh_src.setVal(0.5 * (masses[0] + masses[1]) + 1.0)
    problems = MD.check_shapes(ROOT, w, src, summary, c, mh, frozen, masses)
    assert problems and all("signal pdf at MH" in x for x in problems), problems
    assert MD.check_shapes(ROOT, w, src, summary, c, mh, mh_src, masses) == []
    default = summary["categories"][c]["background"]["functions"][summary["categories"][c]["background"]["default"]]
    par = next(v for v in w.pdf(default).getVariables()
               if not v.isConstant() and "mjj" not in v.GetName() and v.GetName() != summary["mass_variable"])
    par.setVal(par.getVal() + 0.5)
    problems = MD.check_shapes(ROOT, w, src, summary, c, mh, mh_src, masses)
    assert any("background function" in x for x in problems), problems


# ---- fit-range scan ------------------------------------------------------------------------------
def test_fit_range_scan_cuts_a_turnon(ROOT, fit_range, tmp_path_factory):
    """A background with a turn-on centred just above the configured lower edge: the fits fail
    there, and fit_background.py --scan must raise the lower edge, in steps of SCAN_STEP and
    without rebinning, to a point where the dijet functions pass again."""
    xmin, xmax = fit_range
    base = tmp_path_factory.mktemp("scan")
    turnon = (xmin + 2.0, 4.0)  # efficiency 0.38 at the configured lower edge
    truth = syn.generate(base / "inputs", seed=54321, turnon=turnon)
    cfg = syn.workflow_config(xmin, xmax, scan_max=xmin + 40.0)
    step = lambda *a: subprocess.run([sys.executable, *map(str, a)], capture_output=True, text=True)  # noqa: E731
    p1 = step(REPO / "scripts" / "prepare_inputs.py", "--data", truth["files"]["data"],
              "--signal", *truth["files"]["signal"], "--categories", cfg["CATEGORIES"],
              "--exclude", cfg["EXCLUDE"], "--lumi", cfg["LUMI"], "--signal-label", cfg["SIGNAL_LABEL"],
              "-o", base / "inputs.root")
    assert p1.returncode == 0, p1.stderr[-2000:]
    scan_step = float(DEFAULTS["SCAN_STEP"])
    p2 = step(REPO / "scripts" / "fit_background.py", base / "inputs.root", "-o", base / "background",
              "--xmin", xmin, "--xmax", xmax, "--scan", "--scan-max", cfg["SCAN_MAX"],
              "--scan-step", scan_step, "--formats", "png")
    (base / "fit_background.log").write_text(p2.stdout + p2.stderr)
    assert p2.returncode == 0, p2.stdout[-2000:] + p2.stderr[-2000:]
    bkg = json.loads((base / "background" / "background_fits.json").read_text())
    new_xmin = bkg["fit_range"][0]
    print(f"configured lower edge {xmin:g} GeV, turn-on centred at {turnon[0]:g} GeV: "
          f"scan selected {new_xmin:g} GeV")
    assert xmin < new_xmin <= xmin + 40.0
    steps = (new_xmin - xmin) / scan_step
    assert steps == pytest.approx(round(steps), abs=1e-9)
    assert all(c["rebin"] == 1 and c["passing"] for c in bkg["categories"].values())
    # the scan log shows that the fits failed at the configured lower edge
    first = next(line for line in bkg["scan_log"] if "xmin = " in line)
    assert f"xmin = {xmin:g} GeV" in first and "failing" in first, first


# ---- trigger turn-on ------------------------------------------------------------------------------
def test_trigger_turnon_closure(ROOT, fit_range, tmp_path_factory):
    """Data sculpted by an online filter (erf turn-on, efficiency 0.71 x plateau at the lower edge
    of the fit range), with the efficiency measured in a separate file: the workflow with
    TURNON_DATA fits the efficiency (the true turn-on within the uncertainties), keeps the
    configured fit range, multiplies every background function by the turn-on (fixed) so that
    the generating function describes the data and returns the true spectrum, and carries the
    turn-on into the workspace (two nuisance parameters per category, of which its parameters a
    and b are functions) and the datacards (unit Gaussian constraints); the combined workspace
    checks, the expected limits and a short bias test run (--pull-toys is refused)."""
    xmin, xmax = fit_range
    base = tmp_path_factory.mktemp("trigger")
    trigger = dict(plateau=0.9, mu=xmin - 10.0, sigma=25.0)
    truth = syn.generate(base / "inputs", seed=24680, trigger=trigger)
    out = base / "output"
    env = dict(os.environ, OUT=str(out), **syn.workflow_config(xmin, xmax),
               TURNON_DATA=truth["files"]["trigger"], TURNON_TAG=syn.TRIGGER_TAG,
               TURNON_XMIN=f"{xmin - 30.0:g}", TURNON_XMAX=f"{xmax:g}")
    proc = subprocess.run([str(REPO / "run_all.sh"), truth["files"]["data"], *truth["files"]["signal"]],
                          env=env, capture_output=True, text=True, cwd=base)
    (base / "run_all.log").write_text(proc.stdout + proc.stderr)
    assert proc.returncode == 0, f"run_all.sh failed, see {base / 'run_all.log'}"
    load = lambda p: json.loads((out / p).read_text())  # noqa: E731
    ton, bkg, ws, cards = (load("turnon/turnon_fits.json"), load("background/background_fits.json"),
                           load("workspace/dijet_workspace.json"), load("datacards/datacards.json"))
    assert (out / "1b_fit_turnon.log").exists()
    assert ton["fit_range"] == [xmin - 30.0, xmax]
    assert bkg["fit_range"] == [xmin, xmax]  # the turn-on is modelled: no need to raise the lower edge
    e = syn.edges()
    sel = (e[:-1] >= xmin - 1e-9) & (e[1:] <= xmax + 1e-9)
    for cat in syn.CATEGORIES:
        c = cat_name(cat)
        r = ton["categories"][c]
        assert r["ok"], (c, r["status"], r["cov_status"], r["params_at_limit"])
        # the true parameters at the reference mass and scale of the fit
        true = dict(plateau=trigger["plateau"],
                    a=np.sqrt(2) * (r["m0"] - trigger["mu"]) / trigger["sigma"],
                    b=np.sqrt(2) * r["scale"] / trigger["sigma"])
        for k, v in true.items():
            assert abs(r["params"][k]["value"] - v) < MAX_PULL * r["params"][k]["error"], (c, k, r["params"][k], v)
        assert abs(r["correlation_a_b"]) < 1e-6 and xmin - 30.0 < r["m0"] < xmax
        assert (out / "turnon" / "plots" / f"turnon_{c}.png").exists()
        cb = bkg["categories"][c]
        assert cb["turnon"]["params"]["a"]["value"] == r["params"]["a"]["value"]
        gen = cb["fits"]["dijet4"]
        assert gen["turnon"] == dict(a=r["params"]["a"]["value"], b=r["params"]["b"]["value"],
                                     m0=r["m0"], scale=r["scale"])
        assert not gen["verdict"].startswith("fail"), (c, gen["verdict"])
        assert all(f["turnon"] is not None for f in cb["fits"].values() if not f.get("exception"))
        # the generating function x the fitted turn-on reproduces the true expectation
        nu_true = syn.background_expected(cat, trigger=trigger)[sel]
        nu_fit = expected_counts_of_fit(ROOT, gen, cb["bin_edges"], f"trig_{cat}")
        dist = float(np.sum((nu_fit - nu_true) ** 2 / nu_true))
        assert dist < 3 * gen["npar"] + 10, (c, dist)  # + the (small) turn-on uncertainty
        # workspace and datacards
        wt = ws["categories"][c]["turnon"]
        assert wt["nuisances"] == [f"turnon_{c}_e1", f"turnon_{c}_e2"]
        assert cards["categories"][c]["turnon_nuisances"] == wt["nuisances"]
        card = (out / "datacards" / f"datacard_{c}.txt").read_text().split("\n")
        assert all(f"{n}  param  0  1" in card for n in wt["nuisances"])
    assert ws["checks"]["max_abs_diff_bkg_chi2"] < 0.1
    # the combined workspace: the nuisances and the functions a, b of every category
    f = ROOT.TFile.Open(str(out / "datacards" / "datacard_combined.root"))
    w = f.Get("w")
    for cat in syn.CATEGORIES:
        c = cat_name(cat)
        for n in (f"turnon_{c}_e1", f"turnon_{c}_e2"):
            assert w.var(n) and not w.var(n).isConstant(), n
        for k in ("a", "b"):
            fv = w.function(f"turnon_{c}_{k}")
            assert fv and fv.getVal() == pytest.approx(ton["categories"][c]["params"][k]["value"])
    f.Close()
    assert (out / "limits" / "limits.json").exists()  # the expected limits ran with the nuisances
    # the bias test runs with the nuisances (its Asimov fit for sigma_r, the toy fits); with
    # FitDiagnostics (Combine 11.1.0) the Asimov fit crashed on such workspaces
    m = expected_masses(fit_range)[-1]
    p = subprocess.run([sys.executable, str(REPO / "scripts" / "bias_test.py"),
                        out / "datacards" / "datacards.json", "-o", base / "bias", "--masses", str(m),
                        "--mu", "1", "--ntoys", "4", "--toys-per-job", "4", "--generate", "default",
                        "--seed", "2000", "--jobs", "1", "--formats", "png"], capture_output=True, text=True)
    (base / "bias_test.log").write_text(p.stdout + p.stderr)
    assert p.returncode == 0, p.stderr[-3000:]
    res = json.loads((base / "bias" / "bias_results.json").read_text())
    assert res["failed_jobs"] == [] and res["incomplete"] == []
    a = res["asimov"][str(m)]
    assert a["sigma"] > 0 and abs(a["r"] - 1.0) < 0.1 * a["sigma"], a
    for mode in ("envelope", "fixed"):
        s = res["points"][0]["summary"][mode]
        # 4 toys: the mean of r has a spread of about sigma_r / 2, more with the envelope (the toy
        # spread of r can be ~1.5 sigma_r; a mean 1.6 sigma_r from mu was seen in an unbiased
        # setup). 3 sigma_r is about 4 standard errors: it catches gross failures (wrong sign
        # or scale of the signal, r at a boundary), not a bias (the Asimov check above and the
        # bias tests of the cases do that)
        assert s["n"] == 4 and abs(s["mean"] - 1.0) < 3.0 * a["sigma"], (mode, s)
    p = subprocess.run([sys.executable, str(REPO / "scripts" / "bias_test.py"),
                        out / "datacards" / "datacards.json", "-o", base / "bias_pulls", "--masses", str(m),
                        "--mu", "1", "--ntoys", "2", "--toys-per-job", "2", "--generate", "default",
                        "--seed", "2000", "--pull-toys", "2"], capture_output=True, text=True)
    assert p.returncode != 0 and "--pull-toys is not available with a trigger turn-on" in p.stderr


# ---- options and error paths, on the closure inputs ------------------------------------------
def script(name, *args):
    return subprocess.run([sys.executable, str(REPO / "scripts" / name), *map(str, args)],
                          capture_output=True, text=True)


def first_category():
    return cat_name(next(iter(syn.CATEGORIES)))


def test_weights_counts_option_agrees_with_sumw2(run, tmp_path):
    """--weights counts (fit the MC counts, scale the yield back) gives the same results as the
    default SumW2 fit of the weighted templates: uniform weights."""
    c = first_category()
    p = script("fit_signal.py", run["out"] / "inputs.root", "--background",
               run["out"] / "background" / "background_fits.json", "-o", tmp_path,
               "--categories", c, "--weights", "counts", "--min-distance", DEFAULTS["MIN_DISTANCE"],
               "--formats", "png")
    assert p.returncode == 0, p.stderr[-2000:]
    counts = json.loads((tmp_path / "signal_fits.json").read_text())
    assert counts["weights"] == "counts"
    for m, fc in counts["categories"][c]["fits"].items():
        fs = run["sig"]["categories"][c]["fits"][m]
        assert fc["status"] == 0 and fc["cov_qual"] == 3
        for k in ("mean", "sigma", "norm"):
            a, b = fs["params"][k], fc["params"][k]
            assert abs(a["value"] - b["value"]) < 0.2 * a["error"], (m, k, a, b)
            assert b["error"] == pytest.approx(a["error"], rel=0.1), (m, k, a, b)


def test_polynomial_parametrisation_and_no_multipdf(ROOT, run, tmp_path):
    """Polynomial signal models (with pull plots) and a workspace without RooMultiPdf."""
    p = script("parametrize_signal.py", run["out"] / "signal" / "signal_fits.json", "--input",
               run["out"] / "inputs.root", "-o", tmp_path / "param", "--default-model", "pol1",
               "--model", "mean=pol2", "--formats", "png")
    assert p.returncode == 0, p.stderr[-2000:]
    par = json.loads((tmp_path / "param" / "signal_parametrisation.json").read_text())
    for cd in par["categories"].values():
        assert cd["models"]["mean"]["kind"] == "poly" and cd["models"]["mean"]["order"] == 2
        assert cd["models"]["sigma"]["kind"] == "poly" and cd["models"]["sigma"]["order"] == 1
    assert len(list((tmp_path / "param" / "plots").glob("param_*.png"))) == 7 * len(par["categories"])
    ws = tmp_path / "ws" / "w.root"
    p = script("build_workspace.py", "--input", run["out"] / "inputs.root", "--background",
               run["out"] / "background" / "background_fits.json", "--signal",
               tmp_path / "param" / "signal_parametrisation.json", "-o", ws, "--no-multipdf")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    f = ROOT.TFile.Open(str(ws))
    w = f.Get("w")
    classes = {o.ClassName() for o in w.components()}
    assert "RooMultiPdf" not in classes
    for c in par["categories"]:
        cat = w.cat(f"pdfindex_{c}")
        assert cat and cat.size() == len(run["bkg"]["categories"][c]["passing"])
        for fn in run["bkg"]["categories"][c]["passing"]:
            assert w.pdf(f"bkg_{c}_{fn}")
    f.Close()


def test_workspace_refuses_bins_wider_than_1gev(run, tmp_path):
    bkg = json.loads((run["out"] / "background" / "background_fits.json").read_text())
    c = first_category()
    e = bkg["categories"][c]["bin_edges"]
    bkg["categories"][c]["bin_edges"] = e[::2] + ([e[-1]] if (len(e) - 1) % 2 else [])
    bkg["categories"][c]["binning"] = "2 GeV bins (test)"
    (tmp_path / "bkg.json").write_text(json.dumps(bkg))
    p = script("build_workspace.py", "--input", run["out"] / "inputs.root", "--background",
               tmp_path / "bkg.json", "--signal", run["out"] / "signal_param" / "signal_parametrisation.json",
               "-o", tmp_path / "w.root")
    assert p.returncode != 0
    assert "bins wider than 1 GeV" in p.stderr and c in p.stderr and "bin-centre" in p.stderr
    assert not (tmp_path / "w.root").exists()


def test_a_category_without_a_passing_function_fails_the_case(run, tmp_path):
    """With a goodness-of-fit threshold that one category cannot meet, fit_background.py writes
    its outputs and stops with an error naming that category: an analysis case needs a passing
    function in every category (categories are never dropped)."""
    xmin, xmax = run["fit_range"]
    pvals = {c: v["fits"]["dijet4"]["pvalue"] for c, v in run["bkg"]["categories"].items()}
    worst = min(pvals, key=pvals.get)
    others = sorted(v for c, v in pvals.items() if c != worst)
    thr = 0.5 * (pvals[worst] + others[0])
    p = script("fit_background.py", run["out"] / "inputs.root", "--xmin", xmin, "--xmax", xmax,
               "--functions", "dijet4", "--pvalue-threshold", thr, "--formats", "png", "-o", tmp_path / "a")
    assert p.returncode != 0 and "the analysis case fails" in p.stderr and worst in p.stderr
    out = json.loads((tmp_path / "a" / "background_fits.json").read_text())
    assert sorted(out["categories"]) == sorted(pvals) and "dropped_categories" not in out
    assert out["categories"][worst]["passing"] == []


def test_signal_binning_must_match_data(ROOT, run, tmp_path):
    """prepare_inputs.py refuses signal histograms whose binning differs from the data."""
    from array import array
    path = tmp_path / "ZprimeQQ_M300_rebinned.root"
    f = ROOT.TFile(str(path), "RECREATE")
    lo, hi = syn.HIST_RANGE
    for name in syn.category_names().values():
        h = ROOT.TH1D(name, "", int((hi - lo) / 2), array("d", np.arange(lo, hi + 1, 2.0)))
        h.Fill(300.0)
        h.Write()
    ev = ROOT.TH1D("eventsProcessed", "", 1, 0, 1)
    ev.SetBinContent(1, 100.0)
    ev.Write()
    f.Close()
    cfg = syn.workflow_config(*run["fit_range"])
    p = script("prepare_inputs.py", "--data", run["truth"]["files"]["data"], "--signal", path,
               "--categories", cfg["CATEGORIES"], "--exclude", cfg["EXCLUDE"], "--lumi", cfg["LUMI"],
               "--signal-label", cfg["SIGNAL_LABEL"], "-o", tmp_path / "in.root")
    assert p.returncode != 0 and "different binning" in p.stderr, p.stderr[-2000:]


def test_masses_near_the_upper_edge_are_dropped(run, tmp_path):
    """A signal mass closer than --min-distance to the upper edge of the fit range is dropped."""
    bkg = json.loads((run["out"] / "background" / "background_fits.json").read_text())
    xmin = bkg["fit_range"][0]
    top = max(syn.FIT_MASSES)
    bkg["fit_range"] = [xmin, top + 5.0]  # 5 GeV above the highest mass < default distance 10
    if top + 5.0 > syn.HIST_RANGE[1] or xmin + 10.0 > min(syn.FIT_MASSES):
        pytest.skip("fit range not suitable for this check")
    (tmp_path / "bkg.json").write_text(json.dumps(bkg))
    c = first_category()
    p = script("fit_signal.py", run["out"] / "inputs.root", "--background", tmp_path / "bkg.json",
               "-o", tmp_path / "sig", "--categories", c, "--min-distance", DEFAULTS["MIN_DISTANCE"],
               "--formats", "png")
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads((tmp_path / "sig" / "signal_fits.json").read_text())
    assert top in out["categories"][c]["dropped"] and top not in out["categories"][c]["masses"]


def test_fit_signal_stops_on_a_failed_fit(run, tmp_path, monkeypatch):
    """A signal fit that fails (here: one mass made to fail the quality check) makes
    fit_signal.py write its outputs, with the fit flagged, and stop: the analysis case fails."""
    sys.path.insert(0, str(REPO / "scripts"))
    import fit_signal as FS
    c = first_category()
    masses = run["sig"]["categories"][c]["masses"]
    bad = masses[0]
    real = FS.S.fit_ok
    monkeypatch.setattr(FS.S, "fit_ok", lambda fit: real(fit) and fit["mass"] != bad)
    monkeypatch.setattr(sys, "argv", ["fit_signal.py", str(run["out"] / "inputs.root"), "--background",
                                      str(run["out"] / "background" / "background_fits.json"),
                                      "-o", str(tmp_path), "--categories", c,
                                      "--min-distance", DEFAULTS["MIN_DISTANCE"], "--formats", "png"])
    with pytest.raises(SystemExit, match="the analysis case fails"):
        FS.main()
    out = json.loads((tmp_path / "signal_fits.json").read_text())
    fits = out["categories"][c]["fits"]
    assert fits[str(bad)]["usable"] is False
    assert all(f["usable"] for m, f in fits.items() if m != str(bad))


def test_a_failed_signal_fit_fails_the_case(run, tmp_path):
    """A signal fit flagged as failed stops the parametrisation: every signal fit must pass in
    every category of an analysis case."""
    sig = json.loads((run["out"] / "signal" / "signal_fits.json").read_text())
    c = first_category()
    masses = sig["categories"][c]["masses"]
    bad = masses[len(masses) // 2]
    assert all(f["usable"] for f in sig["categories"][c]["fits"].values())
    sig["categories"][c]["fits"][str(bad)]["usable"] = False
    (tmp_path / "sig.json").write_text(json.dumps(sig))
    p = script("parametrize_signal.py", tmp_path / "sig.json", "--input", run["out"] / "inputs.root",
               "-o", tmp_path / "param", "--formats", "png")
    assert p.returncode != 0
    assert "the analysis case fails" in p.stderr and c in p.stderr and str(bad) in p.stderr
