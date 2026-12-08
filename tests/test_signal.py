"""Unit tests for dijetfit.signal (Crystal Ball fits) and the plotting helper."""
from pathlib import Path

import numpy as np
import pytest

import synthetic as syn
from conftest import make_th1
from dijetfit import signal as S
from dijetfit.plotting import fit_plot, legend_width, pull_values

TRUTH = dict(mean=300.0, sigma=25.0, alphaL=0.8, nL=5.0, alphaR=1.5, nR=4.0)  # mean: see truth_for
WEIGHT = 0.01
N_MC = 2.0e5


def truth_for(fit_range):
    """Signal truth for the Asimov tests: TRUTH, centred in the configured fit range."""
    return dict(TRUTH, mean=0.5 * (fit_range[0] + fit_range[1]))


def test_numpy_crystal_ball_matches_roofit(ROOT):  # pure function test, no fit range involved
    x = ROOT.RooRealVar("x_cb", "", 100.0, 700.0)
    pars = {k: ROOT.RooRealVar(f"{k}_cb", "", v) for k, v in TRUTH.items()}
    cb = ROOT.RooCrystalBall("cb_t", "", x, *[pars[k] for k in S.CB_PARAMS[:6]])
    ms = np.array([155.0, 230.0, 279.0, 300.0, 333.0, 400.0, 590.0])
    ref = []
    for m in ms:
        x.setVal(m)
        ref.append(cb.getVal())  # unnormalised value
    assert syn.crystal_ball(ms, **TRUTH) == pytest.approx(np.array(ref), rel=1e-10)


def fit_edges(fit_range):
    xmin, xmax = fit_range
    return np.linspace(xmin, xmax, int(round(xmax - xmin)) + 1)  # 1 GeV bins


def asimov_template(ROOT, fit_range, name):
    """Weighted Asimov template over the fit range: MC counts = N_MC x probability integrated over
    each bin, each event with weight WEIGHT (contents = WEIGHT x counts, errors =
    sqrt(WEIGHT^2 x counts)). Fitted with bin integration (fixture `integrate_bins`), the truth
    is recovered exactly; with bin-centre evaluation it is recovered up to the small O(w^2)
    approximation (see test_background.test_bin_centre_evaluation_at_1gev)."""
    truth = truth_for(fit_range)
    edges = fit_edges(fit_range)
    f = lambda m: syn.crystal_ball(m, **truth)  # noqa: E731
    counts = N_MC * syn.bin_integrals(f, edges) / syn.bin_integrals(f, list(fit_range), nsub=4000)[0]
    return make_th1(ROOT, name, edges, WEIGHT * counts, errors=WEIGHT * np.sqrt(counts))


@pytest.fixture
def integrate_bins(monkeypatch):
    """Integrate the pdf over the bins also for 1 GeV bins."""
    from dijetfit import background as B
    monkeypatch.setattr(B, "BIN_INTEGRATION_ABOVE", 0.5)


def test_common_weight(ROOT, fit_range):
    h = asimov_template(ROOT, fit_range, "cw")
    assert S.common_weight(h) == pytest.approx(WEIGHT)
    h.SetBinError(100, 2 * h.GetBinError(100))
    assert S.common_weight(h) is None


@pytest.mark.parametrize("mode", ["sumw2", "counts"])
def test_fit_recovers_truth_on_asimov(ROOT, fit_range, integrate_bins, mode):
    h = asimov_template(ROOT, fit_range, f"asimov_{mode}")
    truth = truth_for(fit_range)
    r = S.fit_signal(ROOT, h, truth["mean"], f"t_{mode}", weights=mode)
    assert r["status"] == 0 and r["cov_qual"] == 3 and not r["params_at_limit"]
    assert r["n_errors"] == 0 and not r["fixed"]
    assert r["weights_mode"] == mode and r["bin_integration"]
    # Minuit stops at EDM < 1e-3, i.e. within ~0.05 sigma of the exact minimum
    for k, v in truth.items():
        assert abs(r["params"][k]["value"] - v) < 0.1 * r["params"][k]["error"], k
    assert abs(r["params"]["norm"]["value"] - h.Integral()) < 0.1 * r["params"]["norm"]["error"]
    assert r["chi2"] < 0.05  # zero up to Minuit's convergence tolerance


def test_sumw2_and_counts_give_the_same_uncertainties(ROOT, fit_range, integrate_bins):
    """For uniform weights, SumW2-corrected errors equal the MC-statistics errors."""
    h = asimov_template(ROOT, fit_range, "asimov_err")
    m = truth_for(fit_range)["mean"]
    a = S.fit_signal(ROOT, h, m, "t_e1", weights="sumw2")
    b = S.fit_signal(ROOT, h, m, "t_e2", weights="counts")
    c = S.fit_signal(ROOT, h, m, "t_e3", weights="none")
    # equal up to the numerical precision of Hesse's finite-difference second derivatives
    for k in S.ALL_PARAMS:
        assert a["params"][k]["error"] == pytest.approx(b["params"][k]["error"], rel=0.05), k
    # without correction the errors are wrong by ~1/sqrt(w): exactly for the (parabolic) yield and
    # mean; for the other parameters the flat weighted likelihood also distorts Hesse's estimate
    for k in ("norm", "mean"):
        assert c["params"][k]["error"] == pytest.approx(b["params"][k]["error"] / np.sqrt(WEIGHT), rel=0.02), k
    for k in S.ALL_PARAMS:
        assert c["params"][k]["error"] > 0.8 * b["params"][k]["error"] / np.sqrt(WEIGHT), k
    # norm uncertainty = MC statistics: weight x sqrt(N_MC in the range)
    assert b["params"]["norm"]["error"] == pytest.approx(WEIGHT * np.sqrt(h.Integral() / WEIGHT), rel=0.02)


def test_unconverged_fit_is_repeated(ROOT, fit_range, monkeypatch):
    """A minimisation that ends with status != 0 is repeated from where it stopped, before the
    next step of the fit; the result counts only if the repetition ends with status 0."""
    h = asimov_template(ROOT, fit_range, "asimov_retry")
    m = truth_for(fit_range)["mean"]
    ref = S.fit_signal(ROOT, h, m, "t_r0")
    assert all(st["retries"] == 0 for st in ref["stages"])

    class Unconverged:  # a fit result that reports Minuit status 3 (EDM above the tolerance)
        def __init__(self, r):
            self._r = r

        def status(self):
            return 3

        def __getattr__(self, name):
            return getattr(self._r, name)

    real, calls = ROOT.RooExtendPdf.fitTo, []

    def fake(self, *args, **kw):
        r = real(self, *args, **kw)
        calls.append(1)
        return Unconverged(r) if len(calls) == 3 else r  # the first minimisation of stage 3 fails

    monkeypatch.setattr(ROOT.RooExtendPdf, "fitTo", fake)
    r = S.fit_signal(ROOT, h, m, "t_r1")
    assert len(r["stages"]) == len(ref["stages"])
    assert r["stages"][2]["retries"] == 1 and r["stages"][2]["status"] == 0
    assert S.fit_ok(r) and r["status"] == 0


def test_fit_that_never_converges_fails(ROOT, fit_range, monkeypatch):
    """If every repetition of a minimisation ends with status != 0, the fit is not rescued: each
    stage records MAX_RETRIES repetitions and the final fit fails (status != 0)."""
    h = asimov_template(ROOT, fit_range, "asimov_noconv")
    m = truth_for(fit_range)["mean"]

    class Unconverged:
        def __init__(self, r):
            self._r = r

        def status(self):
            return 3

        def __getattr__(self, name):
            return getattr(self._r, name)

    real, calls = ROOT.RooExtendPdf.fitTo, []

    def fake(self, *args, **kw):
        calls.append(1)
        return Unconverged(real(self, *args, **kw))

    monkeypatch.setattr(ROOT.RooExtendPdf, "fitTo", fake)
    r = S.fit_signal(ROOT, h, m, "t_nc")
    assert all(st["retries"] == S.MAX_RETRIES and st["status"] == 3 for st in r["stages"])
    assert len(calls) == len(r["stages"]) * (S.MAX_RETRIES + 1)
    assert r["status"] == 3 and not S.fit_ok(r)


def test_undetermined_tail_is_fixed(ROOT, fit_range):
    """A right tail starting beyond the fit range is fixed, not left floating."""
    edges = fit_edges(fit_range)
    # peak 40 GeV below the upper edge; right tail onset at mean + 3 sigma = upper edge + 35 GeV
    truth = dict(TRUTH, mean=fit_range[1] - 40.0, alphaR=3.0)
    c = 0.5 * (edges[:-1] + edges[1:])
    counts = 1e5 * syn.crystal_ball(c, **truth) / syn.crystal_ball(c, **truth).sum()
    h = make_th1(ROOT, "tail", edges, counts)
    r = S.fit_signal(ROOT, h, truth["mean"], "t_tail")
    assert r["status"] == 0 and r["cov_qual"] == 3
    assert {"alphaR", "nR"} <= set(r["fixed"])
    assert r["fixed"]["alphaR"]["reason"] == "tail outside the fit range"
    # deliberately fixed tail parameters do not count as "at a limit": the fit passes
    assert not set(r["fixed"]) & set(r["params_at_limit"]) and S.fit_ok(r)


def test_left_tail_outside_the_range_is_fixed(ROOT, fit_range):
    """The same for a left tail starting below the lower edge of the fit range."""
    edges = fit_edges(fit_range)
    # peak 40 GeV above the lower edge; left tail onset at mean - 3 sigma = lower edge - 35 GeV
    truth = dict(TRUTH, mean=fit_range[0] + 40.0, alphaL=3.0)
    c = 0.5 * (edges[:-1] + edges[1:])
    counts = 1e5 * syn.crystal_ball(c, **truth) / syn.crystal_ball(c, **truth).sum()
    h = make_th1(ROOT, "ltail", edges, counts)
    r = S.fit_signal(ROOT, h, truth["mean"], "t_ltail")
    assert r["status"] == 0 and r["cov_qual"] == 3
    assert {"alphaL", "nL"} <= set(r["fixed"])
    assert r["fixed"]["alphaL"]["reason"] == "tail outside the fit range"
    assert not set(r["fixed"]) & set(r["params_at_limit"]) and S.fit_ok(r)


def test_tail_running_to_its_limit_is_fixed_there(ROOT, fit_range, monkeypatch):
    """A Gaussian right side (no power-law tail inside the range) with a narrowed alpha range
    (0.1-3; the Gaussian side wants alphaR ~ 5): alphaR runs to the upper limit of its range and
    is fixed there; the fit passes."""
    monkeypatch.setitem(S.RANGES, "alpha", (0.1, 3.0))
    edges = fit_edges(fit_range)
    width = (fit_range[1] - fit_range[0]) / 20  # the onset at alpha_max * sigma stays inside
    truth = dict(TRUTH, mean=0.5 * (fit_range[0] + fit_range[1]), sigma=width, alphaR=50.0)
    c = 0.5 * (edges[:-1] + edges[1:])
    counts = 1e5 * syn.crystal_ball(c, **truth) / syn.crystal_ball(c, **truth).sum()
    h = make_th1(ROOT, "gtail", edges, counts)
    r = S.fit_signal(ROOT, h, truth["mean"], "t_gtail")
    assert r["fixed"]["alphaR"]["reason"] == "at upper limit"
    assert r["fixed"]["alphaR"]["value"] == pytest.approx(S.RANGES["alpha"][1])
    assert not set(r["fixed"]) & set(r["params_at_limit"]) and S.fit_ok(r)


def test_working_ranges_and_their_widening():
    """The working ranges of mean and sigma come from the start values (not clipped to the
    physical limits); a value at a bound that is not a limit widens that bound (sigma x 2 or / 2,
    mean by 3 sigma_start), never beyond the limit; a value at a limit, at a bound beyond it, or
    inside the range changes nothing."""
    limits = dict(mean=(240.0, 560.0), sigma=(8.0, 160.0))
    assert S.working_ranges(400.0, 20.0) == dict(mean=[340.0, 460.0], sigma=[4.0, 60.0])
    r = dict(mean=[340.0, 460.0], sigma=[8.0, 60.0])
    assert S.widen_ranges(dict(mean=400.0, sigma=30.0), r, limits, 20.0) == []
    ch = S.widen_ranges(dict(mean=460.0, sigma=60.0), r, limits, 20.0)
    assert ch == [("mean", "upper", 460.0, 520.0), ("sigma", "upper", 60.0, 120.0)]
    assert r == dict(mean=[340.0, 520.0], sigma=[8.0, 120.0])
    ch = S.widen_ranges(dict(mean=340.0, sigma=120.0), r, limits, 20.0)
    assert ch == [("mean", "lower", 340.0, 280.0), ("sigma", "upper", 120.0, 160.0)]  # capped
    assert S.widen_ranges(dict(mean=300.0, sigma=160.0), r, limits, 20.0) == []  # at the limit
    assert S.widen_ranges(dict(mean=300.0, sigma=8.0), r, limits, 20.0) == []  # at the limit
    r = dict(mean=[340.0, 460.0], sigma=[20.0, 60.0])
    assert S.widen_ranges(dict(mean=400.0, sigma=20.1), r, limits, 20.0) == [("sigma", "lower", 20.0, 10.0)]
    r = dict(mean=[340.0, 460.0], sigma=[4.0, 200.0])  # initial range beyond the limits
    assert S.widen_ranges(dict(mean=400.0, sigma=200.0), r, limits, 20.0) == []
    assert S.widen_ranges(dict(mean=400.0, sigma=4.0), r, limits, 20.0) == []


def test_sigma_range_from_a_bad_width_estimate_is_widened(ROOT, fit_range, integrate_bins, monkeypatch):
    """A width estimate 4 times too small (a noisy template) puts the true sigma above the
    working range: sigma runs into its upper bound, the range is widened and the fit repeated;
    the result is that of a fit with a good estimate, and the fit passes."""
    h = asimov_template(ROOT, fit_range, "asimov_siglim")
    m = truth_for(fit_range)["mean"]
    ref = S.fit_signal(ROOT, h, m, "t_sigref")
    assert ref["ranges_widened"] == [] and S.fit_ok(ref)
    orig = S.start_values
    monkeypatch.setattr(S, "start_values", lambda hist: (orig(hist)[0], orig(hist)[1] / 4))
    r = S.fit_signal(ROOT, h, m, "t_siglim")
    assert [(w["param"], w["side"]) for w in r["ranges_widened"]][0] == ("sigma", "upper")
    assert r["ranges"]["sigma"][1] > TRUTH["sigma"] and S.fit_ok(r)
    for k in S.CB_PARAMS:
        assert r["params"][k]["value"] == pytest.approx(ref["params"][k]["value"], rel=1e-3), k


def test_mean_range_from_a_bad_peak_estimate_is_widened(ROOT, fit_range, integrate_bins, monkeypatch):
    """The same for the mean: a peak estimate 4 sigma_start below the true mean."""
    h = asimov_template(ROOT, fit_range, "asimov_meanlim")
    m = truth_for(fit_range)["mean"]
    orig = S.start_values

    def low_peak(hist):
        pk, s = orig(hist)
        return pk - 4 * 0.75 * s, s  # fit_signal uses 0.75 x the FWHM-based width

    monkeypatch.setattr(S, "start_values", low_peak)
    r = S.fit_signal(ROOT, h, m, "t_meanlim")
    assert ("mean", "upper") in [(w["param"], w["side"]) for w in r["ranges_widened"]]
    assert S.fit_ok(r) and r["params"]["mean"]["value"] == pytest.approx(m, abs=0.5)


def test_core_parameter_at_its_physical_limit_fails_the_fit(ROOT, fit_range, monkeypatch):
    """A floating parameter that ends at its physical limit fails the fit even with status 0 and
    covQual 3: a width estimate 4 times too small, and a sigma limit (lowered for the test)
    between the initial working range and the true sigma; the range is widened up to the limit
    and no further."""
    h = asimov_template(ROOT, fit_range, "asimov_physlim")
    m = truth_for(fit_range)["mean"]
    orig = S.start_values
    monkeypatch.setattr(S, "start_values", lambda hist: (orig(hist)[0], orig(hist)[1] / 4))
    hi0 = S.working_ranges(0.0, 0.75 * S.start_values(h)[1])["sigma"][1]  # fit_signal: 0.75 x
    limit = 0.5 * (hi0 + TRUTH["sigma"])
    assert hi0 < limit < TRUTH["sigma"]
    monkeypatch.setattr(S, "SIGMA_REL_LIMITS", (0.02, limit / m))
    r = S.fit_signal(ROOT, h, m, "t_physlim")
    assert r["ranges_widened"][-1]["new"] == pytest.approx(limit)
    assert r["ranges"]["sigma"][1] == pytest.approx(limit) == r["limits"]["sigma"][1]
    assert "sigma" in r["params_at_limit"]
    assert not S.fit_ok(r)


class _CovNotAccurate:
    """A fit result that reports covariance quality 2 (not positive definite, forced)."""

    def __init__(self, r):
        self._r = r

    def covQual(self):
        return 2

    def __getattr__(self, name):
        return getattr(self._r, name)


def test_undetermined_tail_is_fixed_when_the_covariance_is_not_accurate(ROOT, fit_range, monkeypatch):
    """covQual != 3 with a tail parameter not determined by the template (relative uncertainty
    > 100%; mimicked here for nR): that parameter is fixed at its value and the fit repeated; the
    repeated fit counts (it passes with covQual 3)."""
    h = asimov_template(ROOT, fit_range, "asimov_cov")
    m = truth_for(fit_range)["mean"]
    real = ROOT.RooExtendPdf.fitTo

    def fake(self, *args, **kw):
        r = real(self, *args, **kw)
        nR = self.getVariables().find("nR_t_cov")
        if nR.isConstant():
            return r
        nR.setError(3 * abs(nR.getVal()))
        return _CovNotAccurate(r)

    monkeypatch.setattr(ROOT.RooExtendPdf, "fitTo", fake)
    r = S.fit_signal(ROOT, h, m, "t_cov")
    assert r["fixed"]["nR"]["reason"] == "not determined (covariance not accurate)"
    assert r["stages"][-1]["fixed"] == ["nR"]
    assert r["cov_qual"] == 3 and S.fit_ok(r)


def test_covariance_not_accurate_without_an_undetermined_tail_fails(ROOT, fit_range, monkeypatch):
    """If no tail parameter has a relative uncertainty above 100%, nothing is fixed and the fit
    fails with covQual != 3."""
    h = asimov_template(ROOT, fit_range, "asimov_cov2")
    m = truth_for(fit_range)["mean"]
    real = ROOT.RooExtendPdf.fitTo
    monkeypatch.setattr(ROOT.RooExtendPdf, "fitTo", lambda self, *a, **kw: _CovNotAccurate(real(self, *a, **kw)))
    r = S.fit_signal(ROOT, h, m, "t_cov2")
    assert not any(f["reason"].startswith("not determined") for f in r["fixed"].values())
    assert r["cov_qual"] == 2 and not S.fit_ok(r)


def test_fit_ok_criteria():
    """The pass criteria of a signal fit: status 0, covariance quality 3, no floating parameter at
    a limit; each one alone fails the fit."""
    good = dict(status=0, cov_qual=3, params_at_limit=[])
    assert S.fit_ok(good)
    assert not S.fit_ok(dict(good, status=3))
    assert not S.fit_ok(dict(good, status=-1))
    assert not S.fit_ok(dict(good, cov_qual=2))
    assert not S.fit_ok(dict(good, params_at_limit=["sigma"]))


def test_pull_values():
    """Pull = (data - fit) / data error; a bin without error has no pull."""
    assert pull_values([10.0, 4.0, 0.0], [2.0, 2.0, 0.0], [8.0, 7.0, 0.5]) == [1.0, -1.5, None]


def test_legend_width_follows_the_longest_entry():
    """Short entries keep the former width; a long signal description gets a wider legend (it
    was cut at the right edge of the plot), up to a maximum."""
    assert legend_width(["data", "fit"]) == pytest.approx(0.39)
    wide = legend_width(["RS graviton, M = 400 GeV (#sigma = 1 nb)", "Crystal Ball fit"])
    assert 0.6 < wide <= 0.70
    assert legend_width(["x" * 200]) == 0.70


def test_fit_plot_writes_files(ROOT, tmp_path):
    edges = [0.0, 1.0, 2.0, 3.0]
    h = make_th1(ROOT, "plot", edges, [10.0, 20.0, 15.0])
    fit_plot(ROOT, str(tmp_path / "p"), ["png", "pdf"], h, [11.0, 19.0, 15.0],
             ([0.0, 3.0], [12.0, 14.0]), ["label"])
    assert (tmp_path / "p.png").stat().st_size > 1000
    assert (tmp_path / "p.pdf").stat().st_size > 1000


def test_fit_plot_has_a_pull_sub_pad(ROOT, tmp_path):
    """Every fit plot has a pull sub-pad with (data - fit) / data error per bin (0 where the bin
    has no error)."""
    edges = [0.0, 1.0, 2.0, 3.0, 4.0]
    h = make_th1(ROOT, "pullplot", edges, [10.0, 20.0, 15.0, 0.0])
    h.SetBinError(4, 0.0)
    expected = [11.0, 19.0, 12.0, 1.0]
    fit_plot(ROOT, str(tmp_path / "p"), ["root"], h, expected, ([0.0, 4.0], [12.0, 14.0]), ["label"])
    f = ROOT.TFile.Open(str(tmp_path / "p.root"))
    c = f.Get("c_pullplot")
    pads = {p.GetName(): p for p in c.GetListOfPrimitives() if p.InheritsFrom("TPad")}
    assert set(pads) == {"top", "bot"}
    assert pads["bot"].GetYlowNDC() == pytest.approx(0) and pads["bot"].GetHNDC() < pads["top"].GetHNDC()
    pull = [p for p in pads["bot"].GetListOfPrimitives() if p.GetName() == "pullplot_pull"][0]
    want = [(h.GetBinContent(i) - expected[i - 1]) / h.GetBinError(i) for i in range(1, 4)] + [0.0]
    assert [pull.GetBinContent(i) for i in range(1, 5)] == pytest.approx(want)
    f.Close()


def test_procedure_notes_list_widened_ranges_and_covariance_fixes():
    """fit_signal.py reports the widened ranges and the tails fixed for the covariance (log, plot,
    summary); the standard tail fixes are not listed."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import fit_signal as FS
    fit = dict(ranges_widened=[dict(param="sigma", side="upper", old=37.26, new=74.52)],
               fixed={"nL": dict(value=100.0, reason="at upper limit"),
                      "nR": dict(value=14.1, reason="not determined (covariance not accurate)")})
    assert FS.procedure_notes(fit) == ["sigma range widened (upper bound 37.26 -> 74.52)",
                                       "nR fixed at 14.1 (covariance not accurate)"]
    assert FS.procedure_notes(dict(ranges_widened=[], fixed={})) == []
