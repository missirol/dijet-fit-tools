"""Unit tests for dijetfit.combine and the Combine scripts: datacard text, bias-test statistics,
expected-limit helpers."""
import math

import pytest

from dijetfit import combine as C


def test_datacard_text():
    card = C.datacard_text("CAT_A", "../ws/w.root")
    lines = [ln.split() for ln in card.splitlines()]
    assert ["imax", "1"] == lines[1][:2] and ["jmax", "1"] == lines[2][:2]
    shapes = [ln for ln in lines if ln and ln[0] == "shapes"]
    assert shapes == [["shapes", "ZprimeQQ", "CAT_A", "../ws/w.root", "w:ZprimeQQ_CAT_A"],
                      ["shapes", "bkg", "CAT_A", "../ws/w.root", "w:bkg_CAT_A"],
                      ["shapes", "data_obs", "CAT_A", "../ws/w.root", "w:data_obs_CAT_A"]]
    rows = {ln[0]: ln[1:] for ln in lines if ln and ln[0] in ("observation", "rate")}
    assert rows == {"observation": ["-1"], "rate": ["1", "1"]}
    proc = [ln[1:] for ln in lines if ln and ln[0] == "process"]
    assert proc == [["ZprimeQQ", "bkg"], ["0", "1"]]  # signal = process 0 (scaled by r)
    assert ["pdfindex_CAT_A", "discrete"] in lines
    assert not any(ln and ln[-1] in ("lnN", "shape", "param") for ln in lines)  # no systematics


def test_pull_uses_the_error_on_the_side_of_the_truth():
    assert C.pull(1.2, 1.0, err_lo=0.1, err_hi=0.4) == pytest.approx(2.0)   # above: lower error
    assert C.pull(0.6, 1.0, err_lo=0.1, err_hi=0.4) == pytest.approx(-1.0)  # below: upper error
    assert C.pull(0.6, 1.0, err_lo=0.1, err_hi=0.0) is None
    assert C.pull(0.6, 1.0, err_lo=0.1, err_hi=float("nan")) is None


def test_mean_and_error_and_median():
    s = C.mean_and_error([1.0, 2.0, 3.0, 4.0])
    assert s["n"] == 4 and s["mean"] == pytest.approx(2.5)
    assert s["std"] == pytest.approx(math.sqrt(5 / 3))
    assert s["mean_err"] == pytest.approx(s["std"] / 2)
    assert C.median([3.0, 1.0, 2.0]) == 2.0 and C.median([4.0, 1.0, 2.0, 3.0]) == 2.5
    assert math.isnan(C.median([]))


def test_discrete_profiling_options_are_pairs():
    o = C.DISCRETE_PROFILING_OPTIONS
    assert o[0] == "--cminDefaultMinimizerStrategy"
    assert all(o[i] == "--X-rtd" for i in range(2, len(o), 2))


def test_bias_test_generators():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import bias_test as BT
    meta = dict(categories=dict(
        a=dict(default_index=0, index_to_function={"0": "dijet6", "1": "ua26", "2": "ua25"}),
        b=dict(default_index=0, index_to_function={"0": "moddijet5", "1": "dijet5", "2": "ua24"}),
        c=dict(default_index=0, index_to_function={"0": "dijet5", "1": "moddijet5"})))
    assert BT.gen_indices(meta, "default") == dict(a=0, b=0, c=0)
    assert BT.gen_indices(meta, "alt2") == dict(a=2, b=2, c=0)
    # highest order of the family in each envelope, the default if the family is missing
    assert BT.gen_indices(meta, "family-ua2") == dict(a=1, b=2, c=0)
    assert BT.gen_indices(meta, "family-dijet") == dict(a=0, b=1, c=0)
    assert BT.gen_indices(meta, "family-moddijet") == dict(a=0, b=0, c=1)


def test_bias_test_log_fit_counts(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import bias_test as BT
    log = tmp_path / "combine.log"
    log.write_text("$ combine -M GenerateOnly ws.root -t 3 -n .gen\nGenerate toy 1/3\n"
                   "$ combine -M MultiDimFit ws.root -t 3 --algo none -n .envelope\n"
                   + " --- MultiDimFit ---\nbest fit parameter values: \n   r : +1.0\n" * 2
                   + "MultiDimFit failed\n"
                   "$ combine -M MultiDimFit ws.root -t 3 --algo none -n .fixed\n"
                   + " --- MultiDimFit ---\nbest fit parameter values: \n   r : +1.0\n" * 3)
    assert BT.log_fit_counts(log, "envelope") == dict(ok=2, failed=1, found=True)
    assert BT.log_fit_counts(log, "fixed") == dict(ok=3, failed=0, found=True)
    assert BT.log_fit_counts(log, "pull")["found"] is False
    # Combine's actual layout: after a failure, 'best fit parameter values' is printed again with
    # the previous toy's values (one print per toy); that print is not a success
    fit = " --- MultiDimFit ---\nbest fit parameter values: \n   r : +1.0\nDoing initial fit: \n"
    log.write_text("$ combine -M MultiDimFit ws.root -t 4 --algo none -n .fixed\n" + fit * 2
                   + " WARNING: MultiDimFit failed\n" + fit * 2)
    assert BT.log_fit_counts(log, "fixed") == dict(ok=3, failed=1, found=True)


def test_expected_limits_mass_grid_and_completeness():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import expected_limits as EL
    assert EL.mass_grid(200, 500, 25) == list(range(200, 501, 25))
    assert EL.mass_grid(200, 510, 100) == [200, 300, 400, 500, 510]  # upper end always included
    with pytest.raises(ValueError):
        EL.mass_grid(200, 500, 0)
    good = {"0.025": 0.5, "0.16": 0.7, "0.5": 1.0, "0.84": 1.4, "0.975": 1.9}
    assert EL.is_complete(good)
    assert not EL.is_complete({k: v for k, v in good.items() if k != "0.975"})  # a missing quantile
    assert not EL.is_complete(dict(good, **{"0.16": 1.2}))  # not ordered
    assert not EL.is_complete(dict(good, **{"0.025": 0.0}))  # not positive



def test_bias_summary_by_hand():
    """bias = (mean r - mu) / std(r) over the toys inside the r range (a fit at the boundary of
    the range failed and is left out), with uncertainty 1/sqrt(N)."""
    import math
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import bias_test as BT
    s = BT.summarise([0.0, 1.0, 2.0, 5.0, 10.0, -10.0], mu=1.0, rrange=(-10.0, 10.0))
    # toys used: 0, 1, 2, 5 -> mean 2, std sqrt(((-2)^2 + (-1)^2 + 0 + 3^2) / 3) = sqrt(14/3)
    assert s["n"] == 4 and s["n_at_boundary"] == 2
    assert s["mean"] == 2.0 and s["std"] == math.sqrt(14 / 3)
    assert s["bias_over_sigma"] == (2.0 - 1.0) / math.sqrt(14 / 3)
    assert s["bias_over_sigma_err"] == 0.5
    assert s["median_bias_over_sigma"] == (1.5 - 1.0) / math.sqrt(14 / 3)
    empty = BT.summarise([10.0], mu=1.0, rrange=(-10.0, 10.0))
    assert empty["n"] == 0 and math.isnan(empty["bias_over_sigma"])


def test_bias_threshold_is_a_warning_above_half_a_sigma():
    """The agreed threshold: |bias| > 0.5 sigma is flagged (a warning); exactly 0.5 and an
    undefined bias are not."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import bias_test as BT
    assert BT.BIAS_THRESHOLD == 0.5
    assert BT.above_threshold(0.51, 0.5) and BT.above_threshold(-0.51, 0.5)
    assert not BT.above_threshold(0.5, 0.5) and not BT.above_threshold(-0.49, 0.5)
    assert not BT.above_threshold(float("nan"), 0.5)


def test_bias_rfit_plot_expected_toys(ROOT):
    """The Gaussian fit of the r_fit plots: the expected toys per bin (pull sub-pad) add up to
    the toys in the range, and follow the histogram (regression: they were off by the bin width)."""
    import sys
    from pathlib import Path
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import bias_test as BT
    v = np.random.default_rng(3).normal(1.0, 0.1, 2000)
    h, f, expected = BT.binned_gauss_fit(ROOT, "t_rfit", "r", v, 0.6, 1.4)
    n = h.Integral()
    assert sum(expected) == pytest.approx(n, rel=0.02)
    peak = h.FindFixBin(1.0)
    assert expected[peak - 1] == pytest.approx(h.GetBinContent(peak), rel=0.15)
    assert f.GetParameter(1) == pytest.approx(1.0, abs=0.01)


def test_bias_test_asimov_result_validity():
    """The Asimov fit for sigma_r (MultiDimFit --algo singles) is valid only with a result and two
    positive uncertainties inside the r range; otherwise bias_test.py tries a narrower range
    (outputs as printed by Combine 11.1.0 on a full-data case)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import bias_test as BT
    ok = " --- MultiDimFit ---\nbest fit parameter values and profile-likelihood uncertainties: \n" \
         "   r :    +1.019   -0.711/+0.660 (68%)\n"
    problem, res = BT.asimov_result(ok, -20, 20)
    assert problem == "" and res == dict(r=1.019, err_lo=0.711, err_hi=0.660, sigma=pytest.approx(0.6855))
    failed = "Doing initial fit: \n ---------------------------\n WARNING: MultiDimFit failed\n"
    assert BT.asimov_result(failed, -20, 20) == ("no fit result", None)
    edge = ("[ERROR] Closed range without finding crossing! \n --- MultiDimFit ---\n"
            " Warning - No valid high-error found, will report difference to maximum of range for : r\n"
            "   r :    +1.000   -0.029/+19.000 (68%)\n")
    problem, res = BT.asimov_result(edge, -20, 20)
    assert res is None and "edge of the range" in problem
    low_edge = "   r :    +1.000   -21.000/+0.099 (68%)\n"  # error down to rMin, no warning printed
    assert BT.asimov_result(low_edge, -20, 20)[1] is None
    assert BT.asimov_result("   r :    +1.000   -0.000/+0.000 (68%)\n", -20, 20)[1] is None
    # the ranges are tried from the widest, all contain mu = 1 and get narrower
    rr = BT.ASIMOV_R_RANGES
    assert all(lo < 1 < hi for lo, hi in rr)
    assert all(b[1] - b[0] < a[1] - a[0] for a, b in zip(rr, rr[1:]))
