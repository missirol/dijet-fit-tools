#!/usr/bin/env python3
"""Step 8: bias test of the signal strength with CMS Combine (all categories combined).

For every signal mass M and injected signal strength mu, Combine generates pseudo-data
(binned toys, `combine -M GenerateOnly --expectSignal mu`) from the combined workspace of
make_datacards.py: background = the functions selected by the index (by default the default
function of every category, with the parameters of the fit to data stored in the workspace),
signal = mu x the signal model for sigma = 1 nb at M. The background parameters and yields are
free and uncorrelated across the categories; with a trigger turn-on, its nuisances are at their
nominal values in the generation (--toysNoSystematics) and Gaussian-constrained in the fits;
r is common to all categories.

Every toy is fitted with signal + background, r floating:
  envelope  the background function is profiled (RooMultiPdf, discrete profiling, Combine's
            penalty of 0.5 per parameter on -log L), as in the analysis;
  fixed     the background is fixed to the generating function (its parameters float): a
            reference, which separates any bias of the envelope from that of the fit itself.
Best fits only (MultiDimFit --algo none); the functions chosen by the envelope are recorded.

The bias is measured by the mean of (r_fit - mu) in units of the standard deviation of r_fit
over the toys (the actual statistical uncertainty, including the effect of the envelope). Its
uncertainty is 1/sqrt(N toys). A bias above --bias-threshold (default 0.5 sigma) in absolute
value is shown in the plots and reported with a warning; it does not fail the bias test.
For reference: a bias b (in units of sigma) added in quadrature increases the total uncertainty
by sqrt(1 + b^2) - 1, i.e. 1% for b = 0.14 (a stricter threshold used in some analyses) and
12% for b = 0.5; a Gaussian 68% interval shifted by b covers the true value with probability
68.3% (b = 0), 67.8% (0.14), 62.5% (0.5).

With --pull-toys K, the first K toys of each point are also fitted with uncertainties
(FitDiagnostics --robustFit 1, envelope; ~1 minute per toy; FitDiagnostics of Combine 11.1.0
crashes on workspaces with Gaussian-constrained nuisances such as a trigger turn-on): pull = (r_fit - mu) / sigma, with
the uncertainty on the side of the injected value. The default Hesse/Minos errors are not usable
with the envelope (the function index changes during the error scan).

The expected uncertainty sigma_r at each mass (Asimov data, mu = 1, envelope, --robustFit) is
measured first (MultiDimFit --algo singles, in the r ranges of ASIMOV_R_RANGES in turn until the
fit and both uncertainties are valid, i.e. positive and inside the range); the range of r in the
fits is mu +- R_RANGE_SIGMAS x sigma_r.

Outputs (in --outdir):
  bias_results.json     per point: settings, per-toy results, summary statistics (with
                        `above_threshold`); `points_above_threshold`: the points with a warning;
                        `asimov`: per mass, r, err_lo, err_hi, sigma and the r range used (r_range)
  bias_summary.md       tables, and the list of points above the threshold
  plots/rfit_<gen>_<fit>_M<M>_mu<mu>.png   distribution of r_fit with a Gaussian fit
  plots/pull_<gen>_M<M>_mu<mu>.png         pull distributions (with --pull-toys)
  plots/bias_summary_<gen>.png             bias vs mass for all mu
  work/                 Combine outputs and logs

With --resume, an interrupted run is continued: rerun it with the same arguments and
--resume. Every finished Combine job (and Asimov fit) leaves a marker file (done.json) with its
settings; jobs whose marker matches the current settings (workspace, seed, toys, r range,
generating functions, fits, pull toys, and the exact Combine commands with all their options) and
whose output files still exist are not run again, everything else is.
"""
import argparse
import itertools
import json
import math
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dijetfit import combine as C  # noqa: E402
from dijetfit.common import read_json, setup_root, write_json  # noqa: E402
from dijetfit.plotting import fit_plot  # noqa: E402

R_RANGE_SIGMAS = 20.0
# r ranges of the Asimov fit for sigma_r, tried in turn (around the injected mu = 1)
ASIMOV_R_RANGES = ((-20, 20), (-4, 6), (-1, 3), (0.5, 1.5))
BIAS_THRESHOLD = 0.5  # default of --bias-threshold (warning, not a failure)


def fmt_mu(mu):
    return f"{mu:g}".replace(".", "p").replace("-", "m")


def gen_indices(meta, gen):
    """Index of the generating function per category: 'default', 'altK' (the K-th alternate
    of every category, or its default if it has fewer alternates), or 'family-NAME' (the
    highest-order function of family NAME in the envelope of every category, or its default if
    the family is not in it)."""
    out = {}
    for c, v in meta["categories"].items():
        n = len(v["index_to_function"])
        if gen == "default":
            out[c] = v["default_index"]
        elif gen.startswith("family-"):
            fam = gen.split("-", 1)[1]
            cand = [(int(re.fullmatch(rf"{re.escape(fam)}(\d+)", f).group(1)), int(i))
                    for i, f in v["index_to_function"].items()
                    if re.fullmatch(rf"{re.escape(fam)}\d+", f)]
            out[c] = max(cand)[1] if cand else v["default_index"]
        else:
            k = int(re.fullmatch(r"alt(\d+)", gen).group(1))
            out[c] = k if k < n else v["default_index"]
    return out


def asimov_result(text, rmin, rmax):
    """(problem, result) of an Asimov fit from its MultiDimFit --algo singles output: result
    dict(r, err_lo, err_hi, sigma), or None with the reason. An uncertainty that is not positive
    or reaches the edge of the r range [rmin, rmax] (a failed error scan) is not valid."""
    m = re.findall(r"^\s*r\s*:\s*([-+0-9.eE]+)\s+-([0-9.eE+]+)/\+([0-9.eE+]+)", text, re.M)
    if not m or "MultiDimFit failed" in text:
        return "no fit result", None
    r, lo, hi = map(float, m[-1])
    tol = 1e-3 * (rmax - rmin)
    if not all(math.isfinite(v) for v in (r, lo, hi)) or lo <= 0 or hi <= 0:
        # a failed error scan (e.g. -0/+0) would collapse the r range of every toy fit
        return f"no valid uncertainty (r = {r}, -{lo}/+{hi})", None
    if "No valid" in text or r - lo <= rmin + tol or r + hi >= rmax - tol:
        # an error that reaches the edge of the range would widen the r range of the toy fits
        return f"uncertainty reaches the edge of the range (r = {r}, -{lo}/+{hi})", None
    return "", dict(r=r, err_lo=lo, err_hi=hi, sigma=0.5 * (lo + hi))


def read_tree(ROOT, path, tree, columns):
    """Columns of a TTree as numpy arrays (empty if the file or tree is missing)."""
    if not Path(path).exists():
        return {c: np.array([]) for c in columns}
    f = ROOT.TFile.Open(str(path))
    t = f.Get(tree) if f and not f.IsZombie() else None
    if not t or t.GetEntries() == 0:
        return {c: np.array([]) for c in columns}
    have = {b.GetName() for b in t.GetListOfBranches()}
    cols = [c for c in columns if c in have]
    df = ROOT.RDataFrame(t)
    arr = df.AsNumpy(cols)
    return {c: np.asarray(arr[c]) if c in arr else np.array([]) for c in columns}


class Runner:
    def __init__(self, args, meta, card_dir, work):
        self.args, self.meta, self.work = args, meta, work
        self.ws = (card_dir / meta["combined_workspace"]).resolve()
        self.cats = list(meta["categories"])
        self.idx_names = [meta["categories"][c]["index"] for c in self.cats]
        self.reused = dict(asimov=0, toys=0)
        self._lock = threading.Lock()

    def _settings(self, **kw):
        st = self.ws.stat()
        return dict(workspace=str(self.ws), workspace_size=st.st_size,
                    workspace_mtime=st.st_mtime_ns, **kw)

    def _reuse(self, d, settings):
        """With --resume: the stored result of a finished job with the same settings, else None."""
        marker = d / "done.json"
        if not self.args.resume or not marker.exists():
            return None
        try:
            done = read_json(marker)
        except ValueError:
            return None
        if done.get("settings") != json.loads(json.dumps(settings)):
            return None
        files = [done["result"].get("log"), *done["result"].get("fits", {}).values(),
                 done["result"].get("pull_file")]
        if not all((d / f).exists() for f in files if f):  # outputs deleted since
            return None
        with self._lock:
            self.reused[settings["kind"]] += 1
        return done["result"]

    @staticmethod
    def _finish(d, settings, result):
        write_json(d / "done.json", dict(settings=settings, result=result))

    def combine(self, args, cwd, log):
        C.run(["combine", *map(str, args)], cwd, log)

    def asimov_sigma(self, mass):
        d = self.work / f"asimov_M{mass}"
        # MultiDimFit --algo singles, not FitDiagnostics: FitDiagnostics (Combine 11.1.0) crashes
        # on workspaces with Gaussian-constrained nuisances (e.g. a trigger turn-on).
        # The fit is tried in the r ranges of ASIMOV_R_RANGES in turn, until one gives a valid
        # result: with large data sets sigma_r is much smaller than the widest range, and the fit
        # or its error scan can then fail (no result, or an error reaching the edge of the range).
        cmds = [["-M", "MultiDimFit", self.ws, "-m", mass, "-t", "-1", "--expectSignal", 1,
                 "--toysNoSystematics", "--rMin", lo, "--rMax", hi, "--algo", "singles",
                 "--robustFit", 1, *C.DISCRETE_PROFILING_OPTIONS, "-n", ".asimov"]
                for lo, hi in ASIMOV_R_RANGES]
        # the settings include the exact Combine commands, so that a job is reused only if it was
        # run with the same options
        settings = self._settings(kind="asimov", mass=mass, commands=[list(map(str, c)) for c in cmds])
        done = self._reuse(d, settings)
        if done is not None:
            return done
        d.mkdir(parents=True, exist_ok=True)
        (d / "done.json").unlink(missing_ok=True)
        log = d / "combine.log"
        log.write_text("")
        problems = []
        for (rmin, rmax), cmd in zip(ASIMOV_R_RANGES, cmds):
            n0 = len(log.read_text())
            try:
                self.combine(cmd, d, log)
            except RuntimeError as exc:  # e.g. a crash: try the next range
                problems.append(f"r in [{rmin:g}, {rmax:g}]: {exc}")
                continue
            problem, res = asimov_result(log.read_text()[n0:], rmin, rmax)
            if res is not None:
                res["r_range"] = [rmin, rmax]
                self._finish(d, settings, res)
                return res
            problems.append(f"r in [{rmin:g}, {rmax:g}]: {problem}")
        raise RuntimeError(f"no valid Asimov fit result in {log} ({'; '.join(problems)})")

    def job(self, gen, mass, mu, j, ntoys, seed, rrange, pull_toys):
        """Generate ntoys toys and fit them; returns the per-toy results of this job."""
        d = self.work / f"{gen}_M{mass}_mu{fmt_mu(mu)}" / f"job{j}"
        gidx = gen_indices(self.meta, gen)
        setp = ",".join(f"{self.meta['categories'][c]['index']}={gidx[c]}" for c in self.cats)
        common = [self.ws, "-m", mass, "--toysNoSystematics", "-s", seed]
        toys = d / f"higgsCombine.gen.GenerateOnly.mH{mass}.{seed}.root"
        fit = [*common, "--toysFile", toys.name, "--rMin", rrange[0], "--rMax", rrange[1],
               *C.DISCRETE_PROFILING_OPTIONS]
        cmds = [("gen", ["-M", "GenerateOnly", *common, "-t", ntoys, "--expectSignal", mu,
                         "--saveToys", "--setParameters", setp, "-n", ".gen"])]
        for mode in self.args.fits:
            extra = ["--saveSpecifiedIndex", ",".join(self.idx_names)] if mode == "envelope" else \
                ["--setParameters", setp, "--freezeParameters", ",".join(self.idx_names)]
            cmds.append((mode, ["-M", "MultiDimFit", *fit, "-t", ntoys, "--algo", "none", *extra,
                                "-n", f".{mode}"]))
        if pull_toys:
            cmds.append(("pull", ["-M", "FitDiagnostics", *fit, "-t", pull_toys, "--robustFit", 1,
                                  "--skipBOnlyFit", "-n", ".pull"]))
        settings = self._settings(kind="toys", generate=gen, set_parameters=setp, mass=mass, mu=mu,
                                  job=j, ntoys=ntoys, seed=seed, r_range=list(rrange),
                                  fits=list(self.args.fits), pull_toys=pull_toys,
                                  commands=[list(map(str, c)) for _, c in cmds])
        done = self._reuse(d, settings)
        if done is not None:
            return dict(done, log=d / done["log"], fits={k: d / v for k, v in done["fits"].items()},
                        **({"pull_file": d / done["pull_file"]} if "pull_file" in done else {}))
        d.mkdir(parents=True, exist_ok=True)
        (d / "done.json").unlink(missing_ok=True)
        log = d / "combine.log"
        log.write_text("")
        out = dict(seed=seed, ntoys=ntoys, fits={}, log=log)
        for what, cmd in cmds:
            self.combine(cmd, d, log)
            if what in self.args.fits:
                out["fits"][what] = d / f"higgsCombine.{what}.MultiDimFit.mH{mass}.{seed}.root"
            elif what == "pull":
                out["pull_file"] = d / "fitDiagnostics.pull.root"
        self._finish(d, settings, dict(seed=seed, ntoys=ntoys, log=log.name,
                                       fits={k: v.name for k, v in out["fits"].items()},
                                       **({"pull_file": out["pull_file"].name} if pull_toys else {})))
        return out


def log_fit_counts(log, mode):
    """Successful and failed toy fits reported by Combine in the MultiDimFit section of `mode`
    (the section of the log that starts with the combine command ending in '-n .<mode>').
    Combine prints 'best fit parameter values' after every successful fit and 'MultiDimFit
    failed' otherwise; a failed fit writes no row to the limit tree. After a failure Combine
    still prints 'best fit parameter values' (with the values of the previous toy): that print
    belongs to the failed toy and is not counted as a success."""
    text = Path(log).read_text(errors="replace") if Path(log).exists() else ""
    sections = re.split(r"(?m)^\$ combine ", text)
    sec = [x for x in sections if x.startswith("-M MultiDimFit") and
           re.search(rf"-n \.{re.escape(mode)}\s*$", x.splitlines()[0])]
    body = sec[-1] if sec else ""
    ok = failed = 0
    after_failure = False
    for line in body.splitlines():
        if "MultiDimFit failed" in line:
            failed += 1
            after_failure = True
        elif "best fit parameter values" in line:
            if after_failure:
                after_failure = False  # the stale print of the failed toy
            else:
                ok += 1
    return dict(ok=ok, failed=failed, found=bool(sec))


def collect(ROOT, job, idx_names):
    """Per-toy results of one job from the Combine output files, and the fit counts reported in
    its log (res['log_counts'][mode])."""
    res = {"log_counts": {}}
    for mode, path in job["fits"].items():
        cols = ["iToy", "r", "quantileExpected"] + (idx_names if mode == "envelope" else [])
        a = read_tree(ROOT, path, "limit", cols)
        keep = a["quantileExpected"] == -1 if len(a["quantileExpected"]) else []
        toys = {}
        for i in np.flatnonzero(keep):
            t = int(a["iToy"][i])
            toys[t] = dict(r=float(a["r"][i]))
            if mode == "envelope" and len(a[idx_names[0]]):
                toys[t]["index"] = [int(a[n][i]) for n in idx_names]
        res[mode] = toys
        if job.get("log"):
            res["log_counts"][mode] = log_fit_counts(job["log"], mode)
    if job.get("pull_file"):
        # one row per toy, in order (the tree has no toy number)
        a = read_tree(ROOT, job["pull_file"], "tree_fit_sb", ["r", "rLoErr", "rHiErr", "fit_status"])
        res["pull"] = {t: dict(r=float(r), err_lo=float(lo), err_hi=float(hi), status=int(s))
                       for t, (r, lo, hi, s) in enumerate(zip(a["r"], a["rLoErr"], a["rHiErr"],
                                                              a["fit_status"]), start=1)}
    return res


def summarise(values, mu, rrange):
    v = [x for x in values if rrange[0] < x < rrange[1]]  # a fit at the range boundary failed
    st = C.mean_and_error(v)
    out = dict(n=st["n"], n_at_boundary=len(values) - len(v), mean=st["mean"],
               mean_err=st["mean_err"], std=st["std"], median=C.median(v))
    out["bias"] = st["mean"] - mu
    out["bias_over_sigma"] = (st["mean"] - mu) / st["std"] if st["std"] > 0 else float("nan")
    out["bias_over_sigma_err"] = 1 / math.sqrt(st["n"]) if st["n"] > 0 else float("nan")
    out["median_bias_over_sigma"] = (out["median"] - mu) / st["std"] if st["std"] > 0 else float("nan")
    return out


def above_threshold(bias_over_sigma, threshold):
    """|bias| / sigma above the threshold: a warning (not a failure); never for an undefined bias."""
    return bool(np.isfinite(bias_over_sigma) and abs(bias_over_sigma) > threshold)


def binned_gauss_fit(ROOT, name, xtitle, v, lo, hi, nb=32):
    """Histogram of the values v in [lo, hi] (nb bins) and a binned Poisson maximum-likelihood
    Gaussian fit. The fit evaluates the function at the bin centres, so the fitted function is in
    toys per bin: the expected toys of a bin are its integral over the bin / the bin width.
    Returns (histogram, TF1, expected toys per bin)."""
    h = ROOT.TH1D(f"h_{name}", f";{xtitle};toys", nb, lo, hi)
    h.SetDirectory(0)
    for x in v:
        h.Fill(x)
    for i in range(1, nb + 1):
        h.SetBinError(i, math.sqrt(h.GetBinContent(i)))
    m, s = float(np.mean(v)), float(np.std(v, ddof=1)) or 1.0
    f = ROOT.TF1(f"g_{name}", "gausn", lo, hi)
    w = (hi - lo) / nb
    f.SetParameters(len(v) * w, m, s)
    h.Fit(f, "QLN0")  # Poisson likelihood
    expected = [f.Integral(h.GetXaxis().GetBinLowEdge(i), h.GetXaxis().GetBinUpEdge(i)) / w
                for i in range(1, nb + 1)]
    return h, f, expected


def gauss_plot(ROOT, path, values, title, xtitle, labels, formats, center=None, width=None):
    """Histogram of `values` with a binned maximum-likelihood Gaussian fit (pull sub-pad)."""
    v = np.asarray(values, dtype=float)
    if len(v) < 5:
        return None
    m, s = float(v.mean()), float(v.std(ddof=1)) or 1.0
    lo, hi = (m - 4 * s, m + 4 * s) if center is None else (center - 4 * width, center + 4 * width)
    h, f, expected = binned_gauss_fit(ROOT, Path(path).name, xtitle, v, lo, hi)
    mean, sigma = f.GetParameter(1), f.GetParameter(2)
    w = h.GetXaxis().GetBinWidth(1)
    xs = np.linspace(lo, hi, 400)
    curve = (xs.tolist(), [f.Eval(x) / w for x in xs])
    labels = labels + [f"Gaussian fit: mean {mean:.3g} #pm {f.GetParError(1):.2g}",
                       f"width {abs(sigma):.3g} #pm {f.GetParError(2):.2g}"]
    fit_plot(ROOT, str(path), formats, h, expected, curve, [title] + labels,
             data_label="toys", fit_label="Gaussian fit")
    return dict(mean=mean, mean_err=f.GetParError(1), width=abs(sigma), width_err=f.GetParError(2))


def summary_plot(ROOT, path, points, masses, mus, fits, formats):
    """bias / sigma vs mass, one graph per (mu, fit), with the +- BIAS_THRESHOLD band."""
    c = ROOT.TCanvas("c_sum", "", 900, 600)
    c.SetLeftMargin(0.12)
    ext = [abs(s["bias_over_sigma"]) + s["bias_over_sigma_err"] for p in points.values()
           for f, s in p["summary"].items() if f in fits]
    ymax = max([0.6, 1.3 * BIAS_THRESHOLD] + [1.15 * e for e in ext])
    frame = c.DrawFrame(min(masses) - 40, -ymax, max(masses) + 40, 1.4 * ymax,
                        ";signal mass [GeV];(<r_{fit}> - #mu) / #sigma(r_{fit})")
    frame.GetYaxis().SetTitleOffset(1.3)
    box = ROOT.TBox(min(masses) - 40, -BIAS_THRESHOLD, max(masses) + 40, BIAS_THRESHOLD)
    box.SetFillColorAlpha(ROOT.kGreen - 9, 0.5)
    box.Draw()
    line = ROOT.TLine(min(masses) - 40, 0, max(masses) + 40, 0)
    line.SetLineStyle(2)
    line.Draw()
    leg = ROOT.TLegend(0.14, 0.70, 0.60, 0.89)
    leg.SetNColumns(2)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    colors = [ROOT.kBlack, ROOT.kRed + 1, ROOT.kBlue + 1, ROOT.kGreen + 2, ROOT.kMagenta + 1,
              ROOT.kOrange + 7]
    keep = [box, line, leg]
    for (i, mu), (k, fit) in itertools.product(enumerate(mus), enumerate(fits)):
        xs, ys, es = [], [], []
        for m in masses:
            p = points.get((m, mu))
            if p and fit in p["summary"]:
                s = p["summary"][fit]
                xs.append(m + (i - (len(mus) - 1) / 2) * 6 + k * 2)
                ys.append(s["bias_over_sigma"])
                es.append(s["bias_over_sigma_err"])
        if not xs:
            continue
        g = ROOT.TGraphErrors(len(xs), np.array(xs, "d"), np.array(ys, "d"),
                              np.zeros(len(xs)), np.array(es, "d"))
        g.SetMarkerStyle(20 if fit == "envelope" else 24)
        g.SetMarkerColor(colors[i % len(colors)])
        g.SetLineColor(colors[i % len(colors)])
        g.Draw("P same")
        leg.AddEntry(g, f"#mu = {mu:g}, {fit}", "pl")
        keep.append(g)
    leg.Draw()
    for fmtx in formats:
        c.SaveAs(f"{path}.{fmtx}")


def main():
    global BIAS_THRESHOLD
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datacards", help="datacards.json from make_datacards.py")
    ap.add_argument("-o", "--outdir", default="output/bias")
    ap.add_argument("--masses", nargs="+", type=int,
                    help="signal masses (default: the signal mass points of the workspace)")
    # settings of the bias test: no defaults here, they are set in studies/run_case.sh only
    ap.add_argument("--mu", nargs="+", type=float, required=True,
                    help="injected signal strengths (x sigma = 1 nb; BIAS_MU)")
    ap.add_argument("--ntoys", type=int, required=True, help="toys per point (BIAS_NTOYS)")
    ap.add_argument("--toys-per-job", type=int, required=True,
                    help="toys per Combine job; the seeds depend on it (BIAS_TOYS_PER_JOB)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1,
                    help="Combine processes in parallel (default: number of CPUs)")
    ap.add_argument("--generate", nargs="+", required=True,
                    help="generating background functions (BIAS_GENERATE): 'default', 'altK' (the K-th "
                         "alternate of every category, its default if it has fewer) and/or "
                         "'family-NAME' (the highest order of family NAME in every category, "
                         "its default if the family is not in the envelope)")
    ap.add_argument("--fits", nargs="+", choices=["envelope", "fixed"],
                    default=["envelope", "fixed"])
    ap.add_argument("--pull-toys", type=int, default=0,
                    help="toys per point also fitted with uncertainties (--robustFit; slow)")
    ap.add_argument("--pull-mu", nargs="*", type=float,
                    help="signal strengths for which the pulls are computed (default: all)")
    ap.add_argument("--seed", type=int, required=True, help="random seed of the first job (BIAS_SEED)")
    ap.add_argument("--bias-threshold", type=float, default=BIAS_THRESHOLD,
                    help="|bias| (in units of sigma) above which a point is reported with a warning "
                         f"and highlighted; not a failure (default: {BIAS_THRESHOLD})")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run (same arguments): reuse the finished "
                         "Combine jobs in OUTDIR/work whose settings match")
    ap.add_argument("--formats", nargs="+", default=["png", "pdf"])
    args = ap.parse_args()
    BIAS_THRESHOLD = args.bias_threshold

    for opt, vals in (("--mu", [fmt_mu(v) for v in args.mu]), ("--masses", args.masses or []),
                      ("--generate", args.generate)):
        if len(set(vals)) != len(vals):  # two jobs would share one directory and overwrite each other
            sys.exit(f"ERROR: duplicate values in {opt}: {vals}")
    for g in args.generate:
        if g != "default" and not re.fullmatch(r"alt\d+|family-\w+", g):
            sys.exit(f"ERROR: unknown generator '{g}' (use 'default', 'altK' or 'family-NAME')")
    C.require_tool("combine")
    meta_path = Path(args.datacards)
    meta = read_json(meta_path)
    if not meta.get("combined_workspace"):
        sys.exit("ERROR: no combined workspace (make_datacards.py was run with --no-text2workspace)")
    if args.pull_toys and any(v.get("turnon_nuisances") for v in meta["categories"].values()):
        # FitDiagnostics (Combine 11.1.0) crashes on workspaces with Gaussian-constrained nuisances
        sys.exit("ERROR: --pull-toys is not available with a trigger turn-on (FitDiagnostics crashes "
                 "on workspaces with constrained nuisances)")
    masses = args.masses or sorted(set.intersection(
        *(set(v["masses"]) for v in meta["categories"].values())))
    lo_m, hi_m = meta["mass_range"]
    bad = [m for m in masses if not lo_m <= m <= hi_m]
    if bad:
        sys.exit(f"ERROR: masses {bad} outside the mass range of the workspace [{lo_m}, {hi_m}]")
    outdir = Path(args.outdir)
    work = outdir / "work"
    (outdir / "plots").mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    ROOT = setup_root(load_combine=True)
    runner = Runner(args, meta, meta_path.parent, work)
    idx_names = runner.idx_names
    pull_mu = args.pull_mu if args.pull_mu is not None else args.mu

    print(f"Expected uncertainty on r (Asimov, mu = 1, envelope) at {masses} ...", flush=True)
    asimov, failed_jobs = {}, []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(runner.asimov_sigma, m): m for m in masses}
        for fut in as_completed(futs):
            m = futs[fut]
            try:  # a failing Asimov fit: that mass is left out (listed in failed_jobs), the run goes on
                asimov[m] = fut.result()
            except Exception as e:  # noqa: BLE001
                failed_jobs.append(dict(generate="asimov", mass=m, mu=1.0, job=-1, ntoys=0, seed=-1,
                                        error=str(e)[-2000:]))
                print(f"  WARNING: Asimov fit at M{m} failed, mass left out: {str(e)[-300:]}", flush=True)
    for m in masses:
        if m in asimov:
            a = asimov[m]
            print(f"  M{m}: r = {a['r']:.4f} -{a['err_lo']:.4f}/+{a['err_hi']:.4f}")
    all_masses = list(masses)  # the seeds are assigned over all of them (reproducible, --resume)
    masses = [m for m in masses if m in asimov]
    if not masses:
        sys.exit("ERROR: all Asimov fits failed")

    # ---- toys
    tasks = []
    seed = args.seed - 1  # one seed per job, unique within the run
    for gi, gen in enumerate(args.generate):
        for mi, m in enumerate(all_masses):
            for ui, mu in enumerate(args.mu):
                if m not in asimov:  # Asimov fit failed: no toys, but the seeds stay the same
                    seed += math.ceil(args.ntoys / args.toys_per_job)
                    continue
                half = R_RANGE_SIGMAS * asimov[m]["sigma"]
                rrange = (round(mu - half, 4), round(mu + half, 4))
                njobs = math.ceil(args.ntoys / args.toys_per_job)
                want_pulls = args.pull_toys if any(abs(mu - p) < 1e-9 for p in pull_mu) else 0
                for j in range(njobs):
                    n = min(args.toys_per_job, args.ntoys - j * args.toys_per_job)
                    seed += 1
                    # the pull fits use the first toys of the first jobs, up to --pull-toys
                    pt = max(0, min(n, want_pulls - j * args.toys_per_job))
                    tasks.append((gen, m, mu, j, n, seed, rrange, pt))
    print(f"\n{len(tasks)} Combine jobs ({args.ntoys} toys per point, {len(args.generate)} "
          f"generator(s) x {len(masses)} masses x {len(args.mu)} signal strengths), "
          f"{args.jobs} in parallel", flush=True)
    results = {}
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(runner.job, *t): t for t in tasks}
        for k, fut in enumerate(as_completed(futs), 1):
            t = futs[fut]
            try:  # a failing job is recorded; the others continue
                job = fut.result()
                results.setdefault(t[:3], []).append((t, collect(ROOT, job, idx_names)))
            except Exception as e:  # noqa: BLE001
                failed_jobs.append(dict(generate=t[0], mass=t[1], mu=t[2], job=t[3], ntoys=t[4],
                                        seed=t[5], error=str(e)[-2000:]))
                print(f"  WARNING: job {t[0]} M{t[1]} mu {t[2]:g} #{t[3]} (seed {t[5]}) failed: "
                      f"{str(e)[-300:]}", flush=True)
            if k % max(1, len(tasks) // 20) == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)} jobs done", flush=True)
    if args.resume:
        print(f"--resume: reused {runner.reused['toys']} finished job(s) and "
              f"{runner.reused['asimov']} Asimov fit(s)", flush=True)

    # ---- analysis
    payload = dict(datacards=str(meta_path), masses=masses, mu=args.mu, ntoys=args.ntoys,
                   resumed=dict(runner.reused) if args.resume else None,
                   generate=args.generate, fits=args.fits, bias_threshold=BIAS_THRESHOLD,
                   r_range_sigmas=R_RANGE_SIGMAS, discrete_profiling_options=C.DISCRETE_PROFILING_OPTIONS,
                   categories=runner.cats, asimov=asimov, failed_jobs=failed_jobs, points=[])
    md = [f"# Bias test of the signal strength ({len(runner.cats)} categories combined)\n",
          f"Toys generated by Combine from the combined workspace ({args.ntoys} per point); "
          "bias = (mean r_fit - mu) / std(r_fit) over the toys, uncertainty 1/sqrt(N). "
          f"|bias| above {BIAS_THRESHOLD} sigma is reported with a warning (not a failure).\n",
          "Expected uncertainty sigma_r (Asimov, mu = 1, envelope, robustFit):\n",
          "| M [GeV] | r (Asimov) | sigma_r |", "|---|---|---|"]
    md += [f"| {m} | {asimov[m]['r']:.4f} | -{asimov[m]['err_lo']:.4f} / +{asimov[m]['err_hi']:.4f} |"
           for m in masses]
    lost_masses = [f["mass"] for f in failed_jobs if f["generate"] == "asimov"]
    toy_jobs = [f for f in failed_jobs if f["generate"] != "asimov"]
    if lost_masses:
        md += ["", f"**The Asimov fit failed at M = {lost_masses} GeV: these masses are left out** "
               "(details in bias_results.json, `failed_jobs`)."]
    if toy_jobs:
        md += ["", f"**{len(toy_jobs)} Combine job(s) failed** (their toys count as failed; "
               "details in bias_results.json, `failed_jobs`)."]
    above, incomplete = [], []
    for gen in args.generate:
        gidx = gen_indices(meta, gen)
        pts = {}
        md += ["", f"## Generating functions: {gen}\n",
               ", ".join(f"{c}: {meta['categories'][c]['index_to_function'][str(gidx[c])]}"
                         for c in runner.cats) + "\n",
               f"| M | mu | fit | toys ok | failed | at r boundary | mean r_fit | std r_fit | "
               f"bias / sigma | median bias / sigma | envelope: same function as generated | "
               f"|bias| > {BIAS_THRESHOLD} |",
               "|" + "---|" * 12]
        for m, mu in itertools.product(masses, args.mu):
            jobs = sorted(results.get((gen, m, mu), []), key=lambda x: x[0][3])
            half = R_RANGE_SIGMAS * asimov[m]["sigma"]
            rrange = (round(mu - half, 4), round(mu + half, 4))
            point = dict(generate=gen, mass=m, mu=mu, r_range=list(rrange), toys={}, summary={})
            lost = sum(f["ntoys"] for f in failed_jobs
                       if (f["generate"], f["mass"], f["mu"]) == (gen, m, mu))
            for mode in args.fits:
                vals, same, chosen, indices = [], [], {}, []
                rep_ok = rep_failed = 0
                for t, res in jobs:
                    lc = res.get("log_counts", {}).get(mode, {})
                    rep_ok += lc.get("ok", 0)
                    rep_failed += lc.get("failed", 0)
                    for toy, rec in res.get(mode, {}).items():
                        vals.append(rec["r"])
                        if "index" in rec:
                            indices.append(rec["index"])
                            same.append(np.mean([i == gidx[c] for i, c in zip(rec["index"], runner.cats)]))
                            for i, c in zip(rec["index"], runner.cats):
                                f = meta["categories"][c]["index_to_function"][str(i)]
                                chosen.setdefault(c, {}).setdefault(f, 0)
                                chosen[c][f] += 1
                point["toys"][mode] = vals
                if indices:
                    point["toys"][f"{mode}_index"] = indices  # per toy, in the order of 'categories'
                s = summarise(vals, mu, rrange)
                # failed = no result: fits reported failed by Combine, toys of failed jobs, and any
                # other missing result (should be none; reported as unexplained)
                s["n_failed"] = args.ntoys - len(vals)
                s["n_failed_fit"] = rep_failed
                s["n_lost_in_failed_jobs"] = lost
                s["n_failed_unexplained"] = s["n_failed"] - rep_failed - lost
                s["n_reported_ok"] = rep_ok
                if s["n_failed_unexplained"] or rep_ok != len(vals):
                    print(f"  WARNING: {gen} M{m} mu {mu:g} {mode}: {len(vals)} results, Combine "
                          f"reported {rep_ok} successful and {rep_failed} failed fits, {lost} toys "
                          "lost in failed jobs", flush=True)
                if same:
                    s["fraction_same_function"] = float(np.mean(same))
                    s["chosen_functions"] = chosen
                # |bias| above the threshold (in units of the spread of r_fit): a warning only
                s["above_threshold"] = above_threshold(s["bias_over_sigma"], BIAS_THRESHOLD)
                if s["above_threshold"]:
                    print(f"  WARNING (bias): {gen} M{m} mu {mu:g} {mode}: bias / sigma = "
                          f"{s['bias_over_sigma']:+.3f}, above the threshold {BIAS_THRESHOLD}", flush=True)
                    above.append(dict(generate=gen, mass=m, mu=mu, fit=mode,
                                        bias_over_sigma=s["bias_over_sigma"]))
                if s["n"] == 0 or not np.isfinite(s["bias_over_sigma"]):
                    incomplete.append(f"{gen} M{m} mu {mu:g} {mode}: no bias ({s['n']} usable toys)")
                point["summary"][mode] = s
                tag = f"{gen}_{mode}_M{m}_mu{fmt_mu(mu)}"
                gauss_plot(ROOT, outdir / "plots" / f"rfit_{tag}",
                           [v for v in vals if rrange[0] < v < rrange[1]],
                           f"{gen} bkg, {mode} fit, M = {m} GeV, #mu = {mu:g}", "r_{fit}",
                           [f"{s['n']} toys, bias = ({s['bias_over_sigma']:+.3f} #pm "
                            f"{s['bias_over_sigma_err']:.3f}) #sigma"], args.formats)
                md.append(f"| {m} | {mu:g} | {mode} | {s['n']} | {s['n_failed']} | "
                          f"{s['n_at_boundary']} | {s['mean']:.4f} | {s['std']:.4f} | "
                          f"{s['bias_over_sigma']:+.3f} ± {s['bias_over_sigma_err']:.3f} | "
                          f"{s['median_bias_over_sigma']:+.3f} | "
                          + (f"{100 * s['fraction_same_function']:.0f}%" if same else "-") + " | "
                          + ("**warning**" if s["above_threshold"] else "-") + " |")
            pulls = []
            for t, res in jobs:
                for toy, rec in res.get("pull", {}).items():
                    p = C.pull(rec["r"], mu, rec["err_lo"], rec["err_hi"]) if rec["status"] == 0 else None
                    # an error that reaches the range boundary means the crossing was not found
                    if p is not None and rec["r"] - rec["err_lo"] > rrange[0] + 1e-6 and \
                            rec["r"] + rec["err_hi"] < rrange[1] - 1e-6:
                        pulls.append(p)
                    point["toys"].setdefault("pull_fits", []).append(rec)
            if pulls:
                st = C.mean_and_error(pulls)
                g = gauss_plot(ROOT, outdir / "plots" / f"pull_{gen}_M{m}_mu{fmt_mu(mu)}", pulls,
                               f"{gen} bkg, envelope fit, M = {m} GeV, #mu = {mu:g}",
                               "(r_{fit} - #mu) / #sigma_{r}",
                               [f"{len(pulls)} toys: mean {st['mean']:+.3f} #pm {st['mean_err']:.3f}, "
                                f"std {st['std']:.3f}"], args.formats, center=0.0, width=1.0)
                point["summary"]["pull"] = dict(st, n_requested=sum(len(r.get("pull", {})) for _, r in jobs),
                                                gauss=g)
            pts[(m, mu)] = point
            payload["points"].append(point)
        if any("pull" in p["summary"] for p in pts.values()):
            md += ["", "Pulls (envelope fits with --robustFit uncertainties):\n",
                   "| M | mu | toys | mean pull | std pull |", "|---|---|---|---|---|"]
            for (m, mu), p in pts.items():
                if "pull" in p["summary"]:
                    s = p["summary"]["pull"]
                    md.append(f"| {m} | {mu:g} | {s['n']} / {s['n_requested']} | "
                              f"{s['mean']:+.3f} ± {s['mean_err']:.3f} | {s['std']:.3f} ± {s['std_err']:.3f} |")
        summary_plot(ROOT, outdir / "plots" / f"bias_summary_{gen}", pts, masses, args.mu,
                     args.fits, args.formats)
    payload["points_above_threshold"] = above
    incomplete[:0] = ([f"M{m}: Asimov fit failed, mass left out" for m in lost_masses]
                      + ([f"{len(toy_jobs)} Combine job(s) failed"] if toy_jobs else []))
    payload["incomplete"] = incomplete
    if incomplete:
        md += ["", "## Incomplete bias test\n", "Rerun with `--resume` to repeat only the failed parts.\n"]
        md += [f"- {x}" for x in incomplete]
    md += ["", f"## Points with |bias| > {BIAS_THRESHOLD} sigma (warnings)\n"]
    if above:
        md += ["| generator | M | mu | fit | bias / sigma |", "|---|---|---|---|---|"]
        md += [f"| {f['generate']} | {f['mass']} | {f['mu']:g} | {f['fit']} | {f['bias_over_sigma']:+.3f} |"
               for f in above]
    else:
        md.append("None.")
    write_json(outdir / "bias_results.json", payload)
    (outdir / "bias_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nWritten {outdir / 'bias_results.json'}, {outdir / 'bias_summary.md'}")
    if incomplete:
        sys.exit(f"ERROR: the bias test is incomplete ({'; '.join(incomplete)}); rerun with --resume")


if __name__ == "__main__":
    main()
