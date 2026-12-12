#!/usr/bin/env python3
"""Step 1b (optional): fit the trigger turn-on of every category.

For every category CAT of the prepared inputs that has the turn-on histograms
(CAT/turnon_numerator, CAT/turnon_denominator; prepare_inputs.py --turnon-data), the efficiency
numerator / denominator is fitted in [--xmin, --xmax] with the same function for all categories
(--function, default erf: plateau * 0.5 * (1 + erf((m - mu) / sigma)), fitted as
plateau * Phi(a + b (m - m0) / scale)), by binomial maximum likelihood (see dijetfit/turnon.py).
A fit is acceptable if it converged (status 0) with a positive-definite Hessian (covariance
status 3), the plateau inside (0, 1) (numerically: inside (1e-3, 1 - 1e-6), PLATEAU_MIN and
PLATEAU_MAX of dijetfit/turnon.py) and b > 0 (a rising turn-on); the goodness-of-fit p-value (binomial
likelihood ratio) is reported, not cut on. If any category has no acceptable fit (also when its
fit cannot be done, e.g. too few filled bins: the reason is recorded as `error`), the outputs
are written for inspection and the script stops with an error (the analysis case fails).
The summary gives the fitted shape (efficiency / plateau) at both edges of the fit range; at the
upper edge it should be 1 (the plateau), since the turn-on is extrapolated beyond it.

The fit range must be given explicitly (the script has no built-in range; defaults in
run_all.sh). It must start at or below the lower edge of the background fit range; above its
upper edge the fitted turn-on is extrapolated (it should be on its plateau there).

Outputs (in --outdir):
  turnon_fits.json    per category: parameters (plateau, a, b; derived mu, sigma), the
                      reference mass m0 and scale, covariance, fit quality, and the nuisance
                      basis of (a, b) used by build_workspace.py
  turnon_summary.md   human-readable summary
  plots/turnon_<CAT>.{png,pdf}   efficiency and fit, with pulls (data - fit) / data error
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dijetfit import turnon as T  # noqa: E402
from dijetfit.common import category_labels, setup_root, write_json  # noqa: E402
from dijetfit.plotting import fit_plot  # noqa: E402


def efficiency_hist(ROOT, name, r):
    from array import array
    b = r["bins"]
    edges = b["lo"] + [b["hi"][-1]]
    h = ROOT.TH1D(name, "", len(edges) - 1, array("d", edges))
    h.SetDirectory(0)
    err = T.efficiency_errors(b["numerator"], b["denominator"], b["fitted"])
    for i, (k, n, e) in enumerate(zip(b["numerator"], b["denominator"], err), start=1):
        h.SetBinContent(i, k / n if n > 0 else 0.0)
        h.SetBinError(i, float(e))
    return h


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="ROOT file from prepare_inputs.py (with --turnon-data)")
    ap.add_argument("-o", "--outdir", default="output/turnon")
    ap.add_argument("--xmin", type=float, required=True, help="lower edge of the efficiency fit [GeV]")
    ap.add_argument("--xmax", type=float, required=True, help="upper edge of the efficiency fit [GeV]")
    ap.add_argument("--function", default="erf", choices=T.FUNCTIONS,
                    help="efficiency function, the same for every category (default: erf)")
    ap.add_argument("--formats", nargs="+", default=["png", "pdf"])
    args = ap.parse_args()
    if args.xmax <= args.xmin:
        sys.exit(f"ERROR: empty fit range [{args.xmin:g}, {args.xmax:g}]")

    ROOT = setup_root()
    f = ROOT.TFile.Open(args.input)
    if not f or f.IsZombie():
        sys.exit(f"ERROR: cannot open {args.input}")
    cats = sorted(k.GetName() for k in f.GetListOfKeys() if k.GetClassName().startswith("TDirectory"))
    missing = [c for c in cats if not f.Get(f"{c}/{T.HIST_NUM}") or not f.Get(f"{c}/{T.HIST_DEN}")]
    if missing:
        sys.exit(f"ERROR: no turn-on histograms for {', '.join(missing)} in {args.input} "
                 "(prepare_inputs.py --turnon-data)")
    outdir = Path(args.outdir)
    (outdir / "plots").mkdir(parents=True, exist_ok=True)
    label = category_labels(cats)
    payload = dict(function=args.function, fit_range=[args.xmin, args.xmax],
                   formula="plateau * 0.5 * (1 + erf((m - mu) / sigma)) = plateau * Phi(a + b (m - m0) / scale)",
                   background_factor="Phi(a + b (m - m0) / scale) (plateau absorbed by the yield)",
                   nuisances="(a, b) = fit + sum_j nuisance_basis[:, j] * theta_j, theta_j unit "
                             "Gaussian (eigenvectors of the covariance of a and b, which is diagonal "
                             "at the reference mass m0); theta_j = turnon_CAT_e<j> in the workspace",
                   categories={})
    md = ["# Trigger turn-on fits\n",
          f"Function: {payload['formula']}; fit range [{args.xmin:g}, {args.xmax:g}] GeV; binomial "
          "maximum likelihood (Newton's method, exact Hessian), quoted at the reference mass m0 where "
          "a and b are uncorrelated. Acceptable: converged (status 0) with a positive-definite Hessian "
          "(covariance status 3), plateau inside (0, 1), b > 0. mu, sigma are derived from a, b.\n",
          "| category | plateau | a | b | m0 [GeV] | mu [GeV] | sigma [GeV] | eff/plateau at "
          f"{args.xmin:g} GeV | 1 - eff/plateau at {args.xmax:g} GeV | chi2/ndf | p-value | verdict |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    failing = []
    for c in cats:
        num, den = f.Get(f"{c}/{T.HIST_NUM}"), f.Get(f"{c}/{T.HIST_DEN}")
        try:
            r = T.fit_efficiency(ROOT, num, den, args.xmin, args.xmax, c, args.function)
        except (ValueError, RuntimeError) as exc:  # no fit possible: recorded, the case fails
            payload["categories"][c] = dict(ok=False, error=str(exc))
            failing.append(c)
            md.append(f"| {c} | " + " | ".join(["-"] * 10) + f" | FAIL ({exc}) |")
            print(f"{c:<45s} FAIL: {exc}")
            continue
        payload["categories"][c] = r
        p = r["params"]
        verdict = "pass" if r["ok"] else "FAIL" + (f" (at limit: {', '.join(r['params_at_limit'])})"
                                                   if r["params_at_limit"] else "")
        if not r["ok"]:
            failing.append(c)
        pv = [p[k]["value"] for k in T.FIT_PARAMS]
        rel0 = float(T.shape(args.xmin, pv[1], pv[2], r["m0"], r["scale"]))
        rel1 = 1.0 - float(T.shape(args.xmax, pv[1], pv[2], r["m0"], r["scale"]))
        d = r.get("derived")
        ms = (f"{d['mu']['value']:.1f} ± {d['mu']['error']:.1f} | {d['sigma']['value']:.1f} ± "
              f"{d['sigma']['error']:.1f}") if d else "- | -"
        md.append(f"| {c} | {p['plateau']['value']:.4f} ± {p['plateau']['error']:.4f} | "
                  f"{p['a']['value']:.3f} ± {p['a']['error']:.3f} | {p['b']['value']:.3f} ± "
                  f"{p['b']['error']:.3f} | {r['m0']:.1f} | {ms} | {rel0:.4f} | {rel1:.1e} | {r['chi2']:.1f}/{r['ndf']} | "
                  f"{r['pvalue']:.3g} | {verdict} |")
        h = efficiency_hist(ROOT, f"eff_{c}", r)
        xs = np.linspace(args.xmin, args.xmax, 400)
        ys = T.efficiency(xs, *pv, r["m0"], r["scale"])
        w = r["bins"]["hi"][0] - r["bins"]["lo"][0]
        labels = [label[c],
                  f"plateau = {p['plateau']['value']:.4f} #pm {p['plateau']['error']:.4f}",
                  f"a = {p['a']['value']:.3f} #pm {p['a']['error']:.3f}, b = {p['b']['value']:.3f} "
                  f"#pm {p['b']['error']:.3f} (m_{{0}} = {r['m0']:.1f} GeV)"]
        if d:
            labels.append(f"#mu = {d['mu']['value']:.1f} #pm {d['mu']['error']:.1f} GeV, "
                          f"#sigma = {d['sigma']['value']:.1f} #pm {d['sigma']['error']:.1f} GeV")
        labels += [f"#chi^{{2}}/ndf = {r['chi2']:.1f}/{r['ndf']}, p = {r['pvalue']:.3g}",
                   f"status {r['status']}, cov. status {r['cov_status']}: {verdict}"]
        # fit_plot draws the curve times the bin width: pass the efficiency / bin width
        fit_plot(ROOT, str(outdir / "plots" / f"turnon_{c}"), args.formats, h, r["bins"]["fitted"],
                 (xs.tolist(), (ys / w).tolist()), labels, data_label="efficiency",
                 fit_label=f"{args.function} fit", ytitle="Efficiency",
                 yrange=(0.0, 1.45))
        print(f"{c:<45s} plateau {p['plateau']['value']:.4f}  a {p['a']['value']:.3f} ± {p['a']['error']:.3f}  "
              f"b {p['b']['value']:.3f} ± {p['b']['error']:.3f}  (m0 {r['m0']:.1f})  "
              + (f"mu {d['mu']['value']:.1f}  sigma {d['sigma']['value']:.1f}  " if d else "")
              + f"p {r['pvalue']:.3g}  {verdict}")
    write_json(outdir / "turnon_fits.json", payload)
    (outdir / "turnon_summary.md").write_text("\n".join(md) + "\n")
    print(f"Written {outdir / 'turnon_fits.json'}, {outdir / 'turnon_summary.md'}")
    if failing:
        sys.exit(f"ERROR: turn-on fit failed for {', '.join(failing)}: the analysis case fails")


if __name__ == "__main__":
    main()
