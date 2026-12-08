#!/usr/bin/env python3
"""Step 1: collect the m_jj histograms of all analysis categories into one ROOT file.

Input : one ROOT file per signal mass point (mass parsed from '_M<mass>_' or '_M_<mass>_' in
        the file name, which must contain only one such mass) and one data file.
Output: a ROOT file with, for every category CAT,
            CAT/data_obs          data, copied unchanged
            CAT/ZprimeQQ_<MASS>   signal, scaled by  lumi / N_processed
        where N_processed is the integral of the histogram 'eventsProcessed' of the same
        signal file and lumi is in nb^-1. The signal histograms are therefore the expected
        yields for a signal cross section of 1 nb (ZprimeQQ is only the internal name of the
        signal process). --signal-label is the description of the signal in the plots (e.g.
        "RS graviton"), stored as TNamed 'signal_label'.

Categories are selected with regular expressions (--categories, optionally --exclude): a
histogram of the data file is used if its whole name matches one of the --categories
patterns and none of the --exclude patterns. The category name CAT is the first capture group
of the matching pattern, or the full histogram name if the pattern has no capture group.
Every signal file must contain the same histograms.

Trigger turn-on (optional, --turnon-data FILE --turnon-tag TAG): for every category, the
histogram of FILE with the same name as the data histogram (denominator) and the one whose name
with TAG removed is that name (numerator: the events passing the filter) are copied to
            CAT/turnon_denominator, CAT/turnon_numerator
for the efficiency fit (fit_turnon.py; see dijetfit/turnon.py).

Usage:
    prepare_inputs.py --data DATA.root --signal SIGNAL_M200_*.root ... --lumi LUMI --signal-label LABEL \
        --categories 'REGEX' ['REGEX' ...] --exclude ['REGEX' ...] \
        [--turnon-data FILE --turnon-tag TAG] -o inputs.root
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dijetfit import turnon as T  # noqa: E402
from dijetfit.common import (DATA_NAME, mass_from_filename, select_categories,  # noqa: E402
                             setup_root, signal_hist_name)


def bin_edges(h):
    ax = h.GetXaxis()
    return [ax.GetBinLowEdge(i) for i in range(1, ax.GetNbins() + 2)]


def same_binning(a, b):
    ea, eb = bin_edges(a), bin_edges(b)
    return len(ea) == len(eb) and all(abs(x - y) <= 1e-9 * max(1.0, abs(x)) for x, y in zip(ea, eb))


def histogram_names(tfile):
    """Names of the 1D histograms at the top level of `tfile`."""
    return [k.GetName() for k in tfile.GetListOfKeys() if k.GetClassName().startswith("TH1")]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="data ROOT file")
    ap.add_argument("--signal", nargs="+", required=True, help="signal ROOT files (one per mass)")
    # settings of an analysis case: no defaults here, they are set in run_all.sh only
    ap.add_argument("--signal-label", required=True,
                    help="description of the signal in plots, e.g. 'RS graviton' (SIGNAL_LABEL)")
    ap.add_argument("--lumi", type=float, required=True,
                    help="integrated luminosity in nb^-1 (LUMI)")
    ap.add_argument("--nevents-hist", default="eventsProcessed",
                    help="histogram with the number of processed signal events "
                         "(default: eventsProcessed)")
    ap.add_argument("--categories", nargs="+", required=True, metavar="REGEX",
                    help="regular expressions selecting the category histograms (whole-name "
                         "match); the first capture group, if any, is the category name")
    ap.add_argument("--exclude", nargs="*", required=True, metavar="REGEX",
                    help="regular expressions of histogram names to leave out (EXCLUDE; required, "
                         "may be empty: '--exclude' alone excludes nothing)")
    ap.add_argument("--turnon-data", metavar="FILE",
                    help="ROOT file with the trigger-efficiency histograms (denominator: the "
                         "category histogram name; numerator: the name with --turnon-tag)")
    ap.add_argument("--turnon-tag", metavar="TAG",
                    help="string that the numerator name adds to the denominator name")
    ap.add_argument("-o", "--output", default="inputs.root", help="output ROOT file")
    args = ap.parse_args()

    if bool(args.turnon_data) != bool(args.turnon_tag):
        sys.exit("ERROR: --turnon-data and --turnon-tag go together")
    ROOT = setup_root()

    fdata = ROOT.TFile.Open(args.data)
    if not fdata or fdata.IsZombie():
        sys.exit(f"ERROR: cannot open {args.data}")
    try:
        cats, used = select_categories(histogram_names(fdata), args.categories, args.exclude)
    except (ValueError, re.error) as exc:  # bad regex or duplicate category names
        sys.exit(f"ERROR: category selection: {exc}")
    unused = [pat for pat, n in used.items() if n == 0]
    if unused:  # e.g. a typo: the case would run with fewer categories (categories are never dropped)
        sys.exit(f"ERROR: --categories pattern(s) {unused} select no histogram in {args.data}")
    if not cats:
        sys.exit(f"ERROR: no histogram of {args.data} matches the --categories patterns")
    print(f"{len(cats)} categories: " + ", ".join(f"{c} <- {cats[c]}" for c in sorted(cats)))

    signals = {}
    for path in args.signal:
        mass = mass_from_filename(path)
        if mass is None:
            sys.exit(f"ERROR: cannot parse a unique mass ('_M<mass>_' or '_M_<mass>_') from the "
                     f"file name {path}")
        if mass in signals:
            sys.exit(f"ERROR: two signal files for mass {mass}")
        signals[mass] = path

    out = ROOT.TFile(args.output, "RECREATE")
    yields = {}
    for cat, raw in sorted(cats.items()):
        d = out.mkdir(cat)
        h = fdata.Get(raw).Clone(DATA_NAME)
        h.SetDirectory(0)
        h.SetTitle(f"data, {cat}")
        d.WriteObject(h, DATA_NAME)
        yields[(cat, "data")] = h.Integral()

    if args.turnon_data:
        ft = ROOT.TFile.Open(args.turnon_data)
        if not ft or ft.IsZombie():
            sys.exit(f"ERROR: cannot open {args.turnon_data}")
        tnames = histogram_names(ft)
        print(f"\nTrigger turn-on histograms from {Path(args.turnon_data).name} (numerator tag "
              f"{args.turnon_tag})")
        for cat, raw in sorted(cats.items()):
            if raw not in tnames:
                sys.exit(f"ERROR: no histogram {raw} (turn-on denominator) in {args.turnon_data}")
            try:
                rnum = T.find_numerator(tnames, raw, args.turnon_tag)
            except ValueError as exc:
                sys.exit(f"ERROR: {args.turnon_data}: {exc}")
            hd, hn = ft.Get(raw), ft.Get(rnum)
            if not same_binning(hd, hn):
                sys.exit(f"ERROR: {rnum} and {raw} have different binnings")
            for src, name in ((hd, T.HIST_DEN), (hn, T.HIST_NUM)):
                h = src.Clone(name)
                h.SetDirectory(0)
                h.SetTitle(f"{name.split('_')[1]} of the turn-on, {cat}")
                out.Get(cat).WriteObject(h, name)
            print(f"  {cat}: {rnum} / {raw} ({hn.Integral():.6g} / {hd.Integral():.6g})")
        ft.Close()

    for mass, path in sorted(signals.items()):
        f = ROOT.TFile.Open(path)
        if not f or f.IsZombie():
            sys.exit(f"ERROR: cannot open {path}")
        hn = f.Get(args.nevents_hist)
        if not hn or not hn.InheritsFrom("TH1"):
            sys.exit(f"ERROR: no histogram '{args.nevents_hist}' in {path}")
        nproc = hn.Integral(0, hn.GetNbinsX() + 1)
        if nproc <= 0:
            sys.exit(f"ERROR: '{args.nevents_hist}' in {path} has integral {nproc}")
        scale = args.lumi / nproc
        missing = [cats[c] for c in cats if not f.Get(cats[c])]
        if missing:
            sys.exit(f"ERROR: {path} lacks the histograms {sorted(missing)}")
        print(f"M = {mass} GeV: {Path(path).name}, N_processed = {nproc:.8g}, "
              f"scale = lumi/N = {scale:.6g} (1 nb)")
        for cat in sorted(cats):
            src = f.Get(cats[cat])
            if not same_binning(src, fdata.Get(cats[cat])):
                sys.exit(f"ERROR: {path}: histogram {cats[cat]} has a different binning from the "
                         f"data histogram ({src.GetNbinsX()} bins in [{src.GetXaxis().GetXmin():g}, "
                         f"{src.GetXaxis().GetXmax():g}] vs {fdata.Get(cats[cat]).GetNbinsX()} bins in "
                         f"[{fdata.Get(cats[cat]).GetXaxis().GetXmin():g}, "
                         f"{fdata.Get(cats[cat]).GetXaxis().GetXmax():g}])")
            h = src.Clone(signal_hist_name(mass))
            h.SetDirectory(0)
            if h.GetSumw2N() == 0:
                h.Sumw2()
            h.Scale(scale)
            h.SetTitle(f"{args.signal_label} M={mass} GeV, sigma=1 nb, L={args.lumi:g}/nb, {cat}")
            out.Get(cat).WriteObject(h, signal_hist_name(mass))
            yields[(cat, mass)] = h.Integral()
        f.Close()

    # provenance
    meta = ROOT.TNamed("provenance",
                       f"lumi_invnb={args.lumi:g}; signal_xsec=1nb; nevents_hist={args.nevents_hist}; "
                       f"data={Path(args.data).name}; "
                       f"categories={' '.join(args.categories)}; exclude={' '.join(args.exclude)}; "
                       + (f"turnon_data={Path(args.turnon_data).name}; turnon_tag={args.turnon_tag}; "
                          if args.turnon_data else "")
                       + "; ".join(f"M{m}={Path(p).name}" for m, p in sorted(signals.items())))
    out.cd()
    meta.Write()
    ROOT.TNamed("signal_label", args.signal_label).Write()
    out.Close()

    masses = sorted(signals)
    print(f"\nYields in the full histogram range (signal: sigma = 1 nb, L = {args.lumi:g} nb^-1)")
    print(f"  {'category':<42s} {'data':>12s}" + "".join(f" {'M' + str(m):>10s}" for m in masses))
    for cat in sorted(cats):
        print(f"  {cat:<42s} {yields[(cat, 'data')]:>12.6g}"
              + "".join(f" {yields[(cat, m)]:>10.4g}" for m in masses))
    print(f"\nWritten {args.output}")


if __name__ == "__main__":
    main()
