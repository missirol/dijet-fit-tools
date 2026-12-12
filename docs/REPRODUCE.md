# Reproducing an analysis case step by step

This page gives the individual commands behind `studies/run_case.sh` (which runs `run_all.sh`,
steps 1–7, and the bias test, step 8), so that a case can be reproduced, inspected or partly rerun
by hand. The rules that decide whether a case passes are in
[ANALYSIS_CONVENTIONS.md](ANALYSIS_CONVENTIONS.md), the output files in
[OUTPUT_FORMAT.md](OUTPUT_FORMAT.md). The commands below are those of `run_all.sh` and
`studies/run_case.sh`, with their settings written out as shell variables; running those two
scripts with the same settings gives the same results (expected limits with the envelope can
differ by about 1% between identical runs). Only the bias-test masses, the parallelism and the
plot formats are choices (see step 8).

## 0. Environment

```bash
setup/install_env.sh            # once: ROOT 6.36.14 + CMS Combine 11.1.0 from conda-forge (several minutes)
setup/shell.sh                  # a shell with the environment active (or: source setup/activate.sh)
pytest -m "not closure and not slow"   # optional: unit tests (about 1 minute)
```

All commands below are run in bash (they use bash arrays; `setup/shell.sh` opens a bash shell)
from the repository directory, inside that environment.

## 1. Inputs and settings

Keep the input files of a case in their own directory outside the repository (ROOT files are never
committed). The signal files must contain `_M<mass>_` or `_M_<mass>_` in their names; there must be
at least two. Set:

```bash
DATA=/path/to/inputs/DATA.root                       # data: one m_jj histogram per category
SIGNALS=(/path/to/inputs/SIGNAL_M_*.root)            # signal samples, one per mass
TURNON_DATA=/path/to/inputs/TRIGGER_EFFICIENCY.root  # only for cases with a trigger turn-on, else empty
OUT=output/my_case                                   # output directory of this case
mkdir -p "$OUT"
```

Before running, look at the inputs: list the histograms (to choose the category regular
expressions) and check where the m_jj histograms start being filled (the lower edge of the fit
range must not be below it):

```bash
python3 -c '
import sys, ROOT
f = ROOT.TFile.Open(sys.argv[1])
for k in f.GetListOfKeys():
    if not k.GetClassName().startswith("TH1"):   # files also hold e.g. TNamed keys
        continue
    h = k.ReadObj()
    first = next((b for b in range(1, h.GetNbinsX() + 1) if h.GetBinContent(b) > 0), None)
    lo = h.GetXaxis().GetBinLowEdge(first) if first else None
    print(f"{k.GetName()}: {h.GetNbinsX()} bins [{h.GetXaxis().GetXmin():g}, {h.GetXaxis().GetXmax():g}], "
          f"first filled bin at {lo}, entries {h.Integral():.6g}")
' "$DATA"
```

The settings of a case (defaults in the header of `run_all.sh`; `run_all.sh --print-config`
prints them, all but the output directory `OUT`). `CATEGORIES` and `EXCLUDE` below are an example (an L1S CaloJet case binned in
ΔR′, the default of `run_all.sh` is the |Δy| slices); set them for the case at hand:

```bash
CATEGORIES='(L1SCaloJet_Std_Opt3(dRPrime\d+p\d+to\d+p\d+))_J1J2_mass'  # example; regular expression(s), group 1 = category name
EXCLUDE=""              # regular expressions of histograms to leave out
LUMI=680000             # nb^-1: the signal is normalised to sigma = 1 nb x LUMI
SIGNAL_LABEL="signal"   # description of the signal in the plots
XMIN=150 XMAX=600       # fit range [GeV]; the lower edge is scanned upwards in SCAN_STEP steps ...
SCAN_MAX=200 SCAN_STEP=5   # ... up to SCAN_MAX if a category has no passing background function
MIN_DISTANCE=10         # signal masses closer than this to an edge of the fit range are dropped
REBIN_FACTORS="" SCAN_MAX_UNBINNED=190   # rebinning in the scan: studies only (off)
TURNON_TAG=PassFilterDijetEt30 TURNON_XMIN=130 TURNON_XMAX=500   # trigger turn-on (with TURNON_DATA)
LIMIT_STEP=25           # mass grid of the expected limits [GeV]
FORMATS="png pdf"       # plot formats (run_all.sh default; studies/run_case.sh uses png)
```

A category regular expression must match the whole histogram name; its first capture group is the
category name used in all outputs. Several expressions can be given (space-separated).

## 2. Steps 1–7 (the workflow, `run_all.sh`)

Every step reads the outputs of the previous ones. The options that carry a setting of the case
are required by the scripts (they have no defaults of their own: the defaults are those of
`run_all.sh` and `studies/run_case.sh`, as set above). `run_all.sh` writes the output of each step to
`$OUT/<N>_<step>.log`; the same is done here with `tee`.

**Step 1: inputs.** Selects the category histograms, normalises the signal to 1 nb (× `LUMI`,
divided by the integral of `eventsProcessed`), and with `--turnon-data` copies the denominator
(the category histogram) and numerator (its name with `TURNON_TAG`) of the trigger efficiency.

```bash
read -r -a CATEGORY_ARGS <<< "$CATEGORIES"   # space-separated patterns -> arrays (no glob expansion)
read -r -a EXCLUDE_ARGS <<< "$EXCLUDE"
python3 scripts/prepare_inputs.py --data "$DATA" --signal "${SIGNALS[@]}" --lumi "$LUMI" \
  --signal-label "$SIGNAL_LABEL" --categories "${CATEGORY_ARGS[@]}" --exclude "${EXCLUDE_ARGS[@]}" \
  ${TURNON_DATA:+--turnon-data "$TURNON_DATA" --turnon-tag "$TURNON_TAG"} \
  -o "$OUT/inputs.root" 2>&1 | tee "$OUT/1_prepare_inputs.log"
```

Check: the list of categories and signal masses in the log.

**Step 1b (only with a trigger turn-on): efficiency fits.** Fits plateau × Φ(a + b (m − m0)/scale)
to the efficiency of every category, with the same function for all.

```bash
python3 scripts/fit_turnon.py "$OUT/inputs.root" -o "$OUT/turnon" \
  --xmin "$TURNON_XMIN" --xmax "$TURNON_XMAX" --formats $FORMATS 2>&1 | tee "$OUT/1b_fit_turnon.log"
```

Check: `turnon/turnon_summary.md` (every fit must pass; otherwise the script stops and the case
fails) and the plots `turnon/plots/turnon_<CAT>.png`.

**Step 2: background fits** (with the scan of the lower edge of the fit range). With a turn-on,
every background function is multiplied by the fitted turn-on (parameters fixed).

```bash
python3 scripts/fit_background.py "$OUT/inputs.root" -o "$OUT/background" \
  --xmin "$XMIN" --xmax "$XMAX" --scan --scan-max "$SCAN_MAX" --scan-step "$SCAN_STEP" \
  ${TURNON_DATA:+--turnon "$OUT/turnon/turnon_fits.json"} \
  ${REBIN_FACTORS:+--rebin-factors $REBIN_FACTORS --scan-max-unbinned "$SCAN_MAX_UNBINNED"} \
  --formats $FORMATS 2>&1 | tee "$OUT/2_fit_background.log"
```

(`REBIN_FACTORS` is for studies only and empty by default: the workspace needs 1 GeV bins.)

Check: the selected fit range (`Selected fit range` in the log) and why it was raised (the scan
lines list the categories without a passing function), and `background/background_summary.md`
(passing functions, default and alternates per category). The case fails if a category has no
passing function at `SCAN_MAX`.

**Step 3: signal fits** (in the selected fit range).

```bash
python3 scripts/fit_signal.py "$OUT/inputs.root" --background "$OUT/background/background_fits.json" \
  -o "$OUT/signal" --min-distance "$MIN_DISTANCE" --formats $FORMATS 2>&1 | tee "$OUT/3_fit_signal.log"
```

Check: `signal/signal_summary.md`; every signal fit must pass (otherwise the case fails), and the
masses dropped near the edges of the fit range.

**Step 4: signal parametrisation** (parameters as functions of the mass).

```bash
python3 scripts/parametrize_signal.py "$OUT/signal/signal_fits.json" --input "$OUT/inputs.root" \
  -o "$OUT/signal_param" --formats $FORMATS 2>&1 | tee "$OUT/4_parametrize_signal.log"
```

**Step 5: workspace** (RooMultiPdf of the passing background functions per category, signal
model, data; with a turn-on, its two nuisance parameters per category).

```bash
python3 scripts/build_workspace.py --input "$OUT/inputs.root" \
  --background "$OUT/background/background_fits.json" \
  --signal "$OUT/signal_param/signal_parametrisation.json" \
  -o "$OUT/workspace/dijet_workspace.root" 2>&1 | tee "$OUT/5_build_workspace.log"
```

Check: "Checks on the written workspace" at the end of the log (the workspace reproduces the
background χ² and the signal parametrisation; differences should be at the level of rounding).

**Step 6: datacards** (one per category, their combination, and the combined workspace).

```bash
python3 scripts/make_datacards.py "$OUT/workspace/dijet_workspace.json" -o "$OUT/datacards" \
  2>&1 | tee "$OUT/6_make_datacards.log"
```

**Step 7: expected limits** (asymptotic CLs, blind, all categories combined).

```bash
python3 scripts/expected_limits.py "$OUT/datacards/datacards.json" -o "$OUT/limits" \
  --step "$LIMIT_STEP" --formats $FORMATS 2>&1 | tee "$OUT/7_expected_limits.log"
```

Check: `limits/limits_summary.md`, `limits/expected_limits.png`.

## 3. Step 8: bias test

The short bias test of `studies/run_case.sh` (100 toys per mass at μ = 1, generated with the
default function of every category, fitted with the envelope and with the generating function
fixed):

```bash
BIAS_MASSES="200 300 400 500"   # a choice (BIAS_MASSES of run_case.sh; its default is every signal mass)
python3 scripts/bias_test.py "$OUT/datacards/datacards.json" -o "$OUT/bias" \
  --masses $BIAS_MASSES --mu 1 --ntoys 100 --generate default --fits envelope fixed \
  --toys-per-job 10 --jobs "$(nproc)" --seed 2000 --formats $FORMATS --resume \
  2>&1 | tee -a "$OUT/8_bias_test.log"
```

The masses must be inside the mass range of the workspace (`mass_range` in
`datacards/datacards.json`; if the fit range drops 200 GeV, leave it out). Use the signal mass
points (the `masses` of every category there): masses between them are accepted, but the signal
is then the interpolated model. Without `--masses` every signal mass point is tested. `--jobs` sets only the parallelism; the seeds
depend on `--seed` and `--toys-per-job`, not on `--jobs`. Toys from the alternate functions
(`--generate default alt1 alt2 ...`) or with pulls (`--pull-toys K`) multiply the run time and
are run only when asked for; `--pull-toys` is not available with a trigger turn-on (Combine's
FitDiagnostics crashes on such workspaces). Rerunning the same command with `--resume` continues an interrupted
test. Check: `bias/bias_summary.md` (|bias| > 0.5 σ is reported with a warning, not a failure;
failed toy fits; whether every point is complete).

## 4. The same with the scripts

```bash
export CATEGORIES EXCLUDE LUMI SIGNAL_LABEL XMIN XMAX SCAN_MAX SCAN_STEP MIN_DISTANCE REBIN_FACTORS SCAN_MAX_UNBINNED \
       TURNON_DATA TURNON_TAG TURNON_XMIN TURNON_XMAX LIMIT_STEP FORMATS
OUT="$OUT-scripts" ./run_all.sh "$DATA" "${SIGNALS[@]}"                       # steps 1-7 only, or:
BIAS_MASSES="200 300 400 500" studies/run_case.sh "$OUT-scripts" "$DATA" "${SIGNALS[@]}"   # steps 1-8, resumable
```

Use a new output directory (here `$OUT-scripts`) for the scripts' run: `studies/run_case.sh`
refuses a directory that was run with another configuration (`case_config.txt`), and the
outputs of the manual run stay available for the comparison.

## 5. Where the numbers of a case report come from

| quantity | file |
|---|---|
| selected fit range | `background/background_fits.json`: `fit_range`; the scan in `scan_log` |
| functions per category | `background/background_fits.json`: `categories.<CAT>.default`, `.passing` (default first) |
| turn-on fits | `turnon/turnon_fits.json`: `categories.<CAT>.params`, `derived` (μ, σ), `pvalue`, `ok` |
| signal fits | `signal/signal_summary.md`; `signal/signal_fits.json` |
| expected limits | `limits/limits.json`: `limits.<M>.expected` (quantiles 0.025 … 0.975) |
| bias | `bias/bias_results.json`: `points[].summary.<envelope or fixed>.bias_over_sigma`; σ_r of the Asimov fits in `asimov` |

A case **fails** (see ANALYSIS_CONVENTIONS.md) if a category has no passing background function
at the highest allowed lower edge, if a turn-on fit or a signal fit fails; categories are never
dropped. The failing step writes its outputs for inspection and stops. A failed turn-on fit
stops at step 1b, before any background fit. Without a passing background function in some
category, step 2 still writes `background/background_fits.json` (with the last lower edge the
scan tried, at most `SCAN_MAX`), so steps 3–4 can be run by hand (as above) to see the signal fits; steps 5–8
need every category to pass.
