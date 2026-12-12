#!/bin/bash
# Run the full workflow:  ./run_all.sh DATA.root SIGNAL_M200.root SIGNAL_M300.root [...]
# (at least two signal files: the signal model is interpolated between mass points)
# Steps 1-7: inputs, (1b: trigger turn-on fits, with TURNON_DATA), background fits, signal fits, signal parametrisation, workspace, Combine
# datacards, expected limits. The bias test (step 8, scripts/bias_test.py, CPU-intensive) is run
# separately.
#
# This file holds the analysis configuration: the defaults of the settings below are defined here
# only. The scripts have no defaults for them (they require them on the command line).
# Environment variables (optional):
#   OUT       output directory                         (default: output)
#   LUMI      integrated luminosity in nb^-1           (default: 680000)
#   SIGNAL_LABEL  description of the signal in the plots, e.g. "RS graviton" (default: signal)
#   XMIN      lower edge of the fit range [GeV]        (default: 150; scanned upwards if needed)
#   XMAX      upper edge of the fit range [GeV]        (default: 600)
#   SCAN_MAX  largest lower edge allowed [GeV]         (default: 200; if a category still has no
#             passing background function there, the analysis case fails)
#   SCAN_STEP step of the scan of the lower edge [GeV] (default: 5)
#   MIN_DISTANCE  signal masses closer than this to an edge of the fit range are dropped [GeV]
#             (default: 10)
#   REBIN_FACTORS  space-separated rebin factors for the scan (default: none = no rebinning;
#             build_workspace.py refuses rebinned categories, so this is only for studies)
#   SCAN_MAX_UNBINNED  with REBIN_FACTORS: largest lower edge tried before rebinning [GeV]
#             (default: 190)
#   CATEGORIES  space-separated regular expressions selecting the category histograms
#             (whole-name match; first capture group = category name; the patterns cannot
#             contain spaces, use \s instead)
#             (default: the |dY| slices L1SCaloJet_Std_Mjj150dPhi1p0dY<A>to<B>_J1J2_mass)
#   EXCLUDE   space-separated regular expressions of histograms to leave out
#             (default: the inclusive slice 0p0to1p1; EXCLUDE="" excludes nothing)
#   TURNON_DATA  ROOT file with the trigger-efficiency histograms of the categories (default:
#             empty = no turn-on); if given, the efficiency of every category is fitted (step 1b,
#             fit_turnon.py) and every background function is multiplied by that turn-on
#   TURNON_TAG  string that the numerator name (events passing the filter) adds to the category
#             histogram name (default: PassFilterDijetEt30)
#   TURNON_XMIN  lower edge of the efficiency fit [GeV] (default: 130; at most XMIN)
#   TURNON_XMAX  upper edge of the efficiency fit [GeV] (default: 500; above it, up to XMAX, the
#             fitted turn-on is extrapolated: it must be on its plateau there)
#   LIMIT_STEP  spacing of the mass grid of the expected limits [GeV] (default: 25)
#   FORMATS   plot formats                             (default: "png pdf")
#
# "run_all.sh --print-config" prints the settings (with these defaults) and exits.
# The output of every step (stdout and stderr, i.e. also warnings and errors) is in OUT/<N>_<step>.log.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${OUT:-output}"
LUMI="${LUMI:-680000}"
SIGNAL_LABEL="${SIGNAL_LABEL:-signal}"
XMIN="${XMIN:-150}"
XMAX="${XMAX:-600}"
SCAN_MAX="${SCAN_MAX:-200}"
SCAN_STEP="${SCAN_STEP:-5}"
MIN_DISTANCE="${MIN_DISTANCE:-10}"
REBIN_FACTORS="${REBIN_FACTORS:-}"
SCAN_MAX_UNBINNED="${SCAN_MAX_UNBINNED:-190}"
CATEGORIES="${CATEGORIES:-(L1SCaloJet_Std_Mjj150dPhi1p0dY\d+p\d+to\d+p\d+)_J1J2_mass}"
EXCLUDE="${EXCLUDE-L1SCaloJet_Std_Mjj150dPhi1p0dY0p0to1p1_J1J2_mass}"
TURNON_DATA="${TURNON_DATA:-}"
TURNON_TAG="${TURNON_TAG:-PassFilterDijetEt30}"
TURNON_XMIN="${TURNON_XMIN:-130}"
TURNON_XMAX="${TURNON_XMAX:-500}"
LIMIT_STEP="${LIMIT_STEP:-25}"
FORMATS="${FORMATS:-png pdf}"
if [ "${1:-}" = "--print-config" ]; then
  for v in LUMI SIGNAL_LABEL XMIN XMAX SCAN_MAX SCAN_STEP MIN_DISTANCE REBIN_FACTORS SCAN_MAX_UNBINNED \
           CATEGORIES EXCLUDE TURNON_DATA TURNON_TAG TURNON_XMIN TURNON_XMAX LIMIT_STEP FORMATS; do
    echo "$v=${!v}"
  done
  exit 0
fi
if [ $# -lt 3 ]; then
  echo "usage: $0 DATA.root SIGNAL.root SIGNAL.root [SIGNAL.root ...]  (at least two signal files)" >&2
  exit 1
fi
read -r -a CATEGORY_ARGS <<< "$CATEGORIES"
read -r -a EXCLUDE_ARGS <<< "$EXCLUDE"
REBIN_ARGS=()
if [ -n "$REBIN_FACTORS" ]; then
  read -r -a FACTORS <<< "$REBIN_FACTORS"
  REBIN_ARGS=(--rebin-factors "${FACTORS[@]}" --scan-max-unbinned "$SCAN_MAX_UNBINNED")
fi
DATA="$1"; shift
TURNON_ARGS=()
TURNON_BKG_ARGS=()
if [ -n "$TURNON_DATA" ]; then
  TURNON_ARGS=(--turnon-data "$TURNON_DATA" --turnon-tag "$TURNON_TAG")
  TURNON_BKG_ARGS=(--turnon "$OUT/turnon/turnon_fits.json")
fi

mkdir -p "$OUT"
set -x
python3 "$HERE/scripts/prepare_inputs.py" --data "$DATA" --signal "$@" --lumi "$LUMI" --signal-label "$SIGNAL_LABEL" \
  --categories "${CATEGORY_ARGS[@]}" --exclude ${EXCLUDE_ARGS[@]+"${EXCLUDE_ARGS[@]}"} ${TURNON_ARGS[@]+"${TURNON_ARGS[@]}"} \
  -o "$OUT/inputs.root" 2>&1 | tee "$OUT/1_prepare_inputs.log"
if [ -n "$TURNON_DATA" ]; then
  python3 "$HERE/scripts/fit_turnon.py" "$OUT/inputs.root" -o "$OUT/turnon" \
    --xmin "$TURNON_XMIN" --xmax "$TURNON_XMAX" --formats $FORMATS 2>&1 | tee "$OUT/1b_fit_turnon.log"
fi
python3 "$HERE/scripts/fit_background.py" "$OUT/inputs.root" -o "$OUT/background" \
  --xmin "$XMIN" --xmax "$XMAX" --scan --scan-max "$SCAN_MAX" --scan-step "$SCAN_STEP" ${REBIN_ARGS[@]+"${REBIN_ARGS[@]}"} \
  ${TURNON_BKG_ARGS[@]+"${TURNON_BKG_ARGS[@]}"} \
  --formats $FORMATS 2>&1 | tee "$OUT/2_fit_background.log"
python3 "$HERE/scripts/fit_signal.py" "$OUT/inputs.root" \
  --background "$OUT/background/background_fits.json" -o "$OUT/signal" \
  --min-distance "$MIN_DISTANCE" --formats $FORMATS 2>&1 | tee "$OUT/3_fit_signal.log"
python3 "$HERE/scripts/parametrize_signal.py" "$OUT/signal/signal_fits.json" \
  --input "$OUT/inputs.root" -o "$OUT/signal_param" --formats $FORMATS \
  2>&1 | tee "$OUT/4_parametrize_signal.log"
python3 "$HERE/scripts/build_workspace.py" --input "$OUT/inputs.root" \
  --background "$OUT/background/background_fits.json" \
  --signal "$OUT/signal_param/signal_parametrisation.json" \
  -o "$OUT/workspace/dijet_workspace.root" 2>&1 | tee "$OUT/5_build_workspace.log"
python3 "$HERE/scripts/make_datacards.py" "$OUT/workspace/dijet_workspace.json" \
  -o "$OUT/datacards" 2>&1 | tee "$OUT/6_make_datacards.log"
python3 "$HERE/scripts/expected_limits.py" "$OUT/datacards/datacards.json" -o "$OUT/limits" \
  --step "$LIMIT_STEP" --formats $FORMATS 2>&1 | tee "$OUT/7_expected_limits.log"
