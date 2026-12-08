# Dijet resonance search: signal and background fits

Builds the inputs of the statistical analysis of a search for dijet resonances (Z'→qq) in CMS
data: parametric fits of the m_jj spectrum in categories of the two jets (by default 11 slices
of their rapidity separation |Δy|), written to a RooWorkspace (format:
[docs/OUTPUT_FORMAT.md](docs/OUTPUT_FORMAT.md)), Combine datacards, expected limits and bias tests.

The analysis decisions the code implements are listed in
[docs/ANALYSIS_CONVENTIONS.md](docs/ANALYSIS_CONVENTIONS.md); how to configure and run an
analysis case (inputs and categories of your choice) in [studies/cases/README.md](studies/cases/README.md).

## Setup

ROOT 6.36.14 (PyROOT, RooFit), numpy, and CMS Combine 11.1.0 (`RooMultiPdf` in step 5, the
datacards and statistical tests in steps 6-8). `setup/install_env.sh [PREFIX]` creates such
an environment from conda-forge (default `<repo>/env`, with micromamba in `<repo>/bin`; Linux
x86-64; it can be run from any directory). Then work in it in one of three ways (all commands
in this README assume one of them):

| command | does |
|---|---|
| `setup/shell.sh [PREFIX]` | opens a new bash shell (reading your `~/.bashrc`) with the environment active; leave it with `exit` |
| `source setup/activate.sh` | activates the environment in the current bash or zsh shell (it takes no arguments; another environment: `export DIJET_ENV=PREFIX` first) |
| `setup/envrun.sh COMMAND ...` | runs one command in the environment, e.g. `setup/envrun.sh pytest` |

A non-default environment is given with `DIJET_ENV=PREFIX` (or as the argument of `shell.sh`).
`activate.sh` changes the current shell: besides activating the environment it sets
`MAMBA_ROOT_PREFIX` (if unset) and defines micromamba's shell function. All three first remove
any other ROOT installation set up in the calling shell (e.g. by `thisroot.sh`): `ROOTSYS`,
`PYTHONPATH`, `PYTHONHOME`, `LD_LIBRARY_PATH`, `DYLD_LIBRARY_PATH`, `LD_PRELOAD`,
`ROOT_INCLUDE_PATH`, `CPLUS_INCLUDE_PATH`, `C_INCLUDE_PATH`, `CLING_STANDARD_PCH`, and ROOT
`bin` directories in `PATH` (list in `setup/_clean_env.sh`); a line says what was removed
(settings of the analysis environment itself, when it is already active, are not reported).
Otherwise the environment's Python can load the other ROOT's libraries or bindings, and
`import ROOT` crashes.

## Workflow

```
./run_all.sh DATA.root SIGNAL_M200_*.root SIGNAL_M300_*.root ...
```

runs steps 1-7 below (outputs in `output/`, logs `output/<N>_<step>.log` with stdout and
stderr; the settings are environment variables listed in the header of `run_all.sh`, and
`./run_all.sh --print-config` prints them with their defaults, except the output directory `OUT`). Each step is
a separate script with `--help`; every step reads only the outputs of the previous ones, so
any step can be re-run on its own. The settings of a case have their defaults only in
`run_all.sh` (and, for the bias test, in `studies/run_case.sh`): the scripts require them on the
command line (`--lumi`, `--signal-label`, `--xmin/--xmax`, `--scan-max`, `--scan-step`,
`--min-distance`, `--step`, the bias-test settings, ...), so that a script run by hand cannot
use a different value silently (checked by `tests/test_drivers.py`). Defaults in the scripts
remain only for analysis criteria that are not settings of a case (e.g. `--pvalue-threshold`,
see [docs/ANALYSIS_CONVENTIONS.md](docs/ANALYSIS_CONVENTIONS.md)), output paths, plot formats
and parallelism. The bias test (step 8) is CPU-intensive and is run
separately (see [Bias test](#bias-test-step-8)).

| step | script | does | main outputs |
|---|---|---|---|
| 1 | `scripts/prepare_inputs.py` | collects the m_jj histograms of the categories selected by regular expressions (`--categories`, `--exclude`; the category name is the first capture group); data unchanged, signal scaled to σ = 1 nb: × `--lumi` (nb⁻¹, `LUMI` in `run_all.sh`, default 680000) / integral of `eventsProcessed`; `--signal-label` (`SIGNAL_LABEL` in `run_all.sh`) describes the signal in the plots (`ZprimeQQ` is only the internal process name) | `inputs.root` with `CAT/data_obs`, `CAT/ZprimeQQ_<MASS>`, TNamed `provenance` and `signal_label`; with `--turnon-data`, `CAT/turnon_denominator`, `CAT/turnon_numerator` |
| 1b | `scripts/fit_turnon.py` | only with `TURNON_DATA` (trigger turn-on, see below): fits the efficiency of the online filter per category, plateau × ½(1 + erf((m − μ)/σ)) = plateau × Φ(a + b (m − m0)/scale), in `TURNON_XMIN`–`TURNON_XMAX` (default 130–500 GeV) | `turnon/turnon_fits.json`, `turnon_summary.md`, plots |
| 2 | `scripts/fit_background.py` | fits candidate background functions to `data_obs` per category; selects the passing ones; with `--scan`, chooses the common fit range (per-category rebinning only for studies, with `--rebin-factors`; `--rebin CAT=N` fixes it without a scan) | `background_fits.json`, `background_summary.md`, plots |
| 3 | `scripts/fit_signal.py` | fits each signal template with a double-sided Crystal Ball, in the same range/binning | `signal_fits.json`, `signal_summary.md`, plots |
| 4 | `scripts/parametrize_signal.py` | interpolates the signal parameters and yield in the mass (spline by default, `--default-model polN` / `--model PARAM=polN` for polynomials) | `signal_parametrisation.json`, plots |
| 5 | `scripts/build_workspace.py` | writes the workspace and checks that it reproduces the fit results | `workspace/dijet_workspace.root` (+ `.json` summary) |
| 6 | `scripts/make_datacards.py` | one Combine datacard per category (everything taken from the workspace), their combination, and `text2workspace.py`; checks the expected yields and the normalised shapes of the combined workspace against the source workspace | `datacards/datacard_CAT.txt`, `datacard_combined.{txt,root}`, `datacards.json` |
| 7 | `scripts/expected_limits.py` | expected 95% CL upper limits on r (asymptotic CLs, blind, envelope), all categories combined, every `LIMIT_STEP` GeV (default 25) | `limits/limits.json`, `limits_summary.md`, `expected_limits.png` |
| 8 | `scripts/bias_test.py` | bias test of the signal strength with Combine toys, all categories combined | `bias/bias_results.json`, `bias_summary.md`, plots |

Every fit produces a plot with the distribution, the fit and a pull sub-pad,
(data − fit)/σ_data. RooFit/Minuit warnings and errors are counted per fit and reported in
the plots and the summaries.

### Categories (step 1)

The scripts contain no category names. `prepare_inputs.py --categories REGEX [REGEX ...]`
selects the histograms whose whole name matches one of the patterns (and none of
`--exclude`); the first capture group of the matching pattern names the category. The
analysis defaults, set in `run_all.sh` (`CATEGORIES`, `EXCLUDE`), select the 11 |Δy| slices
`L1SCaloJet_Std_Mjj150dPhi1p0dY<A>to<B>_J1J2_mass` and leave out the inclusive `0p0to1p1`.
All later steps work on whatever categories `inputs.root` contains.

### Trigger turn-on (steps 1, 1b, 2, 5, 6, 8)

An online filter based on other objects than those of the analysis (L1S CaloJet cases: the
filter on standard L1T jets) sculpts the m_jj spectrum at low mass. With `TURNON_DATA=FILE`
(a file with, per category, the m_jj histogram of an efficiency sample, the denominator, and the
same histogram for the events passing the filter, whose name adds `TURNON_TAG`, default
`PassFilterDijetEt30`):

* `prepare_inputs.py --turnon-data FILE --turnon-tag TAG` copies both histograms to
  `CAT/turnon_denominator` and `CAT/turnon_numerator`;
* `fit_turnon.py` fits the efficiency (binomial likelihood, Newton's method with the exact
  Hessian) with the same function for every category, written as plateau × Φ(a + b (m − m0)/scale)
  (the erf turn-on in a well-conditioned form: μ and σ are nearly degenerate when only the tail of
  the turn-on is in the range; they are reported, derived from a and b); a fit fails if it does
  not converge to a positive-definite covariance, or with the plateau at 0 or 1 (outside
  (10⁻³, 1 − 10⁻⁶)) or b ≤ 0 (the analysis case then fails); the p-value is reported;
* `fit_background.py --turnon turnon/turnon_fits.json` multiplies every background function by
  Φ(a + b (m − m0)/scale) with a and b fixed to the efficiency fit (the plateau is absorbed by
  the yield); the starting values include it. It warns if a turn-on is not on its plateau
  (1 − efficiency/plateau > 10⁻³) at `TURNON_XMAX` while the fit range extends beyond it, and the
  summary gives efficiency/plateau at the lower edge of the fit range;
* `build_workspace.py` writes a and b as functions of two nuisance parameters per category
  (eigenvectors of their covariance), and `make_datacards.py` constrains them with unit
  Gaussians (`param 0 1`), uncorrelated across categories;
* `bias_test.py` generates the toys with the nuisances at their nominal values
  (`--toysNoSystematics`) and fits them with the nuisances floating within their constraints;
  `--pull-toys` is not available (Combine's FitDiagnostics crashes on these workspaces).

Without `TURNON_DATA` (the default, e.g. for L1T jets) nothing changes.

### Fit range and binning (step 2)

The fit range is the same for all categories and is always given on the command line
(`--xmin/--xmax`); the scripts have no built-in range. The analysis defaults live in
`run_all.sh` (150–600 GeV, scan up to a lower edge of 200 GeV, the highest allowed),
overridable with environment variables. With `--scan` the lower edge is raised in `--scan-step`
steps (`SCAN_STEP`, default 5 GeV; up to `--scan-max`) until every category has at least one passing function. Every step is
logged. Nothing in the code depends on the value of the lower edge (the background functions
are written in m/√s and a reference mass from the fit range, the signal masses kept follow from
the range): any XMIN works, provided the data are filled from there. `fit_background.py` stops
with an error if a category has no data in the first bin of the fit range, which happens when
XMIN is below a cut on m_jj applied to the input histograms (e.g. histograms of events with
m_jj > 170 GeV fitted from 150 GeV).

Rebinning is switched off by default: `build_workspace.py` refuses categories with bins wider
than 1 GeV, because the fits integrate the pdfs over such bins while Combine evaluates them at
the bin centres (see `docs/OUTPUT_FORMAT.md`).
For studies it can be switched on with `REBIN_FACTORS` (`--rebin-factors`, e.g. `2 5 10`): the
failing categories are then rebinned at `SCAN_MAX_UNBINNED` (default 190 GeV) with the smallest
factor that works, before the lower edge is raised further.

**An analysis case fails** (the workflow stops with an error) if a category still has no
passing background function at the highest allowed lower edge (`SCAN_MAX`, 200 GeV), or if any
signal fit fails in any category. Categories are never dropped: all categories of a case must
work, otherwise a different categorisation is needed. Signal mass points closer than
10 GeV to either edge of the fit range (or outside it) are dropped (with the defaults, M200 is
dropped above 190 GeV).

### Background functions and selection

The function families of the analysis note's background table, with x = m_jj/√s and the
number of parameters including the normalisation p0 (`--functions` selects a subset):

| family | parameters | form |
|---|---|---|
| `dijet` | 3–6 | p0 (1−x)^p1 / x^(p2 + p3 ln x + p4 ln²x + p5 ln³x) |
| `moddijet` | 3–6 | p0 (1−x^{1/3})^p1 / x^(p2 + p3 ln x + p4 ln²x + p5 ln³x) |
| `ua2` | 3–6 | p0 x^−p1 exp(−(p2 x + p3 x² + p4 x³ + p5 x⁴)) |
| `modexp` | 3–5 | p0 exp(p1 x^p2); p0 exp(p1 x^p2 + p1 (1−x)^p3); p0 exp(p1 x^p2 + p3 (1−x)^p4) |
| `polypow` | 3–5 | p0 (1 + p1 x + p2 x² + p3 x³)^−p_last |
| `polyext` | 5–6 | p0 (1−x)^p1 (1 + p4 x + p5 x²) x^−(p2 + p3 ln x) |

`ua23` (x^−p1 exp(−p2 x)) is not in the note's table, whose `ua2` family starts at 4
parameters; it is kept so that every family of this form starts at 3 parameters. The
`modexp`, `polypow` and `polyext` functions are not log-linear in their parameters: their
starting values come from a search over the parameters that enter non-linearly (the others
solved exactly at each point) followed by a full Poisson fit (`dijetfit/background.py`). A fit is
acceptable if it has status 0, covariance quality 3, no parameter at a limit and goodness-of-fit
p > 0.05 (`--pvalue-threshold`); only acceptable fits are used. A minimisation that has not
converged (Minuit status ≠ 0) is repeated from where it stopped, up to 3 times (recorded as
`retries`, one entry per minimisation). A shape parameter that ends at
its limit has its range re-centred and is fitted again (up to 3 times) before it counts as at
its limit; the yield may vary between 0.5 and 1.5 times the events in the fit range. In each family, a sequence of
standard Fisher F-tests fixes the highest order: starting from the lowest acceptable order, the
next order is taken while it is significantly better (F-test p-value < 0.05,
`--ftest-threshold`) and its fit is acceptable. The `RooMultiPdf` of the category contains:

* the default: among the families' highest orders, the one with the largest p-value;
* up to 5 alternates (`--max-alternates`), so up to 6 functions: first the highest order of
  each other family with an acceptable function, ranked by p-value (so every such family is
  represented: there are 6 families), then the other acceptable functions, of order at most
  their family's highest order, ranked by p-value.

With `--alternates family-max`, only the highest order of each family is used (at most one
function per family). It was tried against the envelope bias of the signal strength and did
not reduce it (bias test of November 2026, results in the discussion of PR #2).

With 1 GeV bins the background and signal pdfs are evaluated at the bin centres and normalised
by their sum over the bin centres (not by their integral), in the fits and in the workspace:
the expected counts per bin then add up exactly to the yield, as the extended likelihood of
RooFit and Combine assumes. With the integral as normalisation they differ by O(10⁻⁵)
(background) and O(10⁻⁶) (signal); with ~2×10⁷ background events per category this pulled
the background parameters by O(1σ) and the signal strength in Combine by up to ~2σ (background)
and 0.3σ at 200 GeV (signal). The bin-sum normalised pdfs agree with exact bin integrals (the
model of Combine's RooParametricShapeBinPdf) to ~10⁻⁶ relative, ~10⁻⁴ of the statistical
uncertainty per bin.

`demo/bin_normalisation/` is a standalone workflow (artificial data with a known truth) that
shows how the integral normalisation biases the fits, and compares the bin-sum normalisation
with exact bin integration (see its README).

`studies/category_optimisation/` compares category definitions in |Δy| and |Δφ| of the two jets
by S/√B, from 2D histograms of the data and signal files (see its README); it is a study, not a
step of the workflow.

### Signal fits

Double-sided `RooCrystalBall` (common σ). The fit releases the parameters in stages
(core, then tail onsets α, then tail exponents n); a tail parameter that the template does not
determine (the tail lies outside the fit range, or n runs to its limit, i.e. the tail is
exponential) is fixed and recorded in `signal_fits.json`. A minimisation that has not
converged (Minuit status ≠ 0, e.g. EDM just above the tolerance) is repeated from where it
stopped, up to twice, before the next step (recorded as `retries` per stage); the fit passes
only if it ends with status 0. The working ranges of the mean and σ come from estimates on the
template (peak ± 3 σ_start, 0.2–3 σ_start, from the width at half maximum); for a broad, noisy
template the estimate can be several times too small. If the mean or σ ends at a bound of its
working range, that bound is widened (σ × 2 or ÷ 2, the mean by 3 σ_start) and the whole fit
repeated, up to 3 times and never beyond the physical limits (mean 0.6–1.4 M, σ 0.02–0.4 M;
a fit at such a limit fails); the initial ranges are not clipped to the limits, so fits that do
not reach a bound are unchanged. If the covariance quality is not 3, the tail parameter with
the largest relative uncertainty above 100% (not determined by the template) is fixed at its
value and the fit repeated (up to twice). `signal_fits.json` records per fit the final working
`ranges`, the physical `limits`, the widenings (`ranges_widened`) and the fixed parameters with
their reason (`fixed`); the log, the plots and `signal_summary.md` list these steps. The templates are weighted (MC counts
× L / N_processed); by default they are fitted as weighted histograms with SumW2-corrected
uncertainties; for the fit the weights are rescaled to a mean of 1 (and the yield scaled back),
because Minuit's convergence criterion depends on the overall scale of the likelihood.
`--weights counts` fits the MC counts instead (Poisson errors) and scales the yield back, which
is equivalent for uniform weights; for templates with non-uniform weights it falls back to the
default (the mode actually used is `weights_mode` of each fit in `signal_fits.json`). Two further modes exist for comparisons: `asymptotic`
(RooFit's AsymptoticError; RooFit warns that it is not designed for binned data) and `none`
(no error correction; uncertainties wrong by about 1/√w).

A signal fit is *failed* if it has status != 0, covariance quality != 3 or a parameter at its
limit (after the fixing rules). Every signal fit must pass in every category: a failed fit is
recorded in `signal_fits.json` (`usable: false`) and the workflow stops (the analysis case
fails). The goodness-of-fit p-value is reported as a quality figure and does not
reject fits. In the parametrisation, each parameter is interpolated only through the mass points
where it was floating in the fit (values fixed by the procedure are not measurements), or
through all points if fewer than two of them float.

## Running an analysis case

`studies/run_case.sh` runs one case end to end: the workflow (steps 1–7, with the case's
settings as the environment variables of `run_all.sh`) and a short bias test (step 8: by
default 100 toys per mass at μ = 1, generated with the default function of every category and
fitted with the envelope and with the generating function fixed).

```
CATEGORIES='(L1SCaloJet_Std_Opt1dRap\d+p\d+to\d+p\d+dPhi\d+p\d+to\d+p\d+)_J1J2_mass' EXCLUDE="" XMIN=170 \
  setup/envrun.sh studies/run_case.sh output/opt1 DATA.root SIGNAL_M200_*.root SIGNAL_M300_*.root ...
```

Each part leaves a marker when it finishes, so the same command continues an interrupted run
(the bias test resumes from its finished Combine jobs). The configuration is saved in
`OUTDIR/case_config.txt`, and a rerun with another configuration in the same directory is
refused. The bias settings (`BIAS_MU`, `BIAS_NTOYS`, `BIAS_GENERATE`, `BIAS_MASSES`, `BIAS=0` to
skip it, ...) are listed in the header of the script; see also
[studies/cases/README.md](studies/cases/README.md). The individual commands of every step, to
reproduce a case by hand or rerun one step, are in [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Expected limits (step 7)

```
python3 scripts/expected_limits.py output/datacards/datacards.json -o output/limits \
  (--step 25 | --masses 200 250 300) [--jobs N]
```

One of `--step` (`LIMIT_STEP` of `run_all.sh`) and `--masses` is required.

For every mass of the grid (every `--step` GeV over the signal mass range of the workspace, the
highest mass always included; masses between the signal mass points use the interpolated signal
model), Combine computes the expected 95% CL upper limit on r (× σ = 1 nb) with the asymptotic CLs
method (`-M AsymptoticLimits --run blind`): the Asimov data set of the background-only hypothesis,
built from the background model of the workspace (the fit to data), without looking at the data.
The background function is profiled (discrete profiling options). `limits.json` stores the
quantiles 0.025, 0.16, 0.5, 0.84 and 0.975 per mass; `limits_summary.md` has the table and
`expected_limits.png` the median with the 68% and 95% bands. A mass point fails if Combine fails
or does not return all five quantiles (positive and ordered): it is listed in `failed_masses`
and the script (and `run_all.sh`) exits with an error after writing its outputs.

## Bias test (step 8)

```
python3 scripts/bias_test.py output/datacards/datacards.json -o output/bias \
  --mu 1 --ntoys 100 --toys-per-job 10 --generate default --fits envelope fixed --seed 2000 \
  [--masses 200 300 400 500] [--pull-toys 25 --pull-mu 1]
```

These are the settings of the short bias test of `studies/run_case.sh` (its `BIAS_*` defaults;
the script requires them, see [docs/REPRODUCE.md](docs/REPRODUCE.md), step 8). A longer study
uses e.g. `--mu 0 0.5 1 5 --ntoys 300 --generate default alt1 alt2`.

For every signal mass and injected signal strength μ (× σ = 1 nb), Combine generates binned toys
from the combined workspace (background: the default function of every category, with the
parameters of the fit to data; `--generate altK` uses the K-th alternates instead, `--generate family-NAME`
the highest order of family NAME in every category; a category with fewer alternates, or
without that family, uses its default) and fits them with signal + background, all categories
together (r common, background parameters uncorrelated):

* `envelope`: the background function is profiled (discrete profiling), as in the analysis;
* `fixed`: the background is the generating function (reference).

The bias is (⟨r_fit⟩ − μ) / std(r_fit) over the toys (uncertainty 1/√N). A bias above 0.5 in
absolute value (`--bias-threshold`) is shown in the summary plot (band), printed as a warning,
flagged in the tables (`above_threshold`) and listed at the end of `bias_summary.md`
(`points_above_threshold` in `bias_results.json`); it does not fail the bias test. For
reference: added in quadrature, a bias b increases the total uncertainty by √(1 + b²) − 1, i.e.
12% for b = 0.5 and 1% for b = 0.14 (a stricter threshold used in some analyses); a 68% interval
shifted by b covers the true value in 62.5% (b = 0.5) or 67.8% (b = 0.14) of cases. The expected uncertainty σ_r at each mass is measured first (Asimov, μ = 1,
`MultiDimFit --algo singles --robustFit 1`, in narrower r ranges in turn until the fit and both
uncertainties are valid: with the full data set σ_r is much smaller than the widest range, where
the fit or its error scan can fail; `asimov.<M>` in `bias_results.json` has σ_r, the two
uncertainties and the range used, `r_range`). With `--pull-toys K`, the first K toys of each point (taken from as many jobs
as needed) are also fitted with uncertainties (`FitDiagnostics --robustFit 1`, about a minute per toy) and the
pulls (r_fit − μ)/σ_r are reported. FitDiagnostics (Combine 11.1.0) crashes on workspaces with a
trigger turn-on (Gaussian-constrained nuisances), so `--pull-toys` is not available for them.

Every job (`--toys-per-job` toys) has its own random seed. A toy fit counts as successful only if
it has a result in Combine's output tree, and the Combine log of every job is checked: the
numbers of successful (`n_reported_ok`) and failed fits (`n_failed_fit`) are stored per point,
together with toys lost in Combine jobs that failed (`n_lost_in_failed_jobs`; the run continues
and the failed jobs are listed in `failed_jobs`; a mass whose Asimov fit fails is left out and
listed there too, and the other masses keep their seeds) and any other missing result
(`n_failed_unexplained`, which should be 0). If a mass, a Combine job or all toys of a point are
lost, the outputs are still written (`incomplete` in `bias_results.json`, a section of
`bias_summary.md`) and the script exits with an error; `--resume` then repeats only the failed
parts. An Asimov fit without a valid uncertainty on r (e.g. a failed error scan) counts as failed. `bias_results.json` also stores, per toy, r and,
for the envelope fits, the selected function index of every category (`envelope_index`, in the
order of `categories`).

An interrupted run (for example a machine that is shut down) is continued by running the same
command again with `--resume`: every finished Combine job leaves a marker (`done.json`) with its
settings, and jobs whose settings match are reused instead of being run again (also the Asimov
fits). The run then completes as if it had not been interrupted; `bias_results.json` records
how many jobs were reused (`resumed`).

## Tests

Run inside the analysis environment, from the repository root:

```
pytest                                   # everything, fit range 150-600 GeV (~10 min)
pytest -m "not closure and not slow"     # unit tests only (~1 min)
pytest --fit-xmin 160 --fit-xmax 650     # another fit range (inside 100-800 GeV)
```

The fit range used by all tests is a command-line option (`--fit-xmin`, `--fit-xmax`;
default 150-600 GeV, as in `run_all.sh`).

* **Unit tests** (`tests/test_*.py`) check the building blocks against exact answers: category
  selection, fit-range windows and rebinning, splines and their RooFit formulas, the background
  functions (formulas, decorrelated basis, starting values), the goodness-of-fit and F-test
  helpers (F-test p-values against the closed form), the acceptance of a background fit (status
  0, covQual 3, no parameter at a limit, p above the threshold), the Crystal Ball definition,
  the pull sub-pad of the fit plots, the bias threshold (a warning above 0.5 σ) and the
  expected counts of the bias-test r plots, and fits of Asimov histograms (contents equal to
  the expectation), which must return the generating parameters. One of them guards against
  the bias of bin-centre evaluation for wide bins. The signal-fit procedure: a width or peak
  estimate far off widens the working range and gives the result of a fit with good start
  values; a parameter at its physical limit fails the fit; with an inaccurate covariance an
  undetermined tail parameter is fixed (and without one the fit fails).
* **Closure test** (`tests/test_closure.py`): `tests/synthetic.py` generates inputs in the real
  format from known functions (dijet background, Crystal Ball signal at 200-500 GeV, and an
  extra 350 GeV sample kept out of the fits), with settings that differ on purpose from the
  real ones (category names, histogram range, luminosity). `run_all.sh` runs on them with the
  configured fit range, and every step is compared with the truth: input normalisation and
  category selection, the fit range (must stay as configured), the fit of the generating
  background function, the signal fits (likelihood ratio against the truth), the interpolated
  signal model at 350 GeV, the workspace content (the spline models against an independent
  spline through the fitted points where each parameter floated), one plot per fit, and the
  Combine steps
  (below). A modified input with empty bins at the lower edge must be refused by
  `fit_background.py`.
* **Combine tests** (also in `tests/test_closure.py`): the datacards of step 6; a Combine fit
  to its own Asimov data set (generating background function) returns the injected signal
  strength within 2% of its uncertainty, for no signal and 3σ (regression test for the
  normalisation of the background pdfs: with the old normalisation it was off by 1.2σ); `-m`
  sets the mass; the shape check of `make_datacards.py` catches a modified parameter; the
  expected limits of step 7 exist at every mass of the grid, with ordered quantiles, the median
  agrees with 1.96 σ_r (asymptotic CLs, σ_r from a `--robustFit` Asimov fit, within −15%/+30%:
  the envelope makes the limit wider than 1.96 σ_r),
  and a failing Combine job is reported; `studies/run_case.sh` skips finished parts, runs the
  short bias test, and refuses another configuration in the same directory;
  `bias_test.py` runs end to end (two generators, several jobs: every fit counted in the
  Combine log, unique seeds, pull toys from several jobs, fixed-function fits close) and keeps
  going when a Combine job fails; the Asimov fit for σ_r retries a narrower r range when the
  first one fails, and its output is accepted only with valid uncertainties inside the range.
* **Demo, study and setup tests** (`tests/test_demo.py`, `tests/test_studies.py`,
  `tests/test_setup.py`; marked `slow`): the bin-normalisation demo runs and shows the expected
  biases; the category study runs on synthetic histograms (no scheme above the upper bound);
  the setup scripts keep a ROOT installation of the calling shell out of the environment (with a
  fake one that fails if loaded).
* **Scan test** (also in `tests/test_closure.py`): a background with a turn-on just above the
  configured lower edge; `fit_background.py --scan` must raise the lower edge past it.
* **Trigger turn-on** (`tests/test_turnon.py`, and a closure test in `tests/test_closure.py`):
  the efficiency fit returns the true turn-on, the nuisance basis reproduces the covariance,
  the derivatives of the likelihood, the workspace formulas of a and b, background fits of Asimov data with a fixed turn-on, the
  datacard lines; in the closure test, data sculpted by an online filter whose efficiency is
  measured in a separate file run through `run_all.sh` with `TURNON_DATA`: the efficiency fits
  agree with the truth, the fit range stays as configured, the generating function × turn-on
  reproduces the true spectrum, the nuisances reach the workspace, the datacards and the
  combined workspace, and a short bias test runs with them: its Asimov fit returns the injected
  signal strength (within 0.1 σ_r) and the mean of its 4 toys is compatible with it (within 3 σ_r, a check for gross failures only);
  `--pull-toys` is refused. A failed efficiency fit (a falling efficiency, too few
  filled bins; an efficiency at its maximum is not acceptable either) makes `fit_turnon.py` exit with an error after writing its outputs, and
  `fit_background.py` refuses a failed turn-on fit or a turn-on range that starts above the
  lower edge.
* **Manual instructions** (`tests/test_drivers.py`): the commands of
  [docs/REPRODUCE.md](docs/REPRODUCE.md) call the same scripts with the same options as
  `run_all.sh` and `studies/run_case.sh`, and every setting of `run_all.sh` is described there.

The synthetic inputs can also be generated on their own: `python tests/synthetic.py -o DIR
[--turnon-mid M] [--trigger-mu M]` prints the matching `run_all.sh` command (`--turnon-mid`: a
turn-on in the background itself, for the scan test; `--trigger-mu`: an online filter with a
separate efficiency file, for the trigger turn-on).

## Inputs

ROOT input files are **never committed** to this repository (`*.root` is git-ignored). The
signal mass is read from the signal file name, which must contain `_M<mass>_` or `_M_<mass>_`
(e.g. `SIGNAL_M300_v1.root`, `SIGNAL_M_300_v1.root`).
