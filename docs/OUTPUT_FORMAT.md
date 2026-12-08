# Output format: the workspace file

The final output of the workflow is **one ROOT file**
(default `output/workspace/dijet_workspace.root`, written by `scripts/build_workspace.py`)
containing **one `RooWorkspace` named `w`** with the signal and background models of all
categories. The naming follows the conventions of the CMS Combine tool, so that the
workspace can be used directly in a shape datacard (see the example below). Next to it,
`dijet_workspace.json` summarises the content (object names, binning, background function
index map, consistency checks).

## Categories

The categories are those selected in step 1 (`prepare_inputs.py --categories/--exclude`); each
category name `CAT` is the first capture group of the matching pattern. With the defaults of
`run_all.sh`, a category is a slice in the rapidity separation of the two jets, named after
the input histogram without the `_J1J2_mass` suffix, e.g.
`L1SCaloJet_Std_Mjj150dPhi1p0dY0p4to0p5` (0.4 < |Δy| < 0.5): 11 categories (0.0–0.1, …,
1.0–1.1; the inclusive 0.0–1.1 histogram is excluded). Categories are independent: no
parameter is shared between them, except the signal mass `MH`.

## Objects

`ZprimeQQ` is the internal name of the signal process, whatever the signal model (e.g. an RS
graviton); its description in the plots is `SIGNAL_LABEL` of `run_all.sh` (`prepare_inputs.py --signal-label`).

| name | class | meaning |
|---|---|---|
| `MH` | `RooRealVar` (constant) | resonance mass hypothesis [GeV], range = mass points used (200–500); constant, so that it is a fixed hypothesis set by Combine's `-m` and not a fitted parameter |
| `mjj_CAT` | `RooRealVar` | observable m_jj [GeV]; range = fit range, binning = binning of the category |
| `data_obs_CAT` | `RooDataHist` | observed data in the fit range |
| `ZprimeQQ_CAT` | `RooCrystalBall` | signal shape: double-sided Crystal Ball with common sigma |
| `ZprimeQQ_CAT_mean`, `_sigma`, `_alphaL`, `_nL`, `_alphaR`, `_nR` | `RooFormulaVar(MH)` | signal shape parameters as functions of `MH` |
| `ZprimeQQ_CAT_norm` | `RooFormulaVar(MH)` | expected signal yield **inside the fit range** for a signal cross section of **1 nb** and the luminosity given to `prepare_inputs.py` (`LUMI` of `run_all.sh`, default 680000 nb⁻¹) |
| `bkg_CAT` | `RooMultiPdf` (Combine) | background model: discrete choice among the accepted functions |
| `pdfindex_CAT` | `RooCategory` | index of the background function used by `bkg_CAT`; default (index 0) = the F-test-selected family maximum with the largest goodness-of-fit p-value |
| `<func>_c<i>_CAT` | `RooConstVar` | per-fit constants of the formula of background function `<func>` (decorrelation matrix, centres, reference mass; see below) |
| `bkg_CAT_<func>` | `RooGenericPdf` | each accepted background function (e.g. `bkg_CAT_dijet5`) |
| `<func>_p<k>_CAT` | `RooRealVar` | parameters of background function `<func>` (floating, set to the fitted values) |
| `bkg_CAT_norm` | `RooRealVar` | background yield in the fit range (floating; set to the fitted value of the default function) |
| `turnon_CAT_e1`, `turnon_CAT_e2` | `RooRealVar` | only with the trigger turn-on: nuisance parameters of the turn-on of the category (value 0, range ±7; unit Gaussian constraints in the datacard) |
| `turnon_CAT_a`, `turnon_CAT_b` | `RooFormulaVar(e1, e2)` | only with the trigger turn-on: parameters of the turn-on Φ(a + b (m − m0)/scale), (a, b) = fit + Σ_j √λ_j v_j e_j, e_j = `turnon_CAT_e<j>` (eigen-decomposition of their covariance from the efficiency fit); arguments of every `bkg_CAT_<func>` after its constants |
| `turnon_CAT_m0`, `turnon_CAT_scale` | `RooConstVar` | only with the trigger turn-on: reference mass and scale [GeV] of the turn-on (the last arguments of every `bkg_CAT_<func>`) |

Notes:

* **Yields are always yields inside the fit range** (the range of `mjj_CAT`), for signal and
  background alike.
* **Signal normalisation**: the templates were scaled by L / N_processed (N_processed = integral
  of `eventsProcessed` in the signal file), i.e. to σ = 1 nb. A Combine signal strength `r`
  is therefore the cross section × branching fraction in nb.
* **Signal parametrisation**: by default a natural cubic spline through the values fitted at the
  mass points (polynomials can be chosen in `parametrize_signal.py`). Every signal fit must pass
  (otherwise the analysis case fails and no workspace is built). Each parameter is interpolated only through the mass points where it was floating in
  the fit (values fixed by the fitting procedure are not measurements), or through all points if
  fewer than two float; beyond its outermost points used, a parameter is held constant (e.g.
  `alphaR` when it was fixed at the highest mass because the right tail lies outside the fit
  range). The functions are clamped
  so that interpolation cannot produce an invalid shape: `alphaL`, `alphaR`, `nL`, `nR` to the
  ranges allowed in the signal fits (α in [0.1, 8], n in [0.5, 100]), `sigma` to at least 1 GeV,
  the yield to non-negative values; the mean is not clamped. `MH` is limited to the mass range
  covered by every category, so no parameter is extrapolated.
* **Background functions** (see `scripts/fit_background.py` and `dijetfit/background.py`):
  the families of the analysis note: `dijet`, `moddijet` (3–6 parameters), `ua2` (4–6 in the
  note; `ua23` is an addition), `modexp`, `polypow` (3–5) and `polyext` (5–6); the number
  includes the normalisation (forms in the README). The formulas are written in a numerically decorrelated parametrisation: the fitted
  parameters `<func>_p<k>_CAT` (the q) are related to the parameters p of the published form by
  p = p_start + M q (log-linear families: p = M q on centred terms), and have uncertainties of
  order 1 at the start. The per-fit constants of the formula (M, the centres p_start or t̄, the
  reference mass) are `RooConstVar` arguments `<func>_c<i>_CAT` of the pdf (listed in
  `background_fits.json`, `constants`), so that all fits of a function share one compiled
  formula. The parameters of the published form are in `background_fits.json`
  (`params_original`).
* **Trigger turn-on** (only when `run_all.sh` has `TURNON_DATA`; see
  `docs/ANALYSIS_CONVENTIONS.md` and `dijetfit/turnon.py`): every background function of the
  category is multiplied by Φ(a + b (m − m0)/scale) = ½(1 + erf((m − μ)/σ)) (Φ the normal
  cumulative distribution; a = `turnon_CAT_a`, b = `turnon_CAT_b`, m0 = `turnon_CAT_m0`, scale =
  `turnon_CAT_scale`; σ = √2 scale/b, μ = m0 − a scale/b). At `turnon_CAT_e1` = `turnon_CAT_e2`
  = 0 these are the values of the efficiency fit, with which the background functions were
  fitted (in the fits they were fixed). The efficiency fits are in `turnon/turnon_fits.json` (per
  category: `params` plateau, a, b with values and errors, `m0`, `scale`, `cov` of
  (plateau, a, b), `cov_shape` of (a, b), `nuisance_basis` (the columns √λ_j v_j), `derived` μ, σ
  with errors, the fit quality and the p-value) and `turnon/plots/turnon_CAT.*`;
  `background_fits.json` repeats them per category (`turnon`: `function`, `fit_range`, `m0`,
  `scale`, `params`, `derived`, `cov_shape`, `nuisance_basis`, `pvalue` of the efficiency fit;
  `shape_at_xmin`, the turn-on shape (efficiency / plateau) at the lower edge of the background
  fit range; `off_plateau_at_fit_range_max`, 1 − the shape at the upper edge of the turn-on fit
  range, and a `warning` if it exceeds 10⁻³ while the background fit range extends beyond it)
  and per fit (`turnon`: the fixed a, b, m0, scale). `dijet_workspace.json` has, per category,
  `turnon` (null without a turn-on): `nuisances` (the names of e1, e2), `params` (the names of
  a, b, m0, scale), `values` and `errors` of a and b, `constants` (m0, scale), `derived` (μ, σ
  with errors) and `nuisance_basis`.
* **Background functions in `bkg_CAT`** (at most 6): a fit is acceptable if it has status 0,
  covariance quality 3 (a minimisation with status ≠ 0 is repeated up to 3 times), no parameter
  at a limit (after up to 3 re-centrings of its range) and
  goodness-of-fit p-value > 0.05. In each
  family, standard Fisher F-tests (threshold 0.05), starting from the lowest acceptable order,
  give the highest order. The default is the family maximum with the largest p-value; up to 5
  alternates: first the highest orders of the other families (one per family), then the other
  acceptable functions of order at most their family's maximum, each group ranked by p-value. `pdfindex_CAT` index 0 is the default, then the alternates in this order.
  With `fit_background.py --alternates family-max`, only the highest order of each family is
  used (at most one function per family); `background_fits.json` records the choice
  (`alternates`: `orders` or `family-max`).
* **Normalisation of the pdfs** (background and signal): each pdf carries its own integrator setting,
  `RooBinIntegrator` with one point per bin, i.e. the pdf is normalised by the sum of its values
  at the bin centres times the bin width, not by its integral. Combine (like RooFit for binned
  data) predicts N × pdf(bin centre) × width per bin, but uses N as the total of the extended
  likelihood; with the bin-sum normalisation the two agree exactly, and the likelihood is the
  binned Poisson likelihood of the bin-centre predictions. With the integral as normalisation
  they differ by O(10⁻⁵) (midpoint rule), which for ~2×10⁷ events per category pulls the
  background parameters by O(1σ) and the fitted signal strength in Combine by up to ~2σ (also
  for Combine's own toys). The signal pdf (RooCrystalBall, analytical integral switched off with
  `forceNumInt`) is normalised in the same way: its mismatch of only ~10⁻⁶ biased r by 0.2-0.3σ
  at 200 GeV. The background and signal fits (steps 2, 3) use the same normalisation.
  The `RooBinIntegrator` places its points at the centres of `numBins` equal intervals of the
  range being normalised; this is the set of bin centres only for the full fit range. A pdf
  normalised over a sub-range (e.g. a plot or blinding range) would be evaluated at other points.
* **Binning**: only 1 GeV bins are supported in the workspace (the binning is stored in
  `mjj_CAT`). Combine evaluates the pdfs at the bin centres; for wider bins (a category rebinned
  by the fit-range scan) the fits integrate the pdfs over each bin instead, so the fitted
  parameters would not describe the model that Combine uses. So
  `build_workspace.py` stops with an error for any category with bins wider than 1 GeV; the
  rebinned fit results remain available for inspection.
* `RooMultiPdf` is a Combine class: reading `bkg_CAT` needs the Combine library
  (`gSystem->Load("libHiggsAnalysisCombinedLimit")`). With `build_workspace.py --no-multipdf`
  the file contains everything except the `RooMultiPdf` objects.

## Example datacard (one category)

```
imax 1
jmax 1
kmax *
---------------
shapes ZprimeQQ  CAT  dijet_workspace.root  w:ZprimeQQ_CAT
shapes bkg       CAT  dijet_workspace.root  w:bkg_CAT
shapes data_obs  CAT  dijet_workspace.root  w:data_obs_CAT
---------------
bin          CAT
observation  -1
---------------
bin          CAT       CAT
process      ZprimeQQ  bkg
process      0         1
rate         1         1
---------------
pdfindex_CAT discrete
```

With the trigger turn-on, two more lines constrain its nuisance parameters:

```
turnon_CAT_e1  param  0  1
turnon_CAT_e2  param  0  1
```

`rate 1` means that the normalisation is taken from `ZprimeQQ_CAT_norm` / `bkg_CAT_norm`.
The mass hypothesis is set with `-m`, e.g. `text2workspace.py card.txt -m 300`.

`scripts/make_datacards.py` (step 6 of `run_all.sh`) writes these cards for all categories
(`datacards/datacard_CAT.txt`, with the workspace path relative to the card), combines them with
`combineCards.py` keeping the category names as bin names (`datacard_combined.txt`), and runs
`text2workspace.py` (`datacard_combined.root`). The combined workspace is checked against the source
workspace: expected yields (signal at every mass, background) and normalised shapes (every
background function, and the signal at every mass) at every bin centre. The signal process has the same name in all
categories, so the signal strength `r` is common to all of them; the background parameters,
yields and indices are separate per category (uncorrelated). The only constrained nuisance
parameters are those of the trigger turn-on, if any (separate per category). `datacards.json`
lists the names used by the later steps (categories, index parameters and their functions,
signal masses, `turnon_nuisances`).

Fits with the `RooMultiPdf` use the options recommended for discrete profiling
(`dijetfit/combine.py`, `DISCRETE_PROFILING_OPTIONS`):
`--cminDefaultMinimizerStrategy 0 --X-rtd MINIMIZER_freezeDisassociatedParams
--X-rtd MINIMIZER_multiMin_hideConstants --X-rtd MINIMIZER_multiMin_maskConstraints
--X-rtd MINIMIZER_multiMin_maskChannels=2`. Uncertainties on `r` need `--robustFit 1`: the
default Hesse/Minos errors are wrong with the envelope (the index changes during the error scan).

## Expected limits (step 7)

`scripts/expected_limits.py` runs `combine -M AsymptoticLimits --run blind` on
`datacard_combined.root` with the options above, one job per mass (`-m`), and writes
`limits/limits.json`: `masses`, `quantiles` (`"0.025"`, `"0.16"`, `"0.5"`, `"0.84"`, `"0.975"`),
`limits` (per mass: `expected` = {quantile: upper limit on r}, Combine's exit code `rc`, `log`),
`failed_masses`, and the inputs used (`datacards`, `workspace`, `categories`, `fit_range`, `method`,
`options`). The limits are on r, i.e. on the cross section in units of 1 nb.
