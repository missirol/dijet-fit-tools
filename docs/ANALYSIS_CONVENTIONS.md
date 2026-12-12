# Analysis conventions

Decisions agreed for this analysis. The code implements them; change them only together with the
code, the tests and this file. How the workflow implements them is described in
[README.md](../README.md); the format of the final outputs in [OUTPUT_FORMAT.md](OUTPUT_FORMAT.md).

## Inputs and categories

- An **analysis case** is a set of input files (data and signal ROOT files) plus a choice of
  categories. Each category is an m_jj histogram; the categories of a case are exclusive data
  sets and are fitted independently.
- Categories are selected by regular expressions given to `prepare_inputs.py` (`--categories`,
  `--exclude`). No category names are hard-coded in the scripts; the default selection lives in
  `run_all.sh` only (currently the 11 |Δy| slices `L1SCaloJet_Std_Mjj150dPhi1p0dY<A>to<B>`, without
  the inclusive slice). Other categorisations are run by overriding `CATEGORIES`/`EXCLUDE` (see
  `studies/cases/`).
- Signal normalised to σ = 1 nb: × luminosity (nb⁻¹, default 680000 in `run_all.sh`) / integral of
  `eventsProcessed`.
- Yields always refer to the fit range.
- The settings of an analysis case (luminosity, signal label, fit range and its scan, minimal
  distance of the signal masses from the edges, trigger turn-on, mass grid of the limits, and
  the settings of the bias test) have their defaults in one place only: `run_all.sh` (steps 1–7)
  and `studies/run_case.sh` (bias test). The scripts have no defaults for them and require them
  on the command line, so that a value cannot differ silently between a script and the workflow.

## Fit range

- One fit range for all categories of a case, default 150–600 GeV. The range must stay
  configurable: no fit-range numbers in the scripts (defaults only in `run_all.sh`).
- If background fits fail, the lower edge is raised in 5 GeV steps, at most up to 200 GeV
  (`SCAN_MAX` in `run_all.sh`).
- The data must be filled from the lower edge up: the lower edge cannot be below a cut on m_jj
  applied to the input histograms (`fit_background.py` refuses it).
- Signal mass points closer than 10 GeV to either edge are dropped (M200 is dropped if the lower
  edge goes above 190 GeV).
- Rebinning is switched off (the workspace only supports 1 GeV bins); it stays available for
  studies (`--rebin-factors`), per category and logged.

## Background model

- A background fit is acceptable only with p > 5%, fit status 0, covariance quality 3 and no
  parameter at a limit. A minimisation that ends with status ≠ 0 is repeated from where it
  stopped, up to 3 times; the last repetition counts. RooFit warnings do not by themselves fail a fit; there is no cut on pulls.
- Families: those of the analysis note's background table (dijet, moddijet, ua2, modexp,
  polypow, polyext). ua23 (not in the note) is the lowest order of the ua2 family, i.e. part of
  its F-test sequence (orders 3–6), not a family of its own.
- Per family (its orders), standard F-tests (5%) from the lowest acceptable order give the
  highest order. Default function = the family maximum with the largest p-value. Up to 5
  alternates (RooMultiPdf: up to 6 functions), so that every family with an acceptable function
  is represented: first the highest orders of the other families, ranked by p-value, then the
  other acceptable orders up to their family maximum, ranked by p-value.

## Trigger turn-on (online filter)

Applies to the categories of cases where an online filter based on other objects than those of
the analysis sculpts the m_jj spectrum (so far: L1S CaloJets, filter on standard L1T jets,
`PassFilterDijetEt30`); not to the L1T-jet cases. Switched on with `TURNON_DATA` in `run_all.sh`.

- Per category (signal region), the efficiency of the filter is numerator / denominator: the
  denominator is the category's m_jj histogram of the trigger-efficiency file, the numerator the
  histogram of the same name with the filter tag (`TURNON_TAG`) added.
- The efficiency is fitted with the same function for every category of a case:
  plateau × ½(1 + erf((m − μ)/σ)), binomial maximum likelihood, in a configurable range
  (defaults in `run_all.sh`: 130–500 GeV, starting at or below the lower edge of the background
  fit range; above its upper edge the turn-on is extrapolated, on its plateau: a warning, not a
  failure, if its shape there is more than 10⁻³ below the plateau). The erf is
  parametrised as Φ(a + b (m − m0)/scale) (Φ the normal cumulative distribution, m0 a reference
  mass, scale the half-width of the range): the same curve, but well-conditioned when only the
  tail of the turn-on is in the range (μ and σ, derived from a and b, are reported). A turn-on fit
  is acceptable if it converged (status 0) with a positive-definite covariance (status 3), the
  plateau inside (0, 1) and b > 0 (a rising turn-on); its p-value is reported, not cut on. A
  failed turn-on fit fails the analysis case.
- Background model = turn-on × original background function (any of the families); the plateau
  is absorbed by the background yield. In the background fits outside Combine (F-tests, function
  selection, the fit-range scan), the turn-on parameters are fixed to the values of the
  efficiency fit.
- In the datacards, the turn-on parameters (a, b) get Gaussian nuisance parameters sized by the
  efficiency-fit uncertainties: two unit-Gaussian nuisances per category, along the eigenvectors
  of the covariance of (a, b) (plateau profiled; m0 is chosen where a and b are uncorrelated). Every category is
  independent: no correlation of the turn-on parameters across categories.
- The signal model is **not** multiplied by the turn-on: the trigger selection is applied to the
  simulated events, so the signal templates already include it. A data/MC correction for a
  different trigger efficiency in simulation and data is neglected for now (none is applied to
  the simulated events). The background, on the other hand, is measured in data after the
  trigger decision, so its model is the turn-on times a smoothly falling spectrum.
- Bias-test toys are generated with the turn-on nuisances at their nominal values (Combine
  `--toysNoSystematics`); in the fits of the toys they float within their constraints.

## Signal model

- Signal fits: weighted templates with SumW2 errors by default; the MC-counts approach
  (`--weights counts`) stays available as an option.
- A signal fit fails if status ≠ 0, covariance quality ≠ 3, or a floating parameter ends at its
  limit (tail parameters that the procedure deliberately fixes do not count). Signal
  p-values are a quality figure, not a cut. A minimisation that ends with status ≠ 0 is repeated
  from where it stopped, up to 2 times; the last repetition counts.
- Ranges of the core parameters: the working ranges of the mean and σ come from estimates on
  the template (peak ± 3 σ_start, 0.2–3 σ_start). If the mean or σ ends at a bound of its working
  range, that bound is widened (σ × 2 or ÷ 2, the mean by 3 σ_start) and the fit repeated from
  the start, up to 3 times, but never beyond the physical limits 0.6–1.4 M (mean) and
  0.02–0.4 M (σ); a fit that ends at a physical limit fails. The initial working ranges are not
  clipped to the physical limits, so that a fit that does not reach a bound is unchanged.
- If the covariance quality is not 3, the tail parameter with the largest relative uncertainty
  above 100% (not determined by the template) is fixed at its value and the fit repeated, one
  parameter at a time, up to 2 times; the fit then counts with the parameter fixed (it is not
  used in the interpolation at that mass). Without such a parameter, the fit fails.
- Signal parameters vs mass: splines by default, polynomials via the command line. Each parameter
  is interpolated only through the mass points where it was floating in the fit (with fewer than
  two such points: through all points), and held constant beyond the outermost points used.

## When an analysis case fails

A case fails if any category has no passing background function at the highest allowed lower
edge, if any signal fit fails in any category, or (with the trigger turn-on) if any turn-on fit
fails. Categories are never dropped: a failing case
needs another categorisation.

## Statistical tests (CMS Combine)

- One datacard per category; data, background model and signal are all taken from the workspace.
- All statistical tests use the combination of all categories of the case: background
  parameters, yields, function indices and turn-on nuisances uncorrelated across categories;
  only the signal strength of a given signal is common to all of them.
- Expected limits: 95% CL upper limits on r, asymptotic CLs, blind (Asimov data of the
  background-only hypothesis), discrete profiling of the background function.
- Bias tests: toys with injected signal strengths per signal mass, generated from the default
  function of every category, fitted with background + signal, both with the envelope (discrete
  profiling) and with the generating function fixed. bias = (⟨r⟩ − μ) / std(r); |bias| > 0.5 is
  shown in the plots and reported with a warning, but does not fail a bias test.

## Plots

Every fit has a plot with a pull sub-pad, pull = (data − fit) / data error.
