"""Unit tests of the workflow drivers and of failure handling in the scripts (no fits)."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from dijetfit import combine as C

REPO = Path(__file__).resolve().parents[1]
RUN_ALL = REPO / "run_all.sh"


def print_config(**env):
    clean = {k: v for k, v in os.environ.items()
             if k not in ("LUMI", "SIGNAL_LABEL", "XMIN", "XMAX", "SCAN_MAX", "SCAN_STEP", "MIN_DISTANCE",
                          "REBIN_FACTORS", "SCAN_MAX_UNBINNED", "CATEGORIES", "EXCLUDE",
                          "LIMIT_STEP", "FORMATS")}
    p = subprocess.run([str(RUN_ALL), "--print-config"], env=dict(clean, **env),
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return dict(line.split("=", 1) for line in p.stdout.splitlines())


def defaults_in_header():
    """The defaults documented in the header comment of run_all.sh, e.g. '(default: 150'."""
    out = {}
    for line in RUN_ALL.read_text().splitlines():
        m = re.match(r"#\s+([A-Z_]+)\s.*\(default: ([0-9.]+)[;)]", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def test_run_all_prints_its_configuration():
    """--print-config gives the settings with the defaults of run_all.sh (those documented in its
    header) and the values of the environment; run_case.sh records it with every case."""
    cfg = print_config()
    documented = defaults_in_header()
    for v in ("LUMI", "XMIN", "XMAX", "SCAN_MAX", "SCAN_STEP", "LIMIT_STEP"):
        assert v in documented, v
        assert float(cfg[v]) == float(documented[v]), (v, cfg[v], documented[v])
    assert cfg["MIN_DISTANCE"] == "10" and cfg["SCAN_MAX_UNBINNED"] == "190"
    assert cfg["SIGNAL_LABEL"] == "signal"
    assert print_config(SIGNAL_LABEL="RS graviton")["SIGNAL_LABEL"] == "RS graviton"
    assert print_config(XMIN="172", EXCLUDE="")["XMIN"] == "172"
    assert print_config(EXCLUDE="")["EXCLUDE"] == ""  # EXCLUDE="" excludes nothing


def test_run_all_passes_its_settings_and_logs_stderr():
    """Every step's log gets stdout and stderr (warnings and errors), and the fit-range settings
    of run_all.sh reach the scripts (no hidden defaults in the scripts)."""
    text = RUN_ALL.read_text()
    tees = [line for line in text.splitlines() if "| tee" in line]
    assert len(tees) == 7 and all("2>&1 | tee" in line for line in tees), tees
    for opt, var in (("--signal-label", "SIGNAL_LABEL"), ("--scan-step", "SCAN_STEP"), ("--min-distance", "MIN_DISTANCE"),
                     ("--scan-max", "SCAN_MAX"), ("--step", "LIMIT_STEP"), ("--lumi", "LUMI")):
        assert f'{opt} "${var}"' in text, opt


def test_datacard_takes_the_background_pdf_from_its_process_name():
    """The shapes lines name the workspace pdfs <process>_<category> for every process."""
    text = C.datacard_text("catA", "ws.root", signal="sig", bkg="background", data="obs")
    shapes = [line.split() for line in text.splitlines() if line.startswith("shapes")]
    assert [s[1] for s in shapes] == ["sig", "background", "obs"]
    assert [s[4] for s in shapes] == ["w:sig_catA", "w:background_catA", "w:obs_catA"]
    default = C.datacard_text("catA", "ws.root")
    assert f"w:{C.BKG_PROCESS}_catA" in default


class _Hist:
    def GetNbinsX(self):
        return 450


@pytest.fixture
def fit_background(monkeypatch):
    sys.path.insert(0, str(REPO / "scripts"))
    import fit_background as FB
    monkeypatch.setattr(FB, "window_hist", lambda *a, **kw: _Hist())
    return FB


def test_numerical_failure_of_a_fit_fails_that_function(fit_background, monkeypatch):
    """A numerical failure (e.g. no valid starting point) fails only that function."""
    FB = fit_background

    def fit(ROOT, name, h, cat):
        raise RuntimeError(f"{name}: no valid starting point")

    monkeypatch.setattr(FB.B, "fit_function", fit)
    _, fits, passing = FB.fit_category(None, None, "c", 150, 600, 1, ["dijet3", "dijet4"],
                                       dict(pvalue_threshold=0.05, ftest_threshold=0.05))
    assert passing == [] and [f["status"] for f in fits] == [-1, -1]
    assert all("no valid starting point" in f["exception"] for f in fits)


def test_code_error_in_a_fit_stops_the_run(fit_background, monkeypatch):
    """An error in the code (e.g. a KeyError) is not turned into a failed fit, which would silently
    remove a function from every envelope."""
    FB = fit_background

    def fit(ROOT, name, h, cat):
        raise KeyError("p3")

    monkeypatch.setattr(FB.B, "fit_function", fit)
    with pytest.raises(KeyError):
        FB.fit_category(None, None, "c", 150, 600, 1, ["dijet3"],
                        dict(pvalue_threshold=0.05, ftest_threshold=0.05))
