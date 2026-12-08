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
                          "LIMIT_STEP", "FORMATS", "TURNON_DATA", "TURNON_TAG", "TURNON_XMIN",
                          "TURNON_XMAX")}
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
    for v in ("LUMI", "XMIN", "XMAX", "SCAN_MAX", "SCAN_STEP", "LIMIT_STEP", "TURNON_XMIN", "TURNON_XMAX"):
        assert v in documented, v
        assert float(cfg[v]) == float(documented[v]), (v, cfg[v], documented[v])
    assert cfg["MIN_DISTANCE"] == "10" and cfg["SCAN_MAX_UNBINNED"] == "190"
    assert cfg["SIGNAL_LABEL"] == "signal"
    assert cfg["TURNON_DATA"] == "" and cfg["TURNON_TAG"] == "PassFilterDijetEt30"  # no turn-on by default
    assert print_config(SIGNAL_LABEL="RS graviton")["SIGNAL_LABEL"] == "RS graviton"
    assert print_config(XMIN="172", EXCLUDE="")["XMIN"] == "172"
    assert print_config(EXCLUDE="")["EXCLUDE"] == ""  # EXCLUDE="" excludes nothing


def test_run_all_passes_its_settings_and_logs_stderr():
    """Every step's log gets stdout and stderr (warnings and errors), and the fit-range settings
    of run_all.sh reach the scripts (no hidden defaults in the scripts)."""
    text = RUN_ALL.read_text()
    tees = [line for line in text.splitlines() if "| tee" in line]
    assert len(tees) == 8 and all("2>&1 | tee" in line for line in tees), tees
    for opt, var in (("--turnon-data", "TURNON_DATA"), ("--turnon-tag", "TURNON_TAG"),
                     ("--signal-label", "SIGNAL_LABEL"), ("--scan-step", "SCAN_STEP"), ("--min-distance", "MIN_DISTANCE"),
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

    def fit(ROOT, name, h, cat, turnon=None):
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

    def fit(ROOT, name, h, cat, turnon=None):
        raise KeyError("p3")

    monkeypatch.setattr(FB.B, "fit_function", fit)
    with pytest.raises(KeyError):
        FB.fit_category(None, None, "c", 150, 600, 1, ["dijet3"],
                        dict(pvalue_threshold=0.05, ftest_threshold=0.05))


def script_options(text):
    """{script name: set of --options} of the python3 commands in a shell text (continuation lines
    joined)."""
    text = re.sub(r"\\\n", " ", text)
    opt = re.compile(r"(?<![\w-])(--[a-z][a-z0-9-]*)")
    # options collected in bash arrays (NAME=(--opt ...)) and passed as ${NAME[@]...}
    arrays = {}
    for name, body in re.findall(r"(\w+)=\((.*?)\)", text):
        arrays.setdefault(name, set()).update(opt.findall(body))
    out = {}
    for line in text.splitlines():
        m = re.search(r"python3\s+\S*?scripts/(\w+\.py)(.*)", line)
        if m:
            o = out.setdefault(m.group(1), set())
            o.update(opt.findall(m.group(2)))
            for name in re.findall(r"\$\{(\w+)\[@\]", m.group(2)):
                o.update(arrays.get(name, ()))
    return out


def test_manual_instructions_match_the_scripts():
    """docs/REPRODUCE.md gives the commands of run_all.sh (steps 1-7) and of the bias test of
    studies/run_case.sh (step 8) with the same scripts and options."""
    doc = (REPO / "docs" / "REPRODUCE.md").read_text()
    manual = script_options("\n".join(re.findall(r"```bash\n(.*?)```", doc, re.S)))
    auto = script_options((REPO / "run_all.sh").read_text())
    auto.update(script_options((REPO / "studies" / "run_case.sh").read_text()))
    assert set(manual) == set(auto), (sorted(manual), sorted(auto))
    for name, opts in auto.items():
        assert manual[name] == opts, (name, sorted(manual[name] ^ opts))
    # every setting of run_all.sh appears in the instructions
    for v in print_config():
        assert v in doc, v
