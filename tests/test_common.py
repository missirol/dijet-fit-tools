"""Unit tests for dijetfit.common: category selection, labels, file-name parsing, message counting."""
import pytest

from dijetfit.common import (category_labels, count_messages, mass_from_filename, masses_inside,
                             select_categories)

NAMES = ["Jet_dY0p0to0p5_mass", "Jet_dY0p5to1p0_mass", "Jet_dY0p0to1p0_mass", "Jet_dY0p0to0p5_pt",
         "eventsProcessed"]


def test_select_with_capture_group_and_exclude():
    cats, used = select_categories(NAMES, [r"(Jet_dY\d+p\d+to\d+p\d+)_mass"], [r"Jet_dY0p0to1p0_mass"])
    assert cats == {"Jet_dY0p0to0p5": "Jet_dY0p0to0p5_mass", "Jet_dY0p5to1p0": "Jet_dY0p5to1p0_mass"}
    assert used == {r"(Jet_dY\d+p\d+to\d+p\d+)_mass": 2}


def test_select_without_group_uses_full_name_and_whole_match():
    cats, _ = select_categories(NAMES, [r"Jet_dY0p0to0p5_.*"])
    assert cats == {"Jet_dY0p0to0p5_mass": "Jet_dY0p0to0p5_mass", "Jet_dY0p0to0p5_pt": "Jet_dY0p0to0p5_pt"}
    # a partial match is not enough
    cats, used = select_categories(NAMES, [r"Jet_dY0p0"])
    assert cats == {} and used == {r"Jet_dY0p0": 0}


def test_select_several_patterns_and_unused_pattern():
    cats, used = select_categories(NAMES, [r"(Jet_dY0p0to0p5)_mass", r"(Jet_dY0p5to1p0)_mass", "nomatch"])
    assert sorted(cats) == ["Jet_dY0p0to0p5", "Jet_dY0p5to1p0"]
    assert used["nomatch"] == 0


def test_select_duplicate_category_names_is_an_error():
    with pytest.raises(ValueError):
        select_categories(NAMES, [r"(Jet_dY0p0to0p5)_.*"])


def test_category_labels_strip_common_prefix_at_word_boundary():
    lab = category_labels(["Ana_Sel_dY0p0to0p5", "Ana_Sel_dY0p5to1p0"])
    assert lab == {"Ana_Sel_dY0p0to0p5": "dY0p0to0p5", "Ana_Sel_dY0p5to1p0": "dY0p5to1p0"}
    assert category_labels(["only_one"]) == {"only_one": "only_one"}


def test_mass_from_filename():
    assert mass_from_filename("/a/b/SIGNAL_M500_v1.root") == 500
    assert mass_from_filename("/a/b/SIGNAL_M_450_v1.root") == 450
    assert mass_from_filename("x-ZprimeQQ_M1250_synthetic.root") == 1250
    assert mass_from_filename("data.root") is None
    # several mass-like parts: accepted if they agree, refused (None) if they differ
    assert mass_from_filename("SIGNAL_M_300_M300_v1.root") == 300
    assert mass_from_filename("Run3_M2_SIGNAL_M_300_v1.root") is None
    assert mass_from_filename("SIGNAL_M300.root") is None  # no '_' after the mass


def test_count_messages():
    text = "\n".join([
        "[#0] ERROR:Minimization -- RooMinimizer::calculateHessErrors() Error when calculating Hessian",
        "[#1] WARNING:InputArguments -- something",
        "Warning in <TCanvas::Constructor>: Deleting canvas with same name",
        "Error in <TFormula::Eval>: bad",
        "[#1] INFO:Fitting -- RooAddition::defaultErrorLevel(...) using its error level",
        "plain line with errors and warnings in lower case",
    ])
    assert count_messages(text) == (2, 2)


def test_masses_inside_drop_both_edges():
    """Signal masses at least min_distance inside both edges are kept (the 200 GeV point is
    dropped when the lower edge goes above 190 GeV)."""
    masses = [200, 250, 300, 500, 590]
    assert masses_inside(masses, 150, 600, 10) == [200, 250, 300, 500, 590]
    assert masses_inside(masses, 190, 600, 10) == [200, 250, 300, 500, 590]  # 200 = 190 + 10: kept
    assert masses_inside(masses, 195, 600, 10) == [250, 300, 500, 590]
    assert masses_inside(masses, 150, 595, 10) == [200, 250, 300, 500]
    assert masses_inside(masses, 150, 600, 60) == [250, 300, 500]


def test_signal_label_from_the_inputs_file(ROOT, tmp_path):
    """The signal description stored by prepare_inputs.py; the default for files without it."""
    from dijetfit.common import SIGNAL_LABEL, signal_label
    f = ROOT.TFile.Open(str(tmp_path / "a.root"), "RECREATE")
    assert signal_label(f) == SIGNAL_LABEL
    ROOT.TNamed("signal_label", "RS graviton").Write()
    assert signal_label(f) == "RS graviton"
    f.Close()
