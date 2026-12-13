"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, Einrasten der Permalink-Werte."""

import pytest

import eum_constants as C
import eum_evaluation as ev
import eum_presets as P


def test_jedes_preset_hat_hilfetext_und_alle_schluessel():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_werte_sind_gueltige_optionen():
    for name, p in C.PRESETS.items():
        assert p["skala"] in C.SKALEN, name
        assert p["mp"] in C.M_OPTIONS and p["md"] in C.M_OPTIONS, name
        assert C.INST_MIN <= p["inst"] <= C.INST_MAX and C.NETZ_MIN <= p["netz"] <= C.NETZ_MAX, name


def test_standard_preset_ist_die_standardeinstellung():
    p = C.PRESETS["Zwei Wege, M passt"]
    assert ev.Settings(p["skala"], p["mp"], p["md"], p["inst"], p["netz"]) == ev.Settings()
    assert next(iter(C.PRESETS)) == "Zwei Wege, M passt"


def test_setting_specs_decken_jeden_preset_schluessel_ab():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_permalinkwerte_werden_eingerastet_oder_begrenzt(state_key):
    spec = P.SETTING_SPECS[state_key]
    if spec.options:
        assert P.snap(spec, 1e30) == max(spec.options)
        assert P.snap(spec, 1e-30) == min(spec.options)
        for o in spec.options:
            assert P.snap(spec, o) == o
    else:
        assert P.snap(spec, spec.hi + 5) == spec.hi and P.snap(spec, spec.lo - 5) == spec.lo


def test_einrasten_nimmt_die_naechste_option_nach_dem_logarithmus():
    spec = P.SETTING_SPECS["mp_select"]
    assert P.snap(spec, 9) == 10 and P.snap(spec, 11) == 10 and P.snap(spec, 2.4) == 2 and P.snap(spec, 2.6) == 2.9


def test_jedes_preset_der_zwei_wege_hat_die_im_hilfetext_genannte_klasse():
    """Die Hilfetexte nennen eine Klasse je Preset; die Rechnung muss sie bestätigen (Plattformfall „Riesiges M“ nur als Band)."""
    erwartet = {
        "Zwei Wege, M passt": {"r"},
        "M groß, ohne Effekt (1000)": {"r"},
        "M zu klein: abgeschnitten": {"a"},
        "M zu klein: unzulässig": {"u"},
        "Skala ×100, M = 10": {"u"},
        "Skala ×100, M passend": {"r"},
        "Riesiges M (10^9)": {"g", "r"},
    }
    for name, p in C.PRESETS.items():
        a = ev.analyse_main(ev.Settings(p["skala"], p["mp"], p["md"]))
        assert a.code in erwartet[name], (name, a.code)
