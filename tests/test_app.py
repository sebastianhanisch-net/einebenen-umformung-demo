"""End-to-end-Test über Streamlits AppTest: Standardlauf, jeder Preset-Button, jeder Regler (Seitenleiste und Experimente) an seinen Grenzen und in jeder Auswahl,
jede Ansicht rendert. Geprüft wird, dass kein Python-Fehler auftritt (auch kein `StreamlitDuplicateElementId` bei gleich aussehenden Diagrammen) und dass die Verdikt-Texte
zur Einstellung passen. AppTest löst keine Mausklicks im Browser aus (Plotly-Diagramme: nicht mit echtem Klick getestet)."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import eum_constants as C

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))
REGLER = ("radio", "select_slider", "number_input", "selectbox")


def _fresh() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _texte(at) -> str:
    return " ".join(str(e.value) for kind in (at.success, at.warning, at.error, at.info, at.markdown) for e in kind)


def test_app_laedt_ohne_fehler_mit_standardwerten():
    at = _fresh()
    assert at.title and "Big-M" in at.title[0].value
    assert [c.key for c in at.get("plotly_chart")] == ["main_chart", "e1_chart", "e2_chart", "e3_chart"]  # Standardfamilie ohne Netzgrafik


def test_standardlauf_zeigt_das_verdikt_der_hauptansicht():
    at = _fresh()
    # Standard: M^P = M^D = 10, Kosten ×1: Zwei Wege liefert das richtige Optimum 26
    assert any("26" in e.value and "Das MIP meldet" in e.value for e in at.success)
    assert at.metric[0].value == "26"


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_laeuft_und_aendert_die_hauptansicht(name):
    at = _fresh()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, (name, [str(e) for e in at.exception])
    p = C.PRESETS[name]
    assert at.sidebar.radio(key="skala_radio").value == p.get("skala", C.DEFAULT_SKALA)
    assert at.sidebar.select_slider(key="mp_select").value == p.get("mp", C.DEFAULT_MP)
    assert at.sidebar.select_slider(key="md_select").value == p.get("md", C.DEFAULT_MD)


def test_presets_zeigen_die_erwarteten_klassen_der_hauptansicht():
    erwartet = {  # Zwei Wege: Wahrheit 26 (×1); Klassen aus der Handrechnung (tests/test_algorithm.py)
        "Zwei Wege, M passt": "richtig",
        "M zu klein: abgeschnitten": "abgeschnitten",
        "M zu klein: unzulässig": "unzulässig",
    }
    for name, klasse in erwartet.items():
        at = _fresh()
        at.sidebar.button(key=f"preset_{name}").click().run()
        assert at.metric[2].value == klasse, (name, at.metric[2].value)


@pytest.mark.parametrize("key", ["skala_radio", "mp_select", "md_select"])
def test_jede_auswahl_der_hauptansicht_laeuft(key):
    at = _fresh()
    for wert in C.SKALEN if key == "skala_radio" else C.M_OPTIONS:
        w = at.sidebar.radio(key=key) if key == "skala_radio" else at.sidebar.select_slider(key=key)
        w.set_value(wert).run()
        assert not at.exception, (key, wert, [str(e) for e in at.exception])


@pytest.mark.parametrize("key,wert", [("inst_input", 1), ("inst_input", 300), ("netz_input", 1), ("netz_input", 60)])
def test_instanzen_an_den_grenzen(key, wert):
    at = _fresh()
    at.sidebar.number_input(key=key).set_value(wert).run()
    assert not at.exception, (key, wert, [str(e) for e in at.exception])


def test_zufallsknopf_aendert_die_instanzen_ohne_fehler():
    at = _fresh()
    knopf = [b for b in at.sidebar.button if "Neue Instanzen" in b.label][0]
    knopf.click().run()
    assert not at.exception
    assert 1 <= at.sidebar.number_input(key="inst_input").value <= 300
    assert 1 <= at.sidebar.number_input(key="netz_input").value <= 60


@pytest.mark.parametrize("fam", list(C.FAMILIEN))
def test_experiment_1_jede_familie_an_den_rasterenden(fam):
    at = _fresh()
    at.radio(key="e1_fam").set_value(fam).run()
    for M in (C.M_RASTER[0], C.M_RASTER[len(C.M_RASTER) // 2], C.M_RASTER[-1]):
        at.select_slider(key="e1_M").set_value(M).run()
        assert not at.exception, (fam, M, [str(e) for e in at.exception])


def test_experiment_1_netz_zeigt_eine_instanz_mit_grafik():
    at = _fresh()
    at.radio(key="e1_fam").set_value("netz").run()
    at.sidebar.number_input(key="netz_input").set_value(60).run()
    assert not at.exception
    assert any("Gitternetz-Instanz Nr. 60" in m.value for m in at.markdown)


@pytest.mark.parametrize("scale", C.SKALEN)
@pytest.mark.parametrize("rule", list(C.REGELN))
def test_experiment_2_jede_regel_und_skala(scale, rule):
    at = _fresh()
    at.radio(key="e2_scale").set_value(scale)
    at.selectbox(key="e2_rule").set_value(rule).run()
    assert not at.exception
    assert any(C.REGEL_NAMEN[rule] in e.value for e in list(at.success) + list(at.warning))


def test_experiment_3_jede_stufe_und_live_zeile():
    at = _fresh()
    for M in [m for m in C.M_RASTER if m >= 1e4]:
        at.select_slider(key="e3_M").set_value(M).run()
        assert not at.exception, (M, [str(e) for e in at.exception])
        assert any("Live: Zwei Wege" in m.value for m in at.markdown)


def test_experiment_4_pineda_morales_jede_stufe():
    at = _fresh()
    ergebnis = {}
    for md in (10, 25, 50, 99, 100, 200, 1000):
        at.select_slider(key="pm_md").set_value(md).run()
        assert not at.exception
        ergebnis[md] = [e.value for e in list(at.success) + list(at.warning) if e.value.startswith("Pineda/Morales mit")]
    assert "meldet 1" in ergebnis[50][0] and "Status 0" in ergebnis[50][0]
    assert "102" in ergebnis[100][0] and "Wahrheit" in ergebnis[100][0]


def test_hauptansicht_bei_skala_100_und_m_300_ist_richtig_und_bei_10_unzulaessig():
    at = _fresh()
    at.sidebar.button(key="preset_Skala ×100, M passend").click().run()
    assert at.metric[2].value == "richtig"
    at.sidebar.button(key="preset_Skala ×100, M = 10").click().run()
    assert at.metric[2].value == "unzulässig"


def test_riesiges_m_ist_plattformabhaengig_nur_als_band_geprueft():
    """Preset „Riesiges M (10^9)“: unter Windows meldet HiGHS 14 (zu gut), andere Plattformen können 26 melden; geprüft wird nur, dass es eine der beiden Klassen ist."""
    at = _fresh()
    at.sidebar.button(key="preset_Riesiges M (10^9)").click().run()
    assert at.metric[2].value in ("richtig", "zu gut")
