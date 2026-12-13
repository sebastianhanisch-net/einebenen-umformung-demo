"""Verdikte an von Hand gesetzten Werten: jede Zahl im Text und jede Art (success/warning/error/info) hat hier ihre Aussage.

Die Verdikte der Experimente lesen eine Messreihe; geprüft wird deshalb an kleinen, von Hand gebauten Messreihen (Struktur wie `eum_frozen.json`), nicht an der echten Datei.
Die Zahlen der echten Datei stehen in `test_claims.py`."""

import eum_constants as C
import eum_evaluation as ev


def _fro(lp1="rrru", lp100="uuuu", netz_codes=None, retry="----"):
    """Kleine Messreihe: je Schlüssel dieselbe Kennbuchstabenfolge (4 Instanzen); `netz_codes` je Instanz."""
    keys = [str(int(M)) for M in C.M_RASTER] + list(C.REGELN)
    netz_codes = netz_codes or ["r", "r", "g"]
    return {
        "lp1A": {"codes": {k: lp1 for k in keys}, "retry": {k: retry for k in keys}},
        "lp1B": {"codes": {k: lp1 for k in keys}, "retry": {k: retry for k in keys}},
        "lp100A": {"codes": {k: lp100 for k in keys}, "retry": {k: retry for k in keys}},
        "lp100B": {"codes": {k: lp100 for k in keys}, "retry": {k: retry for k in keys}},
        "netz": {"n": len(netz_codes), "instanzen": [{"codes": {k: c for k in keys}, "retry": {}, "opt": 1.0, "pes": 1.0} for c in netz_codes]},
    }


def test_klassenzaehlung_ordnet_buchstaben_den_klassen_zu():
    c = ev.class_counts("rruagk4t")
    assert (c["richtig"], c["unzulaessig"], c["abgeschnitten"], c["zu_gut"], c["zu_gut_klar"], c["status4"], c["zeitlimit"], c["n"]) == (2, 1, 1, 2, 1, 1, 1, 8)


def test_verdikt_welches_m_nennt_zaehler_und_art():
    kind, text = ev.verdict_welches_m(_fro("rrua"), "lp1", 10)
    assert kind == "warning"
    assert "2 von 4 richtig (1 unzulässig, 1 abgeschnitten, 0 zu gut, 0 Status 4" in text and "Satz B" in text
    kind, text = ev.verdict_welches_m(_fro("rrrr"), "lp1", 100)
    assert kind == "success" and "4 von 4 richtig" in text
    kind, text = ev.verdict_welches_m(_fro("rrgg"), "lp1", 10**7)
    assert kind == "error" and "2 zu gut" in text


def test_verdikt_welches_m_netz_hat_keinen_satz_b():
    kind, text = ev.verdict_welches_m(_fro(), "netz", 10)
    assert kind == "error" and "2 von 3 richtig" in text and "Satz B" not in text and "Gitternetz, 60 Instanzen" in text


def test_verdikt_regel_schwelle_95_prozent_ist_einschliesslich():
    zwanzig_richtig = "r" * 19 + "u"  # 95 %
    assert ev.verdict_regel(_fro(zwanzig_richtig, zwanzig_richtig), 1, "sicher")[0] == "success"
    achtzehn = "r" * 18 + "uu"  # 90 %
    assert ev.verdict_regel(_fro(achtzehn, achtzehn), 1, "sicher")[0] == "warning"


def test_verdikt_regel_nimmt_den_schlechteren_der_beiden_skalen():
    kind, text = ev.verdict_regel(_fro("rrrr", "uuuu"), 1, "regel_max_b")
    assert kind == "warning" and "bei Kosten ×1 4 von 4 richtig" in text and "bei ×100 0 von 4" in text
    kind, text = ev.verdict_regel(_fro("rrrr", "uuuu"), 100, "regel_max_b")
    assert "bei Kosten ×100 0 von 4 richtig" in text and "bei ×1 4 von 4" in text


def test_verdikt_falle_zaehlt_zu_gut_je_familie_und_nennt_einsatz():
    fro = _fro("rrgg", "rrrr")
    kind, text = ev.verdict_falle(fro, 10**7)
    assert kind == "error"
    assert "2 von 4 Läufen bei Kosten ×1 (Satz B: 2), 0 von 4 bei ×100 (Satz B: 0), 1 von 3 im Gitternetz" in text
    assert "×1 ab M = 5" in text and "×100 kein Fall im Raster" in text
    kind, _ = ev.verdict_falle(_fro("rrrr", "rrrr", ["r", "r"]), 10**7)
    assert kind == "info"


def test_verdikt_sicher_nennt_beide_skalen_und_wiederholung():
    fro = _fro("rrr4", "rrrr", retry="---r")
    kind, text = ev.verdict_sicher(fro)
    assert kind == "success"
    assert "bei Kosten ×1 3 von 4 richtig, bei ×100 4 von 4" in text and "Status 4: 1 und 0" in text and "richtig: 1 und 0" in text


def test_verdikt_muster_nennt_aufrufe_und_netzgroesse():
    fro = {"muster": {"n": 5, "richtig": 5, "aufrufe_je_instanz": [128], "zulaessige_muster": [4, 6, 5, 5, 5]}}
    kind, text = ev.verdict_muster(fro)
    assert kind == "success" and "5 von 5 Instanzen richtig" in text and "128 Löser-Aufrufen" in text and "im Mittel 5 zulässige" in text
    assert "2^25 = 33 554 432" in text
    fro["muster"]["richtig"] = 4
    assert ev.verdict_muster(fro)[0] == "warning"


def test_verdikt_pineda_morales_je_zweig():
    assert ev.verdict_pm(25, 200, 1.0)[0] == "warning" and "meldet 1 mit Status 0" in ev.verdict_pm(25, 200, 1.0)[1]
    kind, text = ev.verdict_pm(100, 200, 102.0)
    assert kind == "success" and "meldet 102" in text
    assert ev.verdict_pm(10, 200, None)[0] == "warning"


def test_verdikt_probieren_bleibt_stehen_oder_findet_die_wahrheit():
    assert ev.verdict_probieren([(25.0, 1.0), (50.0, 1.0)])[0] == "warning"
    kind, text = ev.verdict_probieren([(25.0, 1.0), (50.0, 1.0), (100.0, 102.0)])
    assert kind == "success" and "102" in text and "M^P = 200" in text
    assert "M^P = 200" in ev.verdict_probieren([(25.0, 1.0), (50.0, 1.0)])[1]


def test_zahlenformat_deutsch():
    assert ev.de(26.0) == "26" and ev.de(1.5) == "1,5" and ev.de(None) == "–" and ev.de(0.30000000000000004) == "0,3"
    assert ev.de(14.000000016, 8) == "14"  # acht signifikante Stellen reichen nicht, um die Abweichung zu zeigen; die Klasse „zu gut“ steht daneben
    assert ev.tausend(33554432) == "33 554 432"
