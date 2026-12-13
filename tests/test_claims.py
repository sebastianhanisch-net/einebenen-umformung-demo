"""Jede Zahl im README und in den festen Texten der App steht hier und wird aus der Rechnung bzw. der eingefrorenen Messreihe neu bestimmt.

Aufbau: `BEHAUPTUNGEN` ist eine Liste (Textstück, aus der Messung berechneter Text); der Test prüft (1) dass das Textstück im README steht und (2) dass es mit dem
berechneten Text übereinstimmt. Spalten, die an Plattform und Löser hängen (zu gut, Status 4), stehen mit der Messung als Band: der Test prüft die Datei, nicht die Plattform;
ob dieselbe Zahl auf anderer Plattform entsteht, prüft `tools/eum_make_tables.py --check` (Band)."""

import json
import math
from pathlib import Path

import pytest

import eum_algorithm as A
import eum_constants as C
import eum_evaluation as ev
import eum_scenario as S

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
APP = (ROOT / "app.py").read_text(encoding="utf-8")
FRO = ev.load_frozen()


def z(fam, key, kl, s="A"):
    return ev.counts_for(FRO, fam, str(key), s)[kl]


def paar(fam, key, kl):
    return f"{z(fam, key, kl, 'A')} / {z(fam, key, kl, 'B')}"


def prozent(n, d):
    return f"{100 * n / d:.1f}".replace(".", ",")


def tabellenzeilen() -> list:
    """Textstücke der Befundtabelle, aus der eingefrorenen Messreihe berechnet; jedes muss wörtlich im README stehen."""
    p = paar
    return [
        f"{p('lp1', 10, 'richtig')} richtig; {p('lp1', 10, 'unzulaessig')} unzulässig ({prozent(z('lp1', 10, 'unzulaessig'), 300)} % / {prozent(z('lp1', 10, 'unzulaessig', 'B'), 300)} %), "
        f"{p('lp1', 10, 'abgeschnitten')} abgeschnitten ({prozent(z('lp1', 10, 'abgeschnitten'), 300)} % / {prozent(z('lp1', 10, 'abgeschnitten', 'B'), 300)} %)",
        f"M = 20: {p('lp1', 20, 'richtig')} richtig; M = 40: {p('lp1', 40, 'richtig')}; M = 60 und 100: {p('lp1', 60, 'richtig')}",
        f"M = 10: {p('lp100', 10, 'richtig')} richtig (300 unzulässig); M = 300: {p('lp100', 300, 'richtig')}; M = 1000: {p('lp100', 1000, 'richtig')}; "
        f"M = 3000: {p('lp100', 3000, 'richtig')}; M = 10^5: {p('lp100', 10**5, 'richtig')}",
        f"„zu gut“: erstmals bei M = 10^6 ({p('lp1', 10**6, 'zu_gut')} Läufe), 10^7: {p('lp1', 10**7, 'zu_gut')}, 10^8: {p('lp1', 10**8, 'zu_gut')}, 10^9: {p('lp1', 10**9, 'zu_gut')} von 300",
        f"erstmals bei M = 10^8 ({p('lp100', 10**8, 'zu_gut')}), 10^9: {p('lp100', 10**9, 'zu_gut')}",
        f"Kosten ×1: {p('lp1', 'regel_max_b', 'richtig')} richtig; Kosten ×100: {p('lp100', 'regel_max_b', 'richtig')} richtig ({p('lp100', 'regel_max_b', 'unzulaessig')} unzulässig)",
        f"Kosten ×1: {p('lp1', 'regel_10_max_daten', 'richtig')}; Kosten ×100: {p('lp100', 'regel_10_max_daten', 'richtig')}",
        f"Kosten ×1: {p('lp1', 'sicher', 'richtig')} richtig (1 Status 4), Kosten ×100: {p('lp100', 'sicher', 'richtig')}",
        f"Halbes sicheres M: {p('lp1', 'halb_sicher', 'richtig')} bzw. {p('lp100', 'halb_sicher', 'richtig')} von 300",
    ]


def test_jedes_textstueck_der_befundtabelle_steht_im_readme():
    for text in tabellenzeilen():
        assert text in README, text


def test_status4_kommt_vereinzelt_in_vielen_bereichen_vor():
    betroffen = {k for fam in ("lp1A", "lp1B", "lp100A", "lp100B") for k, c in FRO[fam]["codes"].items() if "4" in c and k.isdigit()}
    assert {"10", "200", "1000", "10000", "100000"} <= {str(int(k)) for k in betroffen}  # Beispiele im README: M = 10, 200, 10^4, 10^5 (Satz A) und 1000 (Satz B)
    assert "Beispiele in Satz A: M = 10, 200, 10^4, 10^5" in README
    for k in ("10", "200", "10000", "100000"):
        assert "4" in FRO["lp1A"]["codes"][k] or "4" in FRO["lp100A"]["codes"][k], k


def test_status4_haeufigkeit_nach_m_und_abgeschnitten_bei_riesigem_m():
    """README (Aussagenprüfung P1): Status 4 bei M = 5, 10^8, 10^9 je 0 von 1200 Läufen, 37 Fälle insgesamt, 28 im Raster; abgeschnitten bei ×1 und 10^8/10^9: 4 von 1200."""
    def je_m(M):
        k = str(int(M))
        return sum(FRO[f]["codes"][k].count("4") for f in ("lp1A", "lp1B", "lp100A", "lp100B")), sum(len(FRO[f]["codes"][k]) for f in ("lp1A", "lp1B", "lp100A", "lp100B"))
    for M in (5, 10**8, 10**9):
        assert je_m(M) == (0, 1200), M
    assert sum(je_m(M)[0] for M in C.M_RASTER) == 28
    assert sum(c.count("4") for f in ("lp1A", "lp1B", "lp100A", "lp100B") for c in FRO[f]["codes"].values()) == 37
    assert sum(1 for M in C.M_RASTER if 10 <= M <= 10**7 and je_m(M)[0] > 0) >= 1 and all(je_m(M)[0] <= 10 for M in C.M_RASTER)
    abg = [(f, k, FRO[f]["codes"][k].count("a")) for f in ("lp1A", "lp1B") for k in ("100000000", "1000000000")]
    assert sum(n for _, _, n in abg) == 4 and sum(len(FRO[f]["codes"][k]) for f in ("lp1A", "lp1B") for k in ("100000000", "1000000000")) == 1200
    assert {(f, k): n for f, k, n in abg} == {("lp1A", "100000000"): 2, ("lp1A", "1000000000"): 0, ("lp1B", "100000000"): 1, ("lp1B", "1000000000"): 1}
    for text in ("nicht bei M = 5 und nicht bei 10^8 und 10^9 (je 0 von 1200 Läufen)", "Mit 37 Fällen insgesamt (28 davon im M-Raster)", "4 von 1200 Läufen (2 Sätze mal 2 M-Werte mal 300 Instanzen)"):
        assert text in README, text
    assert "(Kosten ×1, M = 10^8 und 10^9: 4 von 1200 Läufen)" in APP
    assert "meist mit Status 0" not in APP and "mit Status 0, bei **unzulässig** mit Status 2" in APP


def test_eingeschraenkte_aussagen_kleinert_und_riesiges_m_in_readme_und_app():
    """Aussagenprüfung P1: Kleinert et al. nur für die Prüfung gegen Ecken; zu großes M „schneidet nichts ab“ steht nirgends mehr."""
    for text in ("zeigen das für die Prüfung, dass M keine Ecke des Dual-Polyeders abschneidet", "die Prüfung gegen optimale Duale ist so schwer wie das Bilevel-Problem selbst"):
        assert text in README and text in APP, text
    assert "schneidet nichts ab" not in APP and "schneidet nichts ab" not in README
    assert "zusätzlich verfehlt der Löser bei solchem M gelegentlich numerisch das Optimum" in APP


def test_scheinloesungen_bei_kosten_100_und_10_hoch_7_im_ersten_lauf():
    """README Zeile „… bei Kosten ×100“: im ersten Lauf kein Fall bei M ≤ 10^7; die Wiederholung nach Status 4 ergibt bei 10^7 (Satz A) einmal „zu gut“."""
    for s in "AB":
        for M in (10**7, 10**6, 10**5):
            assert ev.counts_for(FRO, "lp100", str(M), s)["zu_gut"] == 0, (s, M)
    assert FRO["lp100A"]["codes"][str(10**7)].count("4") >= 1 and "g" in {FRO["lp100A"]["retry"][str(10**7)][i] for i, ch in enumerate(FRO["lp100A"]["codes"][str(10**7)]) if ch == "4"}
    assert "kein Fall im ersten Lauf (eine Wiederholung nach Status 4 ergibt bei 10^7 einmal „zu gut“)" in README


def test_wiederholung_nach_status4_ist_fast_immer_richtig():
    nicht = []
    gesamt = 0
    for fam in ("lp1A", "lp1B", "lp100A", "lp100B"):
        for k, c in FRO[fam]["codes"].items():
            for i, ch in enumerate(c):
                if ch == "4":
                    gesamt += 1
                    if FRO[fam]["retry"][k][i] != "r":
                        nicht.append((fam, k))
    assert gesamt >= 20 and len(nicht) <= 3
    assert ("lp100A", str(10**7)) in nicht  # Kosten ×100, M = 10^7, Satz A: „zu gut“
    assert all(k in ("halb_sicher", str(10**7)) for _, k in nicht), nicht  # sonst bräuchte der README-Satz eine weitere Ausnahme


def test_zwei_wege_zahlen_von_hand():
    t = A.truth(S.zwei_wege(1))
    assert list(t.fopt[:3]) == pytest.approx([30, 28, 26]) and t.opt == pytest.approx(26) and not t.feas[3]
    assert "Führerziel 30, 28, 26" in README and "Optimum 26 bei x = 2" in README
    assert A.safe_M(S.zwei_wege(1)) == pytest.approx((6, 3)) and "M^D = 3 · s, M^P = 6" in README
    assert "Kosten ×100 verschieben sich die Schwellen auf 150 und 300" in README
    for M, erwartet in ((1.0, None), (1.5, 30.0), (2.0, 30.0), (2.9, 30.0), (3.0, 26.0)):
        v = A.solve_kkt(S.zwei_wege(1), 10.0, M).value
        assert (v is None) if erwartet is None else v == pytest.approx(erwartet, abs=1e-6)


def test_gitternetz_zahlen():
    for key, r, g in ((10, 0, 0), (20, 9, 0), (30, 51, 0), (40, 60, 0), (10**5, 60, 0), (10**6, 46, 14), (10**7, 8, 52), (10**9, 7, 53)):
        assert (z("netz", key, "richtig"), z("netz", key, "zu_gut")) == (r, g), key
    assert "M = 10: 0 richtig (60 unzulässig); M = 20: 9; M = 30: 51; M = 40 bis 10^5: 60 von 60; M = 10^6: 46 richtig und 14 zu gut; M = 10^7: 8 und 52; M = 10^9: 7 und 53" in README
    assert z("netz", 10, "unzulaessig") == 60
    assert ev.netz_ambig(FRO) == 17 and "in 17 von 60 Instanzen" in README
    assert (len(S.NETZ_EDGES), len(S.NETZ_PATHS), len(S.NETZ_DECISIONS)) == (12, 12, 443)


def test_zu_gut_ist_immer_klar_und_nie_unterhalb_von_1e6():
    for fam, sets in (("lp1", "AB"), ("lp100", "AB"), ("netz", "A")):
        for s in sets:
            for M in C.M_RASTER:
                c = ev.counts_for(FRO, fam, str(int(M)), s)
                assert c["zu_gut"] == c["zu_gut_klar"]
                if M < 1e6:
                    assert c["zu_gut"] == 0
    assert ev.onset(FRO, "lp1") == 10**6 and ev.onset(FRO, "lp100") == 10**8 and ev.onset(FRO, "netz") == 10**6
    assert "Klasse „zu gut im Rahmen der Löser-Toleranz“ blieb leer" in README


def test_high_point_und_muster():
    assert ev.hp_counts(FRO, "A")[0] == 208 and ev.hp_counts(FRO, "B")[0] == 209 and ev.hp_counts(FRO, "A")[1]
    assert "in 208 / 209 von 300 Instanzen, nie schlechter" in README
    m = FRO["muster"]
    assert (m["n"], m["richtig"], m["aufrufe_je_instanz"]) == (300, 300, [128])
    assert round(sum(m["zulaessige_muster"]) / 300, 2) == 5.23 and "im Mittel 5,23 zulässige Muster" in README
    assert "300 von 300 richtig, 128 Löser-Aufrufe je Instanz gegen 1" in README
    assert 2**25 == 33554432 and "2^25 = 33 554 432" in README and 2 ** (3 + 2) == 32 and 2 ** (4 + 3) == 128


def test_pineda_morales_zahlen():
    for md, erwartet in ((25, 1.0), (50, 1.0), (99, 1.0), (100, 102.0), (200, 102.0)):
        v = A.solve_kkt(S.pineda_morales(), 200.0, float(md)).value
        assert -v == pytest.approx(erwartet, abs=1e-6), md
    assert "Bei M^P = 200: M^D = 25, 50, 99: das MIP meldet 1 mit Status 0; ab M^D = 100: 102" in README
    assert ev.probieren() == [(25.0, 1.0), (50.0, 1.0)] and "endet bei 25 und 50 mit dem falschen Wert 1" in README


def test_basenzahlen_im_app_text():
    assert math.comb(25, 12) == 5200300 and math.comb(4 + 3, 3) == 35 and math.comb(3 + 2, 2) == 10
    assert C.SAFE_M_LIMIT == 5000 and "höchstens 5000 Basen" in README
    assert "sind es höchstens 35" in APP and "bis zu {ev.tausend(math.comb(25, 12))}" in APP
    with pytest.raises(ValueError):
        A.dual_vertices(S.grid_net(900001))


def test_vergleich_mit_plan_im_readme():
    assert "208 / 209 statt 218 von 300" in README and "34 / 40 richtig statt 35" in README
    assert "7 / 8 statt 13 von 300" in README and "292 / 294 statt 296" in README and "0 / 3 statt 1" in README and "102 / 110 statt 114" in README
    assert (z("lp1", 10, "richtig"), z("lp1", 10, "richtig", "B")) == (34, 40)
    assert (z("lp1", 10**6, "zu_gut"), z("lp1", 10**6, "zu_gut", "B")) == (7, 8)
    assert (z("lp1", "halb_sicher", "richtig"), z("lp1", "halb_sicher", "richtig", "B")) == (102, 110)


def test_zahlen_der_preset_hilfetexte():
    """Die Hilfetexte nennen 26, 30, 14, 3, 2, 1, 1,5, 300, 10^9 und „hundertmal“: Handrechnung bzw. Rechnung."""
    P = S.zwei_wege(1)
    assert A.truth(P).opt == pytest.approx(26)
    assert A.solve_kkt(P, 10.0, 2.0).value == pytest.approx(30)
    assert A.min_dual_bound(P, [1]) == pytest.approx(3) and A.min_dual_bound(P, [2]) == pytest.approx(3) and A.min_dual_bound(P, [0]) == pytest.approx(1.5)
    assert A.solve_kkt(P, 10.0, 1.0).value is None
    assert A.solve_kkt(S.zwei_wege(100), 10.0, 300.0).value == pytest.approx(26, abs=1e-6)
    assert A.solve_kkt(S.zwei_wege(100), 10.0, 10.0).value is None
    assert C.PRESETS["M groß, ohne Effekt (1000)"]["md"] / C.PRESETS["Zwei Wege, M passt"]["md"] == 100
    v = A.solve_kkt(P, 1e9, 1e9).value
    assert v == pytest.approx(26, abs=1e-6) or v == pytest.approx(14, abs=1e-3)  # plattformabhängig: Band (Windows: 14)


def test_meta_der_messung_steht_im_readme():
    m = FRO["meta"]
    assert f"scipy {m['scipy']}" in README and f"Python {m['python']}" in README and m["datum"] in README
    assert json.loads((ROOT / "eum_frozen.json").read_text(encoding="utf-8"))["meta"] == m
