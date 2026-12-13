"""Eingefrorene Messreihen (`eum_frozen.json`, Erzeuger `tools/eum_make_tables.py`): Aufbau, innere Widersprüche, Stichprobe neu gerechnet.

Plattform- und löserabhängige Spalten (zu gut, Status 4, Zeitlimit) werden nur als Band verglichen; die Stichprobe vergleicht r, u, a genau und überspringt Status 4
(Rechenfehler, ohne Muster)."""

import pytest

import eum_algorithm as A
import eum_constants as C
import eum_evaluation as ev
import eum_scenario as S

KEYS = [str(int(M)) for M in C.M_RASTER] + list(C.REGELN)


@pytest.fixture(scope="module")
def fro():
    return ev.load_frozen()


def test_aufbau_und_laengen(fro):
    for name in ("lp1A", "lp1B", "lp100A", "lp100B"):
        d = fro[name]
        assert d["n"] == C.LP_N == 300 and set(d["codes"]) == set(KEYS) and set(d["retry"]) == set(KEYS)
        assert all(len(v) == 300 for v in d["codes"].values()) and all(len(v) == 300 for v in d["retry"].values())
        assert len(d["opt"]) == 300 and len(d["hp"]) == 300
    assert fro["lp1A"]["seeds"] == [700001, 700300] and fro["lp1B"]["seeds"] == [800001, 800300]
    assert fro["lp1A"]["scale"] == 1 and fro["lp100A"]["scale"] == 100
    assert fro["netz"]["n"] == 60 and len(fro["netz"]["instanzen"]) == 60
    assert [i["seed"] for i in fro["netz"]["instanzen"]] == list(C.SEEDS_NETZ)
    assert fro["muster"]["n"] == 300 and len(fro["muster"]["zulaessige_muster"]) == 300
    assert [float(m) for m in fro["m_raster"]] == [float(m) for m in C.M_RASTER]


def test_nur_bekannte_kennbuchstaben_und_summen(fro):
    for name in ("lp1A", "lp1B", "lp100A", "lp100B"):
        for k, codes in fro[name]["codes"].items():
            assert set(codes) <= set(C.CODE), (name, k)
            assert sum(ev.class_counts(codes)[c] for c in C.KLASSEN) == 300
    for i in fro["netz"]["instanzen"]:
        assert set("".join(i["codes"].values())) <= set(C.CODE)
        assert len(i["x_opt"]) == 12 and sum(i["x_opt"]) <= C.NETZ_K and i["pes"] >= i["opt"] - 1e-9


def test_wahrheit_beider_skalen_haengt_nur_an_den_kosten_des_folgers(fro):
    """Die Skala ×100 ändert nur f; die Zielwerte der Entscheidungen bleiben in der Größenordnung gleich (gleiche Instanzen, gleiche Seeds)."""
    assert fro["lp1A"]["seeds"] == fro["lp100A"]["seeds"]
    gleich = sum(1 for a, b in zip(fro["lp1A"]["opt"], fro["lp100A"]["opt"]) if abs(a - b) < 1e-6 * (1 + abs(a)))
    assert gleich >= 250  # der Führer wählt meist dieselbe Entscheidung und dieselbe Reaktion; eine Abweichung ändert die Reaktion des Folgers nicht


def test_zu_gut_gibt_es_nur_bei_sehr_grossem_m(fro):
    """Nie bei M <= 10^5 (Band): das ist die Aussage ‚Einsatz erst bei sehr großem M‘, ohne die Plattform festzulegen."""
    for fam in ("lp1", "lp100", "netz"):
        for M in C.M_RASTER:
            if M <= 1e5:
                assert ev.counts_for(fro, fam, str(int(M)))["zu_gut"] == 0, (fam, M)


def test_high_point_ist_nie_schlechter_als_die_wahrheit(fro):
    for s in ("A", "B"):
        zg, nie, n = ev.hp_counts(fro, s)
        assert nie and 0 < zg <= n


def test_stichprobe_neu_gerechnet_stimmt_mit_der_eingefrorenen_datei(fro):
    bad = []
    for name, scale in (("lp1A", 1), ("lp100A", 100)):
        d = fro[name]
        for i in range(6):
            m = A.measure_instance(S.random_lp(C.SEEDS_A[i], scale))
            assert m["opt"] == pytest.approx(d["opt"][i], rel=1e-6, abs=1e-6)
            for k in KEYS:
                neu, alt = m["codes"][k], d["codes"][k][i]
                if "4" in (neu, alt):
                    continue
                if neu in "rua" or alt in "rua":
                    if neu != alt:
                        bad.append((name, i, k, neu, alt))
                elif k in ("5", "10"):
                    bad.append((name, i, k, neu, alt))
    assert not bad, bad


def test_stichprobe_netz_neu_gerechnet(fro):
    for i in range(2):
        d = fro["netz"]["instanzen"][i]
        P = S.grid_net(C.SEEDS_NETZ[i])
        tr = A.truth_lp(P)
        assert tr.opt == pytest.approx(d["opt"], abs=1e-5) and tr.pes == pytest.approx(d["pes"], abs=1e-5)
        for M in (10, 30, 1000):
            c = A.classify_run(A.solve_kkt(P, float(M), float(M)), tr.opt, P)
            assert c == d["codes"][str(M)] or "4" in (c, d["codes"][str(M)]), (i, M, c, d["codes"][str(M)])
