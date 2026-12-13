"""Orakel-Tests gegen die DEFINITION (DEMO-PLAYBOOK §12, ORACLE-PLAYBOOK §2): Die Wahrheit ist die Aufzählung aller Führerentscheidungen mit exaktem Folger.
Drei voneinander unabhängige Wege:
  (1) Ecken-Aufzählung des Folger-Polyeders (vektorisiert, `truth_vertices`),
  (2) ein LP je Entscheidung mit `linprog` (`truth_lp`; Dual-Simplex, zur Kontrolle der Optimalwerte Interior-Point),
  (3) die Vorhersage aus der Definition: eine Entscheidung überlebt (M^P, M^D), wenn es eine optimale Reaktion mit y, Schlupf <= M^P und ein optimales Dual
      mit allen Einträgen <= M^D gibt (`predict_mip_value`, LPs statt MIP). Das MIP muss genau das melden.
Dazu die M-freie Muster-Aufzählung, Eigenschaften und der Fehlerfinder (ein absichtlich eingebauter Fehler muss auffallen)."""

import numpy as np
import pytest

import eum_algorithm as A
import eum_constants as C
import eum_scenario as S

SEEDS = C.SEEDS_A[:6]


def _klasse(run, opt, P):
    return A.classify_run(run, opt, P)


@pytest.mark.parametrize("seed", SEEDS[:3])
def test_ecken_aufzaehlung_gleich_linprog_je_entscheidung(seed):
    """125 Führerentscheidungen: gleiche Zulässigkeit, gleiches v*, gleiches optimistisches und pessimistisches Führerziel."""
    P = S.random_lp(seed)
    a, b = A.truth_vertices(P), A.truth_lp(P)
    assert len(a.xs) == 125 == len(b.xs)
    assert list(a.feas) == list(b.feas)
    f = a.feas
    assert a.vstar[f] == pytest.approx(b.vstar[f], rel=1e-7, abs=1e-7)
    assert a.fopt[f] == pytest.approx(b.fopt[f], rel=1e-6, abs=1e-6)
    assert a.fpes[f] == pytest.approx(b.fpes[f], rel=1e-6, abs=1e-6)
    assert (a.fopt[f] <= a.fpes[f] + 1e-9).all()


def test_folger_optimalwert_interior_point_gegen_dual_simplex():
    P = S.random_lp(SEEDS[3])
    for x in A.truth_vertices(P).xs[::7]:
        r1, r2 = A.follower_lp(P, x, "highs-ds"), A.follower_lp(P, x, "highs-ipm")
        assert r1.status == r2.status
        if r1.status == 0:
            assert r1.fun == pytest.approx(r2.fun, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("seed", SEEDS)
def test_mip_meldet_was_die_definition_vorhersagt(seed):
    """Für M im Bereich, in dem HiGHS numerisch sauber rechnet (M <= 60): Wert und „unzulässig“ stimmen mit der Vorhersage aus den Schranken je Entscheidung überein."""
    P = S.random_lp(seed)
    for M in (10.0, 20.0, 60.0):
        run = A.solve_kkt(P, M, M)
        wert, _ = A.predict_mip_value(P, M, M)
        if run.status == 4:  # Status 4 gilt als eigener Ausgang, nicht als Abweichung
            continue
        if wert is None:
            assert run.status == 2, (seed, M)
        else:
            assert run.status == 0 and run.value == pytest.approx(wert, abs=1e-5, rel=1e-6), (seed, M)


def test_mip_ohne_big_m_effekt_gleich_wahrheit_ab_sicherem_m():
    """Bei M >= sicheres M ist das MIP nie „abgeschnitten“ und gleich der Wahrheit (Status 4 ausgenommen)."""
    for seed in SEEDS:
        P = S.random_lp(seed)
        Mp, Md = A.safe_M(P)
        run = A.solve_kkt(P, Mp, Md)
        if run.status == 4:
            continue
        assert run.status == 0 and run.value == pytest.approx(A.truth(P).opt, abs=1e-5, rel=1e-6), seed


def test_muster_aufzaehlung_trifft_die_wahrheit():
    """M-frei: je Muster ein MILP ohne Big-M, alle 2^(3+3+...) = 128 Muster; der beste Wert ist die Wahrheit (hier 8 Instanzen)."""
    for seed in C.SEEDS_A[:8]:
        P = S.random_lp(seed)
        res = A.pattern_enumeration(P)
        assert res.calls == 128
        assert res.best == pytest.approx(A.truth(P).opt, abs=1e-5, rel=1e-6), seed


def test_skalierung_der_folgerkosten_aendert_die_wahrheit_nicht():
    for seed in SEEDS[:4]:
        t1, t100 = A.truth(S.random_lp(seed, 1)), A.truth(S.random_lp(seed, 100))
        assert list(t1.feas) == list(t100.feas)
        assert t100.opt == pytest.approx(t1.opt, abs=1e-6, rel=1e-8)
        assert t100.vstar[t100.feas] == pytest.approx(100 * t1.vstar[t1.feas], rel=1e-7)


def test_high_point_relaxation_ist_untere_schranke_und_oft_zu_gut():
    """Die Relaxation ohne Komplementarität ist nie schlechter als die Wahrheit; in mindestens der Hälfte von 40 Instanzen ist sie besser (Band; gemessen: gut 2/3)."""
    zu_gut = 0
    for seed in C.SEEDS_A[:40]:
        P = S.random_lp(seed)
        opt = A.truth(P).opt
        hp = A.high_point_value(P)
        assert hp <= opt + C.TOL_REL * (1 + abs(opt))
        zu_gut += int(hp < opt - C.TOL_REL * (1 + abs(opt)))
    assert zu_gut >= 20


# --- Fehlerfinder und Zweig-Test: ein absichtlich eingebauter Fehler muss auffallen --------------------------------------------------------------
def _anteil_richtig(omit, n=40, M=60.0):
    ok = 0
    for seed in C.SEEDS_A[:n]:
        P = S.random_lp(seed)
        opt = A.truth(P).opt
        run = A.solve_kkt(P, M, M, omit=omit)
        ok += int(_klasse(run, opt, P) == "r")
    return ok / n


def test_modell_ist_bei_m_60_auf_diesen_instanzen_fehlerfrei():
    assert _anteil_richtig(()) >= 0.97


@pytest.mark.parametrize("familie", A.FAMILIEN)
def test_jede_zeilenfamilie_wirkt_auf_mindestens_einer_instanz(familie):
    """Zweig-Test: ließe man die Familie weg, wäre das Ergebnis auf mindestens einer Instanz falsch (sonst liefe die Variante nie)."""
    assert _anteil_richtig((familie,)) < _anteil_richtig(())


def test_fehlerfinder_findet_die_weggelassene_komplementaritaetszeile():
    """Die Mini-Instanz-Prüfung „Zeile μ_j <= M^D (1 − w_j) weglassen“ ist im Bau gemessen: gegen die Wahrheit liegt der Anteil richtiger Läufe deutlich unter 1."""
    assert _anteil_richtig(("mu_m",)) <= 0.85


def test_fehlerfinder_auf_der_mini_instanz(zw1):
    """Ohne die Komplementarität der y-Seite meldet das MIP auf Zwei Wege einen Wert unter 26 (oder ist unbeschränkt/anders): der Prüfer gegen die Wahrheit schlägt an."""
    opt = A.truth(zw1).opt
    run = A.solve_kkt(zw1, 10.0, 10.0, omit=("y_m", "mu_m"))
    assert run.status == 0 and run.value < opt - 1e-6


def test_vorhersage_unterscheidet_die_faelle_der_handrechnung():
    """Der Prüfer `predict_mip_value` rechnet nur mit LPs (kein MIP) und trifft die Handwerte: M^D = 1 unzulässig, 2 → 30 (nur x = 0), 3 → 26."""
    P = S.zwei_wege(1)
    assert A.predict_mip_value(P, 10.0, 1.0)[0] is None
    assert A.predict_mip_value(P, 10.0, 2.0)[0] == pytest.approx(30.0, abs=1e-5)
    assert A.predict_mip_value(P, 10.0, 3.0)[0] == pytest.approx(26.0, abs=1e-5)
