"""Randfälle, an denen die Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): kleinste Instanz, M = 0, Folger nie zulässig, nur ein Führerwert,
nicht eindeutige Duale, Grenzen der Aufzählungen."""

import numpy as np
import pytest

import eum_algorithm as A
import eum_constants as C
import eum_scenario as S


def _winzig(b=3.0, f=1.0, a=1.0, d=1.0, U=2):
    """Ein Führerwert x in 0..U, ein Folger y >= 0 (n = p = 1) mit zwei Zeilen: Nachfrage −x − y <= −b, also y >= b − x, und Kapazität y <= 5 (beschränkt); Kosten f."""
    return S.Problem("winzig", np.array([[-1.0], [1.0]]), np.array([[-1.0], [0.0]]), np.array([-b, 5.0]), np.array([f]), np.array([a]), np.array([d]), U)


def test_kleinste_instanz_ein_fuehrerwert_eine_folgervariable():
    """−x − y <= −3, also y >= 3 − x; Folger minimiert y: y = 3 − x (x <= 3). Führer: x + y = 3 für jedes x → alle Entscheidungen gleich gut; Ergebnis definiert."""
    P = _winzig()
    t = A.truth(P)
    assert list(t.feas) == [True, True, True]
    assert t.fopt == pytest.approx([3.0, 3.0, 3.0])
    assert A.truth_lp(P).fopt == pytest.approx(t.fopt)
    run = A.solve_kkt(P, 10.0, 10.0)
    assert run.status == 0 and run.value == pytest.approx(3.0)
    assert A.pattern_enumeration(P).best == pytest.approx(3.0)
    assert A.safe_M(P)[1] == pytest.approx(1.0)  # A^T λ + f >= 0: −λ + 1 >= 0 → λ <= 1: Ecken λ = 0, λ = 1


def test_m_null_gibt_unzulaessig_und_kein_absturz(zw1):
    for mp, md in ((0.0, 0.0), (0.0, 10.0), (10.0, 0.0)):
        run = A.solve_kkt(zw1, mp, md)
        assert run.status == 2 and run.value is None
        assert A.classify_run(run, 26.0, zw1) == "u"


def test_folger_fuer_keine_entscheidung_zulaessig():
    """Nachfrage 10, aber Kapazität höchstens 4: kein x macht den Folger zulässig. Wahrheit leer, MIP unzulässig, nichts bricht."""
    P = S.Problem("leer", np.array([[-1.0], [1.0]]), np.array([[0.0], [0.0]]), np.array([-10.0, 4.0]), np.array([1.0]), np.array([1.0]), np.array([1.0]), 2)
    t = A.truth(P)
    assert not t.feas.any() and t.opt == float("inf") and t.pes == float("inf")
    assert A.truth_lp(P).opt == float("inf")
    run = A.solve_kkt(P, 100.0, 100.0)
    assert run.status == 2
    assert A.predict_mip_value(P, 100.0, 100.0) == (None, None)
    assert A.pattern_enumeration(P).n_feasible == 0 and A.pattern_enumeration(P).best == float("inf")


def test_nur_ein_fuehrerwert():
    """U = 0: nur x = 0, die Aufzählung hat eine Entscheidung."""
    P = S.zwei_wege(1)
    P.U = 0
    t = A.truth(P)
    assert len(t.xs) == 1 and t.opt == pytest.approx(30.0)
    assert A.solve_kkt(P, 10.0, 10.0).value == pytest.approx(30.0)


def test_alle_kosten_null_jede_reaktion_ist_optimal():
    """f = 0: der Folger ist gleichgültig, jede zulässige Reaktion ist optimal; optimistisch ≠ pessimistisch (Führer wählt unter allen). Das MIP liefert den optimistischen Wert."""
    P = S.zwei_wege(1)
    P.f = np.zeros(2)
    t = A.truth(P)
    assert (t.fopt[:3] <= t.fpes[:3] + 1e-9).all() and (t.fopt[:3] < t.fpes[:3] - 1e-6).any()
    run = A.solve_kkt(P, 10.0, 10.0)
    assert run.status == 0 and run.value == pytest.approx(t.opt, abs=1e-6)
    assert run.value < t.pes - 1e-6


def test_grenzen_der_aufzaehlungen():
    """Muster-Aufzählung und Ecken-Aufzählung verweigern zu große Instanzen mit ValueError statt zu hängen (Gitternetz: 2^25 Muster, 25 über 13 Basen)."""
    P = S.grid_net(C.SEEDS_NETZ[0])
    assert A.n_patterns(P) == 2**25
    with pytest.raises(ValueError):
        A.pattern_enumeration(P)
    with pytest.raises(ValueError):
        A.dual_vertices(P)


def test_grenzfall_m_genau_an_der_schwelle_ist_inklusive(zw1):
    """M^D = 3 (= kleinster nötiger Wert für x = 1, 2) reicht noch, 2,9 nicht (Handwerte); M^P = 6 reicht (kleinste Primal-Schranken 6, 4, 4), 3,9 nicht."""
    assert A.solve_kkt(zw1, 10.0, 3.0).value == pytest.approx(26.0, abs=1e-6)
    assert A.solve_kkt(zw1, 10.0, 2.9).value == pytest.approx(30.0, abs=1e-6)
    assert A.solve_kkt(zw1, 6.0, 10.0).value == pytest.approx(26.0, abs=1e-6)
    assert A.solve_kkt(zw1, 3.9, 10.0).status == 2  # kleinste Primal-Schranke 4: keine Entscheidung überlebt


def test_netz_aufbau_zaehlformeln():
    assert len(S.NETZ_EDGES) == 12 and len(S.NETZ_PATHS) == 12
    assert len(S.NETZ_DECISIONS) == 443  # von Hand: Summe 0: 1; Summe 1: 12; Summe 2: C(12,2) + 12 = 78; Summe 3: C(12,3) + 12·11 = 220 + 132 = 352 → 443
    assert len(S.net_decisions(0)) == 1 and len(S.net_decisions(1)) == 13 and len(S.net_decisions(2)) == 13 + 66 + 12
    assert all(sum(x) <= 3 and max(x) <= 2 for x in S.NETZ_DECISIONS)
