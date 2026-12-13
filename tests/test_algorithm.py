"""Kern gegen Handrechnung auf der Mini-Instanz „Zwei Wege“ (Fixtures in conftest.py) und je Einheit ein Mini-Instanz-Test (DEMO-PLAYBOOK §1b).

Handwerte (alle von Hand nachgerechnet): Reaktion y = (6 − 2x, 2x), Führerziel F(x) = 30 − 2x (30, 28, 26), Folgerkosten 6, 10, 14 (mal s), x = 3 unzulässig;
kleinste Dual-Schranke je x: 1,5·s, 3·s, 3·s; sicheres M: M^D = 3·s, M^P = 6; Folgen für M^D (bei M^P = 10): unter 1,5·s unzulässig, ab 1,5·s bis unter 3·s nur x = 0
(Wert 30), ab 3·s Wert 26."""

import numpy as np
import pytest

import eum_algorithm as A
import eum_scenario as S

SKALEN = (1, 100)


@pytest.mark.parametrize("s", SKALEN)
def test_wahrheit_zwei_wege_von_hand(s):
    t = A.truth(S.zwei_wege(s))
    assert [int(v) for v in t.xs.ravel()] == [0, 1, 2, 3]
    assert list(t.feas) == [True, True, True, False]
    assert t.fopt[:3] == pytest.approx([30.0, 28.0, 26.0], abs=1e-6)
    assert t.fpes[:3] == pytest.approx(t.fopt[:3], abs=1e-6)  # Reaktion eindeutig: optimistisch = pessimistisch
    assert t.vstar[:3] == pytest.approx([6.0 * s, 10.0 * s, 14.0 * s], abs=1e-6)
    assert t.opt == pytest.approx(26.0) and t.x_opt[0] == 2


@pytest.mark.parametrize("s", SKALEN)
def test_wahrheit_zweites_verfahren_linprog_stimmt(s):
    P = S.zwei_wege(s)
    a, b = A.truth_vertices(P), A.truth_lp(P)
    assert list(a.feas) == list(b.feas)
    assert a.fopt[a.feas] == pytest.approx(b.fopt[b.feas], abs=1e-6)
    assert a.vstar[a.feas] == pytest.approx(b.vstar[b.feas], rel=1e-7)


@pytest.mark.parametrize("s", SKALEN)
def test_kleinste_schranken_je_entscheidung(s):
    P = S.zwei_wege(s)
    assert [A.min_dual_bound(P, [x]) for x in (0, 1, 2)] == pytest.approx([1.5 * s, 3.0 * s, 3.0 * s], abs=1e-6)
    assert A.min_dual_bound(P, [3]) is None and A.min_primal_bound(P, [3]) is None  # Folger unzulässig
    assert [A.min_primal_bound(P, [x]) for x in (0, 1, 2)] == pytest.approx([6.0, 4.0, 4.0], abs=1e-6)


@pytest.mark.parametrize("s", SKALEN)
def test_ecken_des_dual_polyeders_und_sicheres_m(s):
    P = S.zwei_wege(s)
    ecken = A.dual_vertices(P)
    assert len(ecken) == 3
    groessen = sorted(max(lam.max(), mu.max()) for lam, mu in ecken)
    # Ecken: (λ = 0, μ = f + ...) mit größtem Eintrag 3 s, (λ = (s, 0, 0), μ = (0, 2 s)) mit 2 s und (λ = (3 s, 2 s, 0), μ = 0) mit 3 s
    assert groessen == pytest.approx([2.0 * s, 3.0 * s, 3.0 * s], abs=1e-9)
    Mp, Md = A.safe_M(P)
    assert Md == pytest.approx(3.0 * s) and Mp == pytest.approx(6.0)


def test_duale_sind_bei_entartung_nicht_eindeutig(zw1):
    """x = 2: alle drei Zeilen sind aktiv; λ = (3, 2, 0) und λ = (4, 3, 1) sind beide optimale Duale (gleicher Dualwert 6·... = Folgerkosten 14)."""
    b = zw1.b - zw1.B @ np.array([2.0])
    for lam in ((3.0, 2.0, 0.0), (4.0, 3.0, 1.0)):
        lam = np.array(lam)
        mu = zw1.A.T @ lam + zw1.f
        assert (mu >= -1e-12).all() and (lam >= 0).all()  # dual zulässig
        assert float(-lam @ b) == pytest.approx(14.0)  # starke Dualität: Dualwert = Folgerkosten v*(2) = 14
    assert A.min_dual_bound(zw1, [2]) == pytest.approx(3.0)  # die kleinere Dual-Lösung bestimmt die nötige Schranke


# --- je Zeilenfamilie: bekannte zulässige Belegung geht durch, gezielt verletzende wird abgelehnt -------------------------------------------
def _belegung(P, x, y, lam, mu, z, w):
    L = A.make_layout(P)
    v = np.zeros(L.nv)
    v[L.ix : L.ix + P.p] = x
    v[L.iy : L.iy + P.n] = y
    v[L.il : L.il + P.m] = lam
    v[L.imu : L.imu + P.n] = mu
    v[L.iz : L.iz + P.m] = z
    v[L.iw : L.iw + P.n] = w
    return v


def _nur_familie(P, familie, v, Mp=10.0, Md=10.0):
    omit = tuple(f for f in A.FAMILIEN if f != familie)
    M = A.build_kkt(P, Mp, Md, omit=omit)
    r = M.A @ v
    return bool(((r >= M.lo - 1e-9) & (r <= M.hi + 1e-9)).all())


GUT = dict(x=[2], y=[2, 4], lam=[3, 2, 0], mu=[0, 0], z=[1, 1, 1], w=[1, 1])
SCHLECHT = {
    "primal": dict(GUT, x=[3], y=[0, 4]),  # Nachfrage nicht erfüllt: 0 + 4 < 6
    "schlupf": dict(GUT, x=[0]),  # Zeile 2 hat Schlupf 4, z = 1 verlangt 0
    "dual_m": dict(GUT, z=[1, 0, 1]),  # λ_2 = 2 > M^D · 0
    "station": dict(GUT, mu=[1, 0]),  # A^T λ − μ ≠ −f
    "y_m": dict(GUT, w=[0, 1]),  # y_1 = 2 > M^P · 0
    "mu_m": dict(GUT, mu=[0, 1], w=[1, 1]),  # μ_2 = 1 > M^D (1 − 1)
}


@pytest.mark.parametrize("familie", A.FAMILIEN)
def test_bekannte_belegung_geht_durch_und_verletzende_wird_abgelehnt(zw1, familie):
    gut = _belegung(zw1, **GUT)
    schlecht = _belegung(zw1, **SCHLECHT[familie])
    assert _nur_familie(zw1, familie, gut)
    assert not _nur_familie(zw1, familie, schlecht), f"Familie {familie} lehnt die verletzende Belegung nicht ab"


def test_gesamtes_modell_nimmt_die_bekannte_belegung_an(zw1):
    M = A.build_kkt(zw1, 10.0, 10.0)
    r = M.A @ _belegung(zw1, **GUT)
    assert ((r >= M.lo - 1e-9) & (r <= M.hi + 1e-9)).all()
    assert int(M.integrality.sum()) == 1 + zw1.m + zw1.n  # x (ganzzahlig) und die Binärvariablen z (3) und w (2)


# --- das MIP: Folgen je M^D (Handwerte) -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("s", SKALEN)
def test_folgen_je_dual_schranke(s):
    P = S.zwei_wege(s)
    erwartet = {0.5: None, 1.0: None, 1.4: None, 1.5: 30.0, 2.0: 30.0, 2.9: 30.0, 3.0: 26.0, 5.0: 26.0, 100.0: 26.0}
    for mult, soll in erwartet.items():
        run = A.solve_kkt(P, 10.0, mult * s)
        if soll is None:
            assert run.status == 2, (mult, run)
        else:
            assert run.status == 0 and run.value == pytest.approx(soll, abs=1e-6), (mult, run.value)


@pytest.mark.parametrize("s,M,soll", [(1, 10, 26.0), (100, 10, None), (1, 200, 26.0), (100, 200, 30.0), (1, 300, 26.0), (100, 300, 26.0), (1, 1000, 26.0), (100, 1000, 26.0)])
def test_gemeinsames_m_bei_beiden_skalen(s, M, soll):
    run = A.solve_kkt(S.zwei_wege(s), M, M)
    if soll is None:
        assert run.status == 2
    else:
        assert run.status == 0 and run.value == pytest.approx(soll, abs=1e-6)


def test_klassen_gegen_die_wahrheit(zw1):
    opt = A.truth(zw1).opt
    assert A.classify_run(A.solve_kkt(zw1, 10, 10), opt, zw1) == "r"
    assert A.classify_run(A.solve_kkt(zw1, 10, 2), opt, zw1) == "a"
    assert A.classify_run(A.solve_kkt(zw1, 10, 1), opt, zw1) == "u"
    fake_status4 = A.MipRun(4, "Solve error", None, None, None, None, None)
    assert A.classify_run(fake_status4, opt) == "4"
    fake_limit = A.MipRun(1, "Zeitlimit", 26.0, np.array([2.0]), np.array([2.0, 4.0]), None, None)
    assert A.classify_run(fake_limit, opt) == "t"


def test_zu_gut_wird_nach_folger_abweichung_unterschieden(zw1):
    """Gemeldet x = 0, y = (2, 4), Wert 14: Folgerkosten 14, sein Optimum bei x = 0 ist 6 → klar keine Reaktion (g). Gemeldet nur 1e-5 unter der Wahrheit
    mit einer optimalen Reaktion → im Rahmen der Toleranz (k)."""
    opt = A.truth(zw1).opt
    klar = A.MipRun(0, "", 14.0, np.array([0.0]), np.array([2.0, 4.0]), None, None)
    assert A.classify_run(klar, opt, zw1) == "g"
    dev, vstar = A.follower_deviation(zw1, [0.0], [2.0, 4.0])
    assert dev == pytest.approx(8.0) and vstar == pytest.approx(6.0)
    fast = A.MipRun(0, "", 26.0 - 1e-4, np.array([2.0]), np.array([2.0, 4.0]), None, None)
    assert A.classify_run(fast, opt, zw1) == "k"


@pytest.mark.parametrize("s", SKALEN)
def test_muster_aufzaehlung_ohne_big_m(s):
    res = A.pattern_enumeration(S.zwei_wege(s))
    assert res.calls == 2 ** (3 + 2) == 32
    assert res.n_feasible == 4  # je ein Muster für x = 0 und x = 1, zwei für den entarteten Fall x = 2
    assert res.best == pytest.approx(26.0, abs=1e-6)
    assert len(res.patterns) == 32 and sum(v is not None for _, v in res.patterns) == 4


def test_high_point_relaxation_ist_untere_schranke(zw1):
    hp = A.high_point_value(zw1)
    assert hp == pytest.approx(14.0)  # x = 0, y = (2, 4): zulässig für den Folger, aber keine Reaktion
    assert hp <= A.truth(zw1).opt


# --- Pineda und Morales (2019), selbst nachgerechnet --------------------------------------------------------------------------------------------
def test_pineda_morales_wahrheit_und_probieren(pm):
    xs = np.linspace(0, 2, 2001)
    F = xs + np.maximum(0.0, 100.0 * (xs - 1.0))  # y(x) = max(0, 100 (x − 1)) aus x − 0,01 y <= 1 und Minimierung von y
    assert F.max() == pytest.approx(102.0) and xs[F.argmax()] == pytest.approx(2.0)
    r = A.follower_lp(pm, [2.0])
    assert r.x[0] == pytest.approx(100.0) and r.ineqlin.marginals[0] == pytest.approx(-100.0)  # Dualpreis 100 = 1/0,01
    werte = {md: -A.solve_kkt(pm, 200.0, md).value for md in (25, 50, 99, 100, 200, 1000)}
    assert werte[25] == pytest.approx(1.0, abs=1e-6) and werte[50] == pytest.approx(1.0, abs=1e-6) and werte[99] == pytest.approx(1.0, abs=1e-6)
    assert werte[100] == pytest.approx(102.0, abs=1e-5) and werte[200] == pytest.approx(102.0, abs=1e-5) and werte[1000] == pytest.approx(102.0, abs=1e-5)
    assert A.solve_kkt(pm, 1e4, 50.0).status == 0 and -A.solve_kkt(pm, 1e4, 50.0).value == pytest.approx(1.0, abs=1e-6)  # großes M^P hilft nicht
    for md in (25, 50, 99, 100):
        assert A.solve_kkt(pm, 200.0, md).status == 0  # Status 0 auch beim falschen Wert: kein Hinweis auf das Abschneiden
