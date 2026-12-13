"""Generatoren: Reproduzierbarkeit (Zufalls-Seed), Wertebereiche, Netzfamilie; eigene Kopie des Zufallsgenerators (Eigenständigkeit)."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

import eum_constants as C
import eum_rng
import eum_scenario as S

ROOT = Path(__file__).resolve().parent.parent
RNG_SHA256 = "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"  # eum_rng.py = Vorlage rng_splitmix64_exact.py, unverändert kopiert
VORLAGE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"


def test_rng_kopie_ist_unveraendert():
    assert hashlib.sha256((ROOT / "eum_rng.py").read_bytes()).hexdigest() == RNG_SHA256
    if VORLAGE.exists():  # im Klon des Repos allein fehlt die Vorlage; dort gilt der gespeicherte Hash
        assert (ROOT / "eum_rng.py").read_bytes() == VORLAGE.read_bytes()


def test_splitmix64_bekannter_wert_und_unabhaengig_von_hash():
    r = eum_rng.SplitMix64(0)
    assert r.next_u64() == 0xE220A8397B1DCDAF  # erster Ausgang von SplitMix64 mit Seed 0 (veröffentlichte Referenz)
    a = [eum_rng.SplitMix64(7).below(10) for _ in range(5)]
    assert a == [eum_rng.SplitMix64(7).below(10) for _ in range(5)]


def test_zufalls_lp_ist_reproduzierbar_und_innerhalb_der_bereiche():
    for seed in C.SEEDS_A[:40] + C.SEEDS_B[:10]:
        P = S.random_lp(seed)
        Q = S.random_lp(seed)
        for x, y in ((P.A, Q.A), (P.B, Q.B), (P.b, Q.b), (P.f, Q.f), (P.a, Q.a), (P.d, Q.d)):
            assert np.array_equal(x, y)
        assert (P.m, P.n, P.p) == (4, 3, 3) and P.U == 4
        assert P.A.min() >= 0 and P.A.max() <= 5 and (P.A.sum(axis=0) > 0).all() and (P.A.sum(axis=1) > 0).all()  # beschränkt: jede Spalte hat einen Eintrag > 0
        assert P.B.min() >= 0 and P.B.max() <= 4 and P.b.min() >= 10 and P.b.max() <= 40
        assert P.f.min() >= -9 and P.f.max() <= 3 and P.a.min() >= -5 and P.a.max() <= 5 and P.d.min() >= -6 and P.d.max() <= 6


def test_skala_100_multipliziert_nur_die_folgerkosten():
    P, Q = S.random_lp(700001, 1), S.random_lp(700001, 100)
    assert np.array_equal(P.A, Q.A) and np.array_equal(P.b, Q.b) and np.array_equal(P.a, Q.a) and np.array_equal(P.d, Q.d)
    assert np.array_equal(100 * P.f, Q.f)


def test_verschiedene_seeds_geben_verschiedene_instanzen():
    assert not np.array_equal(S.random_lp(1).A, S.random_lp(2).A) or not np.array_equal(S.random_lp(1).b, S.random_lp(2).b)


def test_netzfamilie_kanten_wege_entscheidungen():
    assert len(S.NETZ_EDGES) == 12 and len(S.NETZ_PATHS) == 12 and len(S.NETZ_DECISIONS) == 443
    assert all(sum(d) <= 3 and max(d) <= 2 for d in S.NETZ_DECISIONS)
    for path in S.NETZ_PATHS:
        assert len(set(path)) == len(path)  # einfacher Weg: kein Abschnitt doppelt


@pytest.mark.parametrize("seed", C.SEEDS_NETZ[:5])
def test_netz_instanz_bereiche(seed):
    P = S.grid_net(seed)
    assert (P.m, P.n, P.p) == (13, 12, 12)
    assert 4 <= -P.b[0] <= 6 and P.b[1:].min() >= 3 and P.b[1:].max() <= 6
    assert P.f.min() >= 2 and P.d.min() >= 2  # jeder Weg hat mindestens zwei Abschnitte
    assert P.a.min() >= 1 and P.a.max() <= 4
    kosten_spannweite = (float(P.f.min()), float(P.f.max()))
    assert kosten_spannweite[0] < kosten_spannweite[1]


def test_pineda_morales_daten():
    P = S.pineda_morales()
    assert float(P.A[0, 0]) == -0.01 and float(P.B[0, 0]) == 1 and float(P.b[0]) == 1 and P.U == 2 and not P.x_integer
