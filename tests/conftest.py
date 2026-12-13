"""Gemeinsame Fixtures: die Mini-Instanzen, an denen jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b).

Zwei Wege (Handrechnung, alle Zahlen im README): Spediteur mit q = 6 Fahrten, Weg 1 (Fahrzeit 1, Kapazität 6 − 2x), Weg 2 (Fahrzeit 3, Kapazität 4);
Behörde sperrt x in {0,...,3} Spuren (je 6), Risiko 5 je Fahrt auf Weg 1 und 1 auf Weg 2.
Reaktion y = (6 − 2x, 2x); Führerziel F(x) = 6x + 5 (6 − 2x) + 2x = 30 − 2x; x = 3 ist unzulässig (0 + 4 < 6)."""

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.dont_write_bytecode = True

import eum_scenario as S  # noqa: E402


@pytest.fixture
def zw1():
    return S.zwei_wege(1)


@pytest.fixture
def zw100():
    return S.zwei_wege(100)


@pytest.fixture
def pm():
    return S.pineda_morales()
