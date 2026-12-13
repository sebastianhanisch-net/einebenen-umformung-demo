"""Instanzen des linearen Bilevel-Problems und ihre Erzeuger (alle Daten erfunden).

Form: Folger (untere Ebene)  min f·y  mit  A y <= b - B x,  y >= 0   (x steht nur rechts);
      Führer (obere Ebene)   min a·x + d·y,  x ganzzahlig 0..U (oder stetig 0..U), dazu Führer-Nebenbedingungen `extra` auf x.
Vier Familien: Zwei Wege (von Hand), Zufalls-LP, Straßennetz (Gitter 3×3), Pineda/Morales (konstruiertes Zahlenbeispiel)."""

from dataclasses import dataclass

import numpy as np

import eum_constants as C
from eum_rng import SplitMix64


@dataclass
class Problem:
    name: str
    A: np.ndarray  # m × n
    B: np.ndarray  # m × p
    b: np.ndarray  # m
    f: np.ndarray  # n   Folgerkosten
    a: np.ndarray  # p   Führerkosten auf x
    d: np.ndarray  # n   Führerkosten auf y
    U: float  # Obergrenze jeder Führervariablen
    x_integer: bool = True
    extra: tuple = ()  # Führer-Nebenbedingungen auf x: ((Koeffizienten, rechte Seite), ...), je Zeile <=
    decisions: tuple | None = None  # explizite Liste der Führerentscheidungen (sonst alle Vektoren 0..U, die `extra` erfüllen)
    meta: dict | None = None

    @property
    def m(self) -> int:
        return self.A.shape[0]

    @property
    def n(self) -> int:
        return self.A.shape[1]

    @property
    def p(self) -> int:
        return self.B.shape[1]


def _arr(v):
    return np.asarray(v, dtype=float)


def zwei_wege(s: float = 1.0) -> Problem:
    """Der Spediteur fährt q = 6 Fahrten auf Weg 1 (kurz, Fahrzeit 1·s, Kapazität 6 − 2x) und Weg 2 (lang, 3·s, Kapazität 4).
    Die Behörde sperrt x in {0,...,3} Spuren (je 6 Kosten), Risiko 5 je Fahrt auf Weg 1 und 1 je Fahrt auf Weg 2.
    Zeilen: (1) −y1 − y2 <= −6 (Nachfrage), (2) y1 + 2x <= 6, (3) y2 <= 4."""
    return Problem(
        "Zwei Wege",
        _arr([[-1, -1], [1, 0], [0, 1]]),
        _arr([[0], [2], [0]]),
        _arr([-6, 6, 4]),
        _arr([1 * s, 3 * s]),
        _arr([6]),
        _arr([5, 1]),
        3,
        meta={"s": s},
    )


def pineda_morales() -> Problem:
    """Konstruiertes Gegenbeispiel von Pineda und Morales (2019), selbst nachgerechnet: Führer max x + y mit 0 <= x <= 2 (stetig),
    Folger min y mit y >= 0 und x − 0,01 y <= 1. Kein Straßennetz und kein Häufigkeitsbeleg, nur ein Zahlenbeispiel."""
    return Problem(
        "Pineda/Morales",
        _arr([[-0.01]]),
        _arr([[1.0]]),
        _arr([1.0]),
        _arr([1.0]),
        _arr([-1.0]),
        _arr([-1.0]),
        2.0,
        x_integer=False,
    )


def random_lp(seed: int, scale: float = 1.0) -> Problem:
    """Zufalls-LP (Familie F1 der Vormessung, hier mit eigenem Generator): 3 Führervariablen 0..4, 3 Folgervariablen, 4 Zeilen, ganzzahlige
    Koeffizienten; A in 0..5 (jede Spalte und jede Zeile mit mindestens einem Eintrag > 0), B in 0..4, b in 10..40, f in −9..3 (mal Skala),
    a in −5..5, d in −6..6. Der Folger ist beschränkt, weil jede Spalte von A einen positiven Eintrag hat."""
    r = SplitMix64(seed)
    p, n, m = C.LP_P, C.LP_N_Y, C.LP_M

    def ri(lo, hi):
        return lo + r.below(hi - lo + 1)

    A = np.array([[ri(0, 5) for _ in range(n)] for _ in range(m)], float)
    for j in range(n):
        if A[:, j].sum() == 0:
            A[ri(0, m - 1), j] = ri(1, 5)
    for i in range(m):
        if A[i].sum() == 0:
            A[i, ri(0, n - 1)] = ri(1, 5)
    B = np.array([[ri(0, 4) for _ in range(p)] for _ in range(m)], float)
    b = np.array([ri(10, 40) for _ in range(m)], float)
    f = np.array([ri(-9, 3) for _ in range(n)], float) * scale
    a = np.array([ri(-5, 5) for _ in range(p)], float)
    d = np.array([ri(-6, 6) for _ in range(n)], float)
    return Problem(f"Zufalls-LP {seed}", A, B, b, f, a, d, C.LP_U, meta={"seed": seed, "scale": scale})


# --- Straßennetz: Gitter 3×3 -----------------------------------------------------------------------------------------------------------
def _grid_edges():
    edges = []
    for r in range(3):
        for c in range(3):
            v = r * 3 + c
            if c + 1 < 3:
                edges.append((v, v + 1))
            if r + 1 < 3:
                edges.append((v, v + 3))
    return edges


NETZ_EDGES = tuple(_grid_edges())  # 12 Abschnitte
NETZ_POS = {v: (v % 3, -(v // 3)) for v in range(9)}  # Knoten 0 links oben, Knoten 8 rechts unten


def _simple_paths():
    adj = {v: [] for v in range(9)}
    for k, (u, v) in enumerate(NETZ_EDGES):
        adj[u].append((v, k))
        adj[v].append((u, k))
    paths = []

    def dfs(v, seen, used):
        if v == 8:
            paths.append(tuple(used))
            return
        for w, k in adj[v]:
            if w not in seen:
                seen.add(w)
                used.append(k)
                dfs(w, seen, used)
                used.pop()
                seen.discard(w)

    dfs(0, {0}, [])
    return tuple(paths)


NETZ_PATHS = _simple_paths()  # 12 einfache Wege von Knoten 0 nach Knoten 8 (Folgervariablen)


def net_decisions(k_max: int = C.NETZ_K) -> tuple:
    """Alle Sperrungen: je Abschnitt 0 bis 2 Spuren, insgesamt höchstens k_max (443 bei k_max = 3)."""
    out = []

    def rec(i, rest, cur):
        if i == len(NETZ_EDGES):
            out.append(tuple(cur))
            return
        for v in range(min(2, rest) + 1):
            cur.append(v)
            rec(i + 1, rest - v, cur)
            cur.pop()

    rec(0, k_max, [])
    return tuple(out)


NETZ_DECISIONS = net_decisions()


def grid_net(seed: int, k_max: int = C.NETZ_K) -> Problem:
    """Straßennetz: Quelle links oben, Ziel rechts unten, 12 Abschnitte. Folger (Spediteur): q = 4..6 Fahrten auf den 12 einfachen Wegen,
    Kapazität je Abschnitt 3..6 minus gesperrte Spuren, Kosten = Fahrzeit (1..9 je Abschnitt). Führer (Behörde): sperrt je Abschnitt 0 bis 2 Spuren,
    höchstens k_max, Sperrkosten 1..4 je Spur, dazu das Risiko 1..9 je Abschnitt und Fahrt."""
    r = SplitMix64(seed)

    def ri(lo, hi):
        return lo + r.below(hi - lo + 1)

    ne, nr = len(NETZ_EDGES), len(NETZ_PATHS)
    cost = [ri(1, 9) for _ in range(ne)]
    risk = [ri(1, 9) for _ in range(ne)]
    cap = [ri(3, 6) for _ in range(ne)]
    clos = [ri(1, 4) for _ in range(ne)]
    q = ri(4, 6)
    A = np.zeros((1 + ne, nr))
    A[0, :] = -1.0
    for j, path in enumerate(NETZ_PATHS):
        for e in path:
            A[1 + e, j] = 1.0
    B = np.zeros((1 + ne, ne))
    B[1:, :] = np.eye(ne)
    b = np.concatenate([[-float(q)], np.array(cap, float)])
    f = np.array([sum(cost[e] for e in path) for path in NETZ_PATHS], float)
    d = np.array([sum(risk[e] for e in path) for path in NETZ_PATHS], float)
    return Problem(
        f"Gitternetz {seed}",
        A,
        B,
        b,
        f,
        np.array(clos, float),
        d,
        2,
        extra=(((1.0,) * ne, float(k_max)),),
        decisions=NETZ_DECISIONS if k_max == C.NETZ_K else net_decisions(k_max),
        meta={"seed": seed, "q": q, "cost": cost, "risk": risk, "cap": cap, "clos": clos},
    )


def all_decisions(P: Problem) -> np.ndarray:
    """Alle Führerentscheidungen als Zeilen: explizite Liste, sonst alle ganzzahligen Vektoren 0..U, die `extra` erfüllen."""
    if P.decisions is not None:
        return np.array(P.decisions, float)
    import itertools

    xs = np.array(list(itertools.product(range(int(P.U) + 1), repeat=P.p)), float)
    for coef, h in P.extra:
        xs = xs[xs @ np.asarray(coef, float) <= h + 1e-9]
    return xs
