"""Kern: das lineare Bilevel-Problem zu einem MIP umformen (KKT-Bedingungen der unteren Ebene, Komplementarität mit Big-M) und gegen die Wahrheit prüfen.

Folger (untere Ebene):  min f·y  mit  A y <= b - B x,  y >= 0.   Führer (obere Ebene):  min a·x + d·y  über x (ganzzahlig 0..U) und die Reaktion y.
Umformung (Fortuny-Amat und McCarl 1981, Kurzfassung gelesen): Zulässigkeit des Folgers, Dual-Zulässigkeit A^T λ − μ = −f und Komplementarität
λ_i·Schlupf_i = 0, μ_j·y_j = 0, je Paar eine Binärvariable. Mit M^P (Schlupf und y) und M^D (λ und μ):
    Schlupf_i <= M^P (1 − z_i),  λ_i <= M^D z_i,  y_j <= M^P w_j,  μ_j <= M^D (1 − w_j).
Das MIP bildet den optimistischen Fall ab: unter mehreren optimalen Reaktionen wählt der Führer die für ihn beste.

Jede Zeilenfamilie ist eine eigene Einheit (`add_*`); `build_kkt` ruft sie der Reihe nach auf. Die Wahrheit ist die Aufzählung aller Führerentscheidungen mit exaktem Folger
(Ecken-Aufzählung, als zweites Verfahren `linprog`). Scipy (HiGHS) wird erst in den Funktionen importiert, die es brauchen."""

import itertools
from dataclasses import dataclass

import numpy as np

import eum_constants as C
from eum_scenario import Problem, all_decisions

FAMILIEN = ("primal", "schlupf", "dual_m", "station", "y_m", "mu_m")  # Zeilenfamilien des Folgers, jede abschaltbar (Zweig-Test)


# ======================================================================================================================================
# Modellbau: je Zeilenfamilie eine Einheit
# ======================================================================================================================================
@dataclass(frozen=True)
class Layout:
    p: int
    n: int
    m: int

    @property
    def ix(self):
        return 0

    @property
    def iy(self):
        return self.p

    @property
    def il(self):
        return self.p + self.n

    @property
    def imu(self):
        return self.p + self.n + self.m

    @property
    def iz(self):
        return self.p + 2 * self.n + self.m

    @property
    def iw(self):
        return self.p + 2 * self.n + 2 * self.m

    @property
    def nv(self):
        return self.p + 3 * self.n + 2 * self.m


def make_layout(P: Problem) -> Layout:
    return Layout(P.p, P.n, P.m)


class Rows:
    """Sammelt Nebenbedingungszeilen lo <= Zeile·v <= hi."""

    def __init__(self, nv: int):
        self.nv = nv
        self.rows: list = []
        self.lo: list = []
        self.hi: list = []

    def add(self, coefs, lo, hi):
        r = np.zeros(self.nv)
        for k, v in coefs:
            r[k] += v
        self.rows.append(r)
        self.lo.append(lo)
        self.hi.append(hi)

    def __len__(self):
        return len(self.rows)


def add_primal_feasibility(rows: Rows, P: Problem, L: Layout):
    """Zulässigkeit des Folgers: B x + A y <= b."""
    for i in range(P.m):
        co = [(L.ix + j, P.B[i, j]) for j in range(P.p) if P.B[i, j]] + [(L.iy + j, P.A[i, j]) for j in range(P.n) if P.A[i, j]]
        rows.add(co, -np.inf, P.b[i])


def add_slack_bigm(rows: Rows, P: Problem, L: Layout, Mp: float):
    """Komplementarität, primale Seite: Schlupf_i = b_i − (B x + A y)_i  <=  M^P (1 − z_i)."""
    for i in range(P.m):
        co = [(L.ix + j, -P.B[i, j]) for j in range(P.p) if P.B[i, j]] + [(L.iy + j, -P.A[i, j]) for j in range(P.n) if P.A[i, j]] + [(L.iz + i, Mp)]
        rows.add(co, -np.inf, Mp - P.b[i])


def add_dual_bigm(rows: Rows, P: Problem, L: Layout, Md: float):
    """Komplementarität, duale Seite zu den Zeilen: λ_i <= M^D z_i."""
    for i in range(P.m):
        rows.add([(L.il + i, 1.0), (L.iz + i, -Md)], -np.inf, 0.0)


def add_stationarity(rows: Rows, P: Problem, L: Layout):
    """Dual-Zulässigkeit: A^T λ − μ = −f."""
    for j in range(P.n):
        co = [(L.il + i, P.A[i, j]) for i in range(P.m) if P.A[i, j]] + [(L.imu + j, -1.0)]
        rows.add(co, -P.f[j], -P.f[j])


def add_y_bigm(rows: Rows, P: Problem, L: Layout, Mp: float):
    """Komplementarität, primale Seite zu y >= 0: y_j <= M^P w_j."""
    for j in range(P.n):
        rows.add([(L.iy + j, 1.0), (L.iw + j, -Mp)], -np.inf, 0.0)


def add_mu_bigm(rows: Rows, P: Problem, L: Layout, Md: float):
    """Komplementarität, duale Seite zu y >= 0: μ_j <= M^D (1 − w_j)."""
    for j in range(P.n):
        rows.add([(L.imu + j, 1.0), (L.iw + j, Md)], -np.inf, Md)


def add_leader_rows(rows: Rows, P: Problem, L: Layout):
    """Nebenbedingungen des Führers auf x."""
    for coef, h in P.extra:
        rows.add([(L.ix + j, v) for j, v in enumerate(coef) if v], -np.inf, h)


@dataclass
class KktModel:
    c: np.ndarray
    A: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    integrality: np.ndarray
    layout: Layout


def build_kkt(P: Problem, Mp: float, Md: float, omit=(), scaled: bool = False) -> KktModel:
    """Baut das MIP. `omit`: Namen aus FAMILIEN, deren Zeilen weggelassen werden (Zweig- und Fehlerfinder-Tests). `scaled`: jede Zeile durch ihren größten Betrag teilen."""
    L = make_layout(P)
    rows = Rows(L.nv)
    steps = (
        ("primal", lambda: add_primal_feasibility(rows, P, L)),
        ("schlupf", lambda: add_slack_bigm(rows, P, L, Mp)),
        ("dual_m", lambda: add_dual_bigm(rows, P, L, Md)),
        ("station", lambda: add_stationarity(rows, P, L)),
        ("y_m", lambda: add_y_bigm(rows, P, L, Mp)),
        ("mu_m", lambda: add_mu_bigm(rows, P, L, Md)),
    )
    for name, step in steps:
        if name not in omit:
            step()
    add_leader_rows(rows, P, L)
    c = np.zeros(L.nv)
    c[L.ix : L.ix + P.p] = P.a
    c[L.iy : L.iy + P.n] = P.d
    A = np.array(rows.rows) if rows.rows else np.zeros((0, L.nv))
    lo = np.array(rows.lo, float)
    hi = np.array(rows.hi, float)
    if scaled and len(A):
        s = np.abs(A).max(axis=1)
        s[s == 0] = 1.0
        A = A / s[:, None]
        lo, hi = lo / s, hi / s
    lb = np.zeros(L.nv)
    ub = np.full(L.nv, np.inf)
    ub[L.ix : L.ix + P.p] = P.U
    ub[L.iz :] = 1.0
    integ = np.zeros(L.nv)
    if P.x_integer:
        integ[L.ix : L.ix + P.p] = 1
    integ[L.iz :] = 1
    return KktModel(c, A, lo, hi, lb, ub, integ, L)


@dataclass
class MipRun:
    status: int  # scipy.optimize.milp: 0 optimal, 1 Limit, 2 unzulässig, 3 unbeschränkt, 4 sonstiges (HiGHS „Solve error“)
    message: str
    value: float | None
    x: np.ndarray | None
    y: np.ndarray | None
    lam: np.ndarray | None
    mu: np.ndarray | None


def solve_kkt(P: Problem, Mp: float, Md: float, time_limit: float = C.TIME_LIMIT, omit=(), scaled: bool = False) -> MipRun:
    """Löst das MIP mit HiGHS (scipy.optimize.milp, `mip_rel_gap = 0`). Der Status wird nie umgedeutet: nur 0 heißt „vom Löser als optimal gemeldet“."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix

    M = build_kkt(P, Mp, Md, omit=omit, scaled=scaled)
    res = milp(
        M.c,
        constraints=LinearConstraint(csr_matrix(M.A), M.lo, M.hi),
        bounds=Bounds(M.lb, M.ub),
        integrality=M.integrality,
        options=dict(mip_rel_gap=0.0, time_limit=time_limit, disp=False),
    )
    L = M.layout
    if res.x is None or res.status not in (0, 1):
        return MipRun(int(res.status), str(res.message), None, None, None, None, None)
    return MipRun(
        int(res.status),
        str(res.message),
        float(res.fun),
        res.x[L.ix : L.ix + P.p].copy(),
        res.x[L.iy : L.iy + P.n].copy(),
        res.x[L.il : L.il + P.m].copy(),
        res.x[L.imu : L.imu + P.n].copy(),
    )


# ======================================================================================================================================
# Wahrheit: Aufzählung der Führerentscheidungen mit exaktem Folger
# ======================================================================================================================================
def follower_lp(P: Problem, x, method: str = "highs-ds"):
    from scipy.optimize import linprog

    x = np.asarray(x, float)
    return linprog(P.f, A_ub=P.A, b_ub=P.b - P.B @ x, bounds=[(0, None)] * P.n, method=method)


@dataclass
class Truth:
    xs: np.ndarray  # alle Führerentscheidungen (Zeilen)
    feas: np.ndarray  # Folger zulässig?
    vstar: np.ndarray  # Optimalwert des Folgers
    fopt: np.ndarray  # Führerziel bei optimistischer Reaktion (inf, wo der Folger unzulässig ist)
    fpes: np.ndarray  # Führerziel bei pessimistischer Reaktion

    @property
    def opt(self) -> float:
        return float(self.fopt[self.feas].min()) if self.feas.any() else float("inf")

    @property
    def pes(self) -> float:
        return float(self.fpes[self.feas].min()) if self.feas.any() else float("inf")

    @property
    def x_opt(self) -> np.ndarray:
        return self.xs[int(np.argmin(np.where(self.feas, self.fopt, np.inf)))]


def truth_lp(P: Problem, xs=None) -> Truth:
    """Wahrheit mit einem LP je Entscheidung (zweites Verfahren): v*, dann min und max von d·y über die optimalen Reaktionen."""
    from scipy.optimize import linprog

    xs = all_decisions(P) if xs is None else np.asarray(xs, float)
    S = len(xs)
    feas = np.zeros(S, bool)
    vstar = np.full(S, np.inf)
    fopt = np.full(S, np.inf)
    fpes = np.full(S, np.inf)
    for k, x in enumerate(xs):
        r = follower_lp(P, x)
        if r.status != 0:
            continue
        feas[k] = True
        vstar[k] = r.fun
        rhs = P.b - P.B @ x
        A2 = np.vstack([P.A, P.f[None, :]])
        b2 = np.append(rhs, r.fun + 1e-9 * (1 + abs(r.fun)))
        r1 = linprog(P.d, A_ub=A2, b_ub=b2, bounds=[(0, None)] * P.n, method="highs-ds")
        r2 = linprog(-P.d, A_ub=A2, b_ub=b2, bounds=[(0, None)] * P.n, method="highs-ds")
        fopt[k] = float(P.a @ x) + r1.fun
        fpes[k] = float(P.a @ x) - r2.fun
    return Truth(xs, feas, vstar, fopt, fpes)


def truth_vertices(P: Problem, xs=None) -> Truth:
    """Wahrheit durch Ecken-Aufzählung des Folger-Polyeders, für alle Entscheidungen gleichzeitig. Voraussetzung: der Folger ist beschränkt (Zufalls-LP, Zwei Wege)."""
    xs = all_decisions(P) if xs is None else np.asarray(xs, float)
    m, n = P.m, P.n
    G = np.vstack([P.A, -np.eye(n)])
    H = np.hstack([P.b[None, :] - xs @ P.B.T, np.zeros((len(xs), n))])
    of, od = [], []
    for I in itertools.combinations(range(m + n), n):
        Gi = G[list(I), :]
        if abs(np.linalg.det(Gi)) < 1e-9:
            continue
        Y = H[:, list(I)] @ np.linalg.inv(Gi).T
        okm = ((H - Y @ G.T) >= -1e-9).all(axis=1)
        of.append(np.where(okm, Y @ P.f, np.inf))
        od.append(Y @ P.d)
    of, od = np.array(of), np.array(od)
    vstar = of.min(axis=0)
    feas = np.isfinite(vstar)
    optmask = of <= (vstar + 1e-8 * (1 + np.abs(np.where(feas, vstar, 0.0))))[None, :]
    base = xs @ P.a
    fopt = np.where(feas, base + np.where(optmask, od, np.inf).min(axis=0), np.inf)
    fpes = np.where(feas, base + np.where(optmask, od, -np.inf).max(axis=0), np.inf)
    return Truth(xs, feas, vstar, fopt, fpes)


def truth(P: Problem) -> Truth:
    """Wahrheit mit dem schnellen Verfahren, wo es anwendbar ist (wenige Basen), sonst mit je einem LP."""
    from math import comb

    if comb(P.m + P.n, P.n) <= 200:
        return truth_vertices(P)
    return truth_lp(P)


def follower_deviation(P: Problem, x, y) -> tuple[float, float]:
    """(Abweichung, v*): Folgerkosten der gemeldeten Reaktion minus Optimum bei der gemeldeten Entscheidung, und dieses Optimum.
    Ist der Folger bei der gemeldeten Entscheidung unzulässig, ist die Abweichung inf."""
    xr = np.rint(np.asarray(x, float)) if P.x_integer else np.asarray(x, float)
    r = follower_lp(P, xr)
    if r.status != 0:
        return float("inf"), 0.0
    return float(P.f @ np.asarray(y, float) - r.fun), float(r.fun)


def classify_run(run: MipRun, opt: float, P: Problem | None = None) -> str:
    """Kennbuchstabe (siehe C.CODE): r richtig, u unzulässig, a abgeschnitten, g zu gut (klar keine Reaktion), k zu gut (Abweichung im Rahmen der Löser-Toleranz),
    4 Status 4 oder sonstiger Fehlschlag, t Zeitlimit. Immer gegen die Wahrheit `opt`, relative Toleranz C.TOL_REL."""
    if run.status == 2:
        return "u"
    if run.status == 1:
        return "t"
    if run.status != 0 or run.value is None:
        return "4"
    tol = C.TOL_REL * (1 + abs(opt))
    if abs(run.value - opt) <= tol:
        return "r"
    if run.value > opt:
        return "a"
    if P is None:
        return "g"
    dev, vstar = follower_deviation(P, run.x, run.y)
    return "g" if dev > C.KLAR_REL * (1 + abs(vstar)) else "k"


def klasse_of(code: str) -> str:
    return C.CODE[code]


# ======================================================================================================================================
# Was überlebt welches M? (aus der Definition, ohne MIP)
# ======================================================================================================================================
def min_dual_bound(P: Problem, x) -> float | None:
    """Kleinstes t, für das es eine optimale Dual-Lösung (λ, μ) mit allen Einträgen <= t gibt (LP über die Duale mit komplementärem Schlupf). None, wenn der Folger bei x unzulässig ist."""
    from scipy.optimize import linprog

    x = np.asarray(x, float)
    r = follower_lp(P, x)
    if r.status != 0:
        return None
    m, n = P.m, P.n
    slack = P.b - P.B @ x - P.A @ r.x
    nv = m + n + 1
    c = np.zeros(nv)
    c[-1] = 1.0
    Aeq, beq = [], []
    for j in range(n):
        row = np.zeros(nv)
        row[:m] = P.A[:, j]
        row[m + j] = -1.0
        Aeq.append(row)
        beq.append(-P.f[j])
    bounds = [(0, None)] * (m + n + 1)
    for i in range(m):
        if slack[i] > 1e-9:
            bounds[i] = (0, 0)
    for j in range(n):
        if r.x[j] > 1e-9:
            bounds[m + j] = (0, 0)
    Aub = []
    for k in range(m + n):
        row = np.zeros(nv)
        row[k] = 1.0
        row[-1] = -1.0
        Aub.append(row)
    res = linprog(c, A_ub=np.array(Aub), b_ub=np.zeros(m + n), A_eq=np.array(Aeq), b_eq=np.array(beq), bounds=bounds, method="highs-ds")
    return float(res.fun)


def min_primal_bound(P: Problem, x) -> float | None:
    """Kleinstes t, für das es eine optimale Reaktion y mit y_j <= t und Schlupf_i <= t gibt (LP). None, wenn der Folger bei x unzulässig ist."""
    from scipy.optimize import linprog

    x = np.asarray(x, float)
    r = follower_lp(P, x)
    if r.status != 0:
        return None
    rhs = P.b - P.B @ x
    n, m = P.n, P.m
    nv = n + 1
    c = np.zeros(nv)
    c[-1] = 1.0
    A_ub, b_ub = [], []
    for i in range(m):  # A y <= rhs
        A_ub.append(np.append(P.A[i], 0.0))
        b_ub.append(rhs[i])
    A_ub.append(np.append(P.f, 0.0))  # optimal: f·y <= v*
    b_ub.append(r.fun + 1e-9 * (1 + abs(r.fun)))
    for j in range(n):  # y_j <= t
        row = np.zeros(nv)
        row[j] = 1.0
        row[-1] = -1.0
        A_ub.append(row)
        b_ub.append(0.0)
    for i in range(m):  # rhs_i − A_i y <= t
        A_ub.append(np.append(-P.A[i], -1.0))
        b_ub.append(-rhs[i])
    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=[(0, None)] * nv, method="highs-ds")
    return float(res.fun)


def survives(P: Problem, x, Mp: float, Md: float) -> bool:
    """Gibt es bei der Entscheidung x eine optimale Reaktion und eine optimale Duale innerhalb der Schranken? (Primale und duale Seite sind unabhängig.)"""
    tp, td = min_primal_bound(P, x), min_dual_bound(P, x)
    return tp is not None and td is not None and tp <= Mp + 1e-9 and td <= Md + 1e-9


def restricted_leader_value(P: Problem, x, Mp: float) -> float | None:
    """Bestes Führerziel a·x + d·y über die optimalen Reaktionen y mit y_j <= Mp und Schlupf_i <= Mp (optimistisch, unter den Schranken von M^P)."""
    from scipy.optimize import linprog

    x = np.asarray(x, float)
    r = follower_lp(P, x)
    if r.status != 0:
        return None
    rhs = P.b - P.B @ x
    A_ub = np.vstack([P.A, P.f[None, :], -P.A])
    b_ub = np.concatenate([rhs, [r.fun + 1e-9 * (1 + abs(r.fun))], Mp - rhs])
    res = linprog(P.d, A_ub=A_ub, b_ub=b_ub, bounds=[(0, Mp)] * P.n, method="highs-ds")
    if res.status != 0:
        return None
    return float(P.a @ x) + float(res.fun)


def predict_mip_value(P: Problem, Mp: float, Md: float, xs=None) -> tuple[float | None, np.ndarray | None]:
    """Was das MIP bei exakter Rechnung meldet: das beste Führerziel über die Entscheidungen, die bei (M^P, M^D) überleben. (None, None): keine überlebt (unzulässig)."""
    xs = all_decisions(P) if xs is None else np.asarray(xs, float)
    best, bx = None, None
    for x in xs:
        if not survives(P, x, Mp, Md):
            continue
        v = restricted_leader_value(P, x, Mp)
        if v is not None and (best is None or v < best):
            best, bx = v, x
    return best, bx


def dual_vertices(P: Problem) -> list:
    """Ecken des Dual-Polyeders {λ >= 0, μ = A^T λ + f >= 0}: Liste von (λ, μ). Wirft ValueError, wenn zu viele Basen (C.SAFE_M_LIMIT)."""
    from math import comb

    m, n = P.m, P.n
    if comb(m + n, m) > C.SAFE_M_LIMIT:
        raise ValueError(f"zu viele Basen ({comb(m + n, m)}) für die Ecken-Aufzählung")
    Gd = np.vstack([np.eye(m), P.A.T])
    gd = np.concatenate([np.zeros(m), -P.f])
    out = []
    for I in itertools.combinations(range(m + n), m):
        Gi = Gd[list(I), :]
        if abs(np.linalg.det(Gi)) < 1e-9:
            continue
        lam = np.linalg.solve(Gi, gd[list(I)])
        if (Gd @ lam - gd >= -1e-9).all():
            if not any(np.allclose(lam, o[0]) for o in out):
                out.append((lam, P.A.T @ lam + P.f))
    return out


def safe_M(P: Problem, xlo: float | None = None, xhi: float | None = None) -> tuple[float, float]:
    """Sicheres M für lineare, beschränkte Folger mit x nur rechts: M^D = größter Eintrag über die Ecken des Dual-Polyeders; M^P = größtes y_j bzw. größter Schlupf
    über alle zulässigen (x, y) mit x in [xlo, xhi] (je ein LP). Gibt (M^P, M^D) zurück."""
    from scipy.optimize import linprog

    xlo = 0.0 if xlo is None else xlo
    xhi = float(P.U) if xhi is None else xhi
    Md = 0.0
    for lam, mu in dual_vertices(P):
        Md = max(Md, float(lam.max()), float(mu.max()))
    Mp = 0.0
    Aub = np.hstack([P.B, P.A])
    bnds = [(xlo, xhi)] * P.p + [(0, None)] * P.n
    for j in range(P.n):
        cc = np.zeros(P.p + P.n)
        cc[P.p + j] = -1.0
        Mp = max(Mp, -linprog(cc, A_ub=Aub, b_ub=P.b, bounds=bnds, method="highs-ds").fun)
    for i in range(P.m):
        cc = np.concatenate([P.B[i], P.A[i]])
        Mp = max(Mp, P.b[i] - linprog(cc, A_ub=Aub, b_ub=P.b, bounds=bnds, method="highs-ds").fun)
    return float(Mp), float(Md)


# ======================================================================================================================================
# Ohne M: alle Komplementaritätsmuster
# ======================================================================================================================================
@dataclass
class PatternResult:
    best: float  # bestes Führerziel über alle zulässigen Muster (inf: keines)
    n_feasible: int
    calls: int  # Löser-Aufrufe (2^(m+n))
    patterns: list  # (Muster, Zielwert oder None) je Aufruf


def n_patterns(P: Problem) -> int:
    return 2 ** (P.m + P.n)


def pattern_enumeration(P: Problem) -> PatternResult:
    """M-frei: je Zeile λ_i = 0 oder Schlupf_i = 0, je Variable y_j = 0 oder μ_j = 0 (2^(m+n) Muster), je Muster ein MILP ohne Big-M."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix

    if n_patterns(P) > C.MUSTER_LIMIT:
        raise ValueError(f"{n_patterns(P)} Muster: zu viele zum Aufzählen")
    m, n, p = P.m, P.n, P.p
    nv = p + n + m + n
    ix, iy, il, imu = 0, p, p + n, p + n + m
    base, lo0, hi0 = [], [], []
    for i in range(m):
        r = np.zeros(nv)
        r[ix : ix + p] = P.B[i]
        r[iy : iy + n] = P.A[i]
        base.append(r)
        lo0.append(-np.inf)
        hi0.append(P.b[i])
    for j in range(n):
        r = np.zeros(nv)
        r[il : il + m] = P.A[:, j]
        r[imu + j] = -1.0
        base.append(r)
        lo0.append(-P.f[j])
        hi0.append(-P.f[j])
    for coef, h in P.extra:
        r = np.zeros(nv)
        r[ix : ix + p] = coef
        base.append(r)
        lo0.append(-np.inf)
        hi0.append(h)
    c = np.zeros(nv)
    c[ix : ix + p] = P.a
    c[iy : iy + n] = P.d
    lb = np.zeros(nv)
    ub = np.full(nv, np.inf)
    ub[ix : ix + p] = P.U
    integ = np.zeros(nv)
    if P.x_integer:
        integ[ix : ix + p] = 1
    best, nz, calls, out = np.inf, 0, 0, []
    for pat in itertools.product((0, 1), repeat=m + n):
        rows, lo, hi = list(base), list(lo0), list(hi0)
        for i in range(m):
            r = np.zeros(nv)
            if pat[i] == 0:  # λ_i = 0
                r[il + i] = 1.0
                lo.append(0.0)
                hi.append(0.0)
            else:  # Schlupf_i = 0
                r[ix : ix + p] = P.B[i]
                r[iy : iy + n] = P.A[i]
                lo.append(P.b[i])
                hi.append(P.b[i])
            rows.append(r)
        for j in range(n):
            r = np.zeros(nv)
            r[iy + j if pat[m + j] == 0 else imu + j] = 1.0  # y_j = 0 oder μ_j = 0
            rows.append(r)
            lo.append(0.0)
            hi.append(0.0)
        res = milp(
            c,
            constraints=LinearConstraint(csr_matrix(np.array(rows)), lo, hi),
            bounds=Bounds(lb, ub),
            integrality=integ,
            options=dict(mip_rel_gap=0.0, disp=False),
        )
        calls += 1
        if res.status == 0:
            nz += 1
            best = min(best, float(res.fun))
            out.append((pat, float(res.fun)))
        else:
            out.append((pat, None))
    return PatternResult(float(best), nz, calls, out)


def high_point_value(P: Problem) -> float | None:
    """High-Point-Relaxation: nur die Zulässigkeit des Folgers, keine Optimalität (alle Komplementaritätszeilen weggelassen). Untere Schranke der Bilevel-Lösung."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    p, n = P.p, P.n
    c = np.concatenate([P.a, P.d])
    rows = [np.hstack([P.B, P.A])]
    lo = [np.full(P.m, -np.inf)]
    hi = [P.b]
    for coef, h in P.extra:
        rows.append(np.concatenate([np.asarray(coef, float), np.zeros(n)])[None, :])
        lo.append(np.array([-np.inf]))
        hi.append(np.array([h]))
    integ = np.concatenate([np.ones(p) if P.x_integer else np.zeros(p), np.zeros(n)])
    res = milp(
        c,
        constraints=LinearConstraint(np.vstack(rows), np.concatenate(lo), np.concatenate(hi)),
        bounds=Bounds(np.zeros(p + n), np.concatenate([np.full(p, P.U), np.full(n, np.inf)])),
        integrality=integ,
        options=dict(mip_rel_gap=0.0, disp=False),
    )
    return float(res.fun) if res.status == 0 else None


# ======================================================================================================================================
# Regeln für M und Zufalls-LP-Messung je Instanz
# ======================================================================================================================================
def rule_M(P: Problem, rule: str, safe: tuple | None = None) -> tuple[float, float]:
    """(M^P, M^D) nach einer der Regeln aus C.REGELN. `safe` = (M^P, M^D) des sicheren M (wird für „sicher“ und „halb_sicher“ gebraucht)."""
    if rule == "regel_max_b":
        v = float(P.b.max())
        return v, v
    if rule == "regel_10_max_daten":
        v = 10.0 * max(np.abs(P.f).max(), P.b.max(), np.abs(P.A).max(), np.abs(P.B).max())
        return float(v), float(v)
    if rule == "halb_sicher":
        v = 0.5 * max(safe)
        return v, v
    if rule == "sicher":
        return safe
    raise ValueError(rule)


def measure_instance(P: Problem, raster=C.M_RASTER, rules=C.REGELN, with_safe: bool = True) -> dict:
    """Misst eine Instanz: Wahrheit und je Einstellung (gemeinsames M aus dem Raster, Regeln) den Kennbuchstaben des MIP-Laufs. Rückgabe:
    {"opt": Wahrheit, "pes": ..., "codes": {Schlüssel: Buchstabe}, "retry": {Schlüssel: Buchstabe nach Wiederholung mit Zeilenskalierung (nur bei Status 4)}, "hp": High-Point-Wert}."""
    t = truth(P)
    opt = t.opt
    codes, retry, values = {}, {}, {}
    for M in raster:
        run = solve_kkt(P, float(M), float(M))
        key = str(int(M))
        codes[key] = classify_run(run, opt, P)
        values[key] = run.value
        if codes[key] == "4":
            retry[key] = classify_run(solve_kkt(P, float(M), float(M), scaled=True), opt, P)
    if with_safe:
        safe = safe_M(P)
        for rule in rules:
            Mp, Md = rule_M(P, rule, safe)
            run = solve_kkt(P, Mp, Md)
            codes[rule] = classify_run(run, opt, P)
            values[rule] = run.value
            if codes[rule] == "4":
                retry[rule] = classify_run(solve_kkt(P, Mp, Md, scaled=True), opt, P)
    return {"opt": opt, "pes": t.pes, "codes": codes, "retry": retry, "values": values, "hp": high_point_value(P)}
