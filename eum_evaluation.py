"""Kennzahlen, Verdikte und Zugriff auf die eingefrorenen Messreihen.

Jedes Verdikt ist eine reine Funktion `verdict_*(...) -> (Art, Text)`; die App ruft `getattr(st, Art)(Text)`. Alle Zahlen im Text kommen aus der Rechnung
(Hauptansicht, live) oder aus `eum_frozen.json` (Erzeuger `tools/eum_make_tables.py`); `tests/test_verdicts.py` und `tests/test_claims.py` prüfen sie."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import eum_algorithm as A
import eum_constants as C
import eum_scenario as S

FROZEN_PATH = Path(__file__).with_name("eum_frozen.json")


# ======================================================================================================================================
# Zahlenformat
# ======================================================================================================================================
def de(x, nd: int = 4) -> str:
    """Zahl mit deutschem Dezimalkomma; ganze Zahlen ohne Nachkommastellen, sonst höchstens `nd` signifikante Stellen."""
    if x is None:
        return "–"
    if float(x) == int(round(float(x))) and abs(float(x)) < 1e15:
        return str(int(round(float(x))))
    return f"{float(x):.{nd}g}".replace(".", ",")


def tausend(n: int) -> str:
    """33554432 -> '33 554 432' (geschütztes Leerzeichen)."""
    return f"{n:,}".replace(",", " ")


# ======================================================================================================================================
# Hauptansicht „Zwei Wege“ (live)
# ======================================================================================================================================
@dataclass(frozen=True)
class Settings:
    skala: float = C.DEFAULT_SKALA
    mp: float = C.DEFAULT_MP
    md: float = C.DEFAULT_MD
    inst: int = C.DEFAULT_INST
    netz: int = C.DEFAULT_NETZ


@dataclass
class MainAnalysis:
    settings: Settings
    rows: list  # je Entscheidung: x, feasible, y, vstar, F, need_mp, need_md, survives
    opt: float
    x_opt: int
    run: A.MipRun
    code: str
    safe: tuple  # (M^P, M^D) des sicheren M
    dev: float | None  # Folger-Abweichung der gemeldeten Reaktion (nur bei „zu gut“)
    vstar_reported: float | None


def analyse_main(s: Settings) -> MainAnalysis:
    P = S.zwei_wege(s.skala)
    t = A.truth(P)
    rows = []
    for k, x in enumerate(t.xs):
        if not t.feas[k]:
            rows.append(dict(x=int(x[0]), feasible=False, y=None, vstar=None, F=None, need_mp=None, need_md=None, survives=False))
            continue
        y = A.follower_lp(P, x).x
        tp, td = A.min_primal_bound(P, x), A.min_dual_bound(P, x)
        rows.append(
            dict(x=int(x[0]), feasible=True, y=(float(y[0]), float(y[1])), vstar=float(t.vstar[k]), F=float(t.fopt[k]), need_mp=tp, need_md=td, survives=tp <= s.mp + 1e-9 and td <= s.md + 1e-9)
        )
    run = A.solve_kkt(P, float(s.mp), float(s.md))
    code = A.classify_run(run, t.opt, P)
    dev = vstar = None
    if run.x is not None and run.y is not None:
        dev, vstar = A.follower_deviation(P, run.x, run.y)
    return MainAnalysis(s, rows, float(t.opt), int(t.x_opt[0]), run, code, A.safe_M(P), dev, vstar)


def survivors(a: MainAnalysis) -> list:
    return [r["x"] for r in a.rows if r["survives"]]


def verdict_main(a: MainAnalysis):
    """Verdikt der Hauptansicht: sagt, welche Entscheidungen bei (M^P, M^D) überleben, was das MIP meldet und was die Aufzählung."""
    s, run, opt = a.settings, a.run, a.opt
    best = next(r for r in a.rows if r["x"] == a.x_opt)
    need = f"M^P ≥ {de(best['need_mp'], 3)} und M^D ≥ {de(best['need_md'], 3)}"
    ueberlebt = survivors(a)
    ueb = ", ".join(f"x = {x}" for x in ueberlebt) if ueberlebt else "keine"
    gesetzt = f"M^P = {de(s.mp)}, M^D = {de(s.md)}"
    if a.code == "r":
        return "success", (
            f"Das MIP meldet {de(run.value)} bei x = {de(run.x[0])}, y = ({de(run.y[0])}, {de(run.y[1])}), gleich der Aufzählung ({de(opt)} bei x = {a.x_opt}). "
            f"Für x = {a.x_opt} braucht es {need}; gesetzt sind {gesetzt}. Überlebt haben: {ueb}."
        )
    if a.code == "a":
        return "warning", (
            f"Das MIP meldet {de(run.value)} statt {de(opt)}, mit Status {run.status} (Löser meldet „optimal“, nichts deutet auf das Abschneiden hin). "
            f"Überlebt haben nur: {ueb}. Die beste Entscheidung x = {a.x_opt} braucht {need}; gesetzt sind {gesetzt}."
        )
    if a.code == "u":
        kleinste = min(r["need_md"] for r in a.rows if r["feasible"])
        return "warning", (
            f"Das MIP ist unzulässig (Status {run.status}), obwohl das Bilevel-Problem das Optimum {de(opt)} hat: keine Entscheidung überlebt bei {gesetzt}. "
            f"Schon die genügsamste Entscheidung braucht M^D ≥ {de(kleinste, 3)}; für das Optimum x = {a.x_opt} sind es {need}."
        )
    if a.code in ("g", "k"):
        return "error", (
            f"Das MIP meldet {de(run.value)} und liegt damit unter der Wahrheit {de(opt)}: bei x = {de(run.x[0])} ist y = ({de(run.y[0], 6)}, {de(run.y[1], 6)}) "
            f"keine Reaktion des Folgers (Folgerkosten {de(a.dev + a.vstar_reported, 6)}, sein Optimum bei diesem x ist {de(a.vstar_reported, 6)}). "
            f"Die Komplementarität ist nur noch bis auf M mal die Löser-Toleranz erzwungen ({gesetzt}); ob und wo das passiert, hängt an den Toleranzen des Lösers auf dieser Plattform."
        )
    if a.code == "4":
        return "warning", f"HiGHS meldet Status {run.status} („Solve error“) und liefert keine Lösung: ein Rechenfehler, kein Befund über das Problem ({gesetzt}). Eine Wiederholung mit gleichmäßig skalierten Zeilen steht in Experiment 1."
    return "warning", f"HiGHS hat das Zeitlimit erreicht (Status {run.status}); der Wert ist nicht bewiesen ({gesetzt})."


# ======================================================================================================================================
# Eingefrorene Messreihen
# ======================================================================================================================================
@lru_cache(maxsize=1)
def load_frozen() -> dict:
    return json.loads(FROZEN_PATH.read_text(encoding="utf-8"))


def class_counts(codes: str) -> dict:
    """Zählt die Kennbuchstaben (C.CODE) in Klassen; „zu_gut_klar“ = Buchstabe g (Folger-Abweichung groß), „zu_gut“ = g + k."""
    c = {k: 0 for k in C.KLASSEN}
    for ch in codes:
        c[C.CODE[ch]] += 1
    c["zu_gut_klar"] = codes.count("g")
    c["n"] = len(codes)
    return c


def counts_for(fro: dict, fam: str, key: str, sample: str = "A") -> dict:
    """Klassenzählung einer Familie ('lp1', 'lp100', 'netz') bei einem Schlüssel (str(M) oder Regelname)."""
    if fam == "netz":
        return class_counts("".join(i["codes"][key] for i in fro["netz"]["instanzen"]))
    return class_counts(fro[fam + sample]["codes"][key])


def retry_counts(fro: dict, fam: str, key: str, sample: str = "A") -> tuple:
    """(Zahl der Status-4-Läufe, davon nach Wiederholung mit zeilenskaliertem Modell richtig)."""
    if fam == "netz":
        r = [i["retry"].get(key) for i in fro["netz"]["instanzen"] if i["codes"][key] == "4"]
        return len(r), sum(1 for ch in r if ch == "r")
    s = fro[fam + sample]["retry"][key]
    c = fro[fam + sample]["codes"][key]
    n4 = c.count("4")
    return n4, sum(1 for ch, cc in zip(s, c) if cc == "4" and ch == "r")


def onset(fro: dict, fam: str, sample: str = "A"):
    """Kleinstes M des Rasters, bei dem mindestens ein Lauf „zu gut“ ist (None: keines)."""
    for M in C.M_RASTER:
        if counts_for(fro, fam, str(int(M)), sample)["zu_gut"] > 0:
            return M
    return None


def hp_counts(fro: dict, sample: str = "A") -> tuple:
    """High-Point-Relaxation (Zufalls-LP ×1): (Zahl der Instanzen mit besserem Wert als die Wahrheit, nie schlechter?, n)."""
    d = fro["lp1" + sample]
    zu_gut = sum(1 for h, o in zip(d["hp"], d["opt"]) if h < o - C.TOL_REL * (1 + abs(o)))
    nie = all(h <= o + C.TOL_REL * (1 + abs(o)) for h, o in zip(d["hp"], d["opt"]))
    return zu_gut, nie, d["n"]


def netz_ambig(fro: dict) -> int:
    """Gitternetz: Instanzen, in denen die pessimistische Wahrheit schlechter ist als die optimistische (das MIP liefert nur die optimistische)."""
    return sum(1 for i in fro["netz"]["instanzen"] if i["pes"] > i["opt"] + C.TOL_REL * (1 + abs(i["opt"])))


def _cls_text(c: dict) -> str:
    teile = [f"{c['unzulaessig']} unzulässig", f"{c['abgeschnitten']} abgeschnitten", f"{c['zu_gut']} zu gut", f"{c['status4']} Status 4"]
    if c["zeitlimit"]:
        teile.append(f"{c['zeitlimit']} Zeitlimit")
    return ", ".join(teile)


def verdict_welches_m(fro: dict, fam: str, M: float):
    """Experiment 1: Anteile der Klassen bei gemeinsamem M für eine Familie, mit unabhängiger Wiederholung (Satz B) bei der Zufalls-LP."""
    key = str(int(M))
    c = counts_for(fro, fam, key)
    satz = "Gitternetz, 60 Instanzen" if fam == "netz" else f"300 Instanzen, Satz A"
    text = f"{C.FAMILIEN[fam]}, M = {C.m_label(M)}: {c['richtig']} von {c['n']} richtig ({_cls_text(c)}; {satz})."
    if fam != "netz":
        cb = counts_for(fro, fam, key, "B")
        text += f" Unabhängige Wiederholung mit anderen Instanzen (Satz B): {cb['richtig']} von {cb['n']} richtig ({_cls_text(cb)})."
    kind = "error" if c["zu_gut"] > 0 else ("success" if c["richtig"] == c["n"] else "warning")
    return kind, text


def verdict_regel(fro: dict, scale: int, rule: str):
    """Experiment 2: eine Regel für M, bei beiden Skalen (Satz A, daneben Satz B)."""
    fam_a = f"lp{scale}"
    fam_b = "lp100" if scale == 1 else "lp1"
    ca, cb = counts_for(fro, fam_a, rule), counts_for(fro, fam_b, rule)
    ca_b, cb_b = counts_for(fro, fam_a, rule, "B"), counts_for(fro, fam_b, rule, "B")
    text = (
        f"{C.REGEL_NAMEN[rule]}: bei Kosten ×{scale} {ca['richtig']} von {ca['n']} richtig ({_cls_text(ca)}), bei ×{100 if scale == 1 else 1} {cb['richtig']} von {cb['n']} ({_cls_text(cb)}). "
        f"Wiederholung mit anderen Instanzen (Satz B): {ca_b['richtig']} bzw. {cb_b['richtig']} von {ca_b['n']}."
    )
    kind = "success" if min(ca["richtig"], cb["richtig"]) >= 0.95 * ca["n"] else "warning"
    return kind, text


def verdict_falle(fro: dict, M: float):
    """Experiment 3: „größeres M ist sicherer“ — wie viele Läufe bei diesem M einen Wert unter der Wahrheit melden, je Familie, mit Einsatz und Status 4."""
    key = str(int(M))
    c1, c100, cn = counts_for(fro, "lp1", key), counts_for(fro, "lp100", key), counts_for(fro, "netz", key)
    b1, b100 = counts_for(fro, "lp1", key, "B"), counts_for(fro, "lp100", key, "B")
    on = {f: onset(fro, f) for f in ("lp1", "lp100", "netz")}

    def ons(f):
        return "kein Fall im Raster" if on[f] is None else f"ab M = {C.m_label(on[f])}"

    text = (
        f"M = {C.m_label(M)}: Wert unter der Wahrheit in {c1['zu_gut']} von {c1['n']} Läufen bei Kosten ×1 (Satz B: {b1['zu_gut']}), {c100['zu_gut']} von {c100['n']} bei ×100 (Satz B: {b100['zu_gut']}), "
        f"{cn['zu_gut']} von {cn['n']} im Gitternetz. Einsatz (kleinstes M des Rasters mit mindestens einem Fall, Satz A): ×1 {ons('lp1')}, ×100 {ons('lp100')}, Gitternetz {ons('netz')}. "
        f"Status 4 bei diesem M: {c1['status4']} (×1), {c100['status4']} (×100), {cn['status4']} (Gitternetz)."
    )
    kind = "error" if (c1["zu_gut"] + c100["zu_gut"] + cn["zu_gut"]) > 0 else "info"
    return kind, text


def verdict_sicher(fro: dict):
    """Experiment 4: sicheres M und halbes sicheres M, beide Skalen (Satz A)."""
    s1, s100 = counts_for(fro, "lp1", "sicher"), counts_for(fro, "lp100", "sicher")
    h1, h100 = counts_for(fro, "lp1", "halb_sicher"), counts_for(fro, "lp100", "halb_sicher")
    r1, r100 = retry_counts(fro, "lp1", "sicher"), retry_counts(fro, "lp100", "sicher")
    text = (
        f"Sicheres M (Ecken des Dual-Polyeders): bei Kosten ×1 {s1['richtig']} von {s1['n']} richtig, bei ×100 {s100['richtig']} von {s100['n']} (Satz A; Status 4: {s1['status4']} und {s100['status4']}, "
        f"nach Wiederholung mit skalierten Zeilen richtig: {r1[1]} und {r100[1]}). Halbes sicheres M: {h1['richtig']} bzw. {h100['richtig']} von {h1['n']}."
    )
    return "success", text


def verdict_muster(fro: dict):
    """Experiment 5: M-freie Aufzählung der Muster."""
    m = fro["muster"]
    aufrufe = m["aufrufe_je_instanz"][0]
    mittel = sum(m["zulaessige_muster"]) / len(m["zulaessige_muster"])
    kind = "success" if m["richtig"] == m["n"] else "warning"
    return kind, (
        f"Zufalls-LP, Kosten ×1: {m['richtig']} von {m['n']} Instanzen richtig, mit {aufrufe} Löser-Aufrufen je Instanz gegen 1 beim Big-M-MIP (im Mittel {de(mittel, 3)} zulässige Muster). "
        f"Gitternetz: 2^25 = {tausend(2**25)} Muster, nicht aufzählbar."
    )


def probieren(md_start: float = 25.0, mp: float = 200.0, faktor: float = 2.0, grenze: int = 6):
    """Pineda/Morales: „M^D verdoppeln, bis sich der Wert nicht mehr ändert“. Gibt die Folge [(M^D, Wert)] bis zum Stillstand zurück."""
    P = S.pineda_morales()
    folge = []
    md = md_start
    for _ in range(grenze):
        run = A.solve_kkt(P, mp, md)
        folge.append((md, None if run.value is None else -run.value))
        if len(folge) >= 2 and folge[-1][1] is not None and folge[-2][1] is not None and abs(folge[-1][1] - folge[-2][1]) < 1e-9:
            break
        md *= faktor
    return folge


PM_WAHRHEIT = 102.0  # x = 2, y = 100: y(x) = max(0, 100 (x − 1)), Zielwert x + y; selbst nachgerechnet (tests/test_algorithm.py)


def verdict_pm(md: float, mp: float, wert):
    if wert is None:
        return "warning", f"Pineda/Morales mit M^P = {de(mp)}, M^D = {de(md)}: das MIP ist unzulässig oder liefert keine Lösung."
    if abs(wert - PM_WAHRHEIT) < 1e-5:
        return "success", f"Pineda/Morales mit M^P = {de(mp)}, M^D = {de(md)}: das MIP meldet {de(wert)}, die Wahrheit. Der Dualpreis 1 / 0,01 = 100 passt unter M^D."
    return "warning", (
        f"Pineda/Morales mit M^P = {de(mp)}, M^D = {de(md)}: das MIP meldet {de(wert)} mit Status 0, die Wahrheit ist {de(PM_WAHRHEIT)}. "
        f"Der Dualpreis des Folgers bei x = 2 ist 1 / 0,01 = 100 und liegt über M^D: x = 2 wurde abgeschnitten."
    )


def verdict_probieren(folge: list):
    """„M^D verdoppeln, bis sich nichts mehr ändert“ bleibt hier bei einem falschen Wert stehen."""
    w = folge[-1][1]
    pfad = ", ".join(f"M^D = {de(m)}: {de(v)}" for m, v in folge)
    if w is not None and abs(w - PM_WAHRHEIT) < 1e-5:
        return "success", f"Probieren (M^P = 200; {pfad}) endet beim richtigen Wert {de(w)}."
    return "warning", f"Probieren (M^P = 200; {pfad}) hört beim Wert {de(w)} auf, weil sich nichts mehr ändert; richtig ist {de(PM_WAHRHEIT)} (ab M^D = 100). Ein „M erhöhen, bis sich nichts mehr ändert“ ist hier kein Beweis."
