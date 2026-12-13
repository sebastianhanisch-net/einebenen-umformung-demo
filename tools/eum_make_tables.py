"""Erzeugt die eingefrorene Ergebnisdatei `eum_frozen.json` (alle Zahlen der Experimente, die sich nicht live rechnen lassen) und prüft sie.

ENTSCHEIDUNGSKRITERIEN, VOR DEM ERSTEN LAUF FESTGELEGT (2026-12-13). Sie bestimmen, welche Aussagen in README und App stehen dürfen:
  K1  Kernbotschaft „M ist eine Annahme über die Daten“ gilt, wenn bei Kosten ×1 (Satz A) M = 10 in weniger als der Hälfte der 300 Instanzen richtig ist und
      M = 60 bis 1000 in mindestens 99 % richtig; sonst wird die Aussage geändert, nicht die Messung.
  K2  „Zu großes M meldet Lösungen, die besser aussehen als die Wahrheit“ gilt je Familie ab dem kleinsten M des Rasters, bei dem mindestens 1 Instanz „zu gut“
      ist (Einsatz). Die Aussage „der Einsatz hängt an der Skala“ gilt nur, wenn der Einsatz bei ×100 über dem bei ×1 liegt. Alle Spalten „zu gut“ werden als
      Band aus zwei unabhängigen Sätzen (A, B) berichtet, nie als Punktwert.
  K3  Die Faustregel „M = größte rechte Seite“ (von uns gewählt, kein Literaturbeleg) wird als schwach berichtet, wenn sie bei ×100 in höchstens 5 % der Instanzen
      richtig ist; „10 × größter Datenbetrag“ als tragfähig, wenn sie bei beiden Skalen in mindestens 95 % richtig ist.
  K4  Das sichere M gilt als bestätigt, wenn es in mindestens 99 % der Instanzen beider Skalen das Optimum gibt; das halbe sichere M als Gegenprobe (muss deutlich
      weniger geben).
  K5  Die M-freie Muster-Aufzählung gilt als Gegenprobe, wenn sie in 300 von 300 Instanzen die Wahrheit trifft.
  K6  Das Gitternetz zeigt „denselben Befund“ nur, wenn dort ebenfalls kleines M unzulässig/abgeschnitten und sehr großes M „zu gut“ ergibt; sonst steht der
      Unterschied da. Andere Netzfamilien sind nicht gemessen.
Wahrheit: Vollaufzählung der Führerentscheidungen (Ecken-Aufzählung der Zufalls-LP; je ein LP je Entscheidung beim Gitternetz), zweites Verfahren `linprog`
(Test `test_oracle_einebenen_umformung.py`). Löser: scipy.optimize.milp (HiGHS), `mip_rel_gap = 0`, Zeitlimit 20 s. Es gibt keine Abstimmung eines Parameters auf den
Messinstanzen: das M-Raster und die Regeln stehen in eum_constants.py. Satz A (700001..700300) misst, Satz B (800001..800300) wiederholt unabhängig, das Gitternetz
hat die Zufalls-Seeds 900001..900060.

Aufruf (Test-venv, OMP_NUM_THREADS=1, höchstens ein Prozess zugleich):
    python tools/eum_make_tables.py --part lp1A       # Teile: lp1A lp1B lp100A lp100B netz muster
    python tools/eum_make_tables.py --merge           # schreibt eum_frozen.json aus den Teilen
    python tools/eum_make_tables.py --check [N]       # rechnet N Instanzen je Familie neu und vergleicht mit eum_frozen.json (Band bei plattformabhängigen Spalten)
"""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

import eum_algorithm as A  # noqa: E402
import eum_constants as C  # noqa: E402
import eum_scenario as S  # noqa: E402

PARTS_DIR = ROOT / "tools" / "_teile"
FROZEN = ROOT / "eum_frozen.json"
KEYS = [str(int(M)) for M in C.M_RASTER] + list(C.REGELN)
NUMERISCH = "gk4t"  # plattform- und löserabhängige Klassen


def _meta():
    import scipy

    return {
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "plattform": platform.platform(),
        "datum": time.strftime("%Y-%m-%d"),
    }


def part_lp(scale: int, sample: str) -> dict:
    seeds = C.SEEDS_A if sample == "A" else C.SEEDS_B
    codes = {k: [] for k in KEYS}
    retry = {k: [] for k in KEYS}
    opt, hp = [], []
    t0 = time.time()
    for i, seed in enumerate(seeds):
        P = S.random_lp(seed, scale)
        m = A.measure_instance(P)
        opt.append(m["opt"])
        hp.append(m["hp"])
        for k in KEYS:
            codes[k].append(m["codes"][k])
            retry[k].append(m["retry"].get(k, "-"))
        if i % 25 == 24:
            print(f"  lp{scale}{sample}: {i + 1}/{len(seeds)}  {time.time() - t0:.0f} s", flush=True)
    return {
        "scale": scale,
        "sample": sample,
        "seeds": [seeds[0], seeds[-1]],
        "n": len(seeds),
        "codes": {k: "".join(v) for k, v in codes.items()},
        "retry": {k: "".join(v) for k, v in retry.items()},
        "opt": opt,
        "hp": hp,
        "sekunden": round(time.time() - t0, 1),
    }


def part_netz() -> dict:
    inst = []
    t0 = time.time()
    for i, seed in enumerate(C.SEEDS_NETZ):
        P = S.grid_net(seed)
        tr = A.truth_lp(P)
        opt = tr.opt
        codes, vals, retry = {}, {}, {}
        for M in C.M_RASTER:
            run = A.solve_kkt(P, float(M), float(M))
            k = str(int(M))
            codes[k] = A.classify_run(run, opt, P)
            vals[k] = None if run.value is None else round(run.value, 6)
            if codes[k] == "4":
                retry[k] = A.classify_run(A.solve_kkt(P, float(M), float(M), scaled=True), opt, P)
        inst.append(
            {
                "seed": seed,
                "opt": round(opt, 6),
                "pes": round(tr.pes, 6),
                "x_opt": [int(v) for v in tr.x_opt],
                "n_feas": int(tr.feas.sum()),
                "codes": codes,
                "values": vals,
                "retry": retry,
            }
        )
        if i % 5 == 4:
            print(f"  netz: {i + 1}/{len(C.SEEDS_NETZ)}  {time.time() - t0:.0f} s", flush=True)
    return {"n": len(inst), "seeds": [C.SEEDS_NETZ[0], C.SEEDS_NETZ[-1]], "instanzen": inst, "sekunden": round(time.time() - t0, 1)}


def part_muster() -> dict:
    """M-freie Aufzählung auf Satz A (Kosten ×1): trifft die Wahrheit? Löser-Aufrufe und zulässige Muster je Instanz."""
    ok, nz, calls = [], [], []
    t0 = time.time()
    for i, seed in enumerate(C.SEEDS_A):
        P = S.random_lp(seed, 1)
        tr = A.truth(P)
        res = A.pattern_enumeration(P)
        ok.append(bool(abs(res.best - tr.opt) <= C.TOL_REL * (1 + abs(tr.opt))))
        nz.append(res.n_feasible)
        calls.append(res.calls)
        if i % 25 == 24:
            print(f"  muster: {i + 1}/{len(C.SEEDS_A)}  {time.time() - t0:.0f} s", flush=True)
    return {"n": len(ok), "richtig": int(sum(ok)), "aufrufe_je_instanz": sorted(set(calls)), "zulaessige_muster": nz, "sekunden": round(time.time() - t0, 1)}


def run_part(name: str):
    PARTS_DIR.mkdir(exist_ok=True)
    print(f"Teil {name} ...", flush=True)
    if name.startswith("lp"):
        data = part_lp(int(name[2:-1]), name[-1])
    elif name == "netz":
        data = part_netz()
    elif name == "muster":
        data = part_muster()
    else:
        raise SystemExit(f"unbekannter Teil {name}")
    (PARTS_DIR / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    print(f"Teil {name} fertig ({data['sekunden']} s)", flush=True)


def merge():
    out = {"meta": _meta(), "m_raster": [int(M) for M in C.M_RASTER], "regeln": list(C.REGELN)}
    for name in ("lp1A", "lp1B", "lp100A", "lp100B", "netz", "muster"):
        f = PARTS_DIR / f"{name}.json"
        if not f.exists():
            raise SystemExit(f"Teil fehlt: {name}")
        out[name] = json.loads(f.read_text(encoding="utf-8"))
    FROZEN.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print("geschrieben:", FROZEN, f"({FROZEN.stat().st_size} Byte)")


def _bucket(c: str) -> str:
    return "N" if c in NUMERISCH else c


def check(n: int) -> int:
    """Rechnet die ersten n Instanzen je Familie neu. Exakt verglichen werden r, u, a; die plattformabhängigen Klassen (g, k, 4, t) gelten als eine Klasse."""
    fro = json.loads(FROZEN.read_text(encoding="utf-8"))
    bad = 0
    for name, scale in (("lp1A", 1), ("lp100A", 100)):
        d = fro[name]
        for i in range(n):
            m = A.measure_instance(S.random_lp(C.SEEDS_A[i], scale))
            for k in KEYS:
                if _bucket(m["codes"][k]) != _bucket(d["codes"][k][i]):
                    bad += 1
                    print(f"ABWEICHUNG {name} Instanz {i} {k}: neu {m['codes'][k]}, eingefroren {d['codes'][k][i]}")
            if abs(m["opt"] - d["opt"][i]) > 1e-6 * (1 + abs(d["opt"][i])):
                bad += 1
                print(f"ABWEICHUNG {name} Instanz {i}: Wahrheit {m['opt']} gegen {d['opt'][i]}")
    for i in range(min(n, 3)):
        d = fro["netz"]["instanzen"][i]
        P = S.grid_net(C.SEEDS_NETZ[i])
        tr = A.truth_lp(P)
        if abs(tr.opt - d["opt"]) > 1e-5 or abs(tr.pes - d["pes"]) > 1e-5:
            bad += 1
            print(f"ABWEICHUNG Netz {i}: Wahrheit {tr.opt}/{tr.pes} gegen {d['opt']}/{d['pes']}")
        for M in (10, 30, 1000):
            run = A.solve_kkt(P, float(M), float(M))
            c = A.classify_run(run, tr.opt, P)
            if _bucket(c) != _bucket(d["codes"][str(M)]):
                bad += 1
                print(f"ABWEICHUNG Netz {i} M={M}: neu {c}, eingefroren {d['codes'][str(M)]}")
    print(f"GESAMT: {bad} Abweichungen")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--check", nargs="?", const=8, type=int)
    a = ap.parse_args()
    if a.part:
        run_part(a.part)
    elif a.merge:
        merge()
    elif a.check is not None:
        sys.exit(check(a.check))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
