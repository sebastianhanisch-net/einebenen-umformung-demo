"""Aus zwei Ebenen eine machen – KKT-Umformung, Big-M und das sichere M - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein lineares Bilevel-Problem (Behörde sperrt Spuren, Spediteur wählt seine Wege) wird per KKT-Bedingungen und Big-M zu einem MIP umgeformt. Gezeigt wird, dass M eine
Annahme über die Daten ist: zu klein schneidet ab oder macht unzulässig, zu groß meldet ohne Warnung Scheinlösungen. Hauptansicht und kleine Instanzen live, die großen
Messreihen eingefroren (eum_frozen.json, Erzeuger tools/eum_make_tables.py).

Lauffähig mit: streamlit run app.py
"""

import math

import streamlit as st

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)  # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import eum_algorithm as A
import eum_constants as C
import eum_evaluation as ev
import eum_scenario as S
from eum_layout import dunkles_design, kopf_css
from eum_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_instance,
    sidebar_presets,
    sync_query_params,
)
from eum_visualization import build_class_bars, build_main, build_net, build_rules, build_zu_gut

modul_frisch.aktualisieren(__file__)  # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Aus zwei Ebenen eine machen – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _main(skala, mp, md):
    return ev.analyse_main(ev.Settings(skala, mp, md))


@st.cache_data(show_spinner=False)
def _lp_live(seed, scale, M):
    """Eine Zufalls-LP-Instanz live: Wahrheit (Ecken-Aufzählung, 125 Entscheidungen) und ein MIP-Lauf mit gemeinsamem M."""
    P = S.random_lp(seed, scale)
    t = A.truth(P)
    run = A.solve_kkt(P, float(M), float(M))
    return dict(opt=float(t.opt), pes=float(t.pes), x_opt=[int(v) for v in t.x_opt], value=run.value, status=run.status, code=A.classify_run(run, t.opt, P),
                x=None if run.x is None else [float(v) for v in run.x])


@st.cache_data(show_spinner=False)
def _safe_live(skala):
    P = S.zwei_wege(skala)
    return A.safe_M(P), [(lam.tolist(), mu.tolist()) for lam, mu in A.dual_vertices(P)]


@st.cache_data(show_spinner=False)
def _falle_live(skala, M):
    P = S.zwei_wege(skala)
    t = A.truth(P)
    run = A.solve_kkt(P, float(M), float(M))
    code = A.classify_run(run, t.opt, P)
    dev = vstar = None
    if run.x is not None:
        dev, vstar = A.follower_deviation(P, run.x, run.y)
    return dict(opt=float(t.opt), value=run.value, status=run.status, code=code, x=None if run.x is None else float(run.x[0]), y=None if run.y is None else [float(v) for v in run.y],
                dev=dev, vstar=vstar)


@st.cache_data(show_spinner=False)
def _pm(mp, md):
    run = A.solve_kkt(S.pineda_morales(), float(mp), float(md))
    return None if run.value is None else -float(run.value)


@st.cache_data(show_spinner=False)
def _probieren():
    return ev.probieren()


@st.cache_data(show_spinner=False)
def _muster(skala):
    res = A.pattern_enumeration(S.zwei_wege(skala))
    return res.best, res.n_feasible, res.calls, [(list(p), v) for p, v in res.patterns]


fro = ev.load_frozen()

# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in eum_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Aus zwei Ebenen eine machen – KKT-Umformung, Big-M und das sichere M")
st.markdown(
    """
Eine **Behörde** (Führer) sperrt Fahrspuren, ein **Spediteur** (Folger) sucht danach seine billigste Route: ein **Bilevel-Problem** mit zwei Ebenen. Ist der Folger ein lineares Programm,
lässt sich seine Reaktion durch ihre **KKT-Bedingungen** ersetzen, und die Bedingung „Dualpreis mal Schlupf gleich null“ (**Komplementarität**) wird mit **Big-M** und Binärvariablen
linear gemacht: aus zwei Ebenen wird ein **gemischt-ganzzahliges Programm (MIP)**. Die Demo misst, was dabei das **M** anrichtet: zu klein schneidet das Optimum ab oder macht das MIP
unzulässig, zu groß meldet der Löser ohne Warnung Lösungen, die keine Reaktion des Folgers sind. Alle Daten sind erfunden; das Beispiel (Spuren sperren, Gefahrgut umleiten) ist eine
Anwendungskulisse, keine Beratung.

Weiter unten: die **Hauptansicht „Zwei Wege“**, fünf **🔬 Experimente**, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert die Umformung (KKT, Big-M, sicheres M)", expanded=True):
    st.markdown(
        """
1. **Zwei Ebenen.** Der Führer wählt eine Entscheidung *x* (gesperrte Spuren). Der Folger antwortet mit der für ihn billigsten Reaktion *y* (Fahrten je Weg) in dem Netz, das *x* übrig lässt.
   Ohne Umformung muss man für jedes *x* den Folger lösen (Aufzählung): bei 3 Führervariablen mit 5 Werten sind das 125 Entscheidungen, im Gitternetz 443.
2. **KKT-Bedingungen.** Für einen linearen Folger ist *y* genau dann optimal, wenn es Dualpreise λ (je Zeile) und μ (je Variable) gibt, so dass (a) *y* zulässig ist, (b) die Preise zulässig sind
   und (c) **Preis mal Schlupf null** ist: ein Preis ist nur dort positiv, wo die Zeile ausgereizt ist, und eine Variable ist nur dann positiv, wenn ihr Preis null ist.
3. **Big-M.** Das Produkt in (c) ist nichtlinear. Je Paar gibt es eine Binärvariable, und zwei Zeilen mit einer Schranke **M** erzwingen „entweder der Schlupf ist null oder der Preis“.
   *M^P* begrenzt Schlupf und *y* (Größenordnung der rechten Seiten), *M^D* begrenzt die Preise (Größenordnung der Kosten). Das MIP bildet den **optimistischen** Fall ab: Gibt es mehrere
   optimale Reaktionen, wählt der Führer die für ihn beste.
4. **Warum M zählt.** Ist M kleiner als der Preis, den die beste Entscheidung braucht, scheidet sie aus (**abgeschnitten**, oder alles scheidet aus: **unzulässig**). Ist M riesig, erlauben
   die Toleranzen des Lösers „fast komplementäre“ Punkte: ein Wert **unter** der Wahrheit, der zu keiner Reaktion des Folgers gehört (**zu gut**). Der Löser meldet bei **abgeschnitten** und **zu gut**
   mit Status 0, bei **unzulässig** mit Status 2 (jeweils, was er zu lösen glaubt).
5. **Gegenproben.** Die Wahrheit ist die Aufzählung aller Entscheidungen. Ein **sicheres M** lässt sich für lineare, beschränkte Folger aus den Ecken des Dual-Polyeders berechnen. Und es geht ganz
   ohne M: alle 2^(m+n) Komplementaritätsmuster einzeln lösen (nur für kleine Instanzen).
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Hauptansicht „Zwei Wege“**")
    skala = st.radio(
        "Kostenskala s des Folgers", C.SKALEN, key="skala_radio", format_func=lambda v: f"×{v}", horizontal=True,
        help="Alle Fahrkosten des Folgers mit s multipliziert (Minuten ×1, Hundertstel ×100). Dieselbe Aufgabe, nur in anderen Einheiten: die Duale werden s-mal größer.",
    )
    mp = st.select_slider("M^P (Schlupf und y)", options=list(C.M_OPTIONS), key="mp_select", format_func=C.m_label, help="Schranke für den Schlupf der Zeilen und für die Reaktion y.")
    md = st.select_slider("M^D (Dualpreise)", options=list(C.M_OPTIONS), key="md_select", format_func=C.m_label, help="Schranke für λ und μ. Das Beispiel braucht 1,5·s für x = 0 und 3·s für x = 1 und 2.")
    st.markdown("**Instanzen der Experimente**")
    inst = st.number_input("Nr. der Zufalls-LP-Instanz (Satz A)", *bounds("inst_input"), key="inst_input", step=1, help="Instanz 1 bis 300 des Messsatzes A (Zufalls-Seed 700000 + Nr.).")
    netz = st.number_input("Nr. der Gitternetz-Instanz", *bounds("netz_input"), key="netz_input", step=1, help="Instanz 1 bis 60 des Gitternetzes (Zufalls-Seed 900000 + Nr.).")
    st.button("🎲 Neue Instanzen wählen", width="stretch", on_click=randomize_instance)

sync_query_params({"skala_radio": skala, "mp_select": float(mp), "md_select": float(md), "inst_input": int(inst), "netz_input": int(netz)})

# --- Hauptansicht ----------------------------------------------------------------------------------------------------------------------------
st.markdown("## 🎯 Hauptansicht: Zwei Wege")
st.markdown(
    "Der Spediteur fährt **q = 6 Fahrten** auf **Weg 1** (kurz, Fahrzeit 1 je Fahrt, Kapazität 6 − 2x) oder **Weg 2** (lang, Fahrzeit 3, Kapazität 4). Die Behörde sperrt **x ∈ {0, …, 3} Spuren** "
    "(6 Kosten je Spur), das Risiko beträgt 5 je Fahrt auf Weg 1 und 1 auf Weg 2. Sie wählt x so, dass Sperrkosten plus Risiko klein sind, **wissend**, wie der Spediteur danach fährt."
)
a = _main(skala, float(mp), float(md))
m1, m2, m3 = st.columns(3)
m1.metric("Wahrheit (Aufzählung aller Sperrungen)", ev.de(a.opt), delta=f"bei x = {a.x_opt}", delta_color="off")
m2.metric("MIP meldet", "unzulässig" if a.run.value is None else ev.de(a.run.value), delta=f"Status {a.run.status}", delta_color="off")
m3.metric("Klasse gegen die Wahrheit", C.KLASSEN_NAMEN[C.CODE[a.code]], delta=f"M^P = {C.m_label(mp)}, M^D = {C.m_label(md)}", delta_color="off")
st.plotly_chart(build_main(a), width="stretch", key="main_chart")
st.caption("Gefüllt: Entscheidungen, die bei diesem M überleben. Hohl: vom M abgeschnitten. Kreuz: x = 3, der Folger kann die 6 Fahrten nicht mehr erfüllen (0 + 4 < 6). Stern: was das MIP meldet.")
zeilen = []
for r in a.rows:
    if not r["feasible"]:
        zeilen.append({"Sperrungen x": r["x"], "Reaktion y (Weg 1; Weg 2)": "Folger unzulässig", "Folgerkosten": "–", "Führerziel F(x)": "–", "nötig: M^P ≥": "–", "nötig: M^D ≥": "–", "überlebt": "–"})
    else:
        zeilen.append(
            {
                "Sperrungen x": r["x"],
                "Reaktion y (Weg 1; Weg 2)": f"{ev.de(r['y'][0])}; {ev.de(r['y'][1])}",
                "Folgerkosten": ev.de(r["vstar"]),
                "Führerziel F(x)": ev.de(r["F"]),
                "nötig: M^P ≥": ev.de(r["need_mp"], 3),
                "nötig: M^D ≥": ev.de(r["need_md"], 3),
                "überlebt": "ja" if r["survives"] else "nein",
            }
        )
st.dataframe(zeilen, hide_index=True, width="stretch")
kind, text = ev.verdict_main(a)
getattr(st, kind)(text)
st.caption(
    f"Sicheres M für diese Instanz (Ecken des Dual-Polyeders, Experiment 4): M^D = {ev.de(a.safe[1])}, M^P = {ev.de(a.safe[0])}. "
    "„Nötig“ ist die kleinste Schranke, bei der die Entscheidung überlebt (je ein LP); bei x = 2 sind alle drei Zeilen aktiv, die Duale sind dort nicht eindeutig, das kleinste bestimmt M^D."
)

st.markdown("---")

# --- Experiment 1 ----------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 1: Welches M reicht?")
st.caption(
    "Anteile der Klassen über das Raster für das gemeinsame M (M^P = M^D), gemessen an 300 Zufalls-LP-Instanzen je Skala (Satz A) bzw. 60 Instanzen des Gitternetzes; "
    "Wahrheit = Aufzählung aller Führerentscheidungen, Löser HiGHS (scipy.optimize.milp, mip_rel_gap = 0). Eingefroren, Einzelinstanz live bzw. aus der Tabelle."
)
with st.expander("Familien dieser Demo (Kanten, Kosten, Größe)"):
    st.dataframe(
        [dict(zip(("Familie", "Netz", "Kosten", "Größe"), z)) for z in C.NETZ_TABELLE],
        hide_index=True,
        width="stretch",
    )
    st.caption("Die Zahlen gelten nur für diese Familien; Zahlen anderer Demos mit gleichem Namen („Gitter“, „Hub“) sind nicht vergleichbar.")
c1, c2 = st.columns([2, 1])
fam = c1.radio("Familie", list(C.FAMILIEN), key="e1_fam", format_func=lambda f: C.FAMILIEN[f], horizontal=True)
M1 = c2.select_slider("Gemeinsames M", options=list(C.M_RASTER), value=10, key="e1_M", format_func=C.m_label)
counts_by_m = {str(int(M)): ev.counts_for(fro, fam, str(int(M))) for M in C.M_RASTER}
st.plotly_chart(build_class_bars(counts_by_m, str(int(M1))), width="stretch", key="e1_chart")
kind, text = ev.verdict_welches_m(fro, fam, M1)
getattr(st, kind)(text)
n4, n4r = ev.retry_counts(fro, fam, str(int(M1)))
if n4:
    st.caption(f"Status 4 („Solve error“) ist ein eigener Ausgang: bei diesem M {n4} Läufe (Satz A); davon nach einer Wiederholung mit gleichmäßig skalierten Zeilen {n4r} richtig.")
if fam == "netz":
    ni = fro["netz"]["instanzen"][int(netz) - 1]
    key = str(int(M1))
    wert = ni["values"][key]
    st.markdown(
        f"**Gitternetz-Instanz Nr. {int(netz)}** (eingefroren): Wahrheit optimistisch {ev.de(ni['opt'])}, pessimistisch {ev.de(ni['pes'])}; das MIP meldet bei M = {C.m_label(M1)} "
        f"{'nichts (unzulässig)' if wert is None else ev.de(wert)} ({C.KLASSEN_NAMEN[C.CODE[ni['codes'][key]]]}). Rot gestrichelt: die optimale Sperrung der Wahrheit (ist nichts rot, ist keine Sperrung optimal)."
    )
    st.plotly_chart(build_net({k: v for k, v in enumerate(ni["x_opt"]) if v}), width="stretch", key="e1_net")
    st.caption(
        f"Optimistisch ≠ pessimistisch in {ev.netz_ambig(fro)} von {fro['netz']['n']} Gitternetz-Instanzen: das MIP bildet nur den optimistischen Fall ab (Wahrheit der Klassen oben ist der optimistische Wert)."
    )
else:
    scale = 1 if fam == "lp1" else 100
    li = _lp_live(C.SEEDS_A[int(inst) - 1], scale, float(M1))
    wert = "unzulässig" if li["value"] is None else ev.de(li["value"])
    st.markdown(
        f"**Zufalls-LP-Instanz Nr. {int(inst)}** (live, Zufalls-Seed {C.SEEDS_A[int(inst) - 1]}): Wahrheit {ev.de(li['opt'])} bei x = ({', '.join(str(v) for v in li['x_opt'])}); "
        f"das MIP meldet bei M = {C.m_label(M1)} {wert} (Status {li['status']}, **{C.KLASSEN_NAMEN[C.CODE[li['code']]]}**)."
    )

st.markdown("---")

# --- Experiment 2 ----------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 2: Faustregeln gegen die Skala")
st.caption(
    "Eine Regel für M, die bei einer Kostenskala passt, kann bei einer anderen versagen: dieselbe Aufgabe, nur in anderen Einheiten. "
    "Die Regel „größte rechte Seite“ ist von uns als naives Beispiel gewählt, kein Literaturbeleg."
)
e2a, e2b = st.columns(2)
scale2 = e2a.radio("Kostenskala", C.SKALEN, key="e2_scale", format_func=lambda v: f"×{v}", horizontal=True)
rule2 = e2b.selectbox("Regel für M", list(C.REGELN), key="e2_rule", format_func=lambda r: C.REGEL_NAMEN[r])
rc = {r: {1: ev.counts_for(fro, "lp1", r)["richtig"], 100: ev.counts_for(fro, "lp100", r)["richtig"]} for r in C.REGELN}
st.plotly_chart(build_rules(rc), width="stretch", key="e2_chart")
kind, text = ev.verdict_regel(fro, scale2, rule2)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 3 ----------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 3: Die Falle „größeres M ist sicherer“")
st.caption(
    "Ein M, das viel zu groß ist, lässt Punkte zu, die die Komplementarität nur bis auf M mal die Toleranz des Lösers erfüllen; zusätzlich verfehlt der Löser bei solchem M gelegentlich numerisch das Optimum (Kosten ×1, M = 10^8 und 10^9: 4 von 1200 Läufen). "
    "Diese Spalte hängt am Löser und an der Plattform (HiGHS in scipy, hier eingefroren auf Windows gemessen): gezeigt wird ein Band aus zwei unabhängigen Sätzen."
)
M3 = st.select_slider("Gemeinsames M", options=[M for M in C.M_RASTER if M >= 1e4], value=10**7, key="e3_M", format_func=C.m_label)
keys3 = [str(int(M)) for M in C.M_RASTER if M >= 1e4]


def _anteil(fam_, sample, k):
    c = ev.counts_for(fro, fam_, k, sample)
    return 100.0 * c["zu_gut"] / c["n"]


serien = [
    ("Zufalls-LP ×1 (Satz A)", [_anteil("lp1", "A", k) for k in keys3], C.COLOR_CLASS["richtig"], "solid"),
    ("Zufalls-LP ×1 (Satz B)", [_anteil("lp1", "B", k) for k in keys3], C.COLOR_CLASS["richtig"], "dot"),
    ("Zufalls-LP ×100 (Satz A)", [_anteil("lp100", "A", k) for k in keys3], C.COLOR_CLASS["abgeschnitten"], "solid"),
    ("Zufalls-LP ×100 (Satz B)", [_anteil("lp100", "B", k) for k in keys3], C.COLOR_CLASS["abgeschnitten"], "dot"),
    ("Gitternetz", [_anteil("netz", "A", k) for k in keys3], C.COLOR_CLASS["zu_gut"], "solid"),
]
st.plotly_chart(build_zu_gut(serien, keys3), width="stretch", key="e3_chart")
kind, text = ev.verdict_falle(fro, M3)
getattr(st, kind)(text)
fl = _falle_live(skala, float(M3))
if fl["value"] is None:
    st.markdown(f"**Live: Zwei Wege, Kosten ×{skala}, M = {C.m_label(M3)}:** das MIP meldet keine Lösung (Status {fl['status']}).")
else:
    zusatz = ""
    if fl["code"] in ("g", "k"):
        zusatz = f" Folgerkosten der gemeldeten Reaktion {ev.de(fl['dev'] + fl['vstar'], 6)}, sein Optimum bei diesem x ist {ev.de(fl['vstar'], 6)}: keine Reaktion des Folgers."
    st.markdown(
        f"**Live: Zwei Wege, Kosten ×{skala}, M = {C.m_label(M3)}:** das MIP meldet {ev.de(fl['value'], 8)} bei x = {ev.de(fl['x'], 6)}, y = ({ev.de(fl['y'][0], 6)}; {ev.de(fl['y'][1], 6)}) "
        f"(Wahrheit {ev.de(fl['opt'])}; **{C.KLASSEN_NAMEN[C.CODE[fl['code']]]}**, Status {fl['status']}).{zusatz}"
    )

st.markdown("---")

# --- Experiment 4 ----------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 4: Ein sicheres M berechnen, und warum Probieren nicht reicht")
tab_a, tab_b = st.tabs(["Sicheres M aus dem Dual-Polyeder", "Probieren bis zum Stillstand (Pineda/Morales)"])
with tab_a:
    safe, ecken = _safe_live(skala)
    st.markdown(
        "Die optimalen Duale des Folgers liegen im Polyeder {λ ≥ 0, μ = Aᵀλ + f ≥ 0}; jede optimale Seitenfläche enthält eine Ecke. Das **größte** Element aller Ecken ist ein M^D, das keine "
        "Entscheidung abschneidet. M^P folgt aus je einem LP (größtes y und größter Schlupf). Für das Zwei-Wege-Beispiel (Kosten ×" + str(skala) + "):"
    )
    st.dataframe(
        [
            {"Ecke": i + 1, "λ (je Zeile)": "; ".join(ev.de(v) for v in lam), "μ (je Weg)": "; ".join(ev.de(v) for v in mu), "größter Eintrag": ev.de(max(max(lam), max(mu)))}
            for i, (lam, mu) in enumerate(ecken)
        ],
        hide_index=True,
        width="stretch",
    )
    st.markdown(f"**Sicheres M:** M^D = {ev.de(safe[1])}, M^P = {ev.de(safe[0])}.")
    kind, text = ev.verdict_sicher(fro)
    getattr(st, kind)(text)
    st.caption(
        "Grenze: nur lineare, beschränkte Folger mit x ausschließlich auf der rechten Seite; die Ecken-Aufzählung wächst mit der Zahl der Basen: bei der Zufalls-LP (4 Zeilen, 3 Variablen) sind es höchstens 35, "
        f"beim Gitternetz (13 Zeilen, 12 Variablen) bis zu {ev.tausend(math.comb(25, 12))}, mehr als die Grenze von {ev.tausend(C.SAFE_M_LIMIT)}: dort wird das sichere M nicht berechnet. "
        "Allgemein ist ein gültiges M für lineares Bilevel nicht effizient prüfbar, außer P = NP (aus der Literatur, Zusammenfassung gelesen: Kleinert, Labbé, Plein, Schmidt 2020 zeigen das für die Prüfung, dass M keine Ecke des Dual-Polyeders abschneidet; die Prüfung gegen optimale Duale ist so schwer wie das Bilevel-Problem selbst); "
        "dass ein gültiges M polynomieller Größe existiert, zeigt Buchheim 2023 (Zusammenfassung gelesen). Für ganzzahlige untere Ebenen gibt es keine KKT-Umformung."
    )
with tab_b:
    st.markdown(
        "**Konstruiertes Zahlenbeispiel, kein Straßennetz und kein Häufigkeitsbeleg** (Pineda und Morales 2019, selbst nachgerechnet): Der Führer maximiert x + y mit 0 ≤ x ≤ 2, der Folger "
        "minimiert y mit y ≥ 0 und x − 0,01·y ≤ 1. Die Reaktion ist y = max(0, 100·(x − 1)), das Optimum liegt bei x = 2, y = 100 mit dem Wert **102**; der Dualpreis des Folgers ist dort 1/0,01 = 100."
    )
    t1, t2 = st.columns(2)
    mp_pm = t1.select_slider("M^P", options=[200.0, 1e4], value=200.0, key="pm_mp", format_func=C.m_label)
    md_pm = t2.select_slider("M^D", options=[10, 25, 50, 99, 100, 200, 1000], value=50, key="pm_md", format_func=C.m_label)
    kind, text = ev.verdict_pm(float(md_pm), float(mp_pm), _pm(float(mp_pm), float(md_pm)))
    getattr(st, kind)(text)
    folge = _probieren()
    kind, text = ev.verdict_probieren(folge)
    getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 5 ----------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 5: Ohne M, alle Muster")
st.markdown(
    "Statt M zu raten, kann man jedes **Komplementaritätsmuster** einzeln lösen: je Zeile „Preis λ = 0 oder Schlupf = 0“, je Variable „y = 0 oder Preis μ = 0“. Das sind 2^(m+n) Muster, je ein MILP "
    "**ohne Big-M**; das beste zulässige Ergebnis ist die Wahrheit. Der Preis ist die Zahl der Löser-Aufrufe."
)
best, nfeas, calls, pats = _muster(skala)
st.markdown(f"**Zwei Wege (Kosten ×{skala}):** {calls} Löser-Aufrufe (2^({3}+{2})), davon {nfeas} zulässig, bester Wert {ev.de(best)} (Wahrheit {ev.de(a.opt)}).")
zul = []
for pat, v in pats:
    if v is not None:
        zul.append(
            {
                "Zeilen (λ = 0 | Schlupf = 0)": " ".join("Schlupf=0" if b else "λ=0" for b in pat[:3]),
                "Wege (y = 0 | μ = 0)": " ".join("μ=0" if b else "y=0" for b in pat[3:]),
                "Zielwert": ev.de(v),
            }
        )
st.dataframe(zul, hide_index=True, width="stretch")
kind, text = ev.verdict_muster(fro)
getattr(st, kind)(text)
zg, nie, nn = ev.hp_counts(fro)
st.caption(
    f"Zum Vergleich ohne jede Komplementarität (nur die Zulässigkeit des Folgers, High-Point-Relaxation; die Demo „Führer und Folger“ der Linie behandelt sie ausführlich): auf der Zufalls-LP ×1 "
    f"ist ihr Wert in {zg} von {nn} Instanzen besser als die Wahrheit und {'nie' if nie else 'nicht immer'} schlechter (Satz A). Das ist zugleich der Fehlerfinder der Tests."
)

st.markdown("---")

# --- Grenzen ---------------------------------------------------------------------------------------------------------------------------------
st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Folger linear, stetig, beschränkt, x nur rechts** | Ganzzahlige untere Ebene: keine KKT-Bedingungen, die Umformung entfällt. Steht x in der Zielfunktion des Folgers (Maut), werden die Terme bilinear. | Rucksack-Interdiktion, Maut setzen (Stücke der Linie, nur beim Namen genannt) |
| **Das MIP bildet den optimistischen Fall ab** | Bei mehreren optimalen Reaktionen wählt das MIP die für den Führer beste. Der pessimistische Wert ist damit nicht berechnet; im Gitternetz unterscheiden sich beide in einem Teil der Instanzen. | Führer und Folger |
| **M ist bekannt** | Zu klein: abgeschnitten oder unzulässig; zu groß: Wert unter der Wahrheit. Allgemein ist ein gültiges M nicht effizient prüfbar (Literatur). | Experimente 1 bis 4 |
| **Gemessen sind drei Familien** | Zwei Wege (von Hand), Zufalls-LP mit 3 + 3 Variablen und 4 Zeilen, ein 3×3-Gitter mit 12 aufgezählten Wegen. Größere Gitter, Hub-Netze und Zufallsnetze sind nicht gemessen, ebenso Zeit und Knotenzahl gegen M. | – |
| **Der Löser ist HiGHS in scipy** | „Zu gut“ hängt an den Standardtoleranzen und der Plattform; andere Löser (mit SOS1 oder Indikator-Bedingungen) und strengere Toleranzen sind nicht gemessen. `scipy.optimize.milp` kennt kein SOS1. | – |
"""
)
st.markdown(
    """
**Bekannte Probleme und Unsicherheiten.** Die Zahlen der Spalte „zu gut“ sind ein Band aus zwei Sätzen von je 300 Instanzen, kein Punktwert, und wurden auf einem Rechner gemessen; die Tests prüfen sie als Band.
Bei sehr großem M schreibt HiGHS viele Zeilen in das Server-Log (`transformNewIntegerFeasibleSolution`); sie betreffen nur die Ausgabe. Zeit und Knotenzahl hängen nach einer früheren Messung an anderen Instanzen
bis M = 10^4 nicht erkennbar an M; das ist hier nicht neu gemessen und steht deshalb nicht als Befund da. Das Beispiel von Pineda und Morales ist konstruiert. Die Plotly-Diagramme sind nicht mit echtem Mausklick getestet.

**Was ein Löser heute kann** (ohne Messung, ohne Installation; aus der Dokumentation, Zusammenfassung gelesen): MibS (COIN-OR) löst gemischt-ganzzahlige lineare Bilevel-Probleme per Branch-and-Cut,
BilevelJuMP (Julia) bietet unter anderem einen Big-M-Modus, und BOBILib ist eine Instanzbibliothek für gemischt-ganzzahlige lineare Bilevel-Probleme.
"""
)

st.markdown("---")

# --- Formeln ---------------------------------------------------------------------------------------------------------------------------------
with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind die Daten eines linearen Folgers und eines Führers; gesucht sind die Entscheidung $x$ und die Reaktion $y$, die das Führerziel unter der Bedingung minimieren, dass $y$ für den Folger optimal ist.

| Symbol | Bedeutung |
|---|---|
| $x \in \{0,\dots,U\}^p$ | Entscheidung des Führers (gesperrte Spuren) |
| $y \ge 0$ | Reaktion des Folgers (Fahrten je Weg) |
| $A, B, b, f$ | Daten des Folgers: Zeilen $A y \le b - B x$, Kosten $f$ |
| $a, d$ | Kosten des Führers auf $x$ und auf $y$ |
| $\lambda \ge 0$, $\mu \ge 0$ | Dualpreise der Zeilen und der Bedingungen $y \ge 0$ |
| $z_i, w_j \in \{0,1\}$ | Binärvariablen der Komplementarität |
| $M^P$, $M^D$ | Schranke für Schlupf und $y$ bzw. für $\lambda$ und $\mu$ |

**Bilevel-Problem.**
"""
    )
    st.markdown(r"$$\min_{x,\,y}\; a^\top x + d^\top y \quad \text{s.t.}\quad y \in \arg\min_{y' \ge 0} \{\, f^\top y' : A y' \le b - B x \,\}$$")
    st.markdown("**KKT-Bedingungen des Folgers** (für $x$ fest; $m$ Zeilen, $n$ Variablen):")
    st.markdown(r"$$A y \le b - B x, \qquad y \ge 0$$")
    st.markdown(r"$$A^\top \lambda - \mu = -f, \qquad \lambda \ge 0, \quad \mu \ge 0$$")
    st.markdown(r"$$\lambda_i \,\bigl(b - B x - A y\bigr)_i = 0 \quad (i = 1,\dots,m), \qquad \mu_j\, y_j = 0 \quad (j = 1,\dots,n)$$")
    st.markdown("**Big-M-Linearisierung** (Fortuny-Amat und McCarl 1981, Kurzfassung gelesen), eine Binärvariable je Paar:")
    st.markdown(r"$$\bigl(b - B x - A y\bigr)_i \le M^P (1 - z_i), \qquad \lambda_i \le M^D z_i, \qquad z_i \in \{0,1\}$$")
    st.markdown(r"$$y_j \le M^P w_j, \qquad \mu_j \le M^D (1 - w_j), \qquad w_j \in \{0,1\}$$")
    st.markdown(
        "Die Zeilen des MIP sind genau diese; das MIP liefert den **optimistischen** Fall. **Sicheres M** (lineare, beschränkte Folger, $x$ nur rechts): "
        "$M^D$ ist der größte Eintrag über die Ecken des Dual-Polyeders,"
    )
    st.markdown(r"$$M^D = \max \bigl\{ \max_i \lambda_i,\; \max_j \mu_j \bigr\} \quad \text{über die Ecken von } \{\lambda \ge 0,\ \mu = A^\top \lambda + f \ge 0\}$$")
    st.markdown("und $M^P$ das größte $y_j$ bzw. der größte Schlupf über alle zulässigen $(x, y)$. **Ohne M:** je Muster $\\pi \\in \\{0,1\\}^{m+n}$ ein MILP mit den Gleichungen")
    st.markdown(r"$$\lambda_i = 0 \ \text{ oder } \ (b - Bx - Ay)_i = 0, \qquad y_j = 0 \ \text{ oder } \ \mu_j = 0$$")
    st.markdown("**Zwei Wege** (Handrechnung): Reaktion $y = (6 - 2x,\\ 2x)$, Führerziel")
    st.markdown(r"$$F(x) = 6x + 5\,(6 - 2x) + 2x = 30 - 2x, \qquad x \in \{0,1,2\}$$")
    st.markdown("**Pineda und Morales:** der Führer maximiert $x + y$ unter $0 \\le x \\le 2$, der Folger löst")
    st.markdown(r"$$\min_{y \ge 0}\; y \quad \text{s.t.}\quad x - 0{,}01\, y \le 1$$")
    st.markdown(
        "**Literatur** (aus der Literatur, Zusammenfassung gelesen; vor einer Veröffentlichung am Original prüfen): J. Fortuny-Amat, B. McCarl, J. Oper. Res. Soc. 32 (1981) 783–792; "
        "T. Kleinert, M. Labbé, F. Plein, M. Schmidt, Oper. Res. 68(6) (2020) 1716–1721; S. Pineda, J. M. Morales, IEEE Trans. Power Syst. 34(3) (2019) 2469–2471; C. Buchheim, Oper. Res. Lett. 51(6) (2023) 618–622."
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
