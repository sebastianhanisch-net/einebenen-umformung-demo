"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets.

Alle Daten der Demo sind erfunden (Zwei-Wege-Beispiel von Hand gesetzt, Zufalls-LP und Gitternetz aus SplitMix64 mit festem Zufalls-Seed)."""

import math

# --- Regler der Seitenleiste (Hauptansicht „Zwei Wege“) ------------------------------------------------------------------------------------
SKALEN = (1, 100)  # Kostenskala s des Folgers: alle Kosten f mit s multipliziert (Minuten ×1, Hundertstel ×100)
# Raster für M^P (Schranke für Schlupf und y) und M^D (Schranke für die Duale). Die Schwellen des Zwei-Wege-Beispiels liegen bei 1,5 s und 3 s
# (s = 1: 1,5 und 3; s = 100: 150 und 300): das Raster enthält Werte knapp darunter und darüber.
M_OPTIONS = (1, 1.4, 1.5, 2, 2.9, 3, 5, 10, 20, 50, 100, 140, 150, 200, 290, 300, 1000, 1e4, 1e6, 1e8, 1e9)
DEFAULT_SKALA, DEFAULT_MP, DEFAULT_MD = 1, 10, 10
INST_MIN, INST_MAX, DEFAULT_INST = 1, 300, 1  # Nr. der Zufalls-LP-Instanz (Satz A)
NETZ_MIN, NETZ_MAX, DEFAULT_NETZ = 1, 60, 1  # Nr. der Netz-Instanz

# --- Messdesign (vor dem Lauf festgelegt, siehe tools/eum_make_tables.py) -----------------------------------------------------------------
LP_N = 300  # Instanzen je Satz der Zufalls-LP
NETZ_N = 60  # Instanzen des Gitternetzes
SEEDS_A = tuple(range(700001, 700001 + LP_N))  # Satz A: Messung
SEEDS_B = tuple(range(800001, 800001 + LP_N))  # Satz B: unabhängige Wiederholung (Stabilität der Zahlen)
SEEDS_NETZ = tuple(range(900001, 900001 + NETZ_N))
LP_P, LP_N_Y, LP_M, LP_U = 3, 3, 4, 4  # Zufalls-LP: 3 Führervariablen 0..4, 3 Folgervariablen, 4 Zeilen (125 Führerentscheidungen)
NETZ_K = 3  # Behörde sperrt höchstens 3 Spuren
M_RASTER = (5, 10, 20, 30, 40, 60, 100, 200, 300, 1000, 3000, 10**4, 10**5, 10**6, 10**7, 10**8, 10**9)
REGELN = ("regel_max_b", "regel_10_max_daten", "halb_sicher", "sicher")
REGEL_NAMEN = {
    "regel_max_b": "M = größte rechte Seite (von uns gewählte naive Regel)",
    "regel_10_max_daten": "M = 10 × größter Datenbetrag des Folgers",
    "halb_sicher": "M = halbes sicheres M",
    "sicher": "sicheres M (Ecken des Dual-Polyeders)",
}
TOL_REL = 1e-6  # relative Toleranz für „Wert gleich der Wahrheit“
KLAR_REL = 1e-3  # „zu gut“ ist klar eine Nicht-Reaktion, wenn die Folgerkosten der gemeldeten Reaktion um mehr als KLAR_REL·(1+|v*|) über dem Optimum liegen
TIME_LIMIT = 20.0  # Sekunden je MIP-Lauf
MUSTER_LIMIT = 4096  # so viele Muster (2^(m+n)) zählt die M-freie Aufzählung höchstens auf
SAFE_M_LIMIT = 5000  # so viele Basen (m+n über m) durchsucht das sichere M höchstens (Zufalls-LP: 35)

# Klassen eines MIP-Laufs gegen die Wahrheit und ihre Kennbuchstaben in der Tabellendatei
KLASSEN = ("richtig", "unzulaessig", "abgeschnitten", "zu_gut", "status4", "zeitlimit")
KLASSEN_NAMEN = {
    "richtig": "richtig",
    "unzulaessig": "unzulässig",
    "abgeschnitten": "abgeschnitten",
    "zu_gut": "zu gut",
    "status4": "Status 4",
    "zeitlimit": "Zeitlimit",
}
CODE = {"r": "richtig", "u": "unzulaessig", "a": "abgeschnitten", "g": "zu_gut", "k": "zu_gut", "4": "status4", "t": "zeitlimit"}
# g: zu gut, Folger-Abweichung groß (klar keine Reaktion); k: zu gut, Abweichung im Rahmen der Löser-Toleranz; 4: Status 4; t: Zeitlimit (Status 1)

FAMILIEN = {
    "lp1": "Zufalls-LP, Kosten ×1",
    "lp100": "Zufalls-LP, Kosten ×100",
    "netz": "Straßennetz (Gitter 3×3)",
}
NETZ_TABELLE = (
    ("Zwei Wege (Hauptansicht)", "2 Strecken", "Fahrzeit 1 und 3 je Fahrt, Kapazität 6 − 2x und 4", "von Hand gesetzt, 4 Führerentscheidungen"),
    ("Zufalls-LP", "kein Netz", "Folgerkosten f: −9 bis 3 (×1) bzw. −900 bis 300 (×100)", "3 Führervariablen 0..4 (125 Entscheidungen), 3 Folgervariablen, 4 Zeilen"),
    (
        "Straßennetz (Gitter 3×3)",
        "12 Abschnitte, 12 einfache Wege von links oben nach rechts unten",
        "Fahrzeit und Risiko je Abschnitt 1..9, Kapazität 3..6, Sperrkosten je Spur 1..4",
        "q = 4..6 Fahrten, Behörde sperrt je Abschnitt 0 bis 2 Spuren, höchstens 3 (443 Entscheidungen)",
    ),
)

# --- Farben --------------------------------------------------------------------------------------------------------------------------
COLOR_CLASS = {
    "richtig": "#2F6B65",
    "unzulaessig": "#9a9a9a",
    "abgeschnitten": "#e08a1e",
    "zu_gut": "#c0392b",
    "status4": "#7b5ea7",
    "zeitlimit": "#4c78a8",
}
COLOR_LINE = "#4c78a8"
COLOR_CLOSED = "#c0392b"
COLOR_EDGE = "rgba(150,150,150,0.8)"
COLOR_NODE = "#4c78a8"


def m_label(m: float) -> str:
    """M als Text: 10, 1000, 10^6 (Zehnerpotenzen ab 10^4)."""
    if m >= 1e4 and abs(math.log10(m) - round(math.log10(m))) < 1e-9:
        return f"10^{round(math.log10(m))}"
    return f"{m:g}"


# --- Presets (Hauptansicht „Zwei Wege“) ----------------------------------------------------------------------------------------------
PRESETS = {
    "Zwei Wege, M passt": {"skala": 1, "mp": 10, "md": 10, "inst": DEFAULT_INST, "netz": DEFAULT_NETZ},
    "M groß, ohne Effekt (1000)": {"skala": 1, "mp": 1000, "md": 1000, "inst": DEFAULT_INST, "netz": DEFAULT_NETZ},
    "M zu klein: abgeschnitten": {"skala": 1, "mp": 10, "md": 2, "inst": DEFAULT_INST, "netz": DEFAULT_NETZ},
    "M zu klein: unzulässig": {"skala": 1, "mp": 10, "md": 1, "inst": DEFAULT_INST, "netz": DEFAULT_NETZ},
    "Skala ×100, M = 10": {"skala": 100, "mp": 10, "md": 10, "inst": DEFAULT_INST, "netz": DEFAULT_NETZ},
    "Skala ×100, M passend": {"skala": 100, "mp": 10, "md": 300, "inst": DEFAULT_INST, "netz": DEFAULT_NETZ},
    "Riesiges M (10^9)": {"skala": 1, "mp": 1e9, "md": 1e9, "inst": DEFAULT_INST, "netz": DEFAULT_NETZ},
}
PRESET_HELP = {
    "Zwei Wege, M passt": "Der Spediteur fährt 6 Fahrten über zwei Strecken, die Behörde sperrt Spuren. Mit M = 10 überleben alle drei zulässigen Entscheidungen, das MIP findet das Optimum 26.",
    "M groß, ohne Effekt (1000)": "Ein hundertmal größeres M ändert nichts: gleiche Entscheidung, gleicher Wert. Ein Fall ohne Effekt.",
    "M zu klein: abgeschnitten": "M^D = 2 liegt unter dem nötigen Dual-Eintrag 3 für x = 1 und x = 2: nur x = 0 überlebt, das MIP meldet 30 statt 26 mit Status 0.",
    "M zu klein: unzulässig": "M^D = 1 liegt unter 1,5, dem kleinsten Dual-Eintrag, den schon x = 0 braucht: keine Entscheidung überlebt, das MIP ist unzulässig.",
    "Skala ×100, M = 10": "Dieselben Daten mit Kosten in Hundertsteln: Die Duale werden hundertmal größer, M = 10 passt nicht mehr, das MIP ist unzulässig.",
    "Skala ×100, M passend": "Kosten ×100 mit M^D = 300 = 3·s: wieder das Optimum 26.",
    "Riesiges M (10^9)": "Mit M = 10^9 meldet HiGHS auf manchen Plattformen eine Scheinlösung (14 statt 26), auf anderen nicht; die Seite zeigt, was hier gerechnet wurde (Experiment 3).",
}
