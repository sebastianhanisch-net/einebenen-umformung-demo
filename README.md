# Aus zwei Ebenen eine machen – KKT-Umformung, Big-M und das sichere M – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-einebenen-umformung-demo.streamlit.app/)**

Zweites Stück der Linie **Bilevel und Interdiktion** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Eine Behörde (Führer) sperrt Fahrspuren, ein Spediteur (Folger) sucht danach seine billigste Route. Ist der Folger ein lineares Programm, lässt sich seine Reaktion durch ihre KKT-Bedingungen ersetzen, und die Komplementarität („Preis mal Schlupf gleich null“) wird mit Big-M und Binärvariablen linear gemacht: aus zwei Ebenen wird ein gemischt-ganzzahliges Programm. Die Demo misst, was dabei das **M** anrichtet. Alle Daten sind erfunden; das Verkehrsbeispiel ist eine Anwendungskulisse, keine Beratung.

**Einordnung in die Linie.** Vorgänger ist das Stück „Führer und Folger“ (die Aufzählung der Führerentscheidungen wächst exponentiell, die untere Ebene soll zur Nebenbedingung werden: Kante 1→2, *fix*). Danach folgt das Stück zur Interdiktion auf Wegen: Dort steht die Dualisierung (mit einer großen Konstante D, die wie ein Big-M gültig gewählt sein muss) neben der Zeilenerzeugung (Row Generation), die als Master ebenfalls eine solche Konstante D verwendet (Kante 2→3, *fix*). Zum Stück über Rucksack-Interdiktion besteht ein *Kontrast* (Kante 2→6): ist die untere Ebene ganzzahlig, gibt es keine KKT-Bedingungen, die Umformung entfällt. Die Nachbarstücke sind nur beim Namen genannt, ohne Verweis.

## Warum dieses Problem

„M groß genug wählen“ klingt wie eine Nebensache und ist der heikelste Punkt der Umformung: M ist eine **Annahme über die Daten** (die größten Dualpreise und Schlupfwerte, die in einer optimalen Lösung des Folgers vorkommen), und ein Löser prüft sie nicht. Zu kleines M meldet das Optimum zu schlecht oder gar nichts, zu großes M kann einen Wert **unter** der Wahrheit melden, der zu keiner Reaktion des Folgers gehört, und zwar mit Status 0. Die Kernfrage der Demo: Wie oft passiert das bei welchem M, und was hilft?

## Modell

Linearer Folger `min f·y  s. d. A y ≤ b − B x, y ≥ 0`, Führer `min a·x + d·y` mit ganzzahligem x aus {0, …, U} (bei Pineda/Morales stetig) und optional Zeilen für x. KKT: Zulässigkeit des Folgers, duale Zulässigkeit `Aᵀλ − μ = −f` und Komplementarität `λᵢ·Schlupfᵢ = 0`, `μⱼ·yⱼ = 0`. Big-M (Fortuny-Amat und McCarl 1981, aus der Literatur, Zusammenfassung gelesen) ersetzt je Paar das Produkt durch eine Binärvariable und zwei Zeilen: `Schlupf ≤ M^P (1 − z)`, `λ ≤ M^D z`, `y ≤ M^P w`, `μ ≤ M^D (1 − w)`. Das MIP bildet den **optimistischen** Fall ab (bei mehreren optimalen Reaktionen wählt es die für den Führer beste). Formeln und die Handrechnung: 📐-Expander der App.

Eine Entscheidung x **überlebt** bei (M^P, M^D) genau dann, wenn es eine optimale Reaktion mit y und Schlupf höchstens M^P **und** ein optimales Dual mit allen Einträgen höchstens M^D gibt (beide Bedingungen unabhängig; `min_primal_bound`, `min_dual_bound`). Das MIP meldet den besten überlebenden Wert (`predict_mip_value`, Orakel gegen die Definition).

## Methodik

* **Wahrheit:** Aufzählung aller Führerentscheidungen (125 bei der Zufalls-LP, 4 bei Zwei Wege, 443 beim Gitternetz), je ein Folger-LP; Ecken-Aufzählung der Folgerbasen als zweites Verfahren (Zufalls-LP, scipy `linprog` als Gegenprobe).
* **MIP:** `scipy.optimize.milp` (HiGHS) mit `mip_rel_gap = 0`; ein Wert ist **richtig**, wenn er der Wahrheit auf 1e-6 relativ gleicht. Klassen: richtig, unzulässig (Status 2), abgeschnitten (zulässig, aber Wert über der Wahrheit), **zu gut** (Wert unter der Wahrheit; „klar“, wenn die gemeldete Reaktion für den Folger um mehr als 1e-3 relativ vom Optimum abweicht), Status 4 (Rechenfehler, eigener Ausgang, mit Wiederholung bei zeilenskaliertem Modell) und Zeitlimit.
* **Sicheres M:** größter Eintrag über die Ecken des Dual-Polyeders (M^D), größtes y und größter Schlupf je ein LP (M^P); nur für lineare, beschränkte Folger mit x rechts, höchstens 5000 Basen.
* **Ohne M:** alle `2^(m+n)` Komplementaritätsmuster einzeln als MILP ohne Big-M (Zwei Wege: 32; Zufalls-LP: 128).
* **Familien** (nur diese gemessen): Zwei Wege (von Hand), Zufalls-LP (3 + 3 Variablen, 4 Zeilen, Kosten ×1 oder ×100, 300 Instanzen je Satz, zwei unabhängige Sätze A und B), Gitternetz 3×3 (12 Abschnitte, 12 einfache Wege, Fahrzeit und Risiko je Abschnitt 1 bis 9, Kapazität 3 bis 6, Sperrkosten 1 bis 4, 60 Instanzen).
* **Eingefroren:** die Messreihen stehen in `eum_frozen.json` (Erzeuger `tools/eum_make_tables.py`, `--check` rechnet eine Stichprobe neu). Live laufen die Hauptansicht, eine Einzelinstanz je Experiment und die kleinen Rechnungen (Dual-Ecken, Muster, Pineda/Morales).

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen: HiGHS in scipy 1.18.1, Python 3.14.6, Windows 11, gemessen am 2026-12-13. Sie sind **Band-Angaben** (zwei Sätze, Plattform und Löserversion gehören dazu), keine Konstanten. Jede Zahl steht in `tests/test_claims.py`.

| Frage | Befund (Satz A / Satz B, je 300 Instanzen der Zufalls-LP, Kosten ×1, wenn nicht anders gesagt) |
|---|---|
| Zwei Wege: Wahrheit | Führerziel 30, 28, 26 für x = 0, 1, 2 (x = 3 macht den Folger unzulässig); Optimum 26 bei x = 2. Kleinste nötige Dual-Schranke 1,5 · s, 3 · s, 3 · s; sicheres M: M^D = 3 · s, M^P = 6 (`tests/test_algorithm.py`) |
| Zwei Wege: M zu klein | M^D = 1: unzulässig; bei M^P = 10 und M^D zwischen 1,5 und unter 3: Wert 30 (nur x = 0 überlebt), Status 0; ab M^D = 3: 26. Bei Kosten ×100 verschieben sich die Schwellen auf 150 und 300 |
| Zufalls-LP: M = 10 (gemeinsames M) | 34 / 40 richtig; 196 / 184 unzulässig (65,3 % / 61,3 %), 69 / 76 abgeschnitten (23,0 % / 25,3 %) |
| Wie groß muss M sein? | M = 20: 130 / 138 richtig; M = 40: 296 / 298; M = 60 und 100: 300 / 300. Bei M = 60 bis 3000 vereinzelt Status 4 (siehe unten) |
| Skala ×100 (gleiche Aufgabe, Kosten mal 100) | M = 10: 0 / 0 richtig (300 unzulässig); M = 300: 81 / 68; M = 1000: 224 / 234; M = 3000: 291 / 290; M = 10^5: 300 / 300 |
| Scheinlösungen bei riesigem M (Kosten ×1) | „zu gut“: erstmals bei M = 10^6 (7 / 8 Läufe), 10^7: 100 / 97, 10^8: 111 / 120, 10^9: 144 / 160 von 300; bei M ≤ 10^5 kein Fall |
| … bei Kosten ×100 | erstmals bei M = 10^8 (7 / 9), 10^9: 134 / 153; bei M ≤ 10^7 kein Fall im ersten Lauf (eine Wiederholung nach Status 4 ergibt bei 10^7 einmal „zu gut“): der Einsatz hängt an der Skala (10^6 gegen 10^8; das Raster ist dort grob) |
| Gitternetz (60 Instanzen, 443 Entscheidungen) | M = 10: 0 richtig (60 unzulässig); M = 20: 9; M = 30: 51; M = 40 bis 10^5: 60 von 60; M = 10^6: 46 richtig und 14 zu gut; M = 10^7: 8 und 52; M = 10^9: 7 und 53 |
| Regel „größte rechte Seite“ (von uns gewählt, kein Literaturbeleg) | Kosten ×1: 292 / 294 richtig; Kosten ×100: 0 / 3 richtig (299 / 297 unzulässig) |
| Regel „10 × größter Datenbetrag“ | Kosten ×1: 300 / 300; Kosten ×100: 297 / 299 (die übrigen sind Status 4, nach Wiederholung richtig) |
| Sicheres M (Ecken des Dual-Polyeders) | Kosten ×1: 299 / 300 richtig (1 Status 4), Kosten ×100: 300 / 300. Halbes sicheres M: 102 / 110 bzw. 165 / 170 von 300 |
| Pineda/Morales (konstruiertes Zahlenbeispiel, kein Straßennetz) | Bei M^P = 200: M^D = 25, 50, 99: das MIP meldet 1 mit Status 0; ab M^D = 100: 102 (die Wahrheit). „M verdoppeln, bis sich nichts mehr ändert“ endet bei 25 und 50 mit dem falschen Wert 1 |
| Ohne M: alle Muster | Zufalls-LP ×1: 300 von 300 richtig, 128 Löser-Aufrufe je Instanz gegen 1, im Mittel 5,23 zulässige Muster. Gitternetz: 2^25 = 33 554 432 Muster, nicht aufzählbar |
| Ohne jede Komplementarität (High-Point-Relaxation) | Zufalls-LP ×1: Wert besser als die Wahrheit in 208 / 209 von 300 Instanzen, nie schlechter (Heimat der Zahl: das Stück „Führer und Folger“) |
| Optimistisch ≠ pessimistisch | Gitternetz: in 17 von 60 Instanzen ist der pessimistische Wert schlechter; das MIP bildet nur den optimistischen ab |

**Status 4.** HiGHS meldet bei Big-M-Modellen vereinzelt Status 4 („Solve error“), bei M von 10 bis 10^7 (Beispiele in Satz A: M = 10, 200, 10^4, 10^5), nicht bei M = 5 und nicht bei 10^8 und 10^9 (je 0 von 1200 Läufen). Mit 37 Fällen insgesamt (28 davon im M-Raster) lässt sich ein Muster in M weder belegen noch ausschließen. Die Demo zählt das als eigenen Ausgang und wiederholt mit gleichmäßig zeilenskaliertem Modell; die Wiederholung ist fast immer richtig; Ausnahmen gibt es beim halben sicheren M (dort ist ohnehin vieles falsch) und einmal bei Kosten ×100, M = 10^7, Satz A (dort kommt „zu gut“ heraus); die Spalte `retry` in `eum_frozen.json` hat jeden Fall.

**Abgeschnitten bei riesigem M.** Auch das kommt vor: bei Kosten ×1 und M = 10^8 und 10^9 melden 4 von 1200 Läufen (2 Sätze mal 2 M-Werte mal 300 Instanzen) einen Wert über der Wahrheit mit Status 0 (Satz A: 2 bei 10^8; Satz B: je 1 bei 10^8 und 10^9). Der Löser verfehlt dort numerisch das Optimum; das Abschneiden hängt also nicht nur an einem zu kleinen M.

### Befunde und Korrekturen gegenüber dem Plan

Der Plan nannte Erwartungswerte aus der Vormessung; neu gemessen weichen sie ab, und die Demo nennt die neuen:

* **High-Point:** 208 / 209 statt 218 von 300 (andere Instanzen, eigener Generator mit gleicher Familie).
* **M = 10:** 34 / 40 richtig statt 35; unzulässig 65,3 % / 61,3 % statt 62,3 %, abgeschnitten 23,0 % / 25,3 % statt 28,0 %: ein Band, kein Punktwert.
* **Zu gut bei 10^6 (Kosten ×1):** 7 / 8 statt 13 von 300; bei 10^7 100 / 97 und bei 10^9 144 / 160 von 300.
* **„Größte rechte Seite“, Kosten ×1:** 292 / 294 statt 296; **Kosten ×100:** 0 / 3 statt 1.
* **Halbes sicheres M:** 102 / 110 statt 114.
* **Status 4:** nicht erst bei großem M, sondern vereinzelt auch bei kleinem und mittlerem M; der Plan sprach von „300 von 300“ für M = 60 bis 1000, gemessen sind 299 bis 300 (der Rest Status 4).
* **Zu gut als Klasse:** alle gemessenen Fälle sind „klar“ (die gemeldete Reaktion ist für den Folger nicht optimal); die Klasse „zu gut im Rahmen der Löser-Toleranz“ blieb leer.

## Ehrliche Grenzen

* **Drei Familien** gemessen (Zwei Wege, Zufalls-LP mit 3 + 3 Variablen und 4 Zeilen, ein 3×3-Gitter mit aufgezählten Wegen). Größere Gitter, Hub-Netze, Zufallsnetze, ganzzahlige untere Ebenen: nicht gemessen. Die Zahlen sagen nichts über andere Familien.
* **Plattform und Löser:** „zu gut“ hängt an den Standardtoleranzen von HiGHS und an der Plattform (gemessen unter Windows; auf anderen Plattformen kann das Preset „Riesiges M“ 26 statt 14 melden). Die Tests prüfen diese Spalten nur als Band. Andere Löser, strengere Toleranzen und SOS1-Bedingungen sind nicht gemessen (`scipy.optimize.milp` kennt kein SOS1).
* **Zeit und Knoten gegen M:** nicht neu gemessen. Eine frühere Messung (Vormessung der Linie, an anderen Instanzen) zeigte bis M = 10^4 keinen erkennbaren Zusammenhang; das steht hier nicht als Befund.
* **„Größte rechte Seite“** ist eine von uns gewählte, naive Regel und kein Literaturbeleg. Ob in der Praxis solche Regeln verbreitet sind, ist nicht gemessen.
* **„Nicht prüfbar“** gilt nur allgemein: Für lineares Bilevel ist ein gültiges M nicht effizient prüfbar, außer P = NP (Kleinert, Labbé, Plein, Schmidt 2020 zeigen das für die Prüfung, dass M keine Ecke des Dual-Polyeders abschneidet; die Prüfung gegen optimale Duale ist so schwer wie das Bilevel-Problem selbst; aus der Literatur, Zusammenfassung gelesen). Dass ein gültiges M polynomieller Größe existiert, zeigt Buchheim 2023 (Zusammenfassung gelesen). Das sichere M der Demo gilt nur für lineare, beschränkte Folger mit x rechts.
* **Pineda/Morales 2019** ist ein konstruiertes Zahlenbeispiel (kein Straßennetz und kein Häufigkeitsbeleg), selbst nachgerechnet.
* **Ausgabe:** HiGHS schreibt bei sehr großem M Zeilen `HighsMipSolverData::transformNewIntegerFeasibleSolution tmpSolver.run();` in die Konsole (im Log der Cloud-App sichtbar); sie betreffen nur die Ausgabe.
* **Löser heute:** MibS, BilevelJuMP und BOBILib werden nur beim Namen genannt (ohne Messung, Zusammenfassung gelesen).
* **Oberfläche:** Presets liegen in der Seitenleiste (DEMO-PLAYBOOK §2). Die Plotly-Diagramme sind nicht mit echtem Mausklick getestet.

## Verifikation

188 Tests, alle grün (Laufzeit rund 47 Sekunden bei einer Messung am 2026-12-13, ein Prozess, Windows).

- **Kern:** Hauptbeispiel Zwei Wege gegen die Handrechnung, je Einheit der KKT-Zeilen (primale Zulässigkeit, Schlupf-, Dual-, Stationaritäts-, y- und μ-Zeilen) ein Mini-Instanz-Test mit Annahme- und Ablehnungsvektoren (`tests/test_algorithm.py`).
- **Randfälle:** kleinste Instanz, M = 0, keine zulässige Entscheidung, U = 0, f = 0 (optimistisch ≠ pessimistisch), Aufzählungsgrenzen, Schwellen einschließlich, Netz-Zähler (`tests/test_edge_cases.py`).
- **Orakel gegen die Definition** (`tests/test_oracle_einebenen_umformung.py`): Ecken-Aufzählung gegen `linprog` (3 Instanzen mal 125 Entscheidungen), highs-ipm gegen highs-ds, MIP-Wert gegen die LP-Vorhersage aus der Überlebensbedingung (M = 10, 20, 60 auf 6 Seeds), sicheres M, Musteraufzählung gegen die Wahrheit, Skaleninvarianz, High-Point als untere Schranke. **Fehlerfinder:** je weggelassene KKT-Familie fällt der Anteil richtiger Läufe bei M = 60 ab.
- **Verdikte** an von Hand gebauten Messreihen (`tests/test_verdicts.py`), **Presets** (`tests/test_presets.py`), **Messreihen** innere Widersprüche und Stichprobe neu gerechnet (`tests/test_tables.py`), **Generatoren** und Kopie des Zufallsgenerators mit gespeichertem Hash (`tests/test_scenario.py`), **Behauptungen** dieses READMEs (`tests/test_claims.py`).
- **Oberfläche:** AppTest (Standardlauf, jedes Preset, jede Auswahl der Hauptansicht, jede Familie und Regel der Experimente), Layout (Schnellstart in der Seitenleiste, fester Kopf, Markierung), Footer, Laufzeit-Importe (`scipy` steht in `requirements.txt`).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: Hauptansicht, fünf Experimente, Grenzen, Formeln |
| `eum_algorithm.py` | Kern: KKT-Zeilen, Big-M-MIP, Wahrheit, Überlebensbedingung, sicheres M, Musteraufzählung |
| `eum_constants.py` | Regler, Raster, Seeds, Klassen, Farben, Presets, Familientabelle |
| `eum_evaluation.py` | Hauptansicht (live), Zugriff auf `eum_frozen.json`, Verdikte |
| `eum_frozen.json` | eingefrorene Messreihen (Satz A und B, Gitternetz, Muster) |
| `eum_layout.py` | Fester Kopf (Stylesheet) |
| `eum_presets.py` | Permalink, Presets (Seitenleiste), Zufallsknopf |
| `eum_rng.py` | Kopie des SplitMix64-Generators der Vorlage (Hash im Test) |
| `eum_scenario.py` | Zwei Wege, Zufalls-LP, Gitternetz, Pineda/Morales |
| `eum_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `modul_frisch.py` | lädt nach einem Update veränderte Hilfsmodule neu (Cloud) |
| `tools/eum_make_tables.py` | Erzeuger der Messreihen (`--part`, `--merge`, `--check`), Entscheidungskriterien im Kopf |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt, mit scipy) |
| `tests/` | siehe Verifikation |

## Bewusst nicht umgesetzt

* **PDF-Export, Dualitätsumformung ohne Big-M, SOS1/Indikator-Bedingungen:** nicht Gegenstand dieses Stücks (SOS1 kennt `scipy.optimize.milp` nicht).
* **Größere Netze und Zeit/Knoten-Messung:** nicht gemessen, siehe Grenzen.
* **Pessimistischer Fall im MIP:** nicht umgesetzt; die Demo zeigt nur, dass er sich vom optimistischen unterscheiden kann.
* **Ganzzahlige untere Ebene:** hat keine KKT-Bedingungen; das behandelt ein anderes Stück der Linie.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Messreihen neu erzeugen (dauert einige Minuten je Teil): `python tools/eum_make_tables.py --part lp1A` (und `lp1B`, `lp100A`, `lp100B`, `netz`, `muster`), danach `--merge`; Stichprobe prüfen: `--check`.

Gebaut mit Streamlit, Plotly, NumPy und SciPy (HiGHS).

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
