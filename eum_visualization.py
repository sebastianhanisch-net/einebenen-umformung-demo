"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import plotly.graph_objects as go

import eum_constants as C
import eum_scenario as S


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360, legend=True):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="rgba(0,0,0,0)", showlegend=legend)
    if legend:
        fig.update_layout(legend=dict(orientation="h", y=-0.25))
    return lock_axes(fig)


def build_main(a):
    """Hauptansicht: Führerziel F(x) je Sperrung. Überlebende Entscheidungen gefüllt, abgeschnittene hohl, x = 3 (Folger unzulässig) als Kreuz.
    Waagerechte Linie: der Wert, den das MIP meldet, mit Stern an der gemeldeten Entscheidung."""
    fig = go.Figure()
    ok = [r for r in a.rows if r["feasible"]]
    ueb = [r for r in ok if r["survives"]]
    weg = [r for r in ok if not r["survives"]]
    fig.add_trace(
        go.Scatter(x=[r["x"] for r in ueb], y=[r["F"] for r in ueb], mode="markers", name="überlebt bei (M^P, M^D)", marker=dict(size=14, color=C.COLOR_CLASS["richtig"]),
                   hovertemplate="x = %{x}: F = %{y}<extra></extra>")
    )
    fig.add_trace(
        go.Scatter(x=[r["x"] for r in weg], y=[r["F"] for r in weg], mode="markers", name="abgeschnitten", marker=dict(size=14, color="rgba(0,0,0,0)", line=dict(width=2, color="#888")),
                   hovertemplate="x = %{x}: F = %{y} (abgeschnitten)<extra></extra>")
    )
    nein = [r for r in a.rows if not r["feasible"]]
    if nein:
        fig.add_trace(go.Scatter(x=[r["x"] for r in nein], y=[a.opt for _ in nein], mode="markers", name="Folger unzulässig", marker=dict(size=12, symbol="x", color="#888"), hoverinfo="skip"))
    if a.run.value is not None:
        farbe = C.COLOR_CLASS[C.CODE[a.code]]
        fig.add_hline(y=a.run.value, line=dict(color=farbe, dash="dash", width=2))
        fig.add_trace(
            go.Scatter(x=[float(a.run.x[0])], y=[a.run.value], mode="markers", name="meldet das MIP", marker=dict(size=18, symbol="star", color=farbe, line=dict(width=1, color="#333")),
                       hovertemplate="MIP: x = %{x}, Wert %{y}<extra></extra>")
        )
    fig.update_xaxes(title_text="Gesperrte Spuren x", tickmode="array", tickvals=[0, 1, 2, 3], range=[-0.4, 3.4])
    fig.update_yaxes(title_text="Führerziel F(x) = Sperrkosten + Risiko")
    return _base(fig, 340)


def build_class_bars(counts_by_m: dict, selected_key: str | None = None, title_y: str = "Anteil der Läufe (%)"):
    """Gestapelte Anteile der Klassen über das M-Raster. `counts_by_m`: {Schlüssel (str(M)): class_counts(...)} in Rasterreihenfolge."""
    keys = list(counts_by_m)
    labels = [C.m_label(float(k)) for k in keys]
    fig = go.Figure()
    for kl in C.KLASSEN:
        werte = [100.0 * counts_by_m[k][kl] / counts_by_m[k]["n"] for k in keys]
        if not any(werte):
            continue
        fig.add_trace(go.Bar(x=labels, y=werte, name=C.KLASSEN_NAMEN[kl], marker_color=C.COLOR_CLASS[kl], hovertemplate="M = %{x}: %{y:.1f} %<extra>" + C.KLASSEN_NAMEN[kl] + "</extra>"))
    fig.update_layout(barmode="stack")
    if selected_key is not None and selected_key in keys:
        fig.add_vline(x=keys.index(selected_key), line=dict(color="#333", width=2, dash="dot"))
    fig.update_xaxes(title_text="gemeinsames M (M^P = M^D)", type="category")
    fig.update_yaxes(title_text=title_y, range=[0, 100])
    return _base(fig, 380)


def build_rules(rule_counts: dict):
    """Anzahl richtiger Läufe je Regel für M, bei Kosten ×1 und ×100. `rule_counts`: {Regel: {1: Zahl, 100: Zahl}}."""
    regeln = list(rule_counts)
    namen = [C.REGEL_NAMEN[r].split(" (")[0] for r in regeln]
    fig = go.Figure()
    for scale, farbe in ((1, "#2F6B65"), (100, "#e08a1e")):
        fig.add_trace(go.Bar(x=namen, y=[rule_counts[r][scale] for r in regeln], name=f"Kosten ×{scale}", marker_color=farbe, hovertemplate="%{x}: %{y} von 300<extra>×" + str(scale) + "</extra>"))
    fig.update_layout(barmode="group")
    fig.update_xaxes(type="category")
    fig.update_yaxes(title_text="richtige Läufe (von 300)", range=[0, 305])
    return _base(fig, 360)


def build_zu_gut(series: list, keys: list):
    """Anteil „zu gut“ (in %) über große M, je Familie. `series`: Liste (Beschriftung, [Anteil je Schlüssel in keys], Farbe, Strich)."""
    labels = [C.m_label(float(k)) for k in keys]
    fig = go.Figure()
    for name, werte, farbe, strich in series:
        fig.add_trace(go.Scatter(x=labels, y=werte, mode="lines+markers", name=name, line=dict(color=farbe, width=3, dash=strich),
                                 hovertemplate="M = %{x}: %{y:.1f} %<extra>" + name + "</extra>"))
    fig.update_xaxes(title_text="gemeinsames M (M^P = M^D)", type="category")
    fig.update_yaxes(title_text="Läufe mit Wert unter der Wahrheit (%)", range=[0, 100])
    return _base(fig, 360)


def build_net(closed: dict | None = None, title: str = ""):
    """Gitter 3×3: Knoten 0 (links oben) bis 8 (rechts unten); gesperrte Abschnitte rot gestrichelt mit der Zahl gesperrter Spuren. `closed`: {Abschnitt: Spuren}."""
    closed = closed or {}
    fig = go.Figure()
    for k, (u, v) in enumerate(S.NETZ_EDGES):
        (x0, y0), (x1, y1) = S.NETZ_POS[u], S.NETZ_POS[v]
        zu = closed.get(k, 0)
        fig.add_trace(
            go.Scatter(
                x=[x0, x1], y=[y0, y1], mode="lines", hoverinfo="skip", showlegend=False,
                line=dict(color=C.COLOR_CLOSED if zu else C.COLOR_EDGE, width=5 if zu else 3, dash="dash" if zu else "solid"),
            )
        )
        if zu:
            fig.add_annotation(x=(x0 + x1) / 2, y=(y0 + y1) / 2, text=f"−{zu}", showarrow=False, bgcolor="rgba(255,255,255,0.88)", font=dict(color=C.COLOR_CLOSED, size=14))
    xs = [S.NETZ_POS[v][0] for v in range(9)]
    ys = [S.NETZ_POS[v][1] for v in range(9)]
    fig.add_trace(
        go.Scatter(x=xs, y=ys, mode="markers", showlegend=False, hoverinfo="skip", marker=dict(size=18, color=[C.COLOR_CLASS["richtig"] if v in (0, 8) else C.COLOR_NODE for v in range(9)]))
    )
    fig.add_annotation(x=0, y=0.3, text="Start", showarrow=False)
    fig.add_annotation(x=2, y=-2.3, text="Ziel", showarrow=False)
    fig.update_xaxes(visible=False, range=[-0.5, 2.5])
    fig.update_yaxes(visible=False, range=[-2.6, 0.6])
    return _base(fig, 300, legend=False)
