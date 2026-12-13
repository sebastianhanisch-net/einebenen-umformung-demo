"""Permalink (Begrenzen/Einrasten), Presets und Zufalls-Button (Standardmuster aus dem Demo-Portfolio)."""

import math
import random
from dataclasses import dataclass

import streamlit as st

import eum_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None  # bei Auswahlreglern: die erlaubten Werte (ein Permalink rastet auf den nächsten ein)


SETTING_SPECS = {
    "skala_radio": SettingSpec("s", float, C.DEFAULT_SKALA, min(C.SKALEN), max(C.SKALEN), C.SKALEN),
    "mp_select": SettingSpec("mp", float, C.DEFAULT_MP, min(C.M_OPTIONS), max(C.M_OPTIONS), C.M_OPTIONS),
    "md_select": SettingSpec("md", float, C.DEFAULT_MD, min(C.M_OPTIONS), max(C.M_OPTIONS), C.M_OPTIONS),
    "inst_input": SettingSpec("inst", int, C.DEFAULT_INST, C.INST_MIN, C.INST_MAX),
    "netz_input": SettingSpec("netz", int, C.DEFAULT_NETZ, C.NETZ_MIN, C.NETZ_MAX),
}
PRESET_KEYS = {"skala": "skala_radio", "mp": "mp_select", "md": "md_select", "inst": "inst_input", "netz": "netz_input"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def snap(spec: SettingSpec, value):
    """Wert auf die Reglergrenzen begrenzen bzw. auf die nächste erlaubte Option einrasten (bei Optionen nach dem Logarithmus)."""
    if spec.options:
        return min(spec.options, key=lambda o: abs(math.log(o) - math.log(max(value, 1e-9))))
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if value != value or value in (float("inf"), float("-inf")):
                continue
            st.session_state[state_key] = snap(spec, value)
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = f"{value:g}" if isinstance(value, float) else str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler (auch den, zu dem das Preset nichts sagt, dann auf den Standardwert): Markierung und angezeigter Fall passen zusammen."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen
    Standardwert) mit dem Session State. Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS,
    dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das für jeden Regler)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario der Hauptansicht „Zwei Wege“ laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_instance():
    st.session_state["inst_input"] = random.randint(C.INST_MIN, C.INST_MAX)
    st.session_state["netz_input"] = random.randint(C.NETZ_MIN, C.NETZ_MAX)
