from __future__ import annotations

import html
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from features import ajouter_variables

# =============================================================================
# CONFIG
# =============================================================================
DOSSIER = Path(__file__).parent / "artefacts"

st.set_page_config(
    page_title="Prédiction du type d'assurance",
    page_icon=":material/monitor_heart:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =============================================================================
# DESIGN SYSTEM — style « Minimalism & Swiss » · palette cyan / vert santé · Figtree
# =============================================================================
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700&display=swap');

/* ============ Design tokens ============ */
:root {
  --primary: #0E7490;
  --primary-700: #0B5F76;
  --primary-50: #ECFEFF;
  --primary-100: #CFF4F9;
  --ink: #0F2F3C;
  --ink-2: #334E5C;
  --muted: #52687A;
  --line: #D8E7EC;
  --surface: #FFFFFF;
  --canvas: #F4F9FA;
  --amber: #B45309;
  --amber-50: #FFFBEB;
  --amber-line: #FCD9A0;
  --radius: 14px;
  --shadow-sm: 0 1px 2px rgba(15, 47, 60, .05), 0 2px 8px rgba(15, 47, 60, .04);
  --shadow-md: 0 2px 4px rgba(15, 47, 60, .05), 0 12px 28px rgba(15, 47, 60, .08);
  --ease: cubic-bezier(.2, .7, .2, 1);
}

/* ============ Base ============ */
html, body, [class*="css"], .stApp, button, input, textarea, select {
  font-family: 'Figtree', 'Noto Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.stApp {
  background:
    radial-gradient(1200px 420px at 50% -120px, #E3F3F7 0%, rgba(227, 243, 247, 0) 70%),
    var(--canvas);
  color: var(--ink);
}
.block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem; }
footer, [data-testid="stDecoration"] { visibility: hidden; height: 0; }
header[data-testid="stHeader"] { background: transparent; }
p, li { line-height: 1.6; }
::selection { background: var(--primary-100); color: var(--ink); }

@keyframes fadeUp { from { opacity: 0; transform: translateY(8px); } }
@keyframes barGrow { from { transform: scaleX(0); } }
@property --pct { syntax: '<number>'; inherits: false; initial-value: 0; }
@keyframes ringIn { from { --pct: 0; } }

/* ============ En-tête ============ */
.hero {
  position: relative; overflow: hidden;
  display: flex; align-items: center; gap: 1.5rem;
  padding: 2rem 2.2rem; margin-bottom: 1.6rem;
  border-radius: 20px; color: #fff;
  background: linear-gradient(120deg, #0B3C4D 0%, #0D5870 55%, #0E7490 100%);
  box-shadow: var(--shadow-md);
  animation: fadeUp .45s var(--ease) both;
}
.hero::before {
  content: ""; position: absolute; inset: 0; pointer-events: none;
  background-image:
    linear-gradient(rgba(255, 255, 255, .07) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255, 255, 255, .07) 1px, transparent 1px);
  background-size: 34px 34px;
  -webkit-mask-image: linear-gradient(100deg, transparent 15%, #000 100%);
          mask-image: linear-gradient(100deg, transparent 15%, #000 100%);
}
.hero > * { position: relative; }
.hero-icon {
  flex: none; width: 58px; height: 58px; display: grid; place-items: center;
  border-radius: 16px; background: rgba(255, 255, 255, .12);
  border: 1px solid rgba(255, 255, 255, .24);
}
.hero-icon svg { width: 28px; height: 28px; }
.hero h1 {
  margin: 0 0 .35rem 0; padding: 0; color: #fff !important;
  font-size: clamp(1.4rem, 2.5vw, 1.95rem); font-weight: 700; letter-spacing: -.02em; line-height: 1.2;
}
.hero p { margin: 0; max-width: 62ch; font-size: .98rem; color: rgba(255, 255, 255, .86); }
.hero-chips { display: flex; flex-wrap: wrap; gap: .5rem; margin-top: 1rem; }
.chip {
  display: inline-flex; align-items: center; gap: .4rem;
  padding: .28rem .75rem; border-radius: 999px;
  font-size: .8rem; font-weight: 500; color: #fff;
  background: rgba(255, 255, 255, .12); border: 1px solid rgba(255, 255, 255, .22);
}
.chip b { font-weight: 700; font-variant-numeric: tabular-nums; }

/* ============ Onglets ============ */
div[data-baseweb="tab-list"] { gap: .25rem; border-bottom: 1px solid var(--line); }
button[data-baseweb="tab"] {
  height: 48px; padding: 0 1.1rem; background: transparent;
  color: var(--muted); font-weight: 600 !important; font-size: .95rem !important;
  border-radius: 10px 10px 0 0; transition: color .18s ease, background-color .18s ease;
}
button[data-baseweb="tab"]:hover { color: var(--primary); background: var(--primary-50); }
button[data-baseweb="tab"][aria-selected="true"] { color: var(--primary); }
button[data-baseweb="tab"]:focus-visible { outline: 3px solid rgba(14, 116, 144, .35); outline-offset: -3px; }
div[data-baseweb="tab-highlight"] { background: var(--primary); height: 3px; border-radius: 3px 3px 0 0; }
div[data-baseweb="tab-border"] { background: transparent; }
div[data-baseweb="tab-panel"] { padding-top: 1.2rem; animation: fadeUp .35s var(--ease) both; }

/* ============ Titres de section ============ */
.section-title {
  display: flex; align-items: center; gap: .65rem;
  margin: 1.5rem 0 .85rem 0; padding: 0; border: 0;
  font-size: .78rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase;
  color: var(--ink-2);
}
.section-title::before { content: ""; width: 4px; height: 15px; border-radius: 2px; background: var(--primary); }
.section-title::after { content: ""; flex: 1; height: 1px; background: var(--line); }

/* ============ Formulaire ============ */
div[data-testid="stForm"] {
  background: var(--surface); border: 1px solid var(--line); border-radius: 18px;
  padding: .6rem 1.6rem 1.4rem 1.6rem; box-shadow: var(--shadow-sm);
}
div[data-testid="stWidgetLabel"] p { font-size: .84rem; font-weight: 600; color: var(--ink-2); }

div[data-baseweb="input"], div[data-baseweb="select"] > div, div[data-baseweb="base-input"] {
  border-radius: 10px !important; border-color: var(--line) !important; background: #fff !important;
  transition: border-color .16s ease, box-shadow .16s ease;
}
div[data-baseweb="input"]:hover, div[data-baseweb="select"] > div:hover { border-color: #9CC4D0 !important; }
div[data-baseweb="input"]:focus-within, div[data-baseweb="select"] > div:focus-within {
  border-color: var(--primary) !important; box-shadow: 0 0 0 3px rgba(14, 116, 144, .16);
}
input { font-variant-numeric: tabular-nums; }
div[data-testid="stNumberInput"] button { transition: background-color .15s ease; }
div[data-testid="stRadio"] label { cursor: pointer; }
div[data-testid="stRadio"] [role="radiogroup"] { gap: 1.1rem; }


/* Typographie homogène dans les composants BaseWeb (listes déroulantes, champs) */
[data-baseweb] input, [data-baseweb="select"] *, [data-baseweb="popover"] * { font-family: inherit; }
button[data-baseweb="tab"] p { font-size: .97rem; font-weight: 600; }
button[data-testid^="stBaseButton"] p { font-size: 1rem; font-weight: 600; letter-spacing: .005em; }

/* ============ Boutons ============ */
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"],
div.stFormSubmitButton > button,
div.stButton > button[kind="primary"] {
  min-height: 3rem; border: 0 !important; border-radius: 12px !important;
  background: var(--primary) !important; color: #fff !important;
  font-weight: 600 !important; letter-spacing: .005em; cursor: pointer;
  box-shadow: 0 1px 2px rgba(11, 95, 118, .3), 0 6px 16px rgba(14, 116, 144, .22);
  transition: background-color .18s ease, transform .18s var(--ease), box-shadow .18s ease;
}
button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="stBaseButton-primaryFormSubmit"]:hover,
div.stFormSubmitButton > button:hover {
  background: var(--primary-700) !important; transform: translateY(-1px);
  box-shadow: 0 2px 4px rgba(11, 95, 118, .3), 0 10px 22px rgba(14, 116, 144, .28);
}
button[data-testid="stBaseButton-primary"]:active,
button[data-testid="stBaseButton-primaryFormSubmit"]:active,
div.stFormSubmitButton > button:active { transform: translateY(0) scale(.99); }
button:focus-visible { outline: 3px solid rgba(14, 116, 144, .4) !important; outline-offset: 2px; }

div[data-testid="stDownloadButton"] > button,
button[data-testid="stBaseButton-secondary"] {
  min-height: 2.9rem; border-radius: 12px; cursor: pointer;
  border: 1px solid var(--primary); color: var(--primary); background: #fff; font-weight: 600;
  transition: background-color .18s ease, transform .18s var(--ease);
}
div[data-testid="stDownloadButton"] > button:hover,
button[data-testid="stBaseButton-secondary"]:hover { background: var(--primary-50); border-color: var(--primary-700); color: var(--primary-700); }

/* ============ Résultat de prédiction ============ */
.result {
  position: relative; overflow: hidden;
  display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.35fr); gap: 2.2rem; align-items: center;
  padding: 1.7rem 1.9rem 1.7rem 2.1rem; margin: .4rem 0 1rem 0;
  background: var(--surface); border: 1px solid var(--line); border-radius: 18px;
  box-shadow: var(--shadow-md); animation: fadeUp .45s var(--ease) both;
}
.result::before { content: ""; position: absolute; inset: 0 auto 0 0; width: 5px; background: var(--primary); }
.result.warn::before { background: #D97706; }
.result-main { display: flex; align-items: center; gap: 1.3rem; }
.ring {
  --pct: 0; --ring: var(--primary);
  position: relative; flex: none; width: 96px; height: 96px; border-radius: 50%;
  display: grid; place-items: center;
  background: conic-gradient(var(--ring) calc(var(--pct) * 1%), #E3EEF1 0);
  animation: ringIn 1s var(--ease) both;
}
.ring::before { content: ""; position: absolute; inset: 9px; border-radius: 50%; background: var(--surface); }
.ring span { position: relative; font-size: 1.2rem; font-weight: 700; color: var(--ink); font-variant-numeric: tabular-nums; }
.result.warn .ring { --ring: #D97706; }
.result-label { font-size: .75rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase; color: var(--muted); margin-bottom: .3rem; }
.result-value { font-size: 1.8rem; font-weight: 700; letter-spacing: -.02em; line-height: 1.15; color: var(--ink); }
.badge {
  display: inline-block; margin-top: .6rem; padding: .2rem .65rem; border-radius: 999px;
  font-size: .78rem; font-weight: 600; color: var(--primary-700); background: var(--primary-50); border: 1px solid var(--primary-100);
}
.result.warn .badge { color: var(--amber); background: var(--amber-50); border-color: var(--amber-line); }

.prob-row { display: grid; grid-template-columns: 118px minmax(0, 1fr) 58px; align-items: center; gap: .9rem; padding: .38rem 0; }
.prob-name { font-size: .92rem; font-weight: 500; color: var(--ink-2); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.prob-row.top .prob-name { font-weight: 700; color: var(--ink); }
.prob-track { height: 9px; border-radius: 99px; background: #E8F1F4; overflow: hidden; }
.prob-fill {
  display: block; width: 100%; height: 100%; border-radius: 99px; background: #A4C8D3;
  transform-origin: left center; transform: scaleX(var(--w));
  animation: barGrow .8s var(--ease) var(--d) both;
}
.prob-row.top .prob-fill { background: var(--primary); }
.result.warn .prob-row.top .prob-fill { background: #D97706; }
.prob-val { text-align: right; font-size: .9rem; font-weight: 600; color: var(--ink-2); font-variant-numeric: tabular-nums; }
.prob-row.top .prob-val { color: var(--ink); font-weight: 700; }

.result-note {
  display: flex; gap: .7rem; align-items: flex-start;
  padding: .85rem 1rem; margin-bottom: 1rem; border-radius: 12px;
  background: var(--amber-50); border: 1px solid var(--amber-line); color: #7A3E06; font-size: .92rem;
  animation: fadeUp .45s var(--ease) .1s both;
}
.result-note svg { flex: none; width: 18px; height: 18px; margin-top: 2px; }

/* ============ Métriques ============ */
div[data-testid="stMetric"] {
  position: relative; overflow: hidden;
  background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius);
  padding: 1rem 1.2rem; box-shadow: var(--shadow-sm);
  transition: transform .2s var(--ease), box-shadow .2s ease, border-color .2s ease;
}
div[data-testid="stMetric"]::before { content: ""; position: absolute; inset: 0 0 auto 0; height: 3px; background: var(--primary); opacity: .85; }
div[data-testid="stMetric"]:hover { transform: translateY(-2px); box-shadow: var(--shadow-md); border-color: #B9D9E2; }
div[data-testid="stMetricLabel"] p { color: var(--muted) !important; font-weight: 600; font-size: .85rem; }
div[data-testid="stMetric"], div[data-testid="stMetric"] * { font-family: 'Figtree', 'Noto Sans', system-ui, sans-serif !important; }
div[data-testid="stMetricValue"] { color: var(--ink); font-weight: 700; letter-spacing: -.02em; font-variant-numeric: tabular-nums; }

/* ============ Composants Streamlit ============ */
section[data-testid="stFileUploaderDropzone"] {
  border: 1.5px dashed #8FBFCD; border-radius: 16px; background: #F7FCFD;
  transition: background-color .2s ease, border-color .2s ease;
}
section[data-testid="stFileUploaderDropzone"]:hover { background: var(--primary-50); border-color: var(--primary); }
div[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: var(--radius); background: var(--surface); box-shadow: var(--shadow-sm); overflow: hidden; }
div[data-testid="stExpander"] summary { font-weight: 600; transition: background-color .15s ease; }
div[data-testid="stExpander"] summary:hover { background: var(--primary-50); }
div[data-testid="stAlert"] { border-radius: 12px; border: 1px solid var(--line); animation: fadeUp .3s var(--ease) both; }
div[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; box-shadow: var(--shadow-sm); }
div[data-testid="stCode"] pre, .stCode pre { border-radius: 10px; }
hr { border-color: var(--line) !important; margin: 1.4rem 0; }
div[data-testid="stCaptionContainer"] { color: var(--muted); }

/* ============ Pied de page ============ */
.footer {
  display: flex; justify-content: center; align-items: center; gap: .6rem; flex-wrap: wrap;
  margin-top: 2.8rem; padding: 1.2rem 0 .4rem 0; border-top: 1px solid var(--line);
  color: var(--muted); font-size: .84rem;
}
.footer i { width: 4px; height: 4px; border-radius: 50%; background: #9CB6C0; display: inline-block; }

/* ============ Responsive ============ */
@media (max-width: 820px) {
  .hero { flex-direction: column; align-items: flex-start; padding: 1.5rem; gap: 1rem; }
  .result { grid-template-columns: 1fr; gap: 1.3rem; padding: 1.4rem 1.3rem 1.4rem 1.6rem; }
  .prob-row { grid-template-columns: 96px minmax(0, 1fr) 52px; gap: .7rem; }
  div[data-testid="stForm"] { padding: .4rem 1rem 1.1rem 1rem; }
}

/* ============ v2 : finitions ============ */
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: #C4D9E0; border-radius: 10px; border: 2px solid var(--canvas); }
::-webkit-scrollbar-thumb:hover { background: #9CC4D0; }
div[data-testid="stSpinner"] i, div[data-testid="stSpinner"] svg { color: var(--primary) !important; border-top-color: var(--primary) !important; }

/* Décor du hero : tracé ECG discret */
.hero-ecg { position: absolute !important; right: 0; top: 22px; width: 34%; max-width: 380px; height: 64px; opacity: .6; pointer-events: none;
  -webkit-mask-image: linear-gradient(90deg, transparent, #000 35%); mask-image: linear-gradient(90deg, transparent, #000 35%); }
.hero-ecg path { fill: none; stroke: rgba(255, 255, 255, .55); stroke-width: 2; stroke-linecap: round; stroke-linejoin: round;
  stroke-dasharray: 600; stroke-dashoffset: 600; animation: ecg 3.6s var(--ease) .3s infinite; }
@keyframes ecg { 0% { stroke-dashoffset: 600; } 55%, 100% { stroke-dashoffset: 0; } }
.chip.live::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: #34D399; box-shadow: 0 0 0 3px rgba(52, 211, 153, .25); }

/* Zone de résultat avant prédiction (évite le saut de mise en page) */
.placeholder {
  display: flex; align-items: center; gap: 1.1rem; padding: 1.5rem 1.7rem; margin: .4rem 0 1rem 0;
  border: 1.5px dashed #B6D3DC; border-radius: 18px; background: rgba(255, 255, 255, .6); color: var(--muted);
}
.placeholder svg { flex: none; width: 34px; height: 34px; color: #7FB4C4; }
.placeholder b { display: block; color: var(--ink-2); font-size: 1rem; margin-bottom: .1rem; }
.placeholder span { font-size: .92rem; }

/* Écart entre les deux classes les plus probables */
.insight { display: flex; flex-wrap: wrap; gap: .5rem 1.4rem; margin: 0 0 1rem 0; padding: .75rem 1.1rem;
  border-radius: 12px; background: var(--primary-50); border: 1px solid var(--primary-100); color: var(--ink-2); font-size: .9rem;
  animation: fadeUp .45s var(--ease) .12s both; }
.insight b { color: var(--ink); font-variant-numeric: tabular-nums; }

/* Parcours en 3 étapes (lot) */
.steps { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem; margin: .3rem 0 1.1rem 0; }
.step { position: relative; display: flex; gap: .85rem; padding: 1rem 1.1rem; background: var(--surface);
  border: 1px solid var(--line); border-radius: var(--radius); box-shadow: var(--shadow-sm);
  transition: transform .2s var(--ease), box-shadow .2s ease; animation: fadeUp .4s var(--ease) both; }
.step:nth-child(2) { animation-delay: .06s; } .step:nth-child(3) { animation-delay: .12s; }
.step:hover { transform: translateY(-2px); box-shadow: var(--shadow-md); }
.step .step-n { flex: none; line-height: 1; width: 30px; height: 30px; display: grid; place-items: center; border-radius: 50%;
  background: var(--primary-50); color: var(--primary); border: 1px solid var(--primary-100); font-weight: 700; font-size: .9rem; }
.step div b { display: block; color: var(--ink); font-size: .95rem; }
.step div > span { color: var(--muted); font-size: .85rem; line-height: 1.45; display: block; }

/* Indicateurs du lot */
.kpis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1rem; margin: 1.4rem 0 1.2rem 0; }
.kpi { position: relative; overflow: hidden; padding: 1rem 1.2rem; background: var(--surface); border: 1px solid var(--line);
  border-radius: var(--radius); box-shadow: var(--shadow-sm); animation: fadeUp .4s var(--ease) both; }
.kpi:nth-child(2) { animation-delay: .05s; } .kpi:nth-child(3) { animation-delay: .1s; } .kpi:nth-child(4) { animation-delay: .15s; }
.kpi::before { content: ""; position: absolute; inset: 0 0 auto 0; height: 3px; background: var(--primary); opacity: .85; }
.kpi.warn::before { background: #D97706; }
.kpi small { display: block; color: var(--muted); font-weight: 600; font-size: .8rem; margin-bottom: .25rem; }
.kpi strong { display: block; color: var(--ink); font-size: 1.55rem; letter-spacing: -.02em; font-variant-numeric: tabular-nums; line-height: 1.2; }

/* Barres de comparaison (performance) et répartition */
.cmp { padding: 1.2rem 1.4rem 1rem 1.4rem; background: var(--surface); border: 1px solid var(--line); border-radius: 18px; box-shadow: var(--shadow-sm); }
.cmp-row { display: grid; grid-template-columns: minmax(120px, 190px) minmax(0, 1fr) 58px; align-items: center; gap: .9rem; padding: .45rem 0; }
.cmp-name { font-size: .92rem; color: var(--ink-2); font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.cmp-row.best .cmp-name { color: var(--ink); font-weight: 700; }
.cmp-track { position: relative; height: 10px; border-radius: 99px; background: #E8F1F4; }
.cmp-fill { display: block; height: 100%; border-radius: 99px; background: #A4C8D3; transform-origin: left center;
  transform: scaleX(var(--w)); animation: barGrow .8s var(--ease) var(--d) both; }
.cmp-row.best .cmp-fill { background: var(--primary); }
.cmp-val { text-align: right; font-size: .9rem; font-weight: 600; color: var(--ink-2); font-variant-numeric: tabular-nums; }
.cmp-row.best .cmp-val { color: var(--ink); font-weight: 700; }
.cmp-base { position: absolute; top: -5px; bottom: -5px; width: 0; border-left: 2px dashed #D97706; left: var(--b); }
.cmp-legend { display: flex; flex-wrap: wrap; gap: 1.2rem; margin-top: .8rem; padding-top: .8rem; border-top: 1px solid var(--line); font-size: .82rem; color: var(--muted); }
.cmp-legend i { display: inline-block; width: 14px; height: 0; border-top: 2px dashed #D97706; vertical-align: middle; margin-right: .4rem; }
.cmp-legend em { display: inline-block; width: 10px; height: 10px; border-radius: 3px; background: var(--primary); margin-right: .4rem; vertical-align: -1px; font-style: normal; }

@media (max-width: 820px) {
  .steps { grid-template-columns: 1fr; } .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .cmp-row { grid-template-columns: 110px minmax(0, 1fr) 52px; gap: .6rem; } .hero-ecg { display: none; }
}

/* ============ Accessibilité : mouvement réduit ============ */
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: .01ms !important; animation-delay: 0ms !important; transition-duration: .01ms !important; }
}
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def html_compact(fragment: str) -> str:
    """Supprime indentations et sauts de ligne pour éviter que Markdown n'interprète le HTML comme du code."""
    return re.sub(r">\s+<", "><", re.sub(r"\s+", " ", fragment)).strip()


ICON_PULSE = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.8" stroke-linecap="round" '
    'stroke-linejoin="round" aria-hidden="true"><path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 '
    '16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/>'
    '<path d="M3.22 12H9.5l.5-1 2 4.5 2-7 1.5 3.5h5.27"/></svg>'
)
ICON_ALERT = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
    'stroke-linejoin="round" aria-hidden="true"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/>'
    '<path d="M12 9v4"/><path d="M12 17h.01"/></svg>'
)


ICON_USER = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" '
    'stroke-linejoin="round" aria-hidden="true"><path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/>'
    '<circle cx="12" cy="7" r="4"/></svg>'
)
ECG = (
    '<svg class="hero-ecg" viewBox="0 0 460 70" preserveAspectRatio="none" aria-hidden="true">'
    '<path d="M0 40 H120 L138 40 L150 12 L166 62 L180 28 L190 40 H300 L318 40 L330 18 L344 56 L356 34 L364 40 H460"/></svg>'
)


def bloc_comparaison(tableau: pd.DataFrame, hasard: float) -> str:
    """Barres HTML accessibles : échelle 0-100 %, repère du tirage aléatoire."""
    df_c = tableau[["Modèle", "Accuracy"]].dropna().sort_values("Accuracy", ascending=False)
    meilleur = df_c["Accuracy"].max()
    echelle = min(1.0, max(meilleur * 1.15, hasard * 1.3))  # l'axe part de 0 : pas de troncature
    lignes = "".join(
        f'''<div class="cmp-row{' best' if v == meilleur else ''}">
            <span class="cmp-name" title="{html.escape(str(n))}">{html.escape(str(n))}</span>
            <span class="cmp-track" role="img" aria-label="{html.escape(str(n))} : {v:.1%}">
                <span class="cmp-fill" style="--w:{float(v) / echelle:.4f};--d:{i * 70}ms"></span>
                <span class="cmp-base" style="--b:{hasard / echelle * 100:.1f}%"></span>
            </span>
            <span class="cmp-val">{v:.1%}</span>
        </div>'''
        for i, (n, v) in enumerate(zip(df_c["Modèle"], df_c["Accuracy"]))
    )
    return html_compact(
        f'''<div class="cmp">{lignes}
        <div class="cmp-legend"><span><em></em>Meilleur modèle</span>
        <span><i></i>Hasard ({hasard:.0%})</span></div></div>'''
    )


# =============================================================================
# LIBELLÉS
# =============================================================================
LIBELLES = {
    "Age": "Âge",
    "Gender": "Genre",
    "State": "État",
    "Specialty": "Spécialité",
    "Tenure_Months": "Ancienneté (mois)",
    "Distance_To_Facility_Miles": "Distance à l'établissement (miles)",
    "Visits_Last_Year": "Visites l'an dernier",
    "Missed_Appointments": "Rendez-vous manqués",
    "Days_Since_Last_Visit": "Jours depuis la dernière visite",
    "Referrals_Made": "Recommandations faites",
    "Portal_Usage": "Utilise le portail patient",
    "Churned": "Patient parti (churn)",
    "Overall_Satisfaction": "Satisfaction globale",
    "Wait_Time_Satisfaction": "Satisfaction (temps d'attente)",
    "Staff_Satisfaction": "Satisfaction (personnel)",
    "Provider_Rating": "Note du praticien",
    "Avg_Out_Of_Pocket_Cost": "Coût moyen à charge ($)",
    "Billing_Issues": "Problème de facturation",
}
VALEURS = {"Female": "Femme", "Male": "Homme"}

GROUPES = [
    (
        "Profil du patient",
        ["Age", "Gender", "State", "Specialty", "Tenure_Months", "Distance_To_Facility_Miles"],
    ),
    (
        "Activité de soins",
        [
            "Visits_Last_Year",
            "Missed_Appointments",
            "Days_Since_Last_Visit",
            "Referrals_Made",
            "Portal_Usage",
            "Churned",
        ],
    ),
    (
        "Satisfaction",
        [
            "Overall_Satisfaction",
            "Wait_Time_Satisfaction",
            "Staff_Satisfaction",
            "Provider_Rating",
        ],
    ),
    (
        "Aspects financiers",
        ["Avg_Out_Of_Pocket_Cost", "Billing_Issues"],
    ),
]

# =============================================================================
# CHARGEMENT
# =============================================================================
@st.cache_resource(show_spinner="Chargement du modèle…")
def charger_ressources():
    # Poids du réseau extraits du .keras (indépendants de la version de Keras/TensorFlow)
    modele = dict(np.load(DOSSIER / "poids_modele.npz"))
    chemin_paquet = DOSSIER / "pipeline.joblib"
    if chemin_paquet.exists():
        paquet = joblib.load(chemin_paquet)
    else:
        paquet = json.loads((DOSSIER / "metadata.json").read_text(encoding="utf-8"))
        paquet["preprocesseur"] = joblib.load(DOSSIER / "preprocesseur.joblib")
    return modele, paquet


try:
    modele, paquet = charger_ressources()
except Exception as erreur:
    st.error(f"Impossible de charger le modèle depuis le dossier **artefacts** :\n\n`{erreur}`")
    st.stop()

preprocesseur = paquet["preprocesseur"]
classes = paquet["classes"]
variables_finales = paquet["variables_finales"]
champs = paquet["champs_saisie"]


def predire(df_brut: pd.DataFrame):
    """Même chaîne que dans le notebook : variables dérivées → preprocessing → ANN."""
    df = ajouter_variables(df_brut)
    x = preprocesseur.transform(df[variables_finales]).astype("float32")
    # Propagation avant de l'ANN : Dense(relu) -> Dense(relu) -> Dense(softmax)
    # (les Dropout sont inactifs à l'inférence)
    h = np.maximum(x @ modele["W0"] + modele["b0"], 0)
    h = np.maximum(h @ modele["W1"] + modele["b1"], 0)
    z = h @ modele["W2"] + modele["b2"]
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def champ(col: str, spec: dict):
    label = LIBELLES.get(col, col)
    if spec["type"] == "categorie":
        return st.selectbox(
            label,
            spec["valeurs"],
            format_func=lambda v: VALEURS.get(v, v),
            key=col,
        )
    if spec["entier"] and spec["min"] == 0 and spec["max"] == 1:
        return st.radio(
            label,
            [0, 1],
            format_func=lambda v: "Oui" if v == 1 else "Non",
            horizontal=True,
            key=col,
        )
    if spec["entier"]:
        return st.number_input(
            label,
            min_value=int(spec["min"]),
            max_value=int(spec["max"]),
            value=int(spec["defaut"]),
            step=1,
            key=col,
        )
    return st.number_input(
        label,
        min_value=float(spec["min"]),
        max_value=float(spec["max"]),
        value=float(spec["defaut"]),
        step=0.1,
        format="%.1f",
        key=col,
    )


def render_result(classes_list, probas):
    indice = int(probas.argmax())
    confiance = float(probas[indice])
    low_conf = confiance < 0.45
    ordre = np.argsort(probas)[::-1]

    lignes = "".join(
        f'''<div class="prob-row{' top' if rang == 0 else ''}">
            <span class="prob-name" title="{html.escape(str(classes_list[k]))}">{html.escape(str(classes_list[k]))}</span>
            <span class="prob-track" role="img" aria-label="{html.escape(str(classes_list[k]))} : {probas[k]:.1%}">
                <span class="prob-fill" style="--w:{float(probas[k]):.4f};--d:{rang * 80}ms"></span>
            </span>
            <span class="prob-val">{probas[k]:.1%}</span>
        </div>'''
        for rang, k in enumerate(ordre)
    )

    st.markdown(
        html_compact(
            f'''
        <div class="result{' warn' if low_conf else ''}">
            <div class="result-main">
                <div class="ring" style="--pct:{confiance * 100:.1f}" role="img"
                     aria-label="Confiance du modèle : {confiance:.1%}"><span>{confiance:.0%}</span></div>
                <div>
                    <div class="result-label">Assurance prédite</div>
                    <div class="result-value">{html.escape(str(classes_list[indice]))}</div>
                    <span class="badge">{'Confiance faible' if low_conf else 'Confiance du modèle'} · {confiance:.1%}</span>
                </div>
            </div>
            <div>
                <div class="result-label">Répartition des probabilités</div>
                {lignes}
            </div>
        </div>
        '''
        ),
        unsafe_allow_html=True,
    )
    if len(ordre) > 1:
        ecart = float(probas[ordre[0]] - probas[ordre[1]])
        st.markdown(
            html_compact(
                f'''<div class="insight"><span>Écart avec la 2<sup>e</sup> classe (<b>{html.escape(str(classes_list[ordre[1]]))}</b>) :
                <b>{ecart * 100:.1f} points</b></span><span>Classes évaluées : <b>{len(ordre)}</b></span></div>'''
            ),
            unsafe_allow_html=True,
        )
    if low_conf:
        st.markdown(
            html_compact(
                f'''
            <div class="result-note" role="note">{ICON_ALERT}
                <span>La confiance est faible : le modèle hésite entre plusieurs types d'assurance.
                Cette prédiction doit être interprétée avec prudence.</span>
            </div>
            '''
            ),
            unsafe_allow_html=True,
        )


# =============================================================================
# HERO
# =============================================================================
st.markdown(
    html_compact(
        f"""
    <div class="hero">{ECG}
        <div class="hero-icon">{ICON_PULSE}</div>
        <div>
            <h1>Prédiction du type d'assurance patient</h1>
            <p>Réseau de neurones entraîné sur le jeu de données <em>patient_churn_dataset</em>.
               Renseignez un profil patient, ou importez un fichier, pour obtenir le type d'assurance le plus probable.</p>
            <div class="hero-chips">
                <span class="chip"><b>{len(classes)}</b> types d'assurance</span>
                <span class="chip"><b>{len(champs)}</b> variables de saisie</span>
                <span class="chip live">Modèle chargé</span>
                <span class="chip">Usage pédagogique</span>
            </div>
        </div>
    </div>
    """
    ),
    unsafe_allow_html=True,
)

# =============================================================================
# ONGLETS
# =============================================================================
onglet_pred, onglet_lot, onglet_perf = st.tabs(
    ["Prédiction individuelle", "Prédiction par lot", "Performance du modèle"]
)

# -----------------------------------------------------------------------------
# Onglet 1 — Individuel
# -----------------------------------------------------------------------------
with onglet_pred:
    st.markdown(
        "Renseignez les informations du patient. "
        "Les valeurs sont limitées à la plage observée à l'entraînement."
    )

    groupes = [(t, [c for c in cols if c in champs]) for t, cols in GROUPES]
    deja_places = {c for _, cols in groupes for c in cols}
    autres = [c for c in champs if c not in deja_places]
    if autres:
        groupes.append(("Autres informations", autres))

    with st.form("formulaire_patient"):
        valeurs = {}
        for titre, cols in groupes:
            st.markdown(f'<p class="section-title">{titre}</p>', unsafe_allow_html=True)
            colonnes = st.columns(3)
            for i, c in enumerate(cols):
                with colonnes[i % 3]:
                    valeurs[c] = champ(c, champs[c])

        st.markdown("")  # espace
        soumis = st.form_submit_button(
            "Prédire le type d'assurance",
            type="primary",
            width="stretch",
        )

    if soumis:
        with st.spinner("Inférence en cours…"):
            probas = predire(pd.DataFrame([valeurs]))[0]
        st.divider()
        st.markdown('<p class="section-title">Résultat de la prédiction</p>', unsafe_allow_html=True)
        render_result(classes, probas)
        # Fait défiler la page jusqu'au résultat (sans animation si « mouvement réduit »)
        st.html(
            """<script>
            const cible = document.querySelector('.result');
            if (cible) {
              const reduit = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
              cible.scrollIntoView({behavior: reduit ? 'auto' : 'smooth', block: 'center'});
            }
            </script>""",
            unsafe_allow_javascript=True,
        )
    else:
        st.markdown(
            html_compact(
                f'''<div class="placeholder">{ICON_USER}<div><b>Le résultat s'affichera ici</b>
                <span>Renseignez le profil du patient puis lancez la prédiction.</span></div></div>'''
            ),
            unsafe_allow_html=True,
        )


# -----------------------------------------------------------------------------
# Onglet 2 — Lot CSV
# -----------------------------------------------------------------------------
with onglet_lot:
    st.markdown(
        html_compact(
            '''<div class="steps">
            <div class="step"><span class="step-n">1</span><div><b>Préparer</b><span>Téléchargez le fichier modèle et complétez une ligne par patient.</span></div></div>
            <div class="step"><span class="step-n">2</span><div><b>Importer</b><span>Déposez votre fichier CSV dans la zone ci-dessous.</span></div></div>
            <div class="step"><span class="step-n">3</span><div><b>Analyser</b><span>Consultez la répartition et exportez les prédictions.</span></div></div>
            </div>'''
        ),
        unsafe_allow_html=True,
    )
    st.markdown("Colonnes attendues :")
    st.code(", ".join(champs.keys()), language=None)

    modele_csv = pd.DataFrame(
        [
            {
                c: (s["valeurs"][0] if s["type"] == "categorie" else s["defaut"])
                for c, s in champs.items()
            }
        ]
    )
    st.download_button(
        "Télécharger un fichier modèle",
        modele_csv.to_csv(index=False).encode("utf-8"),
        file_name="modele_patients.csv",
        mime="text/csv",
    )

    fichier = st.file_uploader("Fichier CSV des patients", type="csv")

    if fichier is not None:
        df = pd.read_csv(fichier)
        manquantes = [c for c in champs if c not in df.columns]

        if manquantes:
            st.error("Colonnes manquantes dans le fichier : " + ", ".join(manquantes))
        else:
            entree = df[list(champs)].copy()
            invalides = entree.isna().any(axis=1)
            if invalides.any():
                st.warning(
                    f"{int(invalides.sum())} ligne(s) contenant des valeurs manquantes ont été ignorées."
                )
            entree = entree[~invalides]

            if entree.empty:
                st.error("Aucune ligne exploitable dans le fichier.")
            else:
                with st.spinner(f"Prédiction sur {len(entree)} patient(s)…"):
                    probas = predire(entree)

                resultat = df.loc[entree.index].copy()
                resultat["Assurance_Predite"] = [classes[i] for i in probas.argmax(axis=1)]
                resultat["Confiance"] = probas.max(axis=1).round(4)
                for k, nom in enumerate(classes):
                    resultat[f"Proba_{nom}"] = probas[:, k].round(4)

                n_faible = int((resultat["Confiance"] < 0.45).sum())
                dominante = resultat["Assurance_Predite"].mode().iloc[0]
                st.markdown(
                    html_compact(
                        f'''<div class="kpis">
                        <div class="kpi"><small>Patients analysés</small><strong>{len(resultat):,}</strong></div>
                        <div class="kpi"><small>Classe la plus fréquente</small><strong>{html.escape(str(dominante))}</strong></div>
                        <div class="kpi"><small>Confiance moyenne</small><strong>{resultat["Confiance"].mean():.1%}</strong></div>
                        <div class="kpi{' warn' if n_faible else ''}"><small>Confiance faible (&lt; 45 %)</small><strong>{n_faible:,}</strong></div>
                        </div>'''
                    ),
                    unsafe_allow_html=True,
                )

                # Répartition
                c1, c2 = st.columns([1, 1])
                with c1:
                    st.markdown(
                        '<p class="section-title">Répartition des prédictions</p>',
                        unsafe_allow_html=True,
                    )
                    st.bar_chart(resultat["Assurance_Predite"].value_counts())
                with c2:
                    cible = paquet.get("cible", "Insurance_Type")
                    if cible in resultat.columns:
                        exactitude = (resultat["Assurance_Predite"] == resultat[cible]).mean()
                        st.metric("Accuracy sur ce fichier", f"{exactitude:.1%}")
                        st.caption(
                            "Si ce fichier contient des patients vus à l'entraînement, "
                            "ce chiffre est optimiste."
                        )

                st.markdown(
                    '<p class="section-title">Tableau des prédictions</p>',
                    unsafe_allow_html=True,
                )
                st.dataframe(resultat, width="stretch")

                st.download_button(
                    "Télécharger les prédictions",
                    resultat.to_csv(index=False).encode("utf-8"),
                    file_name="predictions_assurance.csv",
                    mime="text/csv",
                )


# -----------------------------------------------------------------------------
# Onglet 3 — Performance
# -----------------------------------------------------------------------------
with onglet_perf:
    metriques = paquet.get("metriques_test")
    hasard = 1 / len(classes)

    if metriques:
        st.markdown(
            '<p class="section-title">Résultats sur le jeu de test</p>',
            unsafe_allow_html=True,
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{metriques['accuracy']:.1%}")
        m2.metric("Accuracy équilibrée", f"{metriques['accuracy_equilibree']:.1%}")
        m3.metric("F1 macro", f"{metriques['f1_macro']:.3f}")
        m4.metric("AUC (OvR)", f"{metriques['auc_ovr']:.3f}")
        st.caption(
            f"Pour {len(classes)} classes équilibrées, un tirage au hasard donne environ "
            f"**{hasard:.0%}** d'accuracy."
        )

    comparaison = paquet.get("comparaison_modeles")
    if comparaison:
        st.markdown(
            '<p class="section-title">Comparaison avec des modèles de référence</p>',
            unsafe_allow_html=True,
        )
        tableau = pd.DataFrame(comparaison)
        c1, c2 = st.columns([1.1, 1])
        with c1:
            st.dataframe(tableau, hide_index=True, width="stretch")
        with c2:
            if "Accuracy" in tableau.columns and "Modèle" in tableau.columns:
                st.markdown(bloc_comparaison(tableau, hasard), unsafe_allow_html=True)

    st.markdown(
        '<p class="section-title">Lecture des résultats</p>',
        unsafe_allow_html=True,
    )
    st.write(
        "Dans les données utilisées, le **coût moyen à charge** est la variable la plus "
        "discriminative : aucun patient Medicare ne dépasse 500 $, alors que les trois "
        "autres assurances sont réparties de façon similaire sur toute la plage des coûts. "
        "Le modèle reconnaît donc surtout **Medicare**, et distingue plus difficilement "
        "Medicaid, Private et Self-Pay."
    )

    with st.expander("Détails techniques du modèle"):
        st.write(f"**Classes prédites :** {', '.join(classes)}")
        st.write(f"**Nombre de variables :** {len(variables_finales)}")
        st.write("**Variables utilisées :**")
        st.code(", ".join(variables_finales), language=None)


# =============================================================================
# FOOTER
# =============================================================================
st.markdown(
    html_compact(
        """
    <div class="footer">
        <span>Prédiction du type d'assurance</span><i></i>
        <span>Réseau de neurones (ANN)</span><i></i>
        <span>Projet ANN Master 2</span>
    </div>
    """
    ),
    unsafe_allow_html=True,
)
