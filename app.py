from __future__ import annotations

import json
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
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =============================================================================
# CSS — design Master 2
# =============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Fond général */
    .stApp {
        background: linear-gradient(180deg, #f1f5f9 0%, #ffffff 40%);
    }

    /* Titre */
    .hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0e7490 100%);
        border-radius: 18px;
        padding: 1.75rem 2rem;
        margin-bottom: 1.5rem;
        color: white;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.25);
    }
    .hero h1 {
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        color: white !important;
    }
    .hero p {
        margin: 0;
        opacity: 0.85;
        font-size: 0.98rem;
    }

    /* Cartes métriques */
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 14px 18px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetric"] label {
        color: #64748b !important;
        font-weight: 500;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-weight: 700;
        color: #0f172a;
    }

    /* Résultat prédiction */
    .result-card {
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        margin: 0.8rem 0 1.2rem 0;
        border: 1px solid #bbf7d0;
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
        box-shadow: 0 4px 14px rgba(16, 185, 129, 0.12);
    }
    .result-card.warn {
        border-color: #fde68a;
        background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
        box-shadow: 0 4px 14px rgba(245, 158, 11, 0.12);
    }
    .result-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748b;
        margin-bottom: 0.25rem;
    }
    .result-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0f172a;
    }
    .result-conf {
        font-size: 0.95rem;
        color: #475569;
        margin-top: 0.35rem;
    }

    /* Sous-titres de section */
    .section-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #1e293b;
        margin: 1.1rem 0 0.6rem 0;
        padding-bottom: 0.35rem;
        border-bottom: 2px solid #e2e8f0;
    }

    /* Onglets */
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }

    /* Bouton principal */
    div.stButton > button[kind="primary"],
    div.stFormSubmitButton > button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        height: 2.9rem !important;
        background: linear-gradient(135deg, #0e7490, #0369a1) !important;
        border: none !important;
    }

    /* Cards / expanders */
    div[data-testid="stExpander"] {
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        background: white;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #94a3b8;
        font-size: 0.82rem;
        margin-top: 2.5rem;
        padding: 1rem 0;
        border-top: 1px solid #e2e8f0;
    }

    /* Dataframes */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
    }

    /* Formulaire */
    div[data-testid="stForm"] {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 1.2rem 1.4rem 0.8rem 1.4rem;
        box-shadow: 0 2px 12px rgba(15, 23, 42, 0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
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
        " Profil du patient",
        ["Age", "Gender", "State", "Specialty", "Tenure_Months", "Distance_To_Facility_Miles"],
    ),
    (
        " Activité de soins",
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
        " Satisfaction",
        [
            "Overall_Satisfaction",
            "Wait_Time_Satisfaction",
            "Staff_Satisfaction",
            "Provider_Rating",
        ],
    ),
    (
        " Aspects financiers",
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

    css = "result-card warn" if low_conf else "result-card"
    st.markdown(
        f"""
        <div class="{css}">
            <div class="result-label">Assurance prédite</div>
            <div class="result-value">{classes_list[indice]}</div>
            <div class="result-conf">Confiance du modèle : <b>{confiance:.1%}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if low_conf:
        st.info(
            " La confiance est faible : le modèle hésite entre plusieurs types d'assurance. "
            "Cette prédiction doit être interprétée avec prudence."
        )

    resultat = (
        pd.DataFrame({"Assurance": classes_list, "Probabilité": probas})
        .set_index("Assurance")
        .sort_values("Probabilité", ascending=False)
    )

    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown('<p class="section-title">Répartition des probabilités</p>', unsafe_allow_html=True)
        st.bar_chart(resultat)
    with c2:
        st.markdown('<p class="section-title">Détail</p>', unsafe_allow_html=True)
        st.dataframe(
            resultat.style.format({"Probabilité": "{:.1%}"}),
            use_container_width=True,
        )


# =============================================================================
# HERO
# =============================================================================
st.markdown(
    """
    <div class="hero">
        <h1> Prédiction du type d'assurance patient</h1>
        <p>
            Réseau de neurones (TensorFlow / Keras) entraîné sur le jeu de données
            <em>patient_churn_dataset</em> · Outil à visée pédagogique
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# ONGLETS
# =============================================================================
onglet_pred, onglet_lot, onglet_perf = st.tabs(
    [" Prédiction individuelle", " Prédiction par lot", " Performance du modèle"]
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
        groupes.append((" Autres informations", autres))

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
            "  Prédire le type d'assurance",
            type="primary",
            use_container_width=True,
        )

    if soumis:
        with st.spinner("Inférence en cours…"):
            probas = predire(pd.DataFrame([valeurs]))[0]
        st.divider()
        st.markdown('<p class="section-title">Résultat de la prédiction</p>', unsafe_allow_html=True)
        render_result(classes, probas)


# -----------------------------------------------------------------------------
# Onglet 2 — Lot CSV
# -----------------------------------------------------------------------------
with onglet_lot:
    st.markdown("Importez un fichier CSV contenant **une ligne par patient**. Colonnes attendues :")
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

                st.success(f" {len(resultat)} patient(s) analysé(s).")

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
                st.dataframe(resultat, use_container_width=True)

                st.download_button(
                    "⬇️ Télécharger les prédictions",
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
            st.dataframe(tableau, hide_index=True, use_container_width=True)
        with c2:
            if "Accuracy" in tableau.columns and "Modèle" in tableau.columns:
                st.bar_chart(tableau.set_index("Modèle")[["Accuracy"]])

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
    """
    <div class="footer">
        Prédiction du type d'assurance · Developpe par DUBEAU ·
        Projet pédagogique Master 2
    </div>
    """,
    unsafe_allow_html=True,
)
