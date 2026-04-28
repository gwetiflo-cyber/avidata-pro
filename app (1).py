import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import date
import io

# ── configuration de la page ──────────────────────────────
st.set_page_config(
    page_title="AviData Pro",
    page_icon="🐔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── style CSS personnalisé ────────────────────────────────
st.markdown("""
<style>
  /* fond général */
  .stApp { background-color: #f8f5f0; }

  /* sidebar */
  [data-testid="stSidebar"] {
    background-color: #1e3a2f;
  }
  [data-testid="stSidebar"] * { color: #d8f3dc !important; }
  [data-testid="stSidebar"] .stRadio label { color: #d8f3dc !important; }

  /* cartes KPI */
  .kpi-card {
    background: white;
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    border-left: 5px solid #2d6a4f;
    box-shadow: 0 2px 8px rgba(0,0,0,0.07);
    margin-bottom: 0.5rem;
  }
  .kpi-card.rouge { border-left-color: #c1121f; }
  .kpi-card.sable { border-left-color: #c9a84c; }
  .kpi-card.bleu  { border-left-color: #52b788; }

  .kpi-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #6b7280;
    margin-bottom: 4px;
  }
  .kpi-value {
    font-size: 2rem;
    font-weight: 800;
    color: #1b2021;
    line-height: 1.1;
  }
  .kpi-sub {
    font-size: 0.7rem;
    color: #9ca3af;
    margin-top: 2px;
  }

  /* titres sections */
  h1, h2, h3 { color: #1e3a2f !important; }

  /* bouton principal */
  .stButton > button {
    background-color: #2d6a4f;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 0.5rem 1.5rem;
  }
  .stButton > button:hover { background-color: #1e3a2f; }

  /* résultat régression */
  .reg-box {
    background: #f0fdf4;
    border: 1.5px solid #bbf7d0;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    font-family: monospace;
    font-size: 0.85rem;
    color: #166534;
    white-space: pre-wrap;
  }

  /* info box */
  .info-box {
    background: #fefce8;
    border-left: 4px solid #c9a84c;
    border-radius: 6px;
    padding: 0.75rem 1rem;
    font-size: 0.85rem;
    color: #713f12;
  }
</style>
""", unsafe_allow_html=True)

# ── données de démonstration ──────────────────────────────
DEMO = [
    {"id_lot":"LOT-001","date":"2024-01-05","race":"Cobb 500","eff_init":1000,
     "batiment":"Bat. A","age":42,"poids":2.35,"morts":18,"alim":190.0,"ic":1.82,
     "temp":27.0,"hum":63.0,"sante":"Bon","notes":"RAS"},
    {"id_lot":"LOT-002","date":"2024-02-10","race":"Ross 308","eff_init":1200,
     "batiment":"Bat. B","age":38,"poids":2.10,"morts":25,"alim":175.0,"ic":1.91,
     "temp":29.0,"hum":70.0,"sante":"Moyen","notes":"Chaleur excessive"},
    {"id_lot":"LOT-003","date":"2024-03-15","race":"Cobb 500","eff_init":800,
     "batiment":"Bat. A","age":45,"poids":2.58,"morts":10,"alim":210.0,"ic":1.76,
     "temp":26.0,"hum":60.0,"sante":"Excellent","notes":"Excellent lot"},
    {"id_lot":"LOT-004","date":"2024-04-20","race":"Hubbard Classic","eff_init":950,
     "batiment":"Bat. C","age":40,"poids":2.22,"morts":30,"alim":185.0,"ic":1.88,
     "temp":30.0,"hum":72.0,"sante":"Moyen","notes":"Stress thermique"},
    {"id_lot":"LOT-005","date":"2024-05-01","race":"Ross 308","eff_init":1100,
     "batiment":"Bat. B","age":35,"poids":1.95,"morts":12,"alim":160.0,"ic":1.79,
     "temp":25.0,"hum":58.0,"sante":"Excellent","notes":""},
]

# ── session state ─────────────────────────────────────────
if "lots" not in st.session_state:
    st.session_state.lots = pd.DataFrame(DEMO)
    # calcul automatique du taux de mortalité
    st.session_state.lots["taux_mort"] = (
        st.session_state.lots["morts"] / st.session_state.lots["eff_init"] * 100
    ).round(2)

# ── fonctions statistiques ────────────────────────────────
def stats_desc(serie):
    """Calcul complet des statistiques descriptives."""
    s = serie.dropna()
    if len(s) == 0:
        return {}
    return {
        "n":        len(s),
        "min":      s.min(),
        "max":      s.max(),
        "moyenne":  s.mean(),
        "mediane":  s.median(),
        "ecart_type": s.std(ddof=0),   # population
        "variance": s.var(ddof=0),
        "cv":       (s.std(ddof=0) / s.mean() * 100) if s.mean() != 0 else 0,
        "q1":       s.quantile(0.25),
        "q3":       s.quantile(0.75),
    }

def regression_ols(X, Y):
    """Régression linéaire simple par moindres carrés ordinaires."""
    n  = len(X)
    Xm = X.mean()
    Ym = Y.mean()
    # calcul des coefficients
    b1 = ((X - Xm) * (Y - Ym)).sum() / ((X - Xm)**2).sum()
    b0 = Ym - b1 * Xm
    # prédictions et métriques
    Yhat  = b0 + b1 * X
    SSres = ((Y - Yhat)**2).sum()
    SStot = ((Y - Ym)**2).sum()
    R2    = 1 - SSres / SStot
    RMSE  = np.sqrt(SSres / (n - 2))
    return b0, b1, R2, RMSE

# ══════════════════════════════════════════════════════════
# SIDEBAR — navigation
# ══════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🐔 AviData Pro")
    st.markdown("*Collecte & Analyse — Élevage avicole*")
    st.markdown("---")

    page = st.radio("Navigation", [
        "📊 Tableau de bord",
        "➕ Saisie d'un lot",
        "📋 Registre",
        "📈 Analyse descriptive",
        "⚡ Régression linéaire",
    ])

    st.markdown("---")
    n_lots = len(st.session_state.lots)
    st.markdown(f"**{n_lots} lot(s)** enregistré(s)")

    if n_lots > 0:
        buf = io.StringIO()
        st.session_state.lots.to_csv(buf, index=False)
        st.download_button(
            "⬇ Exporter CSV",
            data=buf.getvalue(),
            file_name="avidata_export.csv",
            mime="text/csv"
        )

    st.markdown("---")
    st.markdown("<small>INF 232 EC2 — Pigier Cameroun</small>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# PAGE 1 — TABLEAU DE BORD
# ══════════════════════════════════════════════════════════
if page == "📊 Tableau de bord":
    st.title("Tableau de bord")
    st.caption("Indicateurs clés — Élevage de poulet de chair")

    df = st.session_state.lots

    # KPIs
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""<div class="kpi-card">
            <div class="kpi-label">Lots enregistrés</div>
            <div class="kpi-value">{len(df)}</div>
            <div class="kpi-sub">depuis le démarrage</div>
        </div>""", unsafe_allow_html=True)

    with col2:
        val = f"{df['poids'].mean():.2f}" if len(df) else "—"
        st.markdown(f"""<div class="kpi-card sable">
            <div class="kpi-label">Poids moyen (kg)</div>
            <div class="kpi-value">{val}</div>
            <div class="kpi-sub">tous lots confondus</div>
        </div>""", unsafe_allow_html=True)

    with col3:
        val = f"{df['taux_mort'].mean():.1f}%" if len(df) else "—"
        st.markdown(f"""<div class="kpi-card rouge">
            <div class="kpi-label">Mortalité moyenne</div>
            <div class="kpi-value">{val}</div>
            <div class="kpi-sub">taux en %</div>
        </div>""", unsafe_allow_html=True)

    with col4:
        val = f"{df['alim'].mean():.0f}" if len(df) and df['alim'].notna().any() else "—"
        st.markdown(f"""<div class="kpi-card bleu">
            <div class="kpi-label">Aliment moyen (kg/j)</div>
            <div class="kpi-value">{val}</div>
            <div class="kpi-sub">par lot</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    if len(df) == 0:
        st.info("Aucune donnée — commencez par saisir un lot.")
    else:
        col_g1, col_g2 = st.columns(2)

        with col_g1:
            fig1 = px.line(df, x="id_lot", y="poids",
                           title="Évolution du poids moyen par lot",
                           markers=True,
                           color_discrete_sequence=["#2d6a4f"])
            fig1.update_layout(
                plot_bgcolor="white", paper_bgcolor="white",
                xaxis_title="Lot", yaxis_title="Poids (kg)",
                font=dict(family="Arial")
            )
            st.plotly_chart(fig1, use_container_width=True)

        with col_g2:
            colors = ["#52b788" if t < 3 else "#e9c46a" if t < 7 else "#c1121f"
                      for t in df["taux_mort"]]
            fig2 = go.Figure(go.Bar(
                x=df["id_lot"], y=df["taux_mort"],
                marker_color=colors,
                text=df["taux_mort"].apply(lambda x: f"{x}%"),
                textposition="outside"
            ))
            fig2.update_layout(
                title="Taux de mortalité par lot (%)",
                plot_bgcolor="white", paper_bgcolor="white",
                xaxis_title="Lot", yaxis_title="Mortalité (%)",
                font=dict(family="Arial")
            )
            st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════════════════
# PAGE 2 — SAISIE
# ══════════════════════════════════════════════════════════
elif page == "➕ Saisie d'un lot":
    st.title("Enregistrement d'un lot")
    st.caption("Saisie des paramètres zootechniques")

    with st.form("form_lot", clear_on_submit=True):
        st.subheader("Identification du lot")
        c1, c2, c3 = st.columns(3)
        with c1:
            id_lot  = st.text_input("Identifiant *", placeholder="LOT-2025-001")
            eff     = st.number_input("Effectif initial *", min_value=1, value=1000)
        with c2:
            dt      = st.date_input("Date de mise en place *", value=date.today())
            batiment= st.text_input("Bâtiment", placeholder="Bât. A")
        with c3:
            race    = st.selectbox("Race / Souche", ["Cobb 500","Ross 308","Hubbard Classic","Arbor Acres","Race locale"])
            sexe    = st.selectbox("Sexe", ["Mixte","Mâles","Femelles"])

        st.subheader("Paramètres de croissance")
        c4, c5, c6, c7 = st.columns(4)
        with c4:
            age   = st.number_input("Âge à la pesée (jours) *", min_value=1, max_value=70, value=42)
            poids = st.number_input("Poids moyen (kg) *", min_value=0.0, step=0.01, value=2.00)
        with c5:
            morts = st.number_input("Nombre de morts", min_value=0, value=0)
            alim  = st.number_input("Consommation aliment (kg/j)", min_value=0.0, step=0.1)
        with c6:
            ic    = st.number_input("Indice de consommation (IC)", min_value=0.0, step=0.01)
            temp  = st.number_input("Température (°C)", step=0.1)
        with c7:
            hum   = st.number_input("Humidité (%)", min_value=0.0, max_value=100.0, step=0.1)
            phase = st.selectbox("Phase alimentaire", ["Démarrage (0-10j)","Croissance (11-28j)","Finition (29j+)"])

        st.subheader("Santé & Observations")
        c8, c9 = st.columns(2)
        with c8:
            sante   = st.selectbox("État sanitaire", ["Excellent","Bon","Moyen","Mauvais"])
            vaccins = st.text_input("Vaccinations", placeholder="Newcastle, Gumboro...")
        with c9:
            notes = st.text_area("Notes libres", placeholder="Observations, incidents...")

        submitted = st.form_submit_button("✓ Enregistrer le lot", use_container_width=True)

        if submitted:
            if not id_lot:
                st.error("L'identifiant du lot est obligatoire.")
            elif poids <= 0:
                st.error("Le poids moyen doit être supérieur à 0.")
            else:
                taux = round(morts / eff * 100, 2) if eff > 0 else 0
                nouveau = {
                    "id_lot": id_lot, "date": str(dt), "race": race,
                    "eff_init": eff, "batiment": batiment, "age": age,
                    "poids": poids, "morts": morts, "taux_mort": taux,
                    "alim": alim if alim > 0 else None,
                    "ic": ic if ic > 0 else None,
                    "temp": temp if temp > 0 else None,
                    "hum": hum if hum > 0 else None,
                    "sante": sante, "notes": notes,
                }
                st.session_state.lots = pd.concat(
                    [st.session_state.lots, pd.DataFrame([nouveau])],
                    ignore_index=True
                )
                st.success(f"✓ Lot **{id_lot}** enregistré avec succès ! Taux de mortalité : {taux}%")

# ══════════════════════════════════════════════════════════
# PAGE 3 — REGISTRE
# ══════════════════════════════════════════════════════════
elif page == "📋 Registre":
    st.title("Registre des lots")
    st.caption(f"{len(st.session_state.lots)} lot(s) enregistré(s)")

    df = st.session_state.lots.copy()

    if len(df) == 0:
        st.info("Aucune donnée enregistrée.")
    else:
        # coloration du taux de mortalité
        def style_mort(val):
            if val < 3:   return "color: #2d6a4f; font-weight:600"
            elif val < 7: return "color: #c9a84c; font-weight:600"
            else:         return "color: #c1121f; font-weight:600"

        affichage = df[["id_lot","date","race","eff_init","age","poids","morts","taux_mort","ic","sante"]].copy()
        affichage.columns = ["Lot","Date","Race","Effectif","Âge (j)","Poids (kg)","Morts","Mortalité (%)","IC","Santé"]

        st.dataframe(
            affichage.style.applymap(style_mort, subset=["Mortalité (%)"]),
            use_container_width=True, height=400
        )

        st.markdown("---")
        # suppression
        st.subheader("Supprimer un lot")
        lot_a_sup = st.selectbox("Choisir le lot à supprimer", df["id_lot"].tolist())
        if st.button("🗑 Supprimer ce lot", type="secondary"):
            st.session_state.lots = df[df["id_lot"] != lot_a_sup].reset_index(drop=True)
            st.success(f"Lot {lot_a_sup} supprimé.")
            st.rerun()

# ══════════════════════════════════════════════════════════
# PAGE 4 — ANALYSE DESCRIPTIVE
# ══════════════════════════════════════════════════════════
elif page == "📈 Analyse descriptive":
    st.title("Analyse descriptive")
    st.caption("Statistiques complètes sur les données collectées")

    df = st.session_state.lots.copy()

    if len(df) < 2:
        st.warning("Il faut au moins 2 lots pour l'analyse.")
    else:
        col_s, col_g = st.columns([1, 1.6])

        with col_s:
            st.subheader("Poids moyen (kg)")
            s = stats_desc(df["poids"])
            stats_df = pd.DataFrame({
                "Indicateur": ["n (effectif)","Minimum","Maximum","Moyenne",
                               "Médiane","Écart-type","Variance","Coeff. Variation","Q1","Q3"],
                "Valeur": [
                    str(s["n"]),
                    f"{s['min']:.3f} kg",
                    f"{s['max']:.3f} kg",
                    f"{s['moyenne']:.3f} kg",
                    f"{s['mediane']:.3f} kg",
                    f"{s['ecart_type']:.4f}",
                    f"{s['variance']:.4f}",
                    f"{s['cv']:.2f} %",
                    f"{s['q1']:.3f} kg",
                    f"{s['q3']:.3f} kg",
                ]
            })
            st.dataframe(stats_df, use_container_width=True, hide_index=True)

            st.subheader("Mortalité (%)")
            m = stats_desc(df["taux_mort"])
            mort_df = pd.DataFrame({
                "Indicateur": ["Minimum","Maximum","Moyenne","Écart-type"],
                "Valeur": [
                    f"{m['min']:.2f}%", f"{m['max']:.2f}%",
                    f"{m['moyenne']:.2f}%", f"{m['ecart_type']:.4f}",
                ]
            })
            st.dataframe(mort_df, use_container_width=True, hide_index=True)

        with col_g:
            # Histogramme des poids
            fig_hist = px.histogram(df, x="poids", nbins=5,
                                    title="Distribution des poids (histogramme)",
                                    color_discrete_sequence=["#52b788"])
            fig_hist.update_layout(
                plot_bgcolor="white", paper_bgcolor="white",
                xaxis_title="Poids (kg)", yaxis_title="Fréquence",
                bargap=0.05, font=dict(family="Arial")
            )
            st.plotly_chart(fig_hist, use_container_width=True)

            # Nuage de points Poids vs Âge
            fig_sc = px.scatter(df, x="age", y="poids",
                                text="id_lot",
                                title="Poids en fonction de l'âge",
                                color_discrete_sequence=["#2d6a4f"],
                                labels={"age":"Âge (jours)","poids":"Poids (kg)"})
            fig_sc.update_traces(marker_size=10, textposition="top center", textfont_size=9)
            fig_sc.update_layout(plot_bgcolor="white", paper_bgcolor="white",
                                 font=dict(family="Arial"))
            st.plotly_chart(fig_sc, use_container_width=True)

# ══════════════════════════════════════════════════════════
# PAGE 5 — RÉGRESSION LINÉAIRE
# ══════════════════════════════════════════════════════════
elif page == "⚡ Régression linéaire":
    st.title("Régression linéaire simple")
    st.caption("Modèle : Poids = β₀ + β₁ × Âge | Méthode OLS")

    df = st.session_state.lots.dropna(subset=["age","poids"]).copy()

    if len(df) < 2:
        st.warning("Il faut au moins 2 lots pour calculer la régression.")
    else:
        X = df["age"].values
        Y = df["poids"].values
        b0, b1, R2, RMSE = regression_ols(
            pd.Series(X, dtype=float),
            pd.Series(Y, dtype=float)
        )

        col_r, col_g = st.columns([1, 1.5])

        with col_r:
            st.subheader("Résultats du modèle")
            st.markdown(f"""<div class="reg-box">Modèle  : Poids = β₀ + β₁ × Âge
Méthode : OLS (Moindres Carrés)
Observations : {len(df)}

β₀ (constante) = {b0:.4f} kg
β₁ (pente)     = {b1:.4f} kg/jour

R²   = {R2:.4f}  ({R2*100:.1f}% variance expliquée)
RMSE = {RMSE:.4f} kg

Équation :
Poids = {b0:.3f} + {b1:.4f} × Âge</div>""", unsafe_allow_html=True)

            # interprétation automatique
            st.markdown("---")
            st.subheader("Interprétation")
            if R2 >= 0.8:
                qualite = "Très bon ajustement"
                couleur = "success"
            elif R2 >= 0.6:
                qualite = "Ajustement satisfaisant"
                couleur = "info"
            else:
                qualite = "Ajustement faible"
                couleur = "warning"

            getattr(st, couleur)(
                f"**R² = {R2:.4f}** — {qualite}. "
                f"L'âge explique {R2*100:.1f}% de la variation du poids."
            )

            st.info(
                f"Pour chaque jour supplémentaire, le poids augmente "
                f"en moyenne de **{b1*1000:.1f} grammes**."
            )

            # module de prédiction
            st.markdown("---")
            st.subheader("Prédiction")
            age_pred = st.slider("Âge en jours", min_value=1, max_value=70, value=42)
            pred = b0 + b1 * age_pred
            st.success(f"À **{age_pred} jours** → Poids prédit : **{pred:.3f} kg**")

        with col_g:
            # Droite de régression
            x_line = np.linspace(X.min(), X.max(), 100)
            y_line = b0 + b1 * x_line

            fig_reg = go.Figure()
            # points observés
            fig_reg.add_trace(go.Scatter(
                x=X, y=Y, mode="markers+text",
                name="Données observées",
                text=df["id_lot"].tolist(),
                textposition="top center",
                textfont=dict(size=9),
                marker=dict(color="#2d6a4f", size=11)
            ))
            # droite de régression
            fig_reg.add_trace(go.Scatter(
                x=x_line, y=y_line, mode="lines",
                name=f"Régression (R²={R2:.3f})",
                line=dict(color="#c1121f", width=2.5, dash="solid")
            ))
            # point de prédiction
            fig_reg.add_trace(go.Scatter(
                x=[age_pred], y=[pred], mode="markers",
                name=f"Prédiction ({age_pred}j)",
                marker=dict(color="#c9a84c", size=14, symbol="star")
            ))

            fig_reg.update_layout(
                title="Nuage de points + droite de régression",
                xaxis_title="Âge (jours)",
                yaxis_title="Poids (kg)",
                plot_bgcolor="white",
                paper_bgcolor="white",
                font=dict(family="Arial"),
                legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
            )
            st.plotly_chart(fig_reg, use_container_width=True)

            # résidus
            Yhat = b0 + b1 * pd.Series(X)
            residus = pd.Series(Y) - Yhat
            fig_res = go.Figure(go.Bar(
                x=df["id_lot"].tolist(),
                y=residus.round(4).tolist(),
                marker_color=["#52b788" if r >= 0 else "#c1121f" for r in residus],
                name="Résidus"
            ))
            fig_res.add_hline(y=0, line_dash="dash", line_color="gray")
            fig_res.update_layout(
                title="Analyse des résidus",
                xaxis_title="Lot", yaxis_title="Résidu (kg)",
                plot_bgcolor="white", paper_bgcolor="white",
                font=dict(family="Arial"), height=280
            )
            st.plotly_chart(fig_res, use_container_width=True)
