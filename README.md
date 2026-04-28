# 🐔 AviData Pro

**Application de collecte et analyse descriptive de données — Élevage de poulet de chair**

> TP INF 232 EC2 — Analyse de données | Pigier Cameroun

---

## Fonctionnalités

- **Tableau de bord** — KPIs en temps réel + graphiques dynamiques
- **Saisie des données** — formulaire de collecte par lot (poids, mortalité, IC, etc.)
- **Registre** — base de données interactive avec export CSV
- **Analyse descriptive** — moyenne, médiane, écart-type, variance, CV, Q1/Q3, histogramme
- **Régression linéaire** — modèle OLS (Poids ~ Âge), R², RMSE, prédiction interactive

## Technologies

- **Python 3.11**
- **Streamlit** — interface web
- **Pandas / NumPy** — traitement des données
- **Plotly** — visualisations interactives

## Lancer en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Déploiement

Application déployée sur **Streamlit Community Cloud**.
