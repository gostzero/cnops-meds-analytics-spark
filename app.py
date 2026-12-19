import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Observatoire CNOPS — Big Data Spark",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Style CSS moderne & épuré
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        .kpi-card {
            background: linear-gradient(135deg, #111827 0%, #1F2937 100%);
            border: 1px solid #374151;
            border-radius: 12px;
            padding: 16px 20px;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
        }
        .kpi-label { color: #9CA3AF; font-size: 0.85rem; margin-bottom: 4px; }
        .kpi-value { color: #F9FAFB; font-size: 1.75rem; font-weight: 700; margin: 0; }
        .kpi-sub { color: #38BDF8; font-size: 0.78rem; margin-top: 4px; }
        .insight-box {
            background-color: rgba(56, 189, 248, 0.08);
            border-left: 4px solid #38BDF8;
            padding: 10px 14px;
            border-radius: 6px;
            color: #E5E7EB;
            font-size: 0.9rem;
            margin-top: 0.5rem;
            margin-bottom: 1rem;
        }
        .hero-badge {
            display: inline-block;
            background: rgba(56, 189, 248, 0.12);
            color: #38BDF8;
            border: 1px solid rgba(56, 189, 248, 0.35);
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            margin-right: 6px;
            margin-bottom: 8px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

OUTPUT_DIR = Path("data/output")
CLUSTERED_PARQUET = OUTPUT_DIR / "meds_clustered.parquet"
AGG_FORME_PARQUET = OUTPUT_DIR / "agg_by_forme.parquet"
AGG_TYPE_PARQUET = OUTPUT_DIR / "agg_by_type.parquet"
METRICS_JSON = OUTPUT_DIR / "ml_metrics.json"


@st.cache_data
def load_data():
    df_clustered = pd.read_parquet(CLUSTERED_PARQUET)
    df_forme = pd.read_parquet(AGG_FORME_PARQUET)
    df_type = pd.read_parquet(AGG_TYPE_PARQUET)
    with open(METRICS_JSON, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return df_clustered, df_forme, df_type, metrics


def kpi_card(label: str, value: str, sub: str = ""):
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


if not METRICS_JSON.exists():
    st.error("Sorties Spark introuvables. Lance d'abord `python scripts/spark_pipeline.py`.")
    st.stop()

df_clustered, df_forme, df_type, metrics = load_data()

# En-tête moderne
st.markdown(
    """
    <span class="hero-badge">Structured Streaming</span>
    <span class="hero-badge">Spark SQL</span>
    <span class="hero-badge">Spark MLlib</span>
    <span class="hero-badge">data.gov.ma · CNOPS</span>
    """,
    unsafe_allow_html=True,
)
st.title("💊 Observatoire CNOPS — Analyse Décisionnelle des Médicaments")
st.caption("Pipeline Big Data complet exécuté sous Apache Spark 3.5.3 · Visualisation interactive Streamlit & Plotly")

# Sidebar épurée
with st.sidebar:
    st.header("🎛️ Filtres interactifs")
    all_types = sorted(df_clustered["PRINCEPS_GENERIQUE"].dropna().unique())
    type_filter = st.multiselect("Type de médicament", all_types, default=all_types, format_func=lambda x: "Princeps (P)" if x == "P" else "Générique (G)")

    all_remb = sorted(df_clustered["TAUX_REMBOURSEMENT"].dropna().unique())
    remb_filter = st.multiselect("Taux de remboursement", all_remb, default=all_remb)

    search_query = st.text_input("🔎 Rechercher (nom ou DCI)", placeholder="Ex : metformine, doliprane...")
    st.divider()
    st.caption("💡 Laisse la recherche vide pour afficher l'ensemble des 5 917 médicaments.")

filtered = df_clustered[
    df_clustered["PRINCEPS_GENERIQUE"].isin(type_filter)
    & df_clustered["TAUX_REMBOURSEMENT"].isin(remb_filter)
]
if search_query:
    filtered = filtered[
        filtered["NOM"].str.contains(search_query, case=False, na=False)
        | filtered["DCI1"].str.contains(search_query, case=False, na=False)
    ]

# KPIs principaux
c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card("Médicaments analysés", f"{len(filtered):,}".replace(",", " "), f"sur {len(df_clustered):,} au total".replace(",", " "))
with c2:
    ppv_val = f"{filtered['PPV'].mean():.2f} DH" if len(filtered) else "—"
    kpi_card("PPV moyen", ppv_val, "Prix Public de Vente")
with c3:
    br_val = f"{filtered['PRIX_BR'].mean():.2f} DH" if len(filtered) else "—"
    kpi_card("Base remb. moyenne", br_val, "Tarif de référence CNOPS")
with c4:
    gen_share = f"{(filtered['PRINCEPS_GENERIQUE'] == 'G').mean() * 100:.1f} %" if len(filtered) else "0 %"
    kpi_card("Part de Génériques", gen_share, "Levier d'optimisation")

st.write("")

# Onglets digestes
tab1, tab2, tab3, tab4 = st.tabs([
    "🏠 Vue d'ensemble",
    "📊 Spark SQL & Prix",
    "🤖 Modèles MLlib",
    "🔎 Explorateur",
])

with tab1:
    col_left, col_right = st.columns(2)
    with col_left:
        type_counts = filtered["PRINCEPS_GENERIQUE"].value_counts().reset_index()
        type_counts.columns = ["Type", "Nombre"]
        type_counts["Label"] = type_counts["Type"].map({"P": "Princeps (P)", "G": "Générique (G)"})
        fig_donut = px.pie(
            type_counts,
            names="Label",
            values="Nombre",
            hole=0.58,
            color="Label",
            color_discrete_map={"Princeps (P)": "#38BDF8", "Générique (G)": "#818CF8"},
            title="Répartition Princeps vs Génériques",
        )
        fig_donut.update_layout(margin=dict(t=50, b=20, l=20, r=20), template="plotly_dark")
        st.plotly_chart(fig_donut, use_container_width=True)

    with col_right:
        remb_counts = filtered["TAUX_REMBOURSEMENT"].value_counts().reset_index()
        remb_counts.columns = ["Taux", "Nombre"]
        fig_remb = px.bar(
            remb_counts,
            x="Taux",
            y="Nombre",
            text_auto=True,
            color="Taux",
            color_discrete_sequence=["#34D399", "#F472B6"],
            title="Distribution par taux de remboursement",
        )
        fig_remb.update_layout(showlegend=False, margin=dict(t=50, b=20, l=20, r=20), template="plotly_dark")
        st.plotly_chart(fig_remb, use_container_width=True)

    st.markdown(
        '<div class="insight-box">💡 <b>Message clé :</b> Le référentiel CNOPS est équilibré entre médicaments <b>Princeps</b> et <b>Génériques</b>. Les génériques affichent un PPV moyen nettement inférieur, ce qui en fait le principal levier de maîtrise des dépenses de remboursement.</div>',
        unsafe_allow_html=True,
    )

with tab2:
    col1, col2 = st.columns(2)
    with col1:
        df_type_plot = df_type.copy()
        df_type_plot["Label"] = df_type_plot["PRINCEPS_GENERIQUE"].map({"P": "Princeps (P)", "G": "Générique (G)"})
        fig_type = px.bar(
            df_type_plot,
            x="Label",
            y=["ppv_moyen", "prix_br_moyen"],
            barmode="group",
            text_auto=".1f",
            color_discrete_sequence=["#38BDF8", "#818CF8"],
            labels={"value": "Prix moyen (DH)", "Label": "Catégorie", "variable": "Indicateur"},
            title="PPV moyen vs Base de remboursement (Spark SQL)",
        )
        fig_type.update_layout(template="plotly_dark", margin=dict(t=50, b=20, l=20, r=20))
        st.plotly_chart(fig_type, use_container_width=True)

    with col2:
        top_forme = df_forme.head(12)
        fig_forme = px.bar(
            top_forme,
            x="nb_medicaments",
            y="FORME",
            orientation="h",
            color="ppv_moyen",
            color_continuous_scale="Tealgrn",
            labels={"nb_medicaments": "Volume", "FORME": "Forme", "ppv_moyen": "PPV moyen"},
            title="Top 12 formes galéniques (volume & prix)",
        )
        fig_forme.update_layout(yaxis={"categoryorder": "total ascending"}, template="plotly_dark", margin=dict(t=50, b=20, l=20, r=20))
        st.plotly_chart(fig_forme, use_container_width=True)

    st.dataframe(df_type, use_container_width=True, hide_index=True)

with tab3:
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        kpi_card("Accuracy (RF)", f"{metrics['classification']['accuracy'] * 100:.2f} %", "Random Forest · 50 arbres")
    with m2:
        kpi_card("F1-score", f"{metrics['classification']['f1']:.4f}", "Équilibre Précision / Rappel")
    with m3:
        kpi_card("AUC-ROC", f"{metrics['classification']['auc_roc']:.4f}", "Qualité de séparation")
    with m4:
        kpi_card("Silhouette (K-Means)", f"{metrics['clustering']['silhouette']:.4f}", "Segmentation k=3")

    st.write("")
    st.subheader("🎯 Segmentation tarifaire K-Means (k=3)")
    fig_cluster = px.scatter(
        filtered,
        x="PPV",
        y="PRIX_BR",
        color=filtered["CLUSTER"].astype(str),
        color_discrete_sequence=["#38BDF8", "#F472B6", "#34D399"],
        hover_data=["NOM", "DCI1", "PRINCEPS_GENERIQUE", "TAUX_REMBOURSEMENT", "ECART_PPV_BR"],
        labels={"color": "Cluster", "PPV": "PPV (DH)", "PRIX_BR": "Base de remboursement (DH)"},
        title="Clusters tarifaires : PPV vs Base de remboursement",
    )
    fig_cluster.update_layout(template="plotly_dark", margin=dict(t=50, b=20, l=20, r=20))
    st.plotly_chart(fig_cluster, use_container_width=True)

    st.markdown(
        '<div class="insight-box">💡 <b>Lecture MLlib :</b> Le Random Forest distingue les Princeps des Génériques avec une <b>AUC de 0,77</b> uniquement à partir des prix et formes. Le score Silhouette élevé du K-Means (<b>0,9859</b>) s\'explique par quelques médicaments très onéreux qui forment des clusters tarifaires très distincts.</div>',
        unsafe_allow_html=True,
    )

    cluster_summary = (
        filtered.groupby("CLUSTER")
        .agg(
            nb_medicaments=("CODE", "count"),
            ppv_moyen=("PPV", "mean"),
            ph_moyen=("PH", "mean"),
            prix_br_moyen=("PRIX_BR", "mean"),
            ecart_moyen=("ECART_PPV_BR", "mean"),
        )
        .round(2)
        .reset_index()
    )
    st.dataframe(cluster_summary, use_container_width=True, hide_index=True)

with tab4:
    st.subheader("Explorateur détaillé des médicaments")
    st.dataframe(
        filtered[
            ["CODE", "NOM", "DCI1", "FORME", "PPV", "PH", "PRIX_BR", "ECART_PPV_BR", "PRINCEPS_GENERIQUE", "TAUX_REMBOURSEMENT", "CLUSTER"]
        ].sort_values("ECART_PPV_BR", ascending=False),
        use_container_width=True,
        hide_index=True,
        height=480,
    )