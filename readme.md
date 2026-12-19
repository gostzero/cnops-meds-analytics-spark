# Observatoire CNOPS — Pipeline Décisionnel Big Data (Apache Spark)

Mini-projet réalisé dans le cadre du contrôle **Processus décisionnel Big Data** (5e année IA & Data, EMSI).

## 1. Dataset et Problématique
- **Source :** Portail national des données ouvertes (`data.gov.ma`) — CNOPS
- **Jeu de données :** Réf des médicaments (`ref-des-medicaments-cnops-2014.xlsx`)
- **Lien de la fiche :** `URL_DE_LA_FICHE_CNOPS_DATA_GOV_MA`
- **Volume :** 5 917 médicaments, 12 variables (`CODE`, `NOM`, `DCI1`, `DOSAGE1`, `UNITE_DOSAGE1`, `FORME`, `PRESENTATION`, `PPV`, `PH`, `PRIX_BR`, `PRINCEPS_GENERIQUE`, `TAUX_REMBOURSEMENT`).
- **Problématique décisionnelle :** Identifier les écarts entre le Prix Public de Vente (`PPV`) et la base de remboursement (`PRIX_BR`), segmenter les médicaments selon leur profil tarifaire et classifier automatiquement les médicaments **Princeps (P)** vs **Génériques (G)** afin d'éclairer les décisions de remboursement et de maîtrise des dépenses de santé.

## 2. Architecture du Pipeline
data/raw/ref-des-medicaments-cnops-2014.xlsx
  -> scripts/prepare_batches.py (simulation de flux : 12 micro-lots CSV)
     -> data/stream_input/
        -> scripts/spark_pipeline.py
           -> Structured Streaming (ingestion micro-batch + checkpoint)
           -> Spark SQL (nettoyage, indicateurs métier, agrégations)
           -> Spark MLlib (RandomForestClassifier + KMeans k=3)
              -> data/output/ (*.parquet + ml_metrics.json)
                 -> app.py (Streamlit + Plotly)

## 3. Résultats Clés
- **Données propres traitées :** 5 917 médicaments (3 031 Princeps / 2 886 Génériques)
- **Taux de remboursement :** 3 940 médicaments à `70%` / 1 977 à `0%`
- **Classification (`RandomForestClassifier`, `numTrees=50`, `maxDepth=8`) :**
  - Accuracy : **`70.69 %`**
  - F1-score : **`0.7066`**
  - AUC-ROC : **`0.7742`**
- **Clustering (`KMeans`, `k=3`) :**
  - Silhouette Score : **`0.9859`**

## 4. Structure du Projet
cnops_bigdata_spark/
├── data/
│   ├── raw/                  # Fichier source Excel (data.gov.ma)
│   ├── stream_input/         # Micro-lots CSV générés pour le streaming
│   └── output/               # Sorties Parquet, checkpoints et métriques JSON
├── notebooks/
│   └── exploration_mllib.ipynb
├── scripts/
│   ├── prepare_batches.py    # Générateur de micro-lots CSV
│   └── spark_pipeline.py     # Pipeline Structured Streaming + SQL + MLlib
├── app.py                    # Dashboard Streamlit + Plotly
├── requirements.txt
└── README.md

## 5. Instructions de Lancement (Windows / PowerShell)

### Prérequis
- Python 3.10+ et Java (JDK 11 ou 17)
- `winutils.exe` et `hadoop.dll` (Hadoop 3.3.6) placés dans `C:\hadoop\bin`

### Installation et exécution
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install "pyspark==3.5.3" "pandas<3.0.0" setuptools
python scripts/prepare_batches.py
python scripts/spark_pipeline.py
streamlit run app.py

## 6. Limites
- Jeu de données statique datant de 2014 (ne reflète pas les révisions tarifaires récentes).
- Flux temps réel simulé par découpage en micro-lots locaux.
- Le score Silhouette élevé du K-Means est influencé par la présence de médicaments à prix très élevés (valeurs extrêmes).

