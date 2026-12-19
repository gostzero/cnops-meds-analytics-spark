import json
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, LongType
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator, ClusteringEvaluator
import os



os.environ.pop("SPARK_HOME", None)
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] = r"C:\hadoop\bin;" + os.environ["PATH"]

STREAM_INPUT = "data/stream_input"
OUTPUT_DIR = Path("data/output")
CLEAN_PARQUET = str(OUTPUT_DIR / "meds_clean.parquet")
AGG_FORME_PARQUET = str(OUTPUT_DIR / "agg_by_forme.parquet")
AGG_TYPE_PARQUET = str(OUTPUT_DIR / "agg_by_type.parquet")
METRICS_JSON = OUTPUT_DIR / "ml_metrics.json"
CHECKPOINT_DIR = str(OUTPUT_DIR / "checkpoints")

SCHEMA = StructType([
    StructField("CODE", LongType(), True),
    StructField("NOM", StringType(), True),
    StructField("DCI1", StringType(), True),
    StructField("DOSAGE1", StringType(), True),
    StructField("UNITE_DOSAGE1", StringType(), True),
    StructField("FORME", StringType(), True),
    StructField("PRESENTATION", StringType(), True),
    StructField("PPV", DoubleType(), True),
    StructField("PH", DoubleType(), True),
    StructField("PRIX_BR", DoubleType(), True),
    StructField("PRINCEPS_GENERIQUE", StringType(), True),
    StructField("TAUX_REMBOURSEMENT", StringType(), True),
])


def create_spark_session() -> SparkSession:
    return (
        SparkSession.builder
        .appName("CNOPS_Medicaments_BigData")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )


def run_streaming_and_sql(spark: SparkSession):
    print("1. Ingestion Structured Streaming...")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    stream_df = (
        spark.readStream
        .option("header", "true")
        .schema(SCHEMA)
        .csv(STREAM_INPUT)
    )

    # Nettoyage et enrichissement temps réel
    clean_stream = (
        stream_df
        .dropDuplicates(["CODE"])
        .fillna({"DOSAGE1": "INCONNU", "UNITE_DOSAGE1": "INCONNU"})
        .withColumn(
            "TAUX_REM_NUM",
            F.regexp_replace(F.col("TAUX_REMBOURSEMENT"), "%", "").cast(DoubleType())
        )
        .withColumn("ECART_PPV_BR", F.round(F.col("PPV") - F.col("PRIX_BR"), 2))
        .withColumn("ECART_PPV_PH", F.round(F.col("PPV") - F.col("PH"), 2))
        .withColumn(
            "RATIO_REM_PPV",
            F.when(F.col("PPV") > 0, F.round((F.col("PRIX_BR") * F.col("TAUX_REM_NUM") / 100.0) / F.col("PPV"), 3))
            .otherwise(F.lit(0.0))
        )
        .withColumn("IS_ZERO_PPV", F.when(F.col("PPV") == 0, 1).otherwise(0))
        .withColumn("INGESTION_TS", F.current_timestamp())
    )

    # availableNow=True traite tous les lots présents en mode micro-batch puis s'arrête proprement
    # (Pour un flux continu infini pendant la démo, remplacer trigger(availableNow=True) par trigger(processingTime="3 seconds"))
    query = (
        clean_stream.writeStream
        .format("parquet")
        .option("path", CLEAN_PARQUET)
        .option("checkpointLocation", CHECKPOINT_DIR)
        .outputMode("append")
        .trigger(availableNow=True)
        .start()
    )
    query.awaitTermination()
    print(f"   -> Streaming terminé. Données sauvegardées dans {CLEAN_PARQUET}")

    print("2. Prétraitement et agrégations Spark SQL...")
    df_clean = spark.read.parquet(CLEAN_PARQUET)
    df_clean.createOrReplaceTempView("medicaments")

    # Agrégation 1 : synthèse par type (Princeps vs Générique)
    agg_type = spark.sql("""
        SELECT
            PRINCEPS_GENERIQUE,
            COUNT(*) AS nb_medicaments,
            ROUND(AVG(PPV), 2) AS ppv_moyen,
            ROUND(AVG(PH), 2) AS ph_moyen,
            ROUND(AVG(PRIX_BR), 2) AS prix_br_moyen,
            ROUND(AVG(ECART_PPV_BR), 2) AS ecart_moyen_ppv_br,
            SUM(CASE WHEN TAUX_REM_NUM = 70 THEN 1 ELSE 0 END) AS nb_rembourses_70
        FROM medicaments
        GROUP BY PRINCEPS_GENERIQUE
        ORDER BY nb_medicaments DESC
    """)
    agg_type.write.mode("overwrite").parquet(AGG_TYPE_PARQUET)

    # Agrégation 2 : top formes galéniques
    agg_forme = spark.sql("""
        SELECT
            FORME,
            COUNT(*) AS nb_medicaments,
            ROUND(AVG(PPV), 2) AS ppv_moyen,
            ROUND(AVG(PRIX_BR), 2) AS prix_br_moyen,
            ROUND(AVG(ECART_PPV_BR), 2) AS ecart_moyen_ppv_br,
            SUM(CASE WHEN PRINCEPS_GENERIQUE = 'G' THEN 1 ELSE 0 END) AS nb_generiques,
            SUM(CASE WHEN PRINCEPS_GENERIQUE = 'P' THEN 1 ELSE 0 END) AS nb_princeps
        FROM medicaments
        GROUP BY FORME
        HAVING COUNT(*) >= 10
        ORDER BY nb_medicaments DESC
    """)
    agg_forme.write.mode("overwrite").parquet(AGG_FORME_PARQUET)

    print(f"   -> Total lignes propres : {df_clean.count()}")
    return df_clean


def run_mllib(df_clean):
    print("3. Entraînement et évaluation Spark MLlib...")

    # Préparation : on garde les lignes avec étiquette valide P/G
    df_ml = df_clean.filter(F.col("PRINCEPS_GENERIQUE").isin(["P", "G"]))

    # Indexation des variables catégorielles
    label_indexer = StringIndexer(inputCol="PRINCEPS_GENERIQUE", outputCol="label", handleInvalid="skip")
    forme_indexer = StringIndexer(inputCol="FORME", outputCol="forme_idx", handleInvalid="keep")
    unite_indexer = StringIndexer(inputCol="UNITE_DOSAGE1", outputCol="unite_idx", handleInvalid="keep")

    forme_ohe = OneHotEncoder(inputCol="forme_idx", outputCol="forme_vec")
    unite_ohe = OneHotEncoder(inputCol="unite_idx", outputCol="unite_vec")

    feature_cols = ["PPV", "PH", "PRIX_BR", "TAUX_REM_NUM", "ECART_PPV_BR", "ECART_PPV_PH", "IS_ZERO_PPV", "forme_vec", "unite_vec"]
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features", handleInvalid="skip")

    # Modèle 1 : Random Forest (Classification Princeps vs Générique)
    rf = RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=50, maxDepth=8, seed=42)
    clf_pipeline = Pipeline(stages=[label_indexer, forme_indexer, unite_indexer, forme_ohe, unite_ohe, assembler, rf])

    train_df, test_df = df_ml.randomSplit([0.8, 0.2], seed=42)
    clf_model = clf_pipeline.fit(train_df)
    predictions = clf_model.transform(test_df)

    acc_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
    f1_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")
    auc_eval = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")

    accuracy = round(acc_eval.evaluate(predictions), 4)
    f1 = round(f1_eval.evaluate(predictions), 4)
    auc = round(auc_eval.evaluate(predictions), 4)
    print(f"   -> Random Forest : Accuracy={accuracy} | F1={f1} | AUC={auc}")

    # Modèle 2 : K-Means (Clustering tarifaire sur les prix)
    km_assembler = VectorAssembler(inputCols=["PPV", "PH", "PRIX_BR", "ECART_PPV_BR"], outputCol="km_raw", handleInvalid="skip")
    scaler = StandardScaler(inputCol="km_raw", outputCol="km_features", withStd=True, withMean=True)
    kmeans = KMeans(featuresCol="km_features", k=3, seed=42)

    km_pipeline = Pipeline(stages=[km_assembler, scaler, kmeans])
    km_model = km_pipeline.fit(df_ml)
    clustered = km_model.transform(df_ml)

    sil_eval = ClusteringEvaluator(featuresCol="km_features", predictionCol="prediction", metricName="silhouette")
    silhouette = round(sil_eval.evaluate(clustered), 4)
    print(f"   -> K-Means (k=3) : Silhouette={silhouette}")

    # Sauvegarder les prédictions de cluster pour l'app Streamlit
    clustered.select(
        "CODE", "NOM", "DCI1", "FORME", "PPV", "PH", "PRIX_BR",
        "ECART_PPV_BR", "PRINCEPS_GENERIQUE", "TAUX_REMBOURSEMENT",
        F.col("prediction").alias("CLUSTER")
    ).write.mode("overwrite").parquet(str(OUTPUT_DIR / "meds_clustered.parquet"))

    # Sauvegarder les métriques ML en JSON
    metrics = {
        "total_rows": df_ml.count(),
        "train_rows": train_df.count(),
        "test_rows": test_df.count(),
        "classification": {
            "model": "RandomForestClassifier (numTrees=50, maxDepth=8)",
            "accuracy": accuracy,
            "f1": f1,
            "auc_roc": auc,
        },
        "clustering": {
            "model": "KMeans (k=3)",
            "silhouette": silhouette,
        },
    }
    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"   -> Métriques sauvegardées dans {METRICS_JSON}")


def main():
    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")
    try:
        df_clean = run_streaming_and_sql(spark)
        run_mllib(df_clean)
    finally:
        spark.stop()
    print("\nPipeline Spark terminé avec succès.")


if __name__ == "__main__":
    main()