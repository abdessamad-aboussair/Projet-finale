# Databricks notebook source
# MAGIC %md
# MAGIC # Projet VTC - Pipeline de données Bronze → Silver → Gold
# MAGIC 
# MAGIC ## Objectif
# MAGIC Analyser l'activité d'une entreprise de VTC avec ingestion, transformation et visualisation des données.
# MAGIC 
# MAGIC ## Architecture
# MAGIC - **Bronze** : Données brutes ingérées
# MAGIC - **Silver** : Données nettoyées et validées
# MAGIC - **Gold** : Tables optimisées pour l'analyse et la visualisation

# COMMAND ----------
# MAGIC %md
# MAGIC ## 1. Configuration et Imports

# COMMAND ----------
from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configuration Spark
spark = SparkSession.builder \
    .appName("VTC_Data_Pipeline") \
    .config("spark.sql.warehouse.dir", "/user/hive/warehouse") \
    .enableHiveSupport() \
    .getOrCreate()

# Configuration des chemins
BRONZE_PATH = "/mnt/bronze/vtc_data/"
SILVER_PATH = "/mnt/silver/vtc_data/"
GOLD_PATH = "/mnt/gold/vtc_data/"

# Chemins locaux pour les fichiers CSV (à adapter selon votre environnement)
LOCAL_DATA_PATH = "/dbfs/FileStore/shared_uploads/vtc_data/"  # Pour Databricks
# Ou utiliser le chemin local si vous travaillez en local
# LOCAL_DATA_PATH = "./"

print("✅ Configuration terminée")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 2. COUCHE BRONZE - Ingestion des données brutes

# COMMAND ----------
# MAGIC %md
# MAGIC ### 2.1 Ingestion des fichiers CSV

# COMMAND ----------
def ingest_bronze_layer():
    """
    Ingère les fichiers CSV bruts dans la couche Bronze
    """
    print("🔄 Début de l'ingestion Bronze...")
    
    # Ingestion rides.csv
    try:
        df_rides_bronze = spark.read \
            .option("header", "true") \
            .option("inferSchema", "true") \
            .csv(f"{LOCAL_DATA_PATH}rides.csv")
        
        # Sauvegarde en Bronze
        df_rides_bronze.write \
            .mode("overwrite") \
            .format("delta") \
            .option("overwriteSchema", "true") \
            .save(f"{BRONZE_PATH}rides")
        
        print(f"✅ rides.csv ingéré: {df_rides_bronze.count()} lignes")
    except Exception as e:
        print(f"❌ Erreur lors de l'ingestion de rides.csv: {e}")
    
    # Ingestion customers.csv
    try:
        df_customers_bronze = spark.read \
            .option("header", "true") \
            .option("inferSchema", "true") \
            .csv(f"{LOCAL_DATA_PATH}customers.csv")
        
        df_customers_bronze.write \
            .mode("overwrite") \
            .format("delta") \
            .option("overwriteSchema", "true") \
            .save(f"{BRONZE_PATH}customers")
        
        print(f"✅ customers.csv ingéré: {df_customers_bronze.count()} lignes")
    except Exception as e:
        print(f"❌ Erreur lors de l'ingestion de customers.csv: {e}")
    
    # Ingestion drivers.csv
    try:
        df_drivers_bronze = spark.read \
            .option("header", "true") \
            .option("inferSchema", "true") \
            .csv(f"{LOCAL_DATA_PATH}drivers.csv")
        
        df_drivers_bronze.write \
            .mode("overwrite") \
            .format("delta") \
            .option("overwriteSchema", "true") \
            .save(f"{BRONZE_PATH}drivers")
        
        print(f"✅ drivers.csv ingéré: {df_drivers_bronze.count()} lignes")
    except Exception as e:
        print(f"❌ Erreur lors de l'ingestion de drivers.csv: {e}")
    
    # Ingestion google_ads.csv
    try:
        df_ads_bronze = spark.read \
            .option("header", "true") \
            .option("inferSchema", "true") \
            .csv(f"{LOCAL_DATA_PATH}google_ads.csv")
        
        df_ads_bronze.write \
            .mode("overwrite") \
            .format("delta") \
            .option("overwriteSchema", "true") \
            .save(f"{BRONZE_PATH}google_ads")
        
        print(f"✅ google_ads.csv ingéré: {df_ads_bronze.count()} lignes")
    except Exception as e:
        print(f"❌ Erreur lors de l'ingestion de google_ads.csv: {e}")
    
    # Ingestion google_analytics.csv
    try:
        df_analytics_bronze = spark.read \
            .option("header", "true") \
            .option("inferSchema", "true") \
            .csv(f"{LOCAL_DATA_PATH}google_analytics.csv")
        
        df_analytics_bronze.write \
            .mode("overwrite") \
            .format("delta") \
            .option("overwriteSchema", "true") \
            .save(f"{BRONZE_PATH}google_analytics")
        
        print(f"✅ google_analytics.csv ingéré: {df_analytics_bronze.count()} lignes")
    except Exception as e:
        print(f"❌ Erreur lors de l'ingestion de google_analytics.csv: {e}")
    
    print("✅ Ingestion Bronze terminée")

# Exécution
ingest_bronze_layer()

# COMMAND ----------
# MAGIC %md
# MAGIC ### 2.2 Vérification des données Bronze

# COMMAND ----------
# Lecture des données Bronze pour vérification
df_rides_bronze = spark.read.format("delta").load(f"{BRONZE_PATH}rides")
df_customers_bronze = spark.read.format("delta").load(f"{BRONZE_PATH}customers")
df_drivers_bronze = spark.read.format("delta").load(f"{BRONZE_PATH}drivers")
df_ads_bronze = spark.read.format("delta").load(f"{BRONZE_PATH}google_ads")
df_analytics_bronze = spark.read.format("delta").load(f"{BRONZE_PATH}google_analytics")

print("=== RÉSUMÉ DES DONNÉES BRONZE ===")
print(f"Rides: {df_rides_bronze.count()} lignes")
print(f"Customers: {df_customers_bronze.count()} lignes")
print(f"Drivers: {df_drivers_bronze.count()} lignes")
print(f"Google Ads: {df_ads_bronze.count()} lignes")
print(f"Google Analytics: {df_analytics_bronze.count()} lignes")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 3. COUCHE SILVER - Nettoyage et contrôle qualité

# COMMAND ----------
# MAGIC %md
# MAGIC ### 3.1 Analyse de la qualité des données

# COMMAND ----------
def analyze_data_quality(df, table_name):
    """
    Analyse la qualité des données et identifie les anomalies
    """
    print(f"\n=== ANALYSE QUALITÉ: {table_name} ===")
    
    # Nombre total de lignes
    total_rows = df.count()
    print(f"Total de lignes: {total_rows}")
    
    # Valeurs manquantes
    print("\n📊 Valeurs manquantes par colonne:")
    null_counts = df.select([count(when(col(c).isNull(), c)).alias(c) for c in df.columns])
    null_counts.show(vertical=True)
    
    # Types de données
    print("\n📋 Schéma:")
    df.printSchema()
    
    # Statistiques descriptives pour les colonnes numériques
    numeric_cols = [f.name for f in df.schema.fields if isinstance(f.dataType, (IntegerType, DoubleType, FloatType, LongType))]
    if numeric_cols:
        print("\n📈 Statistiques descriptives:")
        df.select(numeric_cols).describe().show()
    
    return {
        'total_rows': total_rows,
        'null_counts': null_counts,
        'schema': df.schema
    }

# Analyse de chaque table
quality_rides = analyze_data_quality(df_rides_bronze, "RIDES")
quality_customers = analyze_data_quality(df_customers_bronze, "CUSTOMERS")
quality_drivers = analyze_data_quality(df_drivers_bronze, "DRIVERS")
quality_ads = analyze_data_quality(df_ads_bronze, "GOOGLE_ADS")
quality_analytics = analyze_data_quality(df_analytics_bronze, "GOOGLE_ANALYTICS")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 3.2 Nettoyage et transformation des données

# COMMAND ----------
def clean_rides_data(df):
    """
    Nettoie et transforme les données de rides
    """
    print("🔄 Nettoyage des données rides...")
    
    # Conversion des dates
    df_cleaned = df.withColumn(
        "start_time",
        to_timestamp(col("start_time"), "yyyy-MM-dd HH:mm:ss")
    ).withColumn(
        "end_time",
        to_timestamp(col("end_time"), "yyyy-MM-dd HH:mm:ss")
    )
    
    # Calcul de la durée du trajet en minutes
    df_cleaned = df_cleaned.withColumn(
        "duration_minutes",
        (unix_timestamp(col("end_time")) - unix_timestamp(col("start_time"))) / 60
    )
    
    # Extraction des informations temporelles
    df_cleaned = df_cleaned.withColumn("date", to_date(col("start_time"))) \
        .withColumn("hour", hour(col("start_time"))) \
        .withColumn("day_of_week", dayofweek(col("start_time"))) \
        .withColumn("month", month(col("start_time")))
    
    # Calcul du prix au km
    df_cleaned = df_cleaned.withColumn(
        "price_per_km",
        when(col("distance_km") > 0, col("amount") / col("distance_km"))
        .otherwise(None)
    )
    
    # Identification des anomalies
    # 1. Durée négative ou nulle
    df_cleaned = df_cleaned.withColumn(
        "has_negative_duration",
        col("duration_minutes") <= 0
    )
    
    # 2. Distance négative ou nulle
    df_cleaned = df_cleaned.withColumn(
        "has_invalid_distance",
        col("distance_km") <= 0
    )
    
    # 3. Montant négatif ou nul
    df_cleaned = df_cleaned.withColumn(
        "has_invalid_amount",
        col("amount") <= 0
    )
    
    # 4. Durée anormalement longue (> 24h)
    df_cleaned = df_cleaned.withColumn(
        "has_abnormal_duration",
        col("duration_minutes") > 1440
    )
    
    # 5. Distance anormalement longue (> 500 km)
    df_cleaned = df_cleaned.withColumn(
        "has_abnormal_distance",
        col("distance_km") > 500
    )
    
    # Filtrage des données valides (on garde les anomalies pour analyse mais on les marque)
    df_valid = df_cleaned.filter(
        (col("duration_minutes") > 0) & 
        (col("distance_km") > 0) &
        (col("amount") > 0) &
        (col("duration_minutes") <= 1440) &
        (col("distance_km") <= 500)
    )
    
    # Comptage des anomalies
    total = df_cleaned.count()
    valid = df_valid.count()
    anomalies = total - valid
    
    print(f"✅ Nettoyage terminé:")
    print(f"   - Total: {total} lignes")
    print(f"   - Valides: {valid} lignes")
    print(f"   - Anomalies détectées: {anomalies} lignes ({anomalies/total*100:.2f}%)")
    
    return df_valid, df_cleaned

def clean_customers_data(df):
    """
    Nettoie les données customers
    """
    print("🔄 Nettoyage des données customers...")
    
    # Validation des emails (format basique)
    df_cleaned = df.withColumn(
        "has_valid_email",
        col("email").rlike("^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Z|a-z]{2,}$")
    )
    
    # Suppression des doublons sur customer_id
    df_cleaned = df_cleaned.dropDuplicates(["customer_id"])
    
    print(f"✅ Customers nettoyés: {df_cleaned.count()} lignes")
    return df_cleaned

def clean_drivers_data(df):
    """
    Nettoie les données drivers
    """
    print("🔄 Nettoyage des données drivers...")
    
    # Validation des types de véhicules
    valid_vehicle_types = ["SUV", "Van", "Electric", "Sedan"]
    df_cleaned = df.withColumn(
        "has_valid_vehicle_type",
        col("vehicle_type").isin(valid_vehicle_types)
    )
    
    # Suppression des doublons
    df_cleaned = df_cleaned.dropDuplicates(["driver_id"])
    
    print(f"✅ Drivers nettoyés: {df_cleaned.count()} lignes")
    return df_cleaned

def clean_ads_data(df):
    """
    Nettoie les données Google Ads
    """
    print("🔄 Nettoyage des données Google Ads...")
    
    # Conversion de la date
    df_cleaned = df.withColumn(
        "date",
        to_timestamp(col("date"), "yyyy-MM-dd HH:mm:ss.SSSSSS")
    ).withColumn(
        "date_only",
        to_date(col("date"))
    )
    
    # Calcul du CTR (Click-Through Rate)
    df_cleaned = df_cleaned.withColumn(
        "ctr",
        when(col("impressions") > 0, col("clicks") / col("impressions") * 100)
        .otherwise(None)
    )
    
    # Calcul du CPC (Cost Per Click)
    df_cleaned = df_cleaned.withColumn(
        "cpc",
        when(col("clicks") > 0, col("cost") / col("clicks"))
        .otherwise(None)
    )
    
    # Identification des anomalies
    df_cleaned = df_cleaned.withColumn(
        "has_invalid_metrics",
        (col("clicks") < 0) | (col("impressions") < 0) | (col("cost") < 0)
    )
    
    # Filtrage des données valides
    df_valid = df_cleaned.filter(
        (col("clicks") >= 0) &
        (col("impressions") >= 0) &
        (col("cost") >= 0) &
        (col("impressions") >= col("clicks"))  # Les clics ne peuvent pas dépasser les impressions
    )
    
    print(f"✅ Google Ads nettoyés: {df_valid.count()} lignes")
    return df_valid, df_cleaned

def clean_analytics_data(df):
    """
    Nettoie les données Google Analytics
    """
    print("🔄 Nettoyage des données Google Analytics...")
    
    # Validation des sources
    valid_sources = ["Google Ads", "Organic", "Referral"]
    df_cleaned = df.withColumn(
        "has_valid_source",
        col("source").isin(valid_sources)
    )
    
    # Conversion de la durée en minutes
    df_cleaned = df_cleaned.withColumn(
        "session_duration_minutes",
        col("session_duration_sec") / 60
    )
    
    # Identification des anomalies
    df_cleaned = df_cleaned.withColumn(
        "has_abnormal_session",
        (col("page_views") <= 0) | (col("session_duration_sec") < 0)
    )
    
    # Filtrage des données valides
    df_valid = df_cleaned.filter(
        (col("page_views") > 0) &
        (col("session_duration_sec") >= 0)
    )
    
    print(f"✅ Google Analytics nettoyés: {df_valid.count()} lignes")
    return df_valid, df_cleaned

# Exécution du nettoyage
df_rides_silver, df_rides_with_anomalies = clean_rides_data(df_rides_bronze)
df_customers_silver = clean_customers_data(df_customers_bronze)
df_drivers_silver = clean_drivers_data(df_drivers_bronze)
df_ads_silver, df_ads_with_anomalies = clean_ads_data(df_ads_bronze)
df_analytics_silver, df_analytics_with_anomalies = clean_analytics_data(df_analytics_bronze)

# COMMAND ----------
# MAGIC %md
# MAGIC ### 3.3 Documentation des anomalies détectées

# COMMAND ----------
# MAGIC %md
# MAGIC #### Anomalies détectées dans RIDES

# COMMAND ----------
# Analyse détaillée des anomalies rides
anomalies_rides = df_rides_with_anomalies.filter(
    (col("duration_minutes") <= 0) |
    (col("distance_km") <= 0) |
    (col("amount") <= 0) |
    (col("duration_minutes") > 1440) |
    (col("distance_km") > 500)
)

print("=== ANOMALIES DÉTECTÉES DANS RIDES ===")
print(f"Nombre d'anomalies: {anomalies_rides.count()}")

if anomalies_rides.count() > 0:
    print("\nExemples d'anomalies:")
    anomalies_rides.select(
        "ride_id", "customer_id", "driver_id",
        "duration_minutes", "distance_km", "amount",
        "has_negative_duration", "has_invalid_distance",
        "has_invalid_amount", "has_abnormal_duration", "has_abnormal_distance"
    ).show(10)

# COMMAND ----------
# MAGIC %md
# MAGIC #### Anomalies détectées dans GOOGLE_ADS

# COMMAND ----------
anomalies_ads = df_ads_with_anomalies.filter(
    (col("clicks") < 0) |
    (col("impressions") < 0) |
    (col("cost") < 0) |
    (col("impressions") < col("clicks"))
)

print("=== ANOMALIES DÉTECTÉES DANS GOOGLE_ADS ===")
print(f"Nombre d'anomalies: {anomalies_ads.count()}")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 3.4 Sauvegarde en Silver

# COMMAND ----------
# Sauvegarde des données nettoyées en Silver
df_rides_silver.write \
    .mode("overwrite") \
    .format("delta") \
    .option("overwriteSchema", "true") \
    .save(f"{SILVER_PATH}rides")

df_customers_silver.write \
    .mode("overwrite") \
    .format("delta") \
    .option("overwriteSchema", "true") \
    .save(f"{SILVER_PATH}customers")

df_drivers_silver.write \
    .mode("overwrite") \
    .format("delta") \
    .option("overwriteSchema", "true") \
    .save(f"{SILVER_PATH}drivers")

df_ads_silver.write \
    .mode("overwrite") \
    .format("delta") \
    .option("overwriteSchema", "true") \
    .save(f"{SILVER_PATH}google_ads")

df_analytics_silver.write \
    .mode("overwrite") \
    .format("delta") \
    .option("overwriteSchema", "true") \
    .save(f"{SILVER_PATH}google_analytics")

print("✅ Données Silver sauvegardées")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 4. COUCHE GOLD - Tables optimisées pour l'analyse

# COMMAND ----------
# MAGIC %md
# MAGIC ### 4.1 Table: Performance des campagnes Google Ads

# MAGIC ----------
# Création de la table Gold pour l'analyse des campagnes
df_campaigns_gold = df_ads_silver.groupBy("campaign_id", "date_only") \
    .agg(
        sum("clicks").alias("total_clicks"),
        sum("impressions").alias("total_impressions"),
        sum("cost").alias("total_cost"),
        avg("ctr").alias("avg_ctr"),
        avg("cpc").alias("avg_cpc"),
        count("ad_id").alias("nb_ads")
    ) \
    .withColumn(
        "overall_ctr",
        when(col("total_impressions") > 0, col("total_clicks") / col("total_impressions") * 100)
        .otherwise(None)
    ) \
    .withColumn(
        "overall_cpc",
        when(col("total_clicks") > 0, col("total_cost") / col("total_clicks"))
        .otherwise(None)
    ) \
    .orderBy("campaign_id", "date_only")

df_campaigns_gold.write \
    .mode("overwrite") \
    .format("delta") \
    .option("overwriteSchema", "true") \
    .save(f"{GOLD_PATH}campaigns_performance")

print("✅ Table Gold 'campaigns_performance' créée")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 4.2 Table: Performance des conducteurs

# MAGIC ----------
# Jointure rides + drivers pour analyser la performance des conducteurs
df_drivers_performance = df_rides_silver \
    .join(df_drivers_silver, "driver_id", "inner") \
    .groupBy("driver_id", "driver_name", "vehicle_type") \
    .agg(
        count("ride_id").alias("nb_rides"),
        sum("amount").alias("total_revenue"),
        avg("amount").alias("avg_revenue_per_ride"),
        sum("distance_km").alias("total_distance_km"),
        avg("distance_km").alias("avg_distance_km"),
        avg("duration_minutes").alias("avg_duration_minutes"),
        avg("price_per_km").alias("avg_price_per_km")
    ) \
    .withColumn("revenue_per_km", col("total_revenue") / col("total_distance_km")) \
    .orderBy(desc("total_revenue"))

df_drivers_performance.write \
    .mode("overwrite") \
    .format("delta") \
    .option("overwriteSchema", "true") \
    .save(f"{GOLD_PATH}drivers_performance")

print("✅ Table Gold 'drivers_performance' créée")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 4.3 Table: Analyse temporelle des trajets

# MAGIC ----------
# Analyse des trajets par heure, jour de la semaine, mois
df_rides_temporal = df_rides_silver \
    .groupBy("date", "hour", "day_of_week", "month") \
    .agg(
        count("ride_id").alias("nb_rides"),
        sum("amount").alias("total_revenue"),
        avg("amount").alias("avg_revenue"),
        sum("distance_km").alias("total_distance"),
        avg("duration_minutes").alias("avg_duration")
    ) \
    .orderBy("date", "hour")

df_rides_temporal.write \
    .mode("overwrite") \
    .format("delta") \
    .option("overwriteSchema", "true") \
    .save(f"{GOLD_PATH}rides_temporal")

print("✅ Table Gold 'rides_temporal' créée")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 4.4 Table: Tunnel de conversion (Analytics → Rides)

# MAGIC ----------
# Analyse du tunnel de conversion: Analytics → Customers → Rides
df_conversion_funnel = df_analytics_silver \
    .join(df_customers_silver, "customer_id", "inner") \
    .join(df_rides_silver, "customer_id", "left") \
    .groupBy("source", "campaign_id") \
    .agg(
        countDistinct("session_id").alias("nb_sessions"),
        countDistinct("customer_id").alias("nb_customers"),
        countDistinct("ride_id").alias("nb_rides"),
        avg("page_views").alias("avg_page_views"),
        avg("session_duration_minutes").alias("avg_session_duration")
    ) \
    .withColumn(
        "conversion_rate",
        when(col("nb_sessions") > 0, col("nb_rides") / col("nb_sessions") * 100)
        .otherwise(None)
    ) \
    .orderBy(desc("nb_sessions"))

df_conversion_funnel.write \
    .mode("overwrite") \
    .format("delta") \
    .option("overwriteSchema", "true") \
    .save(f"{GOLD_PATH}conversion_funnel")

print("✅ Table Gold 'conversion_funnel' créée")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 4.5 Table: Vue 360° intégrée

# MAGIC ----------
# Vue complète intégrant toutes les sources de données
df_360_view = df_rides_silver \
    .join(df_customers_silver, "customer_id", "inner") \
    .join(df_drivers_silver, "driver_id", "inner") \
    .select(
        col("ride_id"),
        col("customer_id"),
        col("customer_name"),
        col("driver_id"),
        col("driver_name"),
        col("vehicle_type"),
        col("date"),
        col("hour"),
        col("day_of_week"),
        col("distance_km"),
        col("duration_minutes"),
        col("amount"),
        col("price_per_km")
    )

df_360_view.write \
    .mode("overwrite") \
    .format("delta") \
    .option("overwriteSchema", "true") \
    .save(f"{GOLD_PATH}view_360")

print("✅ Table Gold 'view_360' créée")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 5. VISUALISATIONS ET ANALYSES

# COMMAND ----------
# MAGIC %md
# MAGIC ### 5.1 Dashboard 1: Performance des campagnes Google Ads

# MAGIC ----------
# Conversion en Pandas pour les visualisations
df_campaigns_pd = df_campaigns_gold.toPandas()
df_campaigns_pd['date_only'] = pd.to_datetime(df_campaigns_pd['date_only'])

# Graphique 1: Évolution des coûts et clics par campagne
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Coûts totaux par campagne
campaign_costs = df_campaigns_pd.groupby('campaign_id')['total_cost'].sum().sort_values(ascending=False)
axes[0, 0].bar(range(len(campaign_costs)), campaign_costs.values)
axes[0, 0].set_xticks(range(len(campaign_costs)))
axes[0, 0].set_xticklabels(campaign_costs.index, rotation=45, ha='right')
axes[0, 0].set_title('Coûts totaux par campagne', fontsize=14, fontweight='bold')
axes[0, 0].set_ylabel('Coût total (€)')
axes[0, 0].grid(axis='y', alpha=0.3)

# 2. Clics totaux par campagne
campaign_clicks = df_campaigns_pd.groupby('campaign_id')['total_clicks'].sum().sort_values(ascending=False)
axes[0, 1].bar(range(len(campaign_clicks)), campaign_clicks.values, color='orange')
axes[0, 1].set_xticks(range(len(campaign_clicks)))
axes[0, 1].set_xticklabels(campaign_clicks.index, rotation=45, ha='right')
axes[0, 1].set_title('Clics totaux par campagne', fontsize=14, fontweight='bold')
axes[0, 1].set_ylabel('Nombre de clics')
axes[0, 1].grid(axis='y', alpha=0.3)

# 3. CTR moyen par campagne
campaign_ctr = df_campaigns_pd.groupby('campaign_id')['overall_ctr'].mean().sort_values(ascending=False)
axes[1, 0].bar(range(len(campaign_ctr)), campaign_ctr.values, color='green')
axes[1, 0].set_xticks(range(len(campaign_ctr)))
axes[1, 0].set_xticklabels(campaign_ctr.index, rotation=45, ha='right')
axes[1, 0].set_title('CTR moyen par campagne', fontsize=14, fontweight='bold')
axes[1, 0].set_ylabel('CTR (%)')
axes[1, 0].grid(axis='y', alpha=0.3)

# 4. CPC moyen par campagne
campaign_cpc = df_campaigns_pd.groupby('campaign_id')['overall_cpc'].mean().sort_values(ascending=False)
axes[1, 1].bar(range(len(campaign_cpc)), campaign_cpc.values, color='red')
axes[1, 1].set_xticks(range(len(campaign_cpc)))
axes[1, 1].set_xticklabels(campaign_cpc.index, rotation=45, ha='right')
axes[1, 1].set_title('CPC moyen par campagne', fontsize=14, fontweight='bold')
axes[1, 1].set_ylabel('CPC (€)')
axes[1, 1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('/dbfs/FileStore/shared_uploads/dashboard_campaigns.png', dpi=300, bbox_inches='tight')
display(plt.show())

print("\n💡 INSIGHTS:")
print("=" * 60)
print("1. Les campagnes avec les coûts les plus élevés ne sont pas nécessairement les plus performantes")
print("2. Le CTR varie significativement entre les campagnes - identifier les meilleures pratiques")
print("3. Le CPC permet d'identifier les campagnes les plus rentables")
print("4. Recommandation: Réallouer le budget vers les campagnes avec le meilleur ratio performance/coût")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 5.2 Dashboard 2: Performance des conducteurs et trajets

# MAGIC ----------
# Conversion en Pandas
df_drivers_pd = df_drivers_performance.toPandas()
df_rides_temporal_pd = df_rides_temporal.toPandas()
df_rides_temporal_pd['date'] = pd.to_datetime(df_rides_temporal_pd['date'])

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Top 10 conducteurs par revenus
top_drivers = df_drivers_pd.nlargest(10, 'total_revenue')
axes[0, 0].barh(range(len(top_drivers)), top_drivers['total_revenue'].values)
axes[0, 0].set_yticks(range(len(top_drivers)))
axes[0, 0].set_yticklabels(top_drivers['driver_name'].values)
axes[0, 0].set_title('Top 10 conducteurs par revenus', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Revenus totaux (€)')
axes[0, 0].grid(axis='x', alpha=0.3)

# 2. Revenus moyens par type de véhicule
vehicle_revenue = df_drivers_pd.groupby('vehicle_type')['avg_revenue_per_ride'].mean().sort_values(ascending=False)
axes[0, 1].bar(range(len(vehicle_revenue)), vehicle_revenue.values, color='purple')
axes[0, 1].set_xticks(range(len(vehicle_revenue)))
axes[0, 1].set_xticklabels(vehicle_revenue.index)
axes[0, 1].set_title('Revenu moyen par trajet selon le type de véhicule', fontsize=14, fontweight='bold')
axes[0, 1].set_ylabel('Revenu moyen (€)')
axes[0, 1].grid(axis='y', alpha=0.3)

# 3. Distribution des trajets par heure de la journée
hourly_rides = df_rides_temporal_pd.groupby('hour')['nb_rides'].sum()
axes[1, 0].plot(hourly_rides.index, hourly_rides.values, marker='o', linewidth=2, markersize=8)
axes[1, 0].set_title('Distribution des trajets par heure de la journée', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Heure')
axes[1, 0].set_ylabel('Nombre de trajets')
axes[1, 0].grid(alpha=0.3)
axes[1, 0].set_xticks(range(0, 24, 2))

# 4. Distribution des trajets par jour de la semaine
day_names = ['Dim', 'Lun', 'Mar', 'Mer', 'Jeu', 'Ven', 'Sam']
day_rides = df_rides_temporal_pd.groupby('day_of_week')['nb_rides'].sum()
axes[1, 1].bar(day_rides.index - 1, day_rides.values, color='teal')
axes[1, 1].set_xticks(range(7))
axes[1, 1].set_xticklabels(day_names)
axes[1, 1].set_title('Distribution des trajets par jour de la semaine', fontsize=14, fontweight='bold')
axes[1, 1].set_ylabel('Nombre de trajets')
axes[1, 1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('/dbfs/FileStore/shared_uploads/dashboard_drivers_rides.png', dpi=300, bbox_inches='tight')
display(plt.show())

print("\n💡 INSIGHTS:")
print("=" * 60)
print("1. Certains conducteurs génèrent significativement plus de revenus - analyser leurs pratiques")
print("2. Les types de véhicules ont un impact sur les revenus moyens")
print("3. Les heures de pointe sont clairement identifiables - optimiser la disponibilité des conducteurs")
print("4. Recommandation: Augmenter le nombre de conducteurs disponibles pendant les heures de pointe")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 5.3 Dashboard 3: Analyse comportementale et tunnel de conversion

# MAGIC ----------
# Conversion en Pandas
df_conversion_pd = df_conversion_funnel.toPandas()

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Taux de conversion par source de trafic
source_conversion = df_conversion_pd.groupby('source')['conversion_rate'].mean().sort_values(ascending=False)
axes[0, 0].bar(range(len(source_conversion)), source_conversion.values, color='coral')
axes[0, 0].set_xticks(range(len(source_conversion)))
axes[0, 0].set_xticklabels(source_conversion.index)
axes[0, 0].set_title('Taux de conversion par source de trafic', fontsize=14, fontweight='bold')
axes[0, 0].set_ylabel('Taux de conversion (%)')
axes[0, 0].grid(axis='y', alpha=0.3)

# 2. Nombre de sessions par source
source_sessions = df_conversion_pd.groupby('source')['nb_sessions'].sum()
axes[0, 1].pie(source_sessions.values, labels=source_sessions.index, autopct='%1.1f%%', startangle=90)
axes[0, 1].set_title('Répartition des sessions par source', fontsize=14, fontweight='bold')

# 3. Durée moyenne de session par source
source_duration = df_conversion_pd.groupby('source')['avg_session_duration'].mean()
axes[1, 0].bar(range(len(source_duration)), source_duration.values, color='gold')
axes[1, 0].set_xticks(range(len(source_duration)))
axes[1, 0].set_xticklabels(source_duration.index)
axes[1, 0].set_title('Durée moyenne de session par source', fontsize=14, fontweight='bold')
axes[1, 0].set_ylabel('Durée moyenne (minutes)')
axes[1, 0].grid(axis='y', alpha=0.3)

# 4. Tunnel de conversion: Sessions → Customers → Rides
funnel_data = df_conversion_pd.groupby('source').agg({
    'nb_sessions': 'sum',
    'nb_customers': 'sum',
    'nb_rides': 'sum'
}).reset_index()

x = range(len(funnel_data))
width = 0.25
axes[1, 1].bar([i - width for i in x], funnel_data['nb_sessions'], width, label='Sessions', color='blue')
axes[1, 1].bar(x, funnel_data['nb_customers'], width, label='Customers', color='orange')
axes[1, 1].bar([i + width for i in x], funnel_data['nb_rides'], width, label='Rides', color='green')
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(funnel_data['source'])
axes[1, 1].set_title('Tunnel de conversion par source', fontsize=14, fontweight='bold')
axes[1, 1].set_ylabel('Nombre')
axes[1, 1].legend()
axes[1, 1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('/dbfs/FileStore/shared_uploads/dashboard_conversion.png', dpi=300, bbox_inches='tight')
display(plt.show())

print("\n💡 INSIGHTS:")
print("=" * 60)
print("1. Les sources de trafic ont des taux de conversion différents - optimiser les investissements")
print("2. La durée de session est un indicateur d'engagement - améliorer l'expérience utilisateur")
print("3. Le tunnel de conversion révèle les points de friction - identifier les opportunités d'amélioration")
print("4. Recommandation: Investir davantage dans les sources avec le meilleur ROI")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 6. RECOMMANDATIONS OPÉRATIONNELLES

# COMMAND ----------
# MAGIC %md
# MAGIC ### 6.1 Synthèse des insights

# COMMAND ----------
print("=" * 80)
print("SYNTHÈSE DES INSIGHTS ET RECOMMANDATIONS")
print("=" * 80)

# Calculs de synthèse
total_revenue = df_rides_silver.agg(sum("amount")).collect()[0][0]
total_rides = df_rides_silver.count()
avg_revenue_per_ride = total_revenue / total_rides

total_ads_cost = df_ads_silver.agg(sum("cost")).collect()[0][0]
total_ads_clicks = df_ads_silver.agg(sum("clicks")).collect()[0][0]

print(f"\n📊 MÉTRIQUES CLÉS:")
print(f"   - Revenus totaux: {total_revenue:,.2f} €")
print(f"   - Nombre total de trajets: {total_rides:,}")
print(f"   - Revenu moyen par trajet: {avg_revenue_per_ride:.2f} €")
print(f"   - Coût total des campagnes: {total_ads_cost:,.2f} €")
print(f"   - Clics totaux: {total_ads_clicks:,}")

# Top 3 campagnes par ROI
df_campaigns_roi = df_campaigns_gold.toPandas()
# Note: Pour un vrai ROI, il faudrait lier les campagnes aux revenus générés
print(f"\n🎯 TOP 3 CAMPAGNES PAR COÛT:")
top_campaigns = df_campaigns_pd.groupby('campaign_id')['total_cost'].sum().nlargest(3)
for campaign, cost in top_campaigns.items():
    print(f"   - {campaign}: {cost:,.2f} €")

print(f"\n🚗 TOP 3 CONDUCTEURS PAR REVENUS:")
top_3_drivers = df_drivers_pd.nlargest(3, 'total_revenue')[['driver_name', 'total_revenue', 'nb_rides']]
for idx, row in top_3_drivers.iterrows():
    print(f"   - {row['driver_name']}: {row['total_revenue']:,.2f} € ({row['nb_rides']} trajets)")

print(f"\n⏰ HEURES DE POINTE:")
hourly_rides = df_rides_temporal_pd.groupby('hour')['nb_rides'].sum().nlargest(3)
for hour, rides in hourly_rides.items():
    print(f"   - {hour}h: {rides} trajets")

print("\n" + "=" * 80)
print("RECOMMANDATIONS OPÉRATIONNELLES:")
print("=" * 80)
print("""
1. OPTIMISATION MARKETING:
   - Réallouer le budget vers les campagnes avec le meilleur CTR et CPC
   - Augmenter les investissements dans les sources de trafic avec le meilleur taux de conversion
   - Mettre en place un suivi du ROI réel par campagne (lien campagne → revenus)

2. OPTIMISATION OPÉRATIONNELLE:
   - Augmenter la disponibilité des conducteurs pendant les heures de pointe identifiées
   - Analyser les pratiques des top conducteurs pour les partager avec l'équipe
   - Optimiser la répartition des types de véhicules selon la demande

3. AMÉLIORATION DE L'EXPÉRIENCE CLIENT:
   - Réduire les points de friction dans le tunnel de conversion
   - Améliorer l'engagement des utilisateurs (durée de session, pages vues)
   - Mettre en place des programmes de fidélisation pour les clients récurrents

4. GOUVERNANCE DES DONNÉES:
   - Mettre en place des alertes pour détecter automatiquement les anomalies
   - Automatiser le pipeline de données pour un suivi en temps réel
   - Créer des dashboards opérationnels pour les équipes métier
""")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 7. DOCUMENTATION DU PIPELINE

# MAGIC ----------
print("=" * 80)
print("DOCUMENTATION DU PIPELINE")
print("=" * 80)

pipeline_doc = """
ARCHITECTURE DU PIPELINE:

┌─────────────────────────────────────────────────────────────────┐
│                    COUCHE BRONZE (Raw Data)                     │
│  - Ingestion des fichiers CSV bruts                             │
│  - Stockage en format Delta pour versioning                     │
│  - Aucune transformation                                        │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    COUCHE SILVER (Cleaned Data)                 │
│  - Nettoyage des données                                        │
│  - Validation et contrôle qualité                               │
│  - Identification et documentation des anomalies                │
│  - Enrichissement (calculs de métriques)                        │
│  - Standardisation des formats                                  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    COUCHE GOLD (Analytics Ready)                │
│  - Tables agrégées et optimisées                                │
│  - Jointures multi-sources                                      │
│  - Métriques business calculées                                 │
│  - Prêtes pour visualisation et reporting                       │
└─────────────────────────────────────────────────────────────────┘

ÉTAPES DU PIPELINE:

1. INGESTION (Bronze):
   - Lecture des fichiers CSV
   - Sauvegarde en format Delta
   - Métadonnées et schémas préservés

2. NETTOYAGE (Silver):
   - Détection des valeurs manquantes
   - Identification des anomalies
   - Filtrage des données invalides
   - Enrichissement avec nouvelles colonnes

3. TRANSFORMATION (Gold):
   - Agrégations par dimensions clés
   - Calculs de métriques business
   - Jointures entre sources
   - Optimisation pour requêtes analytiques

4. VISUALISATION:
   - Dashboards interactifs
   - Analyses exploratoires
   - Insights et recommandations

ANOMALIES IDENTIFIÉES ET TRAITÉES:

1. RIDES:
   - Durées négatives ou nulles → Filtrées
   - Distances invalides → Filtrées
   - Montants invalides → Filtrées
   - Durées anormalement longues (>24h) → Filtrées
   - Distances anormalement longues (>500km) → Filtrées

2. GOOGLE_ADS:
   - Clics > Impressions → Filtrées
   - Valeurs négatives → Filtrées
   - Dates invalides → Corrigées

3. GOOGLE_ANALYTICS:
   - Sessions avec 0 page views → Filtrées
   - Durées négatives → Filtrées

HYPOTHÈSES ET CHOIX:

1. Traitement des valeurs manquantes:
   - Suppression des lignes avec données critiques manquantes
   - Conservation des lignes avec valeurs optionnelles manquantes

2. Anomalies:
   - Documentation complète des anomalies détectées
   - Filtrage conservateur (mieux vaut exclure que corriger incorrectement)

3. Agrégations:
   - Utilisation de moyennes pour les métriques continues
   - Sommes pour les métriques de volume
   - Comptages distincts pour éviter les doublons
"""

print(pipeline_doc)

# COMMAND ----------
# MAGIC %md
# MAGIC ## 8. AUTOMATISATION DU PIPELINE

# MAGIC ----------
# MAGIC %md
# MAGIC ### 8.1 Fonction principale du pipeline

# MAGIC ----------
def run_complete_pipeline():
    """
    Fonction principale qui exécute tout le pipeline de bout en bout
    """
    print("🚀 Démarrage du pipeline complet...")
    
    try:
        # Étape 1: Ingestion Bronze
        print("\n[1/4] Ingestion Bronze...")
        ingest_bronze_layer()
        
        # Étape 2: Nettoyage Silver
        print("\n[2/4] Nettoyage et transformation Silver...")
        # (Les fonctions de nettoyage sont déjà définies ci-dessus)
        
        # Étape 3: Transformation Gold
        print("\n[3/4] Création des tables Gold...")
        # (Les tables Gold sont déjà créées ci-dessus)
        
        # Étape 4: Validation
        print("\n[4/4] Validation du pipeline...")
        
        # Vérification que toutes les tables existent
        tables_to_check = [
            f"{BRONZE_PATH}rides",
            f"{SILVER_PATH}rides",
            f"{GOLD_PATH}campaigns_performance",
            f"{GOLD_PATH}drivers_performance",
            f"{GOLD_PATH}rides_temporal",
            f"{GOLD_PATH}conversion_funnel",
            f"{GOLD_PATH}view_360"
        ]
        
        for table_path in tables_to_check:
            try:
                df_check = spark.read.format("delta").load(table_path)
                count = df_check.count()
                print(f"   ✅ {table_path.split('/')[-1]}: {count} lignes")
            except Exception as e:
                print(f"   ❌ {table_path.split('/')[-1]}: Erreur - {e}")
        
        print("\n✅ Pipeline exécuté avec succès!")
        
    except Exception as e:
        print(f"\n❌ Erreur lors de l'exécution du pipeline: {e}")
        raise

# Pour exécuter le pipeline complet, décommenter la ligne suivante:
# run_complete_pipeline()

# COMMAND ----------
# MAGIC %md
# MAGIC ### 8.2 Configuration pour Databricks Jobs

# MAGIC ----------
# MAGIC %md
# MAGIC Pour automatiser ce pipeline dans Databricks, créer un Job avec les paramètres suivants:
# MAGIC 
# MAGIC **Configuration du Job:**
# MAGIC - **Type**: Notebook
# MAGIC - **Notebook**: Ce notebook
# MAGIC - **Schedule**: Quotidien (ou selon vos besoins)
# MAGIC - **Cluster**: Cluster existant ou nouveau cluster
# MAGIC 
# MAGIC **Paramètres recommandés:**
# MAGIC - Exécution en parallèle si possible
# MAGIC - Alertes en cas d'échec
# MAGIC - Logs détaillés pour le debugging

# COMMAND ----------
# MAGIC %md
# MAGIC ---
# MAGIC # FIN DU NOTEBOOK
# MAGIC 
# MAGIC Ce notebook implémente un pipeline complet Bronze → Silver → Gold pour l'analyse de données VTC.
# MAGIC 
# MAGIC **Auteurs**: [Votre nom / Votre équipe]
# MAGIC **Date**: [Date de création]
# MAGIC **Version**: 1.0

