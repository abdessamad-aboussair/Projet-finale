"""
VTC data pipeline - local version
Uses Pandas instead of Spark
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
import os
warnings.filterwarnings('ignore')

# Setup
BRONZE_DIR = "./bronze/"
SILVER_DIR = "./silver/"
GOLD_DIR = "./gold/"
DATA_DIR = "./"

# Create directories
for dir_path in [BRONZE_DIR, SILVER_DIR, GOLD_DIR]:
    os.makedirs(dir_path, exist_ok=True)

print("Configuration done")

# ============================================================================
# BRONZE LAYER - Raw data ingestion
# ============================================================================

def ingest_bronze_layer():
    """Load CSV files into bronze layer"""
    print("Starting Bronze ingestion...")
    
    try:
        df_rides = pd.read_csv(f"{DATA_DIR}rides.csv")
        df_rides.to_parquet(f"{BRONZE_DIR}rides.parquet", index=False)
        print(f"rides.csv loaded: {len(df_rides)} rows")
    except Exception as e:
        print(f"Error loading rides.csv: {e}")
        df_rides = None
    
    try:
        df_customers = pd.read_csv(f"{DATA_DIR}customers.csv")
        df_customers.to_parquet(f"{BRONZE_DIR}customers.parquet", index=False)
        print(f"customers.csv loaded: {len(df_customers)} rows")
    except Exception as e:
        print(f"Error loading customers.csv: {e}")
        df_customers = None
    
    try:
        df_drivers = pd.read_csv(f"{DATA_DIR}drivers.csv")
        df_drivers.to_parquet(f"{BRONZE_DIR}drivers.parquet", index=False)
        print(f"drivers.csv loaded: {len(df_drivers)} rows")
    except Exception as e:
        print(f"Error loading drivers.csv: {e}")
        df_drivers = None
    
    try:
        df_ads = pd.read_csv(f"{DATA_DIR}google_ads.csv")
        df_ads.to_parquet(f"{BRONZE_DIR}google_ads.parquet", index=False)
        print(f"google_ads.csv loaded: {len(df_ads)} rows")
    except Exception as e:
        print(f"Error loading google_ads.csv: {e}")
        df_ads = None
    
    try:
        df_analytics = pd.read_csv(f"{DATA_DIR}google_analytics.csv")
        df_analytics.to_parquet(f"{BRONZE_DIR}google_analytics.parquet", index=False)
        print(f"google_analytics.csv loaded: {len(df_analytics)} rows")
    except Exception as e:
        print(f"Error loading google_analytics.csv: {e}")
        df_analytics = None
    
    print("Bronze ingestion complete")
    return df_rides, df_customers, df_drivers, df_ads, df_analytics

# ============================================================================
# SILVER LAYER - Data cleaning
# ============================================================================

def clean_rides_data(df):
    """Clean rides data"""
    print("Cleaning rides data...")
    
    # Convert dates
    df['start_time'] = pd.to_datetime(df['start_time'])
    df['end_time'] = pd.to_datetime(df['end_time'])
    
    # Calculate duration
    df['duration_minutes'] = (df['end_time'] - df['start_time']).dt.total_seconds() / 60
    
    # Extract time info
    df['date'] = df['start_time'].dt.date
    df['hour'] = df['start_time'].dt.hour
    df['day_of_week'] = df['start_time'].dt.dayofweek + 1
    df['month'] = df['start_time'].dt.month
    
    # Price per km
    df['price_per_km'] = df['amount'] / df['distance_km']
    df['price_per_km'] = df['price_per_km'].replace([np.inf, -np.inf], np.nan)
    
    # Check for anomalies
    df['has_negative_duration'] = df['duration_minutes'] <= 0
    df['has_invalid_distance'] = df['distance_km'] <= 0
    df['has_invalid_amount'] = df['amount'] <= 0
    df['has_abnormal_duration'] = df['duration_minutes'] > 1440
    df['has_abnormal_distance'] = df['distance_km'] > 500
    
    # Filter valid data
    df_valid = df[
        (df['duration_minutes'] > 0) &
        (df['distance_km'] > 0) &
        (df['amount'] > 0) &
        (df['duration_minutes'] <= 1440) &
        (df['distance_km'] <= 500)
    ].copy()
    
    total = len(df)
    valid = len(df_valid)
    anomalies = total - valid
    
    print(f"Cleaning done:")
    print(f"   Total: {total} rows")
    print(f"   Valid: {valid} rows")
    print(f"   Anomalies: {anomalies} rows ({anomalies/total*100:.2f}%)")
    
    return df_valid, df

def clean_customers_data(df):
    """Clean customers data"""
    print("Cleaning customers data...")
    
    # Check email format
    email_pattern = r'^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}$'
    df['has_valid_email'] = df['email'].str.match(email_pattern, na=False)
    
    # Remove duplicates
    df_cleaned = df.drop_duplicates(subset=['customer_id'])
    
    print(f"Customers cleaned: {len(df_cleaned)} rows")
    return df_cleaned

def clean_drivers_data(df):
    """Clean drivers data"""
    print("Cleaning drivers data...")
    
    valid_vehicle_types = ["SUV", "Van", "Electric", "Sedan"]
    df['has_valid_vehicle_type'] = df['vehicle_type'].isin(valid_vehicle_types)
    
    df_cleaned = df.drop_duplicates(subset=['driver_id'])
    
    print(f"Drivers cleaned: {len(df_cleaned)} rows")
    return df_cleaned

def clean_ads_data(df):
    """Clean Google Ads data"""
    print("Cleaning Google Ads data...")
    
    df['date'] = pd.to_datetime(df['date'])
    df['date_only'] = df['date'].dt.date
    
    # Calculate CTR and CPC
    df['ctr'] = (df['clicks'] / df['impressions'] * 100).replace([np.inf, -np.inf], np.nan)
    df['cpc'] = (df['cost'] / df['clicks']).replace([np.inf, -np.inf], np.nan)
    
    # Filter valid data
    df_valid = df[
        (df['clicks'] >= 0) &
        (df['impressions'] >= 0) &
        (df['cost'] >= 0) &
        (df['impressions'] >= df['clicks'])
    ].copy()
    
    print(f"Google Ads cleaned: {len(df_valid)} rows")
    return df_valid, df

def clean_analytics_data(df):
    """Clean Google Analytics data"""
    print("Cleaning Google Analytics data...")
    
    valid_sources = ["Google Ads", "Organic", "Referral"]
    df['has_valid_source'] = df['source'].isin(valid_sources)
    
    df['session_duration_minutes'] = df['session_duration_sec'] / 60
    
    df_valid = df[
        (df['page_views'] > 0) &
        (df['session_duration_sec'] >= 0)
    ].copy()
    
    print(f"Google Analytics cleaned: {len(df_valid)} rows")
    return df_valid, df

# ============================================================================
# GOLD LAYER - Optimized tables
# ============================================================================

def create_gold_tables(df_rides, df_customers, df_drivers, df_ads, df_analytics):
    """Create Gold layer tables"""
    print("\nCreating Gold tables...")
    
    # Campaign performance
    df_campaigns = df_ads.groupby(['campaign_id', 'date_only']).agg({
        'clicks': 'sum',
        'impressions': 'sum',
        'cost': 'sum',
        'ctr': 'mean',
        'cpc': 'mean',
        'ad_id': 'count'
    }).reset_index()
    df_campaigns.columns = ['campaign_id', 'date_only', 'total_clicks', 'total_impressions', 
                           'total_cost', 'avg_ctr', 'avg_cpc', 'nb_ads']
    df_campaigns['overall_ctr'] = (df_campaigns['total_clicks'] / df_campaigns['total_impressions'] * 100).replace([np.inf, -np.inf], np.nan)
    df_campaigns['overall_cpc'] = (df_campaigns['total_cost'] / df_campaigns['total_clicks']).replace([np.inf, -np.inf], np.nan)
    df_campaigns.to_parquet(f"{GOLD_DIR}campaigns_performance.parquet", index=False)
    print("Table 'campaigns_performance' created")
    
    # Drivers performance
    df_drivers_perf = df_rides.merge(df_drivers, on='driver_id', how='inner')
    df_drivers_perf = df_drivers_perf.groupby(['driver_id', 'driver_name', 'vehicle_type']).agg({
        'ride_id': 'count',
        'amount': ['sum', 'mean'],
        'distance_km': ['sum', 'mean'],
        'duration_minutes': 'mean',
        'price_per_km': 'mean'
    }).reset_index()
    df_drivers_perf.columns = ['driver_id', 'driver_name', 'vehicle_type', 'nb_rides',
                              'total_revenue', 'avg_revenue_per_ride', 'total_distance_km',
                              'avg_distance_km', 'avg_duration_minutes', 'avg_price_per_km']
    df_drivers_perf['revenue_per_km'] = df_drivers_perf['total_revenue'] / df_drivers_perf['total_distance_km']
    df_drivers_perf = df_drivers_perf.sort_values('total_revenue', ascending=False)
    df_drivers_perf.to_parquet(f"{GOLD_DIR}drivers_performance.parquet", index=False)
    print("Table 'drivers_performance' created")
    
    # Temporal analysis
    df_temporal = df_rides.groupby(['date', 'hour', 'day_of_week', 'month']).agg({
        'ride_id': 'count',
        'amount': ['sum', 'mean'],
        'distance_km': 'sum',
        'duration_minutes': 'mean'
    }).reset_index()
    df_temporal.columns = ['date', 'hour', 'day_of_week', 'month', 'nb_rides',
                          'total_revenue', 'avg_revenue', 'total_distance', 'avg_duration']
    df_temporal.to_parquet(f"{GOLD_DIR}rides_temporal.parquet", index=False)
    print("Table 'rides_temporal' created")
    
    # Conversion funnel
    df_conversion = df_analytics.merge(df_customers, on='customer_id', how='inner')
    df_conversion = df_conversion.merge(df_rides[['customer_id', 'ride_id']], on='customer_id', how='left')
    df_conversion = df_conversion.groupby(['source', 'campaign_id']).agg({
        'session_id': 'nunique',
        'customer_id': 'nunique',
        'ride_id': 'nunique',
        'page_views': 'mean',
        'session_duration_minutes': 'mean'
    }).reset_index()
    df_conversion.columns = ['source', 'campaign_id', 'nb_sessions', 'nb_customers',
                            'nb_rides', 'avg_page_views', 'avg_session_duration']
    df_conversion['conversion_rate'] = (df_conversion['nb_rides'] / df_conversion['nb_sessions'] * 100).replace([np.inf, -np.inf], np.nan)
    df_conversion.to_parquet(f"{GOLD_DIR}conversion_funnel.parquet", index=False)
    print("Table 'conversion_funnel' created")
    
    # 360 view
    df_360 = df_rides.merge(df_customers, on='customer_id', how='inner')
    df_360 = df_360.merge(df_drivers, on='driver_id', how='inner')
    df_360 = df_360[['ride_id', 'customer_id', 'customer_name', 'driver_id', 'driver_name',
                    'vehicle_type', 'date', 'hour', 'day_of_week', 'distance_km',
                    'duration_minutes', 'amount', 'price_per_km']]
    df_360.to_parquet(f"{GOLD_DIR}view_360.parquet", index=False)
    print("Table 'view_360' created")
    
    return df_campaigns, df_drivers_perf, df_temporal, df_conversion, df_360

# ============================================================================
# VISUALIZATIONS
# ============================================================================

def create_visualizations(df_campaigns, df_drivers_perf, df_temporal, df_conversion):
    """Create visualizations"""
    print("\nCreating visualizations...")
    
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")
    
    # Dashboard 1: Campaign performance
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    campaign_costs = df_campaigns.groupby('campaign_id')['total_cost'].sum().sort_values(ascending=False)
    axes[0, 0].bar(range(len(campaign_costs)), campaign_costs.values)
    axes[0, 0].set_xticks(range(len(campaign_costs)))
    axes[0, 0].set_xticklabels(campaign_costs.index, rotation=45, ha='right')
    axes[0, 0].set_title('Coûts totaux par campagne', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('Coût total (€)')
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    campaign_clicks = df_campaigns.groupby('campaign_id')['total_clicks'].sum().sort_values(ascending=False)
    axes[0, 1].bar(range(len(campaign_clicks)), campaign_clicks.values, color='orange')
    axes[0, 1].set_xticks(range(len(campaign_clicks)))
    axes[0, 1].set_xticklabels(campaign_clicks.index, rotation=45, ha='right')
    axes[0, 1].set_title('Clics totaux par campagne', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylabel('Nombre de clics')
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    campaign_ctr = df_campaigns.groupby('campaign_id')['overall_ctr'].mean().sort_values(ascending=False)
    axes[1, 0].bar(range(len(campaign_ctr)), campaign_ctr.values, color='green')
    axes[1, 0].set_xticks(range(len(campaign_ctr)))
    axes[1, 0].set_xticklabels(campaign_ctr.index, rotation=45, ha='right')
    axes[1, 0].set_title('CTR moyen par campagne', fontsize=14, fontweight='bold')
    axes[1, 0].set_ylabel('CTR (%)')
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    campaign_cpc = df_campaigns.groupby('campaign_id')['overall_cpc'].mean().sort_values(ascending=False)
    axes[1, 1].bar(range(len(campaign_cpc)), campaign_cpc.values, color='red')
    axes[1, 1].set_xticks(range(len(campaign_cpc)))
    axes[1, 1].set_xticklabels(campaign_cpc.index, rotation=45, ha='right')
    axes[1, 1].set_title('CPC moyen par campagne', fontsize=14, fontweight='bold')
    axes[1, 1].set_ylabel('CPC (€)')
    axes[1, 1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('dashboard_campaigns.png', dpi=300, bbox_inches='tight')
    print("Dashboard 1 saved: dashboard_campaigns.png")
    plt.close()
    
    # Dashboard 2: Drivers performance
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    top_drivers = df_drivers_perf.nlargest(10, 'total_revenue')
    axes[0, 0].barh(range(len(top_drivers)), top_drivers['total_revenue'].values)
    axes[0, 0].set_yticks(range(len(top_drivers)))
    axes[0, 0].set_yticklabels(top_drivers['driver_name'].values)
    axes[0, 0].set_title('Top 10 conducteurs par revenus', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Revenus totaux (€)')
    axes[0, 0].grid(axis='x', alpha=0.3)
    
    vehicle_revenue = df_drivers_perf.groupby('vehicle_type')['avg_revenue_per_ride'].mean().sort_values(ascending=False)
    axes[0, 1].bar(range(len(vehicle_revenue)), vehicle_revenue.values, color='purple')
    axes[0, 1].set_xticks(range(len(vehicle_revenue)))
    axes[0, 1].set_xticklabels(vehicle_revenue.index)
    axes[0, 1].set_title('Revenu moyen par trajet selon le type de véhicule', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylabel('Revenu moyen (€)')
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    hourly_rides = df_temporal.groupby('hour')['nb_rides'].sum()
    axes[1, 0].plot(hourly_rides.index, hourly_rides.values, marker='o', linewidth=2, markersize=8)
    axes[1, 0].set_title('Distribution des trajets par heure de la journée', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Heure')
    axes[1, 0].set_ylabel('Nombre de trajets')
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].set_xticks(range(0, 24, 2))
    
    day_names = ['Dim', 'Lun', 'Mar', 'Mer', 'Jeu', 'Ven', 'Sam']
    day_rides = df_temporal.groupby('day_of_week')['nb_rides'].sum()
    axes[1, 1].bar(day_rides.index - 1, day_rides.values, color='teal')
    axes[1, 1].set_xticks(range(7))
    axes[1, 1].set_xticklabels(day_names)
    axes[1, 1].set_title('Distribution des trajets par jour de la semaine', fontsize=14, fontweight='bold')
    axes[1, 1].set_ylabel('Nombre de trajets')
    axes[1, 1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('dashboard_drivers_rides.png', dpi=300, bbox_inches='tight')
    print("Dashboard 2 saved: dashboard_drivers_rides.png")
    plt.close()
    
    # Dashboard 3: Conversion funnel
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    source_conversion = df_conversion.groupby('source')['conversion_rate'].mean().sort_values(ascending=False)
    axes[0, 0].bar(range(len(source_conversion)), source_conversion.values, color='coral')
    axes[0, 0].set_xticks(range(len(source_conversion)))
    axes[0, 0].set_xticklabels(source_conversion.index)
    axes[0, 0].set_title('Taux de conversion par source de trafic', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('Taux de conversion (%)')
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    source_sessions = df_conversion.groupby('source')['nb_sessions'].sum()
    axes[0, 1].pie(source_sessions.values, labels=source_sessions.index, autopct='%1.1f%%', startangle=90)
    axes[0, 1].set_title('Répartition des sessions par source', fontsize=14, fontweight='bold')
    
    source_duration = df_conversion.groupby('source')['avg_session_duration'].mean()
    axes[1, 0].bar(range(len(source_duration)), source_duration.values, color='gold')
    axes[1, 0].set_xticks(range(len(source_duration)))
    axes[1, 0].set_xticklabels(source_duration.index)
    axes[1, 0].set_title('Durée moyenne de session par source', fontsize=14, fontweight='bold')
    axes[1, 0].set_ylabel('Durée moyenne (minutes)')
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    funnel_data = df_conversion.groupby('source').agg({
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
    plt.savefig('dashboard_conversion.png', dpi=300, bbox_inches='tight')
    print("Dashboard 3 saved: dashboard_conversion.png")
    plt.close()

# ============================================================================
# MAIN FUNCTION
# ============================================================================

def run_complete_pipeline():
    """Run complete pipeline"""
    print("=" * 80)
    print("VTC DATA PIPELINE - BRONZE → SILVER → GOLD")
    print("=" * 80)
    
    # Step 1: Bronze ingestion
    print("\n[1/4] Bronze ingestion...")
    df_rides, df_customers, df_drivers, df_ads, df_analytics = ingest_bronze_layer()
    
    if df_rides is None or df_customers is None or df_drivers is None or df_ads is None or df_analytics is None:
        print("Error during ingestion. Check that all CSV files are present.")
        return
    
    # Step 2: Silver cleaning
    print("\n[2/4] Silver cleaning and transformation...")
    df_rides_silver, _ = clean_rides_data(df_rides)
    df_customers_silver = clean_customers_data(df_customers)
    df_drivers_silver = clean_drivers_data(df_drivers)
    df_ads_silver, _ = clean_ads_data(df_ads)
    df_analytics_silver, _ = clean_analytics_data(df_analytics)
    
    # Save Silver
    df_rides_silver.to_parquet(f"{SILVER_DIR}rides.parquet", index=False)
    df_customers_silver.to_parquet(f"{SILVER_DIR}customers.parquet", index=False)
    df_drivers_silver.to_parquet(f"{SILVER_DIR}drivers.parquet", index=False)
    df_ads_silver.to_parquet(f"{SILVER_DIR}google_ads.parquet", index=False)
    df_analytics_silver.to_parquet(f"{SILVER_DIR}google_analytics.parquet", index=False)
    print("Silver data saved")
    
    # Step 3: Gold transformation
    print("\n[3/4] Creating Gold tables...")
    df_campaigns, df_drivers_perf, df_temporal, df_conversion, df_360 = create_gold_tables(
        df_rides_silver, df_customers_silver, df_drivers_silver, df_ads_silver, df_analytics_silver
    )
    
    # Step 4: Visualizations
    print("\n[4/4] Creating visualizations...")
    create_visualizations(df_campaigns, df_drivers_perf, df_temporal, df_conversion)
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total revenue: {df_rides_silver['amount'].sum():,.2f} €")
    print(f"Total rides: {len(df_rides_silver):,}")
    print(f"Average revenue per ride: {df_rides_silver['amount'].mean():.2f} €")
    print(f"Total campaign costs: {df_ads_silver['cost'].sum():,.2f} €")
    print(f"Total clicks: {df_ads_silver['clicks'].sum():,}")
    
    print("\nPipeline executed successfully!")
    print("\nGenerated files:")
    print("   - dashboard_campaigns.png")
    print("   - dashboard_drivers_rides.png")
    print("   - dashboard_conversion.png")
    print("   - Gold tables in ./gold/ directory")

if __name__ == "__main__":
    run_complete_pipeline()
