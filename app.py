import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Configuration de la page
st.set_page_config(
    page_title="🚕 Uber ML Analytics Dashboard",
    page_icon="🚕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Fonction pour charger les données
@st.cache_data
def load_data():
    """Charge les données Uber depuis le CSV"""
    try:
        df = pd.read_csv("datauber.csv")
        return df
    except FileNotFoundError:
        st.error("❌ Fichier 'datauber.csv' non trouvé. Veuillez vous assurer qu'il est dans le même dossier.")
        return None

# Fonction pour nettoyer les données
@st.cache_data
def clean_data(df):
    """Nettoie les données selon le code du notebook"""
    df_copy = df.copy()
    
    # Traitement des valeurs manquantes
    df_copy["key"] = df_copy["key"].fillna(df_copy["pickup_datetime"])
    df_copy["pickup_datetime"] = df_copy["pickup_datetime"].fillna(df_copy["key"])
    df_copy = df_copy.drop(columns=["key"])
    
    mode_date = df_copy["pickup_datetime"].mode()[0]
    df_copy["pickup_datetime"] = df_copy["pickup_datetime"].fillna(mode_date)
    
    # Traitement des autres valeurs manquantes
    cols_median = ["Unnamed: 0", "fare_amount", "pickup_longitude", "pickup_latitude", 
                   "dropoff_longitude", "dropoff_latitude"]
    for col in cols_median:
        if col in df_copy.columns:
            median_val = df_copy[col].median()
            df_copy[col].fillna(median_val, inplace=True)
    
    cols_mode = ["passenger_count"]
    for col in cols_mode:
        if col in df_copy.columns:
            mode_val = df_copy[col].mode()[0]
            df_copy[col].fillna(mode_val, inplace=True)
    
    # Conversion des types
    df_copy["pickup_datetime"] = pd.to_datetime(df_copy["pickup_datetime"], errors="coerce", utc=True)
    df_copy["passenger_count"] = df_copy["passenger_count"].astype("int64")
    if "Unnamed: 0" in df_copy.columns:
        df_copy["Unnamed: 0"] = df_copy["Unnamed: 0"].astype("int64")
    
    # Renommage
    if "Unnamed: 0" in df_copy.columns:
        df_copy = df_copy.rename(columns={"Unnamed: 0": "drivers_id"})
    
    # Correction des coordonnées
    def fix_coordinates(df):
        df = df.copy()
        lat_swapped = (df['pickup_latitude'] < -50) | (df['dropoff_latitude'] < -50)
        lon_swapped = (df['pickup_longitude'] > 0) | (df['dropoff_longitude'] > 0)
        
        df['pickup_lat_fixed'] = np.where(lat_swapped, df['pickup_longitude'], df['pickup_latitude'])
        df['pickup_lon_fixed'] = np.where(lon_swapped, df['pickup_latitude'], df['pickup_longitude'])
        df['dropoff_lat_fixed'] = np.where(lat_swapped, df['dropoff_longitude'], df['dropoff_latitude'])
        df['dropoff_lon_fixed'] = np.where(lon_swapped, df['dropoff_latitude'], df['dropoff_longitude'])
        
        return df
    
    df_copy = fix_coordinates(df_copy)
    
    # Filtrage géographique NYC
    nyc_bounds = {'lat_min': 40.4, 'lat_max': 41.0, 'lon_min': -74.3, 'lon_max': -73.7}
    df_copy = df_copy[
        (df_copy['pickup_lat_fixed'].between(nyc_bounds['lat_min'], nyc_bounds['lat_max'])) &
        (df_copy['pickup_lon_fixed'].between(nyc_bounds['lon_min'], nyc_bounds['lon_max'])) &
        (df_copy['dropoff_lat_fixed'].between(nyc_bounds['lat_min'], nyc_bounds['lat_max'])) &
        (df_copy['dropoff_lon_fixed'].between(nyc_bounds['lon_min'], nyc_bounds['lon_max']))
    ]
    
    # Filtrage des passagers
    df_copy['passenger_count'] = df_copy['passenger_count'].clip(1, 6)
    
    # Feature engineering
    def haversine_vectorized(lon1, lat1, lon2, lat2):
        lon1, lat1, lon2, lat2 = map(np.radians, [lon1.values, lat1.values, lon2.values, lat2.values])
        dlon = lon2 - lon1
        dlat = lat2 - lat1
        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        r = 3956  # Earth radius in miles
        return c * r
    
    df_copy['trip_distance_miles'] = haversine_vectorized(
        df_copy['pickup_lon_fixed'], df_copy['pickup_lat_fixed'],
        df_copy['dropoff_lon_fixed'], df_copy['dropoff_lat_fixed']
    )
    
    # Features temporelles
    df_copy['pickup_datetime'] = pd.to_datetime(df_copy['pickup_datetime'], utc=True)
    df_copy['hour'] = df_copy['pickup_datetime'].dt.hour
    df_copy['day_of_week'] = df_copy['pickup_datetime'].dt.dayofweek
    df_copy['month'] = df_copy['pickup_datetime'].dt.month
    df_copy['year'] = df_copy['pickup_datetime'].dt.year
    df_copy['is_weekend'] = df_copy['day_of_week'].isin([5, 6]).astype(int)
    
    # Features business
    df_copy['fare_per_mile'] = df_copy['fare_amount'] / df_copy['trip_distance_miles'].replace(0, np.nan)
    df_copy['fare_per_passenger'] = df_copy['fare_amount'] / df_copy['passenger_count']
    
    # Suppression des trajets très courts
    df_copy = df_copy[df_copy['trip_distance_miles'] > 0.01]
    
    return df_copy

# Interface principale
def main():
    st.markdown('<h1 class="main-header">🚕 Uber ML Analytics Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("📊 Navigation")
    page = st.sidebar.selectbox(
        "Choisir une page:",
        ["🏠 Accueil", "📈 Business Understanding", "📊 Data Understanding", 
         "💰 BO1: Optimisation Tarifs", "🗺️ BO2: Segmentation Géographique", 
         "📈 BO3: Prévision Demande", "⏱️ BO4: Prédiction ETA"]
    )
    
    # Chargement des données
    with st.spinner("🔄 Chargement des données..."):
        df_raw = load_data()
        if df_raw is not None:
            df = clean_data(df_raw)
        else:
            st.stop()
    
    # Pages
    if page == "🏠 Accueil":
        show_homepage(df)
    elif page == "📈 Business Understanding":
        show_business_understanding()
    elif page == "📊 Data Understanding":
        show_data_understanding(df)
    elif page == "💰 BO1: Optimisation Tarifs":
        show_bo1_fare_optimization(df)
    elif page == "🗺️ BO2: Segmentation Géographique":
        show_bo2_geographic_segmentation(df)
    elif page == "📈 BO3: Prévision Demande":
        show_bo3_demand_forecasting(df)
    elif page == "⏱️ BO4: Prédiction ETA":
        show_bo4_eta_prediction(df)

def show_homepage(df):
    st.markdown("## 🎯 Vue d'ensemble du projet")
    
    # Métriques principales
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="📊 Total des courses",
            value=f"{len(df):,}",
            delta=f"{len(df) - len(df_raw):,} après nettoyage"
        )
    
    with col2:
        avg_fare = df['fare_amount'].mean()
        st.metric(
            label="💰 Tarif moyen",
            value=f"${avg_fare:.2f}",
            delta=f"${df['fare_amount'].std():.2f} écart-type"
        )
    
    with col3:
        avg_distance = df['trip_distance_miles'].mean()
        st.metric(
            label="📏 Distance moyenne",
            value=f"{avg_distance:.2f} miles",
            delta=f"{df['trip_distance_miles'].std():.2f} écart-type"
        )
    
    with col4:
        unique_drivers = df['drivers_id'].nunique() if 'drivers_id' in df.columns else "N/A"
        st.metric(
            label="👨‍💼 Chauffeurs uniques",
            value=f"{unique_drivers:,}",
            delta="Actifs"
        )
    
    # Graphiques de synthèse
    st.markdown("## 📈 Analyses principales")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 💰 Distribution des tarifs")
        fig = px.histogram(df, x='fare_amount', nbins=50, 
                          title="Distribution des tarifs de course")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📏 Distribution des distances")
        fig = px.histogram(df, x='trip_distance_miles', nbins=50,
                          title="Distribution des distances de trajet")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # Objectifs Business
    st.markdown("## 🎯 Objectifs Business (BO)")
    
    bo_col1, bo_col2 = st.columns(2)
    
    with bo_col1:
        st.markdown("""
        ### 💰 BO1 - Optimisation des tarifs
        - **Objectif**: Déterminer si les tarifs sont justes et optimaux
        - **Métrique**: RMSE < 3.5 USD
        - **Impact**: Maximiser les revenus
        """)
        
        st.markdown("""
        ### 🗺️ BO2 - Segmentation géographique
        - **Objectif**: Réduire le temps d'attente par zone
        - **Métrique**: Silhouette Score > 0.6
        - **Impact**: Améliorer satisfaction client
        """)
    
    with bo_col2:
        st.markdown("""
        ### 📈 BO3 - Prévision de la demande
        - **Objectif**: Prédire la demande à l'avance
        - **Métrique**: MAPE < 15%
        - **Impact**: Optimiser la flotte
        """)
        
        st.markdown("""
        ### ⏱️ BO4 - Prédiction ETA
        - **Objectif**: Estimation précise du temps d'arrivée
        - **Métrique**: MAE < 3 minutes
        - **Impact**: Améliorer expérience client
        """)

def show_business_understanding():
    st.markdown("# 📈 Business Understanding")
    
    st.markdown("""
    ## 🌍 Contexte métier
    
    ### 🚕 Présentation d'Uber
    - **Entreprise**: Uber Inc.
    - **Position**: Plus grande compagnie de taxi au monde
    - **Volume**: Des milliers de clients quotidiennement
    - **Défi principal**: Gestion efficace des données pour optimiser les opérations
    
    ### ⚠️ Problématiques business identifiées
    1. **💰 Tarification non-optimisée** → Perte de revenus potentiels
    2. **⏱️ Temps d'attente clients élevés** → Insatisfaction et perte de parts de marché
    3. **📈 Gestion réactive de la flotte** → Surcoûts opérationnels
    4. **🎯 Estimations ETA imprécises** → Expérience client dégradée
    """)
    
    st.markdown("""
    ## 🎯 Objectifs Business (BO)
    
    ### 💰 BO1 - Optimisation des tarifs
    - **Objectif**: Déterminer si les tarifs facturés sont justes et optimaux
    - **Type problème**: Régression supervisée
    - **Variable cible**: `fare_amount` (coût de la course en USD)
    - **Impact business**: Maximiser les revenus tout en restant compétitif
    
    ### 🗺️ BO2 - Réduction du temps d'attente
    - **Objectif**: Réduire le temps d'attente des clients en optimisant la répartition des chauffeurs
    - **Type problème**: Clustering géospatial + Analyse de patterns
    - **Impact business**: Amélioration satisfaction client et optimisation utilisation flotte
    
    ### 📈 BO3 - Prévision de la demande
    - **Objectif**: Prédire la demande de courses à l'avance pour optimiser la flotte
    - **Type problème**: Prévision de séries temporelles
    - **Impact business**: Optimisation de la flotte et réduction des coûts opérationnels
    
    ### ⏱️ BO4 - Prédiction ETA
    - **Objectif**: Donner aux clients et chauffeurs une estimation précise de l'heure d'arrivée
    - **Type problème**: Régression temporelle
    - **Impact business**: Amélioration expérience client et optimisation planification trajets
    """)
    
    st.markdown("""
    ## ✅ Critères de succès
    
    | BO | Métrique Principale | Seuil Acceptable | Métriques Secondaires |
    |----|--------------------|-----------------|-----------------------|
    | **BO1** | RMSE | < 3.5 USD | MAE < 2.5 USD, R² > 0.75 |
    | **BO2** | Silhouette Score | > 0.6 | Inertia optimisée, Davies-Bouldin < 1 |
    | **BO3** | MAPE | < 15% | MAE acceptable, Prédiction tendances |
    | **BO4** | MAE | < 3 minutes | RMSE < 5 minutes, R² > 0.70 |
    """)

def show_data_understanding(df):
    st.markdown("# 📊 Data Understanding")
    
    # Informations générales
    st.markdown("## 📋 Informations générales")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
        ### 📐 Structure du dataset
        - **Nombre de lignes**: {len(df):,}
        - **Nombre de colonnes**: {len(df.columns)}
        - **Mémoire utilisée**: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB
        """)
    
    with col2:
        st.markdown(f"""
        ### 📊 Période couverte
        - **Début**: {df['pickup_datetime'].min().strftime('%Y-%m-%d')}
        - **Fin**: {df['pickup_datetime'].max().strftime('%Y-%m-%d')}
        - **Durée**: {(df['pickup_datetime'].max() - df['pickup_datetime'].min()).days} jours
        """)
    
    # Types de données
    st.markdown("## 🔍 Types de données")
    st.dataframe(df.dtypes.to_frame('Type de données'))
    
    # Statistiques descriptives
    st.markdown("## 📊 Statistiques descriptives")
    st.dataframe(df.describe())
    
    # Analyse des valeurs manquantes
    st.markdown("## 🔍 Analyse des valeurs manquantes")
    missing_data = pd.DataFrame({
        'Variable': df.columns,
        'Manquantes': df.isnull().sum(),
        'Pourcentage': (df.isnull().sum() / len(df) * 100).round(2)
    })
    missing_data = missing_data[missing_data['Manquantes'] > 0]
    
    if len(missing_data) > 0:
        st.dataframe(missing_data)
    else:
        st.success("✅ Aucune valeur manquante détectée")
    
    # Visualisations
    st.markdown("## 📈 Visualisations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 💰 Distribution des tarifs")
        fig = px.box(df, y='fare_amount', title="Boxplot des tarifs")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 👥 Distribution des passagers")
        passenger_counts = df['passenger_count'].value_counts().sort_index()
        fig = px.bar(x=passenger_counts.index, y=passenger_counts.values,
                    title="Distribution du nombre de passagers")
        st.plotly_chart(fig, use_container_width=True)

def show_bo1_fare_optimization(df):
    st.markdown("# 💰 BO1: Optimisation des tarifs")
    
    st.markdown("""
    ## 🎯 Objectif
    Déterminer si les tarifs facturés sont justes et optimaux en analysant la relation 
    entre les facteurs de course et le prix payé.
    """)
    
    # Analyse des tarifs par facteurs
    st.markdown("## 📊 Analyse des tarifs par facteurs")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 💰 Tarif par heure")
        hourly_fare = df.groupby('hour')['fare_amount'].mean()
        fig = px.bar(x=hourly_fare.index, y=hourly_fare.values,
                    title="Tarif moyen par heure")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 💰 Tarif par jour de la semaine")
        daily_fare = df.groupby('day_of_week')['fare_amount'].mean()
        days = ['Lun', 'Mar', 'Mer', 'Jeu', 'Ven', 'Sam', 'Dim']
        fig = px.bar(x=days, y=daily_fare.values,
                    title="Tarif moyen par jour")
        st.plotly_chart(fig, use_container_width=True)
    
    # Relation distance-tarif
    st.markdown("### 📏 Relation Distance-Tarif")
    sample_data = df.sample(min(5000, len(df)))
    fig = px.scatter(sample_data, x='trip_distance_miles', y='fare_amount',
                    title="Relation entre distance et tarif",
                    opacity=0.6)
    st.plotly_chart(fig, use_container_width=True)
    
    # Métriques de performance
    st.markdown("## 📈 Métriques de performance")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("💰 Tarif moyen", f"${df['fare_amount'].mean():.2f}")
    
    with col2:
        st.metric("📊 Écart-type", f"${df['fare_amount'].std():.2f}")
    
    with col3:
        st.metric("📈 Coefficient de variation", f"{df['fare_amount'].std()/df['fare_amount'].mean():.2f}")

def show_bo2_geographic_segmentation(df):
    st.markdown("# 🗺️ BO2: Segmentation géographique")
    
    st.markdown("""
    ## 🎯 Objectif
    Réduire le temps d'attente des clients en optimisant la répartition des chauffeurs 
    grâce à une segmentation géographique intelligente.
    """)
    
    # Carte des pickups
    st.markdown("## 🗺️ Carte des points de pickup")
    
    # Échantillonnage pour la performance
    sample_size = min(10000, len(df))
    df_sample = df.sample(sample_size)
    
    fig = px.scatter_mapbox(
        df_sample, 
        lat='pickup_lat_fixed', 
        lon='pickup_lon_fixed',
        color='fare_amount',
        size='passenger_count',
        hover_data=['hour', 'day_of_week'],
        mapbox_style="open-street-map",
        title="Points de pickup colorés par tarif"
    )
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)
    
    # Analyse par zones
    st.markdown("## 📊 Analyse par zones géographiques")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📍 Densité des pickups par latitude")
        lat_density = df['pickup_lat_fixed'].value_counts().sort_index()
        fig = px.histogram(df, x='pickup_lat_fixed', nbins=50,
                          title="Distribution des pickups par latitude")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📍 Densité des pickups par longitude")
        fig = px.histogram(df, x='pickup_lon_fixed', nbins=50,
                          title="Distribution des pickups par longitude")
        st.plotly_chart(fig, use_container_width=True)
    
    # Analyse temporelle par zone
    st.markdown("### ⏰ Patterns temporels par zone")
    
    # Créer des zones géographiques
    df['zone_lat'] = pd.cut(df['pickup_lat_fixed'], bins=5, labels=['Zone 1', 'Zone 2', 'Zone 3', 'Zone 4', 'Zone 5'])
    df['zone_lon'] = pd.cut(df['pickup_lon_fixed'], bins=5, labels=['Zone A', 'Zone B', 'Zone C', 'Zone D', 'Zone E'])
    
    hourly_by_zone = df.groupby(['hour', 'zone_lat'])['fare_amount'].count().reset_index()
    fig = px.line(hourly_by_zone, x='hour', y='fare_amount', color='zone_lat',
                  title="Demande par heure et zone")
    st.plotly_chart(fig, use_container_width=True)

def show_bo3_demand_forecasting(df):
    st.markdown("# 📈 BO3: Prévision de la demande")
    
    st.markdown("""
    ## 🎯 Objectif
    Prédire la demande de courses à l'avance pour optimiser la flotte de véhicules 
    et réduire les coûts opérationnels.
    """)
    
    # Analyse temporelle
    st.markdown("## ⏰ Analyse temporelle de la demande")
    
    # Agréger par jour
    daily_demand = df.groupby(df['pickup_datetime'].dt.date).size().reset_index()
    daily_demand.columns = ['date', 'demand']
    daily_demand['date'] = pd.to_datetime(daily_demand['date'])
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📅 Demande quotidienne")
        fig = px.line(daily_demand, x='date', y='demand',
                     title="Évolution de la demande quotidienne")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📊 Demande par heure")
        hourly_demand = df.groupby('hour').size()
        fig = px.bar(x=hourly_demand.index, y=hourly_demand.values,
                    title="Demande moyenne par heure")
        st.plotly_chart(fig, use_container_width=True)
    
    # Analyse saisonnière
    st.markdown("### 🌟 Analyse saisonnière")
    
    monthly_demand = df.groupby('month').size()
    months = ['Jan', 'Fév', 'Mar', 'Avr', 'Mai', 'Jun', 
              'Jul', 'Aoû', 'Sep', 'Oct', 'Nov', 'Déc']
    
    fig = px.bar(x=months, y=monthly_demand.values,
                title="Demande par mois")
    st.plotly_chart(fig, use_container_width=True)
    
    # Patterns de week-end
    st.markdown("### 📅 Comparaison Week-end vs Semaine")
    
    weekend_demand = df.groupby('is_weekend')['fare_amount'].count()
    fig = px.pie(values=weekend_demand.values, names=['Semaine', 'Week-end'],
                title="Répartition demande Week-end vs Semaine")
    st.plotly_chart(fig, use_container_width=True)

def show_bo4_eta_prediction(df):
    st.markdown("# ⏱️ BO4: Prédiction ETA")
    
    st.markdown("""
    ## 🎯 Objectif
    Donner aux clients et chauffeurs une estimation précise du temps d'arrivée 
    en analysant les patterns de trafic et les distances.
    """)
    
    # Analyse des distances
    st.markdown("## 📏 Analyse des distances de trajet")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Distribution des distances")
        fig = px.histogram(df, x='trip_distance_miles', nbins=50,
                          title="Distribution des distances de trajet")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### ⏱️ Distance vs Temps estimé")
        # Estimation basique du temps (1 mile = 2 minutes en moyenne)
        df['estimated_time'] = df['trip_distance_miles'] * 2
        fig = px.scatter(df.sample(min(5000, len(df))), 
                        x='trip_distance_miles', y='estimated_time',
                        title="Relation Distance-Temps estimé")
        st.plotly_chart(fig, use_container_width=True)
    
    # Analyse par heure
    st.markdown("### ⏰ Temps de trajet par heure")
    
    hourly_time = df.groupby('hour')['estimated_time'].mean()
    fig = px.bar(x=hourly_time.index, y=hourly_time.values,
                title="Temps de trajet moyen par heure")
    st.plotly_chart(fig, use_container_width=True)
    
    # Métriques de performance
    st.markdown("## 📈 Métriques de performance ETA")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        avg_time = df['estimated_time'].mean()
        st.metric("⏱️ Temps moyen estimé", f"{avg_time:.1f} min")
    
    with col2:
        st.metric("📏 Distance moyenne", f"{df['trip_distance_miles'].mean():.2f} miles")
    
    with col3:
        st.metric("🚗 Vitesse moyenne estimée", f"{df['trip_distance_miles'].mean() / (avg_time/60):.1f} mph")

if __name__ == "__main__":
    main()
