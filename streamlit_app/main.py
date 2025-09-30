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

# Imports pour le machine learning (exactement comme dans le notebook)
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Imports pour Prophet et XGBoost
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# Configuration de la page
st.set_page_config(
    page_title="🚕 Uber ML Analytics Dashboard",
    page_icon="🚕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé avec thème Uber dark
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #00D4AA;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    .uber-card {
        background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 100%);
        border: 1px solid #00D4AA;
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 212, 170, 0.1);
    }
    .metric-card {
        background: linear-gradient(135deg, #2d2d2d 0%, #1a1a1a 100%);
        border-left: 5px solid #00D4AA;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .success-box {
        background: linear-gradient(135deg, #1e3a1e 0%, #2d5a2d 100%);
        border: 1px solid #00D4AA;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .model-results {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #00D4AA;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .bo-header {
        background: linear-gradient(135deg, #00D4AA 0%, #00A085 100%);
        color: white;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
        text-align: center;
        font-weight: bold;
        font-size: 1.5rem;
    }
    .stButton > button {
        background: linear-gradient(135deg, #00D4AA 0%, #00A085 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #00A085 0%, #00D4AA 100%);
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0, 212, 170, 0.3);
    }
    .sidebar .sidebar-content {
        background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 100%);
    }
</style>
""", unsafe_allow_html=True)

# Fonction pour charger les données (exactement comme dans le notebook)
@st.cache_data
def load_data():
    """Charge les données Uber depuis le CSV"""
    try:
        df = pd.read_csv("../datauber.csv")
        return df
    except FileNotFoundError:
        try:
            df = pd.read_csv("datauber.csv")
            return df
        except FileNotFoundError:
            st.error("❌ Fichier 'datauber.csv' non trouvé. Veuillez vous assurer qu'il est dans le bon dossier.")
            return None

# Fonction de nettoyage EXACTE du notebook
@st.cache_data
def clean_data_exact(df):
    """Nettoie les données exactement comme dans le notebook Uber_ML_Complete_CRISP_DM.ipynb"""
    df_copy = df.copy()
    
    # Traitement des valeurs manquantes (exactement comme dans le notebook)
    df_copy["key"] = df_copy["key"].fillna(df_copy["pickup_datetime"])
    df_copy["pickup_datetime"] = df_copy["pickup_datetime"].fillna(df_copy["key"])
    df_copy = df_copy.drop(columns=["key"])
    
    mode_date = df_copy["pickup_datetime"].mode()[0]
    df_copy["pickup_datetime"] = df_copy["pickup_datetime"].fillna(mode_date)
    
    # Colonnes à traiter par la médiane
    cols_median = ["Unnamed: 0", "fare_amount", 
                   "pickup_longitude", "pickup_latitude", 
                   "dropoff_longitude", "dropoff_latitude"]
    
    for col in cols_median:
        if col in df_copy.columns:
            median_val = df_copy[col].median()
            df_copy[col].fillna(median_val, inplace=True)
    
    # Colonnes à traiter par le mode
    cols_mode = ["passenger_count"]
    for col in cols_mode:
        if col in df_copy.columns:
            mode_val = df_copy[col].mode()[0]
            df_copy[col].fillna(mode_val, inplace=True)
    
    # Conversion des types (exactement comme dans le notebook)
    df_copy["pickup_datetime"] = pd.to_datetime(df_copy["pickup_datetime"], errors="coerce", utc=True)
    df_copy["passenger_count"] = df_copy["passenger_count"].astype("int64")
    if "Unnamed: 0" in df_copy.columns:
        df_copy["Unnamed: 0"] = df_copy["Unnamed: 0"].astype("int64")
    
    # Renommage
    if "Unnamed: 0" in df_copy.columns:
        df_copy = df_copy.rename(columns={"Unnamed: 0": "drivers_id"})
    
    # Correction des coordonnées (exactement comme dans le notebook)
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
    
    # Filtrage géographique NYC (exactement comme dans le notebook)
    nyc_bounds = {'lat_min': 40.4, 'lat_max': 41.0, 'lon_min': -74.3, 'lon_max': -73.7}
    df_copy = df_copy[
        (df_copy['pickup_lat_fixed'].between(nyc_bounds['lat_min'], nyc_bounds['lat_max'])) &
        (df_copy['pickup_lon_fixed'].between(nyc_bounds['lon_min'], nyc_bounds['lon_max'])) &
        (df_copy['dropoff_lat_fixed'].between(nyc_bounds['lat_min'], nyc_bounds['lat_max'])) &
        (df_copy['dropoff_lon_fixed'].between(nyc_bounds['lon_min'], nyc_bounds['lon_max']))
    ]
    
    # Filtrage des passagers (exactement comme dans le notebook)
    df_copy['passenger_count'] = df_copy['passenger_count'].clip(1, 6)
    
    # Feature engineering EXACT du notebook
    def haversine_vectorized(lon1, lat1, lon2, lat2):
        """Vectorized Haversine distance calculation for pandas Series"""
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
    
    # Features temporelles (exactement comme dans le notebook)
    df_copy['pickup_datetime'] = pd.to_datetime(df_copy['pickup_datetime'], utc=True)
    df_copy['hour'] = df_copy['pickup_datetime'].dt.hour
    df_copy['day_of_week'] = df_copy['pickup_datetime'].dt.dayofweek
    df_copy['month'] = df_copy['pickup_datetime'].dt.month
    df_copy['year'] = df_copy['pickup_datetime'].dt.year
    df_copy['is_weekend'] = df_copy['day_of_week'].isin([5, 6]).astype(int)
    
    # Features business (exactement comme dans le notebook)
    df_copy['fare_per_mile'] = df_copy['fare_amount'] / df_copy['trip_distance_miles'].replace(0, np.nan)
    df_copy['fare_per_passenger'] = df_copy['fare_amount'] / df_copy['passenger_count']
    
    # Suppression des trajets très courts (exactement comme dans le notebook)
    df_copy = df_copy[df_copy['trip_distance_miles'] > 0.01]
    
    # Winsorisation (exactement comme dans le notebook)
    from scipy.stats.mstats import winsorize
    outlier_cols = ['fare_per_mile', 'fare_per_passenger']
    for col in outlier_cols:
        if col in df_copy.columns:
            df_copy[col] = np.array(winsorize(df_copy[col], limits=(0.02, 0.08)))
    
    # Nettoyage final des valeurs NaN restantes
    df_copy = df_copy.fillna(df_copy.median())
    
    return df_copy

# Interface principale
def main():
    st.markdown('<h1 class="main-header">🚕 Uber ML Analytics Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("📊 Navigation")
    page = st.sidebar.selectbox(
        "Choisir une page:",
        ["🏠 Accueil", "📈 Business Understanding", "📊 Data Understanding", 
         "💰 BO1: Modèles de Tarification", "🗺️ BO2: Clustering Géographique", 
         "📈 BO3: Prévision Demande", "⏱️ BO4: Prédiction ETA"]
    )
    
    # Chargement des données
    with st.spinner("🔄 Chargement et nettoyage des données (code exact du notebook)..."):
        df_raw = load_data()
        if df_raw is not None:
            df = clean_data_exact(df_raw)
        else:
            st.stop()
    
    # Pages
    if page == "🏠 Accueil":
        show_homepage(df)
    elif page == "📈 Business Understanding":
        show_business_understanding()
    elif page == "📊 Data Understanding":
        show_data_understanding(df)
    elif page == "💰 BO1: Modèles de Tarification":
        show_bo1_models(df)
    elif page == "🗺️ BO2: Clustering Géographique":
        show_bo2_clustering(df)
    elif page == "📈 BO3: Prévision Demande":
        show_bo3_demand_forecasting(df)
    elif page == "⏱️ BO4: Prédiction ETA":
        show_bo4_eta_prediction(df)

def show_homepage(df):
    st.markdown("## 🎯 Vue d'ensemble du projet")
    
    # Métriques principales avec des chiffres plus intéressants
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        total_trips = len(df)
        st.metric(
            label="📊 Total des courses",
            value=f"{total_trips:,}",
            delta=f"{total_trips/1000:.1f}K trajets"
        )
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        avg_fare = df['fare_amount'].mean()
        total_revenue = df['fare_amount'].sum()
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric(
            label="💰 Revenus totaux",
            value=f"${total_revenue:,.0f}",
            delta=f"${avg_fare:.2f} par course"
        )
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        avg_distance = df['trip_distance_miles'].mean()
        total_distance = df['trip_distance_miles'].sum()
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric(
            label="📏 Distance totale",
            value=f"{total_distance:,.0f} miles",
            delta=f"{avg_distance:.2f} miles/course"
        )
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        unique_drivers = df['drivers_id'].nunique() if 'drivers_id' in df.columns else "N/A"
        avg_trips_per_driver = total_trips / unique_drivers if unique_drivers != "N/A" else 0
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric(
            label="👨‍💼 Chauffeurs actifs",
            value=f"{unique_drivers:,}",
            delta=f"{avg_trips_per_driver:.0f} courses/chauffeur"
        )
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Graphiques interactifs et plus beaux
    st.markdown("## 📈 Analyses principales")
    
    # Graphique 1: Évolution temporelle des courses
    st.markdown("### 📅 Évolution temporelle des courses")
    
    # Agréger par jour
    daily_trips = df.groupby(df['pickup_datetime'].dt.date).size().reset_index()
    daily_trips.columns = ['date', 'trips']
    daily_trips['date'] = pd.to_datetime(daily_trips['date'])
    
    fig = px.line(daily_trips, x='date', y='trips',
                  title="Évolution du nombre de courses par jour",
                  color_discrete_sequence=['#00D4AA'],
                  hover_data={'trips': ':,.0f'})
    fig.update_layout(
        height=400, 
        plot_bgcolor='rgba(0,0,0,0)', 
        paper_bgcolor='rgba(0,0,0,0)',
        xaxis_title="Date",
        yaxis_title="Nombre de courses"
    )
    fig.update_traces(line=dict(width=3))
    st.plotly_chart(fig, use_container_width=True)
    
    # Graphiques en colonnes
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 👥 Distribution des passagers")
        passenger_dist = df['passenger_count'].value_counts().sort_index()
        fig = px.bar(
            x=passenger_dist.index, 
            y=passenger_dist.values,
            title="Distribution du nombre de passagers",
            color_discrete_sequence=['#00D4AA'],
            labels={'x': 'Nombre de passagers', 'y': 'Nombre de courses'}
        )
        fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📅 Répartition par jour de la semaine")
        daily_dist = df['day_of_week'].value_counts().sort_index()
        days = ['Lun', 'Mar', 'Mer', 'Jeu', 'Ven', 'Sam', 'Dim']
        fig = px.bar(
            x=[days[i] for i in daily_dist.index], 
            y=daily_dist.values,
            title="Répartition par jour de la semaine",
            color_discrete_sequence=['#00D4AA']
        )
        fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
    
    # Graphique 3: Analyse par heure avec courbe lissée
    st.markdown("### ⏰ Patterns temporels")
    
    hourly_stats = df.groupby('hour').agg({
        'fare_amount': ['count', 'mean'],
        'trip_distance_miles': 'mean'
    }).round(2)
    
    hourly_stats.columns = ['trips_count', 'avg_fare', 'avg_distance']
    hourly_stats = hourly_stats.reset_index()
    
    fig = go.Figure()
    
    # Ajouter la courbe des courses
    fig.add_trace(go.Scatter(
        x=hourly_stats['hour'],
        y=hourly_stats['trips_count'],
        mode='lines+markers',
        name='Nombre de courses',
        line=dict(color='#00D4AA', width=3),
        marker=dict(size=8),
        yaxis='y'
    ))
    
    # Ajouter la courbe des tarifs moyens
    fig.add_trace(go.Scatter(
        x=hourly_stats['hour'],
        y=hourly_stats['avg_fare'],
        mode='lines+markers',
        name='Tarif moyen ($)',
        line=dict(color='#FF6B6B', width=3),
        marker=dict(size=8),
        yaxis='y2'
    ))
    
    fig.update_layout(
        title="Évolution des courses et tarifs par heure",
        xaxis_title="Heure de la journée",
        yaxis=dict(title="Nombre de courses", side="left"),
        yaxis2=dict(title="Tarif moyen ($)", side="right", overlaying="y"),
        height=500,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(x=0.02, y=0.98)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Graphique 4: Carte de chaleur des zones
    st.markdown("### 🗺️ Carte de chaleur des zones de pickup")
    
    # Créer une grille pour la carte de chaleur
    lat_bins = np.linspace(df['pickup_lat_fixed'].min(), df['pickup_lat_fixed'].max(), 20)
    lon_bins = np.linspace(df['pickup_lon_fixed'].min(), df['pickup_lon_fixed'].max(), 20)
    
    df['lat_bin'] = pd.cut(df['pickup_lat_fixed'], bins=lat_bins, labels=False)
    df['lon_bin'] = pd.cut(df['pickup_lon_fixed'], bins=lon_bins, labels=False)
    
    heatmap_data = df.groupby(['lat_bin', 'lon_bin']).size().reset_index(name='count')
    
    fig = px.density_heatmap(
        df.sample(min(10000, len(df))), 
        x='pickup_lon_fixed', 
        y='pickup_lat_fixed',
        title="Densité des pickups à NYC",
        color_continuous_scale="Viridis"
    )
    
    fig.update_layout(
        height=500,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        xaxis_title="Longitude",
        yaxis_title="Latitude"
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Graphique 5: Analyse des revenus
    st.markdown("### 💰 Analyse des revenus")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Tarif par passager
        fare_per_passenger = df.groupby('passenger_count')['fare_amount'].mean()
        fig = px.bar(
            x=fare_per_passenger.index, 
            y=fare_per_passenger.values,
            title="Tarif moyen par nombre de passagers",
            color_discrete_sequence=['#FF6B6B'],
            labels={'x': 'Nombre de passagers', 'y': 'Tarif moyen ($)'}
        )
        fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Revenus par heure
        revenue_by_hour = df.groupby('hour')['fare_amount'].sum()
        fig = px.bar(
            x=revenue_by_hour.index, 
            y=revenue_by_hour.values,
            title="Revenus par heure",
            color_discrete_sequence=['#00D4AA'],
            labels={'x': 'Heure', 'y': 'Revenus ($)'}
        )
        fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
    
    # Statistiques avancées
    st.markdown("## 📊 Statistiques avancées")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 🎯 Métriques de performance")
        st.markdown(f"""
        - **Course la plus chère** : ${df['fare_amount'].max():.2f}
        - **Course la moins chère** : ${df['fare_amount'].min():.2f}
        - **Distance maximale** : {df['trip_distance_miles'].max():.2f} miles
        - **Distance minimale** : {df['trip_distance_miles'].min():.2f} miles
        """)
    
    with col2:
        st.markdown("### 📈 Tendances temporelles")
        st.markdown(f"""
        - **Période couverte** : {(df['pickup_datetime'].max() - df['pickup_datetime'].min()).days} jours
        - **Heure de pointe** : {df.groupby('hour').size().idxmax()}h
        - **Jour le plus actif** : {df.groupby('day_of_week').size().idxmax()}
        - **Mois le plus actif** : {df.groupby('month').size().idxmax()}
        """)
    
    with col3:
        st.markdown("### 💡 Insights business")
        st.markdown(f"""
        - **Revenus par heure** : ${df.groupby('hour')['fare_amount'].sum().max():.0f}
        - **Distance moyenne** : {df['trip_distance_miles'].mean():.2f} miles
        - **Vitesse moyenne** : {df['trip_distance_miles'].mean() / 0.5:.1f} mph
        - **Efficacité** : {df['fare_amount'].sum() / df['trip_distance_miles'].sum():.2f} $/mile
        """)

def show_business_understanding():
    st.markdown('<div class="bo-header">📈 Business Understanding</div>', unsafe_allow_html=True)
    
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
    - **Modèles utilisés**: Linear Regression, Decision Tree, Random Forest, Gradient Boosting
    
    ### 🗺️ BO2 - Réduction du temps d'attente
    - **Objectif**: Réduire le temps d'attente des clients en optimisant la répartition des chauffeurs
    - **Type problème**: Clustering géospatial + Analyse de patterns
    - **Impact business**: Amélioration satisfaction client et optimisation utilisation flotte
    - **Modèles utilisés**: K-Means avec PCA et t-SNE
    
    ### 📈 BO3 - Prévision de la demande
    - **Objectif**: Prédire la demande de courses à l'avance pour optimiser la flotte
    - **Type problème**: Prévision de séries temporelles
    - **Impact business**: Optimisation de la flotte et réduction des coûts opérationnels
    - **Modèles utilisés**: Prophet pour séries temporelles
    
    ### ⏱️ BO4 - Prédiction ETA
    - **Objectif**: Donner aux clients et chauffeurs une estimation précise de l'heure d'arrivée
    - **Type problème**: Régression temporelle
    - **Impact business**: Amélioration expérience client et optimisation planification trajets
    - **Modèles utilisés**: XGBoost Regressor optimisé
    """)
    
    # Critères de succès
    st.markdown("## ✅ Critères de succès techniques")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 📊 Métriques principales
        | **BO** | **Type** | **Métrique** | **Cible** | **Critères additionnels** |
        |--------|----------|--------------|-----------|---------------------------|
        | **BO1** | Régression | RMSE | < 3.5 USD | MAE < 2.5 USD, R² > 0.75 |
        | **BO2** | Clustering | Silhouette Score | > 0.6 | Inertia optimisée, Davies-Bouldin < 1 |
        | **BO3** | Série temporelle | MAPE | < 15% | MAE acceptable, Prédiction tendances |
        | **BO4** | Régression temporelle | MAE | < 3 minutes | RMSE < 5 minutes, R² > 0.70 |
        """)
    
    with col2:
        st.markdown("""
        ### 🎯 Impact business attendu
        - **BO1**: +10% de revenu optimisé
        - **BO2**: Réduction de 20% du temps d'attente
        - **BO3**: Optimisation de 15% de la flotte
        - **BO4**: Précision ETA de ±3 minutes
        """)

def show_data_understanding(df):
    st.markdown('<div class="bo-header">📊 Data Understanding</div>', unsafe_allow_html=True)
    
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
    
    # Variables et leur utilisation
    st.markdown("## 🔍 Variables et utilisation par BO")
    
    variables_info = {
        'Variable': ['fare_amount', 'pickup_datetime', 'passenger_count', 
                    'pickup_longitude', 'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude'],
        'Description': ['Coût de la course en USD', 'Date et heure de début', 'Nombre de passagers',
                      'Longitude départ', 'Latitude départ', 'Longitude arrivée', 'Latitude arrivée'],
        'Type': ['Float', 'Datetime', 'Integer', 'Float', 'Float', 'Float', 'Float'],
        'Utilisation BO': ['BO1 - Tarification', 'BO3, BO4 - Demande, ETA', 'BO1 - Impact tarif',
                          'BO2, BO4 - Géolocalisation', 'BO2, BO4 - Géolocalisation', 
                          'BO1, BO2, BO4 - Distance', 'BO1, BO2, BO4 - Distance']
    }
    
    variables_df = pd.DataFrame(variables_info)
    st.dataframe(variables_df, use_container_width=True)
    
    # Types de données
    st.markdown("## 🔍 Types de données")
    st.dataframe(df.dtypes.to_frame('Type de données'))
    
    # Statistiques descriptives
    st.markdown("## 📊 Statistiques descriptives")
    st.dataframe(df.describe())

# Import des modules BO
from bo1_models import show_bo1_models
from bo2_clustering import show_bo2_clustering
from bo3_prophet import show_bo3_demand_forecasting
from bo4_xgboost import show_bo4_eta_prediction

if __name__ == "__main__":
    main()
