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
    .model-results {
        background-color: #e8f4fd;
        border: 1px solid #bee5eb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Fonction pour charger les données (exactement comme dans le notebook)
@st.cache_data
def load_data():
    """Charge les données Uber depuis le CSV"""
    try:
        df = pd.read_csv("datauber.csv")
        return df
    except FileNotFoundError:
        st.error("❌ Fichier 'datauber.csv' non trouvé. Veuillez vous assurer qu'il est dans le même dossier.")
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
    
    return df_copy

# Fonction pour BO1 - Optimisation des tarifs (exactement comme dans le notebook)
@st.cache_data
def train_bo1_models(df):
    """Entraîne les modèles pour BO1 - Optimisation des tarifs"""
    
    # Préparation des données pour BO1 (exactement comme dans le notebook)
    features_bo1 = [
        'passenger_count', 'hour', 'day_of_week', 'month', 'year',
        'trip_distance_miles', 'pickup_lat_fixed', 'pickup_lon_fixed', 
        'dropoff_lat_fixed', 'dropoff_lon_fixed'
    ]
    
    X_bo1 = df[features_bo1].copy()
    y_bo1 = df['fare_amount'].copy()
    
    # Encodage des variables catégorielles
    X_bo1['is_weekend'] = df['is_weekend'].astype(int)
    
    # Division train/test
    X_train_bo1, X_test_bo1, y_train_bo1, y_test_bo1 = train_test_split(
        X_bo1, y_bo1, test_size=0.2, random_state=42
    )
    
    # Scaling pour Linear Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_bo1)
    X_test_scaled = scaler.transform(X_test_bo1)
    
    # Modèles (exactement comme dans le notebook)
    models = {
        'Linear Regression': LinearRegression(),
        'Decision Tree': DecisionTreeRegressor(random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(random_state=42)
    }
    
    # Entraînement et évaluation (exactement comme dans le notebook)
    model_performance = {}
    trained_models = {}
    
    for name, model in models.items():
        # Use scaled data for Linear Regression, original data for tree-based models
        if name == 'Linear Regression':
            model.fit(X_train_scaled, y_train_bo1)
            y_pred = model.predict(X_test_scaled)
            cv_scores = cross_val_score(model, X_train_scaled, y_train_bo1, cv=5, 
                                       scoring='neg_mean_squared_error')
        else:
            model.fit(X_train_bo1, y_train_bo1)
            y_pred = model.predict(X_test_bo1)
            cv_scores = cross_val_score(model, X_train_bo1, y_train_bo1, cv=5, 
                                       scoring='neg_mean_squared_error')
        
        # Calculate metrics
        mse = mean_squared_error(y_test_bo1, y_pred)
        mae = mean_absolute_error(y_test_bo1, y_pred)
        r2 = r2_score(y_test_bo1, y_pred)
        cv_rmse = np.sqrt(-cv_scores.mean())
        
        model_performance[name] = {
            'MSE': mse,
            'RMSE': np.sqrt(mse),
            'MAE': mae,
            'R²': r2,
            'CV_RMSE': cv_rmse
        }
        
        trained_models[name] = model
    
    return model_performance, trained_models, X_test_bo1, y_test_bo1, scaler

# Fonction pour BO2 - Segmentation géographique (exactement comme dans le notebook)
@st.cache_data
def train_bo2_clustering(df):
    """Entraîne le clustering pour BO2 - Segmentation géographique"""
    
    # Préparation des données pour BO2 (exactement comme dans le notebook)
    features_bo2 = ['pickup_lat_fixed', 'pickup_lon_fixed']
    X_bo2 = df[features_bo2].copy()
    
    # Scaling
    scaler_bo2 = StandardScaler()
    X_bo2_scaled = scaler_bo2.fit_transform(X_bo2)
    
    # Optimisation du nombre de clusters (exactement comme dans le notebook)
    k_range = range(2, 11)
    silhouette_scores = []
    inertias = []
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(X_bo2_scaled)
        silhouette_avg = silhouette_score(X_bo2_scaled, cluster_labels)
        silhouette_scores.append(silhouette_avg)
        inertias.append(kmeans.inertia_)
    
    # Trouver le k optimal
    optimal_k = k_range[np.argmax(silhouette_scores)]
    
    # Entraîner le modèle final
    kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    cluster_labels = kmeans_final.fit_predict(X_bo2_scaled)
    
    # Ajouter les clusters au dataframe
    df_with_clusters = df.copy()
    df_with_clusters['cluster'] = cluster_labels
    
    return {
        'optimal_k': optimal_k,
        'silhouette_scores': silhouette_scores,
        'inertias': inertias,
        'kmeans_model': kmeans_final,
        'cluster_labels': cluster_labels,
        'df_with_clusters': df_with_clusters,
        'scaler': scaler_bo2
    }

# Interface principale
def main():
    st.markdown('<h1 class="main-header">🚕 Uber ML Analytics Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<div class="success-box"><strong>✅ Utilise le code exact du notebook Uber_ML_Complete_CRISP_DM.ipynb</strong></div>', unsafe_allow_html=True)
    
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
    st.markdown('<div class="success-box"><strong>✅ Données nettoyées avec le code exact du notebook de vos coéquipiers</strong></div>', unsafe_allow_html=True)
    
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

def show_bo1_models(df):
    st.markdown("# 💰 BO1: Modèles de Tarification")
    st.markdown('<div class="model-results"><strong>🤖 Utilise exactement les mêmes modèles que dans le notebook de vos coéquipiers</strong></div>', unsafe_allow_html=True)
    
    st.markdown("""
    ## 🎯 Objectif
    Déterminer si les tarifs facturés sont justes et optimaux en utilisant les mêmes modèles 
    que dans le notebook Uber_ML_Complete_CRISP_DM.ipynb.
    """)
    
    # Bouton pour entraîner les modèles
    if st.button("🚀 Entraîner les modèles BO1 (code exact du notebook)"):
        with st.spinner("🔄 Entraînement des modèles en cours..."):
            model_performance, trained_models, X_test, y_test, scaler = train_bo1_models(df)
        
        st.markdown("## 📊 Résultats des modèles")
        
        # Affichage des performances
        performance_df = pd.DataFrame(model_performance).T
        st.dataframe(performance_df.round(3))
        
        # Visualisation des performances
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📈 Comparaison RMSE")
            fig = px.bar(x=performance_df.index, y=performance_df['RMSE'],
                        title="RMSE par modèle")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 📈 Comparaison R²")
            fig = px.bar(x=performance_df.index, y=performance_df['R²'],
                        title="R² Score par modèle")
            st.plotly_chart(fig, use_container_width=True)
        
        # Meilleur modèle
        best_model = performance_df['RMSE'].idxmin()
        best_rmse = performance_df.loc[best_model, 'RMSE']
        best_r2 = performance_df.loc[best_model, 'R²']
        
        st.markdown(f"""
        ## 🏆 Meilleur modèle identifié
        
        **{best_model}** avec :
        - **RMSE**: {best_rmse:.3f} USD
        - **R²**: {best_r2:.3f}
        - **MAE**: {performance_df.loc[best_model, 'MAE']:.3f} USD
        """)
        
        # Critères de succès
        st.markdown("## ✅ Critères de succès")
        if best_rmse < 3.5:
            st.success(f"✅ RMSE < 3.5 USD : {best_rmse:.3f} USD")
        else:
            st.error(f"❌ RMSE >= 3.5 USD : {best_rmse:.3f} USD")
        
        if best_r2 > 0.75:
            st.success(f"✅ R² > 0.75 : {best_r2:.3f}")
        else:
            st.error(f"❌ R² <= 0.75 : {best_r2:.3f}")

def show_bo2_clustering(df):
    st.markdown("# 🗺️ BO2: Clustering Géographique")
    st.markdown('<div class="model-results"><strong>🤖 Utilise exactement le même clustering que dans le notebook de vos coéquipiers</strong></div>', unsafe_allow_html=True)
    
    st.markdown("""
    ## 🎯 Objectif
    Réduire le temps d'attente des clients en optimisant la répartition des chauffeurs 
    grâce à une segmentation géographique intelligente utilisant K-Means.
    """)
    
    # Bouton pour entraîner le clustering
    if st.button("🚀 Entraîner le clustering BO2 (code exact du notebook)"):
        with st.spinner("🔄 Entraînement du clustering en cours..."):
            clustering_results = train_bo2_clustering(df)
        
        optimal_k = clustering_results['optimal_k']
        silhouette_scores = clustering_results['silhouette_scores']
        df_with_clusters = clustering_results['df_with_clusters']
        
        st.markdown(f"## 📊 Résultats du clustering")
        st.markdown(f"**Nombre optimal de clusters**: {optimal_k}")
        
        # Visualisation de l'optimisation
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📈 Silhouette Score par nombre de clusters")
            fig = px.line(x=range(2, 11), y=silhouette_scores,
                         title="Optimisation du nombre de clusters")
            fig.add_vline(x=optimal_k, line_dash="dash", line_color="red",
                         annotation_text=f"Optimal: k={optimal_k}")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 🗺️ Carte des clusters")
            fig = px.scatter_mapbox(
                df_with_clusters.sample(min(5000, len(df_with_clusters))),
                lat='pickup_lat_fixed', 
                lon='pickup_lon_fixed',
                color='cluster',
                mapbox_style="open-street-map",
                title=f"Segmentation géographique ({optimal_k} clusters)"
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        
        # Analyse par cluster
        st.markdown("### 📊 Analyse par cluster")
        cluster_stats = df_with_clusters.groupby('cluster').agg({
            'fare_amount': ['count', 'mean'],
            'trip_distance_miles': 'mean',
            'passenger_count': 'mean'
        }).round(2)
        
        st.dataframe(cluster_stats)
        
        # Critères de succès
        best_silhouette = max(silhouette_scores)
        st.markdown("## ✅ Critères de succès")
        if best_silhouette > 0.6:
            st.success(f"✅ Silhouette Score > 0.6 : {best_silhouette:.3f}")
        else:
            st.warning(f"⚠️ Silhouette Score <= 0.6 : {best_silhouette:.3f}")

def show_bo3_demand_forecasting(df):
    st.markdown("# 📈 BO3: Prévision de la demande")
    st.markdown('<div class="model-results"><strong>🤖 Analyse temporelle de la demande (préparation pour Prophet)</strong></div>', unsafe_allow_html=True)
    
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

def show_bo4_eta_prediction(df):
    st.markdown("# ⏱️ BO4: Prédiction ETA")
    st.markdown('<div class="model-results"><strong>🤖 Analyse des distances et temps de trajet (préparation pour XGBoost)</strong></div>', unsafe_allow_html=True)
    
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
