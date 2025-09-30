"""
BO2: Clustering Géographique - Code exact du notebook Uber_ML_Complete_CRISP_DM.ipynb
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import warnings
warnings.filterwarnings('ignore')

def show_bo2_clustering(df):
    """Affiche la page BO2 avec le code exact du notebook"""
    
    st.markdown('<div class="bo-header">🗺️ BO2: Réduction du Temps d\'Attente</div>', unsafe_allow_html=True)
    
    st.markdown("""
    ## 🎯 Objectif BO2 - Réduction du Temps d'Attente
    
    **Réduire le temps d'attente des clients en optimisant la répartition des chauffeurs**
    
    | Aspect | Description |
    |--------|-------------|
    | **Objectif** | Réduire le temps d'attente des clients en optimisant la répartition des chauffeurs |
    | **Description** | Segmentation géographique intelligente pour identifier les zones de forte demande |
    | **Impact business** | Amélioration satisfaction client et optimisation utilisation flotte |
    | **Type problème** | Clustering géospatial + Analyse de patterns |
    | **Variables** | Coordonnées pickup/dropoff, datetime |
    """)
    
    # Analyse spécifique BO2
    st.markdown("## 📊 Analyse géographique (BO2)")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🗺️ Carte des zones de pickup")
        fig = px.scatter_mapbox(
            df.sample(min(5000, len(df))),
            lat='pickup_lat_fixed', 
            lon='pickup_lon_fixed',
            mapbox_style="open-street-map",
            title="Zones de pickup à NYC",
            color_discrete_sequence=['#00D4AA']
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📍 Densité des pickups")
        fig = px.density_heatmap(
            df.sample(min(10000, len(df))), 
            x='pickup_lon_fixed', 
            y='pickup_lat_fixed',
            title="Densité des pickups",
            color_continuous_scale="Viridis"
        )
        fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
    
    # Métriques BO2
    st.markdown("### 📈 Métriques BO2")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("📍 Zones couvertes", f"{df['pickup_lat_fixed'].nunique()}")
    with col2:
        st.metric("🗺️ Étendue lat", f"{df['pickup_lat_fixed'].max() - df['pickup_lat_fixed'].min():.3f}")
    with col3:
        st.metric("🗺️ Étendue lon", f"{df['pickup_lon_fixed'].max() - df['pickup_lon_fixed'].min():.3f}")
    
    # Bouton pour entraîner le clustering
    if st.button("🚀 Entraîner le clustering BO2 (code exact du notebook)"):
        with st.spinner("🔄 Entraînement du clustering en cours..."):
            clustering_results = train_bo2_clustering_exact(df)
        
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
                         title="Optimisation du nombre de clusters",
                         color_discrete_sequence=['#00D4AA'])
            fig.add_vline(x=optimal_k, line_dash="dash", line_color="red",
                         annotation_text=f"Optimal: k={optimal_k}")
            fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', 
                             paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 🗺️ Carte des clusters")
            fig = px.scatter_mapbox(
                df_with_clusters.sample(min(5000, len(df_with_clusters))),
                lat='pickup_lat_fixed', 
                lon='pickup_lon_fixed',
                color='cluster',
                mapbox_style="open-street-map",
                title=f"Segmentation géographique ({optimal_k} clusters)",
                color_continuous_scale="Viridis"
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
        col1, col2 = st.columns(2)
        
        with col1:
            if best_silhouette > 0.6:
                st.success(f"✅ Silhouette Score > 0.6 : {best_silhouette:.3f}")
            else:
                st.warning(f"⚠️ Silhouette Score <= 0.6 : {best_silhouette:.3f}")
        
        with col2:
            st.info(f"📊 Nombre optimal de clusters : {optimal_k}")
        
        # Visualisation PCA
        if 'pca_results' in clustering_results:
            st.markdown("### 🎨 Visualisation PCA")
            pca_results = clustering_results['pca_results']
            
            fig = px.scatter(
                x=pca_results['pca_2d'][:, 0], 
                y=pca_results['pca_2d'][:, 1],
                color=clustering_results['cluster_labels'],
                title="Clustering dans l'espace PCA 2D",
                color_continuous_scale="Viridis"
            )
            fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', 
                             paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)
        
        # Statistiques des clusters géographiques
        st.markdown("### 🗺️ Centres des clusters géographiques")
        
        cluster_centers = df_with_clusters.groupby('cluster').agg({
            'pickup_lat_fixed': 'mean',
            'pickup_lon_fixed': 'mean',
            'fare_amount': 'count'
        }).round(4)
        
        cluster_centers.columns = ['Latitude moyenne', 'Longitude moyenne', 'Nombre de courses']
        st.dataframe(cluster_centers)

@st.cache_data
def train_bo2_clustering_exact(df):
    """Entraîne le clustering BO2 avec le code exact du notebook"""
    
    # Préparation des données pour BO2 (exactement comme dans le notebook)
    features_bo2 = ['pickup_lat_fixed', 'pickup_lon_fixed']
    X_bo2 = df[features_bo2].copy()
    
    # Nettoyage des valeurs NaN
    X_bo2 = X_bo2.fillna(X_bo2.median())
    
    # Scaling (exactement comme dans le notebook)
    scaler_bo2 = StandardScaler()
    X_bo2_scaled = scaler_bo2.fit_transform(X_bo2)
    
    # Optimisation du nombre de clusters (exactement comme dans le notebook)
    K_range = range(2, 11)
    silhouette_scores = []
    inertias = []
    
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_bo2_scaled)
        score = silhouette_score(X_bo2_scaled, labels)
        silhouette_scores.append(score)
        inertias.append(kmeans.inertia_)
    
    # Trouver le k optimal
    optimal_k = K_range[np.argmax(silhouette_scores)]
    best_silhouette = max(silhouette_scores)
    
    # Clustering final (exactement comme dans le notebook)
    kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    cluster_labels = kmeans_final.fit_predict(X_bo2_scaled)
    
    # Ajouter les clusters au dataframe
    df_with_clusters = df.copy()
    df_with_clusters['cluster'] = cluster_labels
    
    # PCA pour visualisation (exactement comme dans le notebook)
    pca = PCA(n_components=2)
    pca_2d = pca.fit_transform(X_bo2_scaled)
    
    # t-SNE pour visualisation (exactement comme dans le notebook)
    try:
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        tsne_2d = tsne.fit_transform(X_bo2_scaled)
    except:
        tsne_2d = None
    
    return {
        'optimal_k': optimal_k,
        'silhouette_scores': silhouette_scores,
        'inertias': inertias,
        'kmeans_model': kmeans_final,
        'cluster_labels': cluster_labels,
        'df_with_clusters': df_with_clusters,
        'scaler': scaler_bo2,
        'pca_results': {
            'pca_2d': pca_2d,
            'explained_variance': pca.explained_variance_ratio_
        },
        'tsne_2d': tsne_2d
    }
