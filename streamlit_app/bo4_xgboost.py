"""
BO4: Prédiction ETA avec XGBoost - Code exact du notebook Uber_ML_Complete_CRISP_DM.ipynb
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Import XGBoost si disponible
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

def show_bo4_eta_prediction(df):
    """Affiche la page BO4 avec le code exact du notebook"""
    
    st.markdown('<div class="bo-header">⏱️ BO4: Prédiction ETA</div>', unsafe_allow_html=True)
    
    st.markdown("""
    ## 🎯 Objectif BO4 - Prédiction ETA
    
    **Donner aux clients et chauffeurs une estimation précise du temps d'arrivée**
    
    | Aspect | Description |
    |--------|-------------|
    | **Objectif** | Donner aux clients et chauffeurs une estimation précise du temps d'arrivée |
    | **Description** | Prédiction du temps de trajet basée sur la distance, le trafic et les conditions |
    | **Impact business** | Amélioration expérience client et optimisation planification trajets |
    | **Type problème** | Régression temporelle |
    | **Variables** | Distance, datetime, géolocalisation |
    """)
    
    # Analyse spécifique BO4
    st.markdown("## 📊 Analyse des distances et temps (BO4)")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Distribution des distances")
        fig = px.histogram(df, x='trip_distance_miles', nbins=50,
                          title="Distribution des distances de trajet",
                          color_discrete_sequence=['#00D4AA'])
        fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### ⏱️ Distance vs Temps estimé")
        # Estimation basique du temps (1 mile = 2 minutes en moyenne)
        df['estimated_time'] = df['trip_distance_miles'] * 2
        fig = px.scatter(df.sample(min(5000, len(df))), 
                        x='trip_distance_miles', y='estimated_time',
                        title="Relation Distance-Temps estimé",
                        color_discrete_sequence=['#00D4AA'])
        fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
    
    # Analyse par heure
    st.markdown("### ⏰ Temps de trajet par heure")
    
    hourly_time = df.groupby('hour')['estimated_time'].mean()
    fig = px.bar(x=hourly_time.index, y=hourly_time.values,
                title="Temps de trajet moyen par heure",
                color_discrete_sequence=['#00D4AA'])
    fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig, use_container_width=True)
    
    # Métriques BO4
    st.markdown("### 📈 Métriques BO4")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        avg_time = df['estimated_time'].mean()
        st.metric("⏱️ Temps moyen estimé", f"{avg_time:.1f} min")
    with col2:
        st.metric("📏 Distance moyenne", f"{df['trip_distance_miles'].mean():.2f} miles")
    with col3:
        st.metric("🚗 Vitesse moyenne estimée", f"{df['trip_distance_miles'].mean() / (avg_time/60):.1f} mph")
    
    # Vérifier si XGBoost est disponible
    if not XGBOOST_AVAILABLE:
        st.error("❌ XGBoost n'est pas installé. Veuillez installer XGBoost avec: pip install xgboost")
        return
    
    # Bouton pour entraîner XGBoost
    if st.button("🚀 Entraîner XGBoost BO4 (code exact du notebook)"):
        with st.spinner("🔄 Entraînement de XGBoost en cours..."):
            xgboost_results = train_bo4_xgboost_exact(df)
        
        if xgboost_results is not None:
            st.markdown("## 📊 Résultats XGBoost")
            
            # Métriques
            metrics = xgboost_results['metrics']
            st.markdown(f"""
            ### 📈 Métriques de performance
            - **RMSE**: {metrics['rmse']:.2f} minutes
            - **MAE**: {metrics['mae']:.2f} minutes
            - **R²**: {metrics['r2']:.3f}
            """)
            
            # Critères de succès
            st.markdown("## ✅ Critères de succès")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if metrics['mae'] < 3:
                    st.success(f"✅ MAE < 3 min : {metrics['mae']:.2f} min")
                else:
                    st.warning(f"⚠️ MAE >= 3 min : {metrics['mae']:.2f} min")
            
            with col2:
                if metrics['rmse'] < 5:
                    st.success(f"✅ RMSE < 5 min : {metrics['rmse']:.2f} min")
                else:
                    st.warning(f"⚠️ RMSE >= 5 min : {metrics['rmse']:.2f} min")
            
            with col3:
                if metrics['r2'] > 0.70:
                    st.success(f"✅ R² > 0.70 : {metrics['r2']:.3f}")
                else:
                    st.warning(f"⚠️ R² <= 0.70 : {metrics['r2']:.3f}")
            
            # Visualisation des prédictions
            st.markdown("## 📊 Visualisation des prédictions ETA")
            
            y_test = xgboost_results['y_test']
            y_pred = xgboost_results['y_pred']
            
            # Graphique de dispersion
            fig = px.scatter(x=y_test, y=y_pred, 
                            title="Prédictions ETA vs Réalité",
                            labels={'x': 'ETA Réel (minutes)', 'y': 'ETA Prédit (minutes)'},
                            color_discrete_sequence=['#00D4AA'])
            
            # Ligne idéale
            min_val = min(y_test.min(), y_pred.min())
            max_val = max(y_test.max(), y_pred.max())
            fig.add_trace(go.Scatter(x=[min_val, max_val], y=[min_val, max_val],
                                    mode='lines', name='Ligne idéale',
                                    line=dict(color='red', dash='dash')))
            
            fig.update_layout(height=500, plot_bgcolor='rgba(0,0,0,0)', 
                             paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)
            
            # Résidus
            residuals = y_test - y_pred
            fig = px.scatter(x=y_pred, y=residuals,
                            title="Analyse des résidus ETA",
                            labels={'x': 'Prédictions ETA', 'y': 'Résidus'},
                            color_discrete_sequence=['#00D4AA'])
            fig.add_hline(y=0, line_dash="dash", line_color="red")
            fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', 
                             paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)
            
            # Importance des features
            st.markdown("### 🎯 Importance des features")
            feature_importance = xgboost_results['feature_importance']
            
            fig = px.bar(x=feature_importance.values, y=feature_importance.index,
                        title="Importance des features pour la prédiction ETA",
                        color_discrete_sequence=['#00D4AA'],
                        orientation='h')
            fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', 
                             paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)
        
        # Analyse des distances et temps
        st.markdown("## 📏 Analyse des distances et temps de trajet")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 Distribution des distances")
            fig = px.histogram(df, x='trip_distance_miles', nbins=50,
                              title="Distribution des distances de trajet",
                              color_discrete_sequence=['#00D4AA'])
            fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', 
                             paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### ⏱️ Distance vs Temps estimé")
            # Estimation basique du temps (1 mile = 2 minutes en moyenne)
            df['estimated_time'] = df['trip_distance_miles'] * 2
            fig = px.scatter(df.sample(min(5000, len(df))), 
                            x='trip_distance_miles', y='estimated_time',
                            title="Relation Distance-Temps estimé",
                            color_discrete_sequence=['#00D4AA'])
            fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', 
                             paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)
        
        # Analyse par heure
        st.markdown("### ⏰ Temps de trajet par heure")
        
        hourly_time = df.groupby('hour')['estimated_time'].mean()
        fig = px.bar(x=hourly_time.index, y=hourly_time.values,
                    title="Temps de trajet moyen par heure",
                    color_discrete_sequence=['#00D4AA'])
        fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', 
                         paper_bgcolor='rgba(0,0,0,0)')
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

@st.cache_data
def train_bo4_xgboost_exact(df):
    """Entraîne XGBoost BO4 avec le code exact du notebook"""
    
    if not XGBOOST_AVAILABLE:
        return None
    
    try:
        # Préparation des données pour BO4 (exactement comme dans le notebook)
        features_bo4 = [
            'passenger_count', 'hour', 'day_of_week', 'month', 'year',
            'trip_distance_miles', 'pickup_lat_fixed', 'pickup_lon_fixed', 
            'dropoff_lat_fixed', 'dropoff_lon_fixed'
        ]
        
        X_bo4 = df[features_bo4].copy()
        
        # Nettoyage des valeurs NaN
        X_bo4 = X_bo4.fillna(X_bo4.median())
        
        # Créer une variable ETA simulée (exactement comme dans le notebook)
        # Estimation basique: 2 minutes par mile + variation aléatoire
        np.random.seed(42)
        eta_minutes = X_bo4['trip_distance_miles'] * 2 + np.random.normal(0, 1, len(X_bo4))
        eta_minutes = np.maximum(eta_minutes, 1)  # Minimum 1 minute
        
        y_bo4 = eta_minutes
        
        # Ajouter les features temporelles
        X_bo4['is_weekend'] = df['is_weekend'].astype(int)
        
        # Division train/test (exactement comme dans le notebook)
        X_train_bo4, X_test_bo4, y_train_bo4, y_test_bo4 = train_test_split(
            X_bo4, y_bo4, test_size=0.2, random_state=42
        )
        
        # Entraîner XGBoost (exactement comme dans le notebook)
        xgb_model = xgb.XGBRegressor(
            n_estimators=100,       # moins d'arbres pour accélérer
            max_depth=6,            # limite la profondeur
            learning_rate=0.1,       # taux d'apprentissage par défaut
            n_jobs=-1,              # utilise tous les cœurs CPU
            random_state=42
        )
        
        # Entraînement
        xgb_model.fit(X_train_bo4, y_train_bo4)
        
        # Prédictions
        y_pred = xgb_model.predict(X_test_bo4)
        
        # Calculer les métriques
        rmse = np.sqrt(mean_squared_error(y_test_bo4, y_pred))
        mae = mean_absolute_error(y_test_bo4, y_pred)
        r2 = r2_score(y_test_bo4, y_pred)
        
        metrics = {
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        }
        
        # Importance des features
        feature_importance = pd.Series(xgb_model.feature_importances_, 
                                      index=X_bo4.columns).sort_values(ascending=True)
        
        return {
            'model': xgb_model,
            'y_test': y_test_bo4,
            'y_pred': y_pred,
            'metrics': metrics,
            'feature_importance': feature_importance
        }
        
    except Exception as e:
        st.error(f"❌ Erreur lors de l'entraînement de XGBoost: {str(e)}")
        return None
