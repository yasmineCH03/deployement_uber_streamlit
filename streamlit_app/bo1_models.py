"""
BO1: Modèles de Tarification - Code exact du notebook Uber_ML_Complete_CRISP_DM.ipynb
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.tree import DecisionTreeRegressor
import warnings
warnings.filterwarnings('ignore')

def show_bo1_models(df):
    """Affiche la page BO1 avec le code exact du notebook"""
    
    st.markdown('<div class="bo-header">💰 BO1: Optimisation des Tarifs</div>', unsafe_allow_html=True)
    
    st.markdown("""
    ## 🎯 Objectif BO1 - Optimisation des Tarifs
    
    **Déterminer si les tarifs facturés sont justes et optimaux**
    
    | Aspect | Description |
    |--------|-------------|
    | **Objectif** | Déterminer si les tarifs facturés sont justes et optimaux |
    | **Description** | L'objectif est de s'assurer que le prix d'une course correspond bien à des facteurs tels que la distance parcourue, la durée et le nombre de passagers |
    | **Impact business** | Maximiser les revenus tout en restant compétitif |
    | **Type problème** | Régression supervisée |
    | **Variable cible** | `fare_amount` (coût de la course en USD) |
    """)
    
    # Analyse spécifique BO1
    st.markdown("## 📊 Analyse des tarifs (BO1)")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 💰 Distribution des tarifs")
        fig = px.histogram(df, x='fare_amount', nbins=50, 
                          title="Distribution des tarifs de course",
                          color_discrete_sequence=['#00D4AA'],
                          hover_data={'fare_amount': ':$.2f'})
        fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📏 Tarif vs Distance")
        fig = px.scatter(df.sample(min(5000, len(df))), 
                        x='trip_distance_miles', y='fare_amount',
                        title="Relation Distance-Tarif",
                        color_discrete_sequence=['#00D4AA'])
        fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
    
    # Métriques BO1
    st.markdown("### 📈 Métriques BO1")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("💰 Tarif moyen", f"${df['fare_amount'].mean():.2f}")
    with col2:
        st.metric("📊 Tarif médian", f"${df['fare_amount'].median():.2f}")
    with col3:
        st.metric("📈 Écart-type", f"${df['fare_amount'].std():.2f}")
    
    # Bouton pour entraîner les modèles
    if st.button("🚀 Entraîner les modèles BO1 (code exact du notebook)"):
        with st.spinner("🔄 Entraînement des modèles en cours..."):
            model_performance, trained_models, X_test, y_test, scaler = train_bo1_models_exact(df)
        
        st.markdown("## 📊 Résultats des modèles")
        
        # Affichage des performances
        performance_df = pd.DataFrame(model_performance).T
        st.dataframe(performance_df.round(3))
        
        # Visualisation des performances
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📈 Comparaison RMSE")
            fig = px.bar(x=performance_df.index, y=performance_df['RMSE'],
                        title="RMSE par modèle",
                        color_discrete_sequence=['#00D4AA'])
            fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', 
                             paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 📈 Comparaison R²")
            fig = px.bar(x=performance_df.index, y=performance_df['R²'],
                        title="R² Score par modèle",
                        color_discrete_sequence=['#00D4AA'])
            fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', 
                             paper_bgcolor='rgba(0,0,0,0)')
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
        col1, col2 = st.columns(2)
        
        with col1:
            if best_rmse < 3.5:
                st.success(f"✅ RMSE < 3.5 USD : {best_rmse:.3f} USD")
            else:
                st.error(f"❌ RMSE >= 3.5 USD : {best_rmse:.3f} USD")
        
        with col2:
            if best_r2 > 0.75:
                st.success(f"✅ R² > 0.75 : {best_r2:.3f}")
            else:
                st.error(f"❌ R² <= 0.75 : {best_r2:.3f}")
        
        # Visualisation des prédictions
        st.markdown("## 📊 Visualisation des prédictions")
        
        # Utiliser le meilleur modèle pour les prédictions
        if best_model == 'Linear Regression':
            y_pred = trained_models[best_model].predict(scaler.transform(X_test))
        else:
            y_pred = trained_models[best_model].predict(X_test)
        
        # Graphique de dispersion
        fig = px.scatter(x=y_test, y=y_pred, 
                        title=f"Prédictions vs Réalité - {best_model}",
                        labels={'x': 'Valeurs réelles', 'y': 'Prédictions'},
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
                        title="Analyse des résidus",
                        labels={'x': 'Prédictions', 'y': 'Résidus'},
                        color_discrete_sequence=['#00D4AA'])
        fig.add_hline(y=0, line_dash="dash", line_color="red")
        fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', 
                         paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)

@st.cache_data
def train_bo1_models_exact(df):
    """Entraîne les modèles BO1 avec le code exact du notebook"""
    
    # Préparation des données pour BO1 (exactement comme dans le notebook)
    features_bo1 = [
        'passenger_count', 'hour', 'day_of_week', 'month', 'year',
        'trip_distance_miles', 'pickup_lat_fixed', 'pickup_lon_fixed', 
        'dropoff_lat_fixed', 'dropoff_lon_fixed'
    ]
    
    X_bo1 = df[features_bo1].copy()
    y_bo1 = df['fare_amount'].copy()
    
    # Nettoyage des valeurs NaN (exactement comme dans le notebook)
    X_bo1 = X_bo1.fillna(X_bo1.median())
    y_bo1 = y_bo1.fillna(y_bo1.median())
    
    # Encodage des variables catégorielles
    X_bo1['is_weekend'] = df['is_weekend'].astype(int)
    
    # Division train/test (exactement comme dans le notebook)
    X_train_bo1, X_test_bo1, y_train_bo1, y_test_bo1 = train_test_split(
        X_bo1, y_bo1, test_size=0.2, random_state=42
    )
    
    # Scaling pour Linear Regression (exactement comme dans le notebook)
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
