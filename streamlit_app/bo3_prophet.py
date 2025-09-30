"""
BO3: Prévision de la demande avec Prophet - Code exact du notebook Uber_ML_Complete_CRISP_DM.ipynb
"""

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

# Import Prophet si disponible
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

def show_bo3_demand_forecasting(df):
    """Affiche la page BO3 avec le code exact du notebook"""
    
    st.markdown('<div class="bo-header">📈 BO3: Prévision de la Demande</div>', unsafe_allow_html=True)
    
    st.markdown("""
    ## 🎯 Objectif BO3 - Prévision de la Demande
    
    **Prédire la demande de courses à l'avance pour optimiser la flotte**
    
    | Aspect | Description |
    |--------|-------------|
    | **Objectif** | Prédire la demande de courses à l'avance pour optimiser la flotte |
    | **Description** | Modélisation des séries temporelles pour anticiper les pics de demande |
    | **Impact business** | Optimisation de la flotte et réduction des coûts opérationnels |
    | **Type problème** | Prévision de séries temporelles |
    | **Variables** | pickup_datetime, patterns temporels |
    """)
    
    # Analyse spécifique BO3
    st.markdown("## 📊 Analyse temporelle (BO3)")
    
    # Agréger par jour
    daily_demand = df.groupby(df['pickup_datetime'].dt.date).size().reset_index()
    daily_demand.columns = ['date', 'demand']
    daily_demand['date'] = pd.to_datetime(daily_demand['date'])
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📅 Demande quotidienne")
        fig = px.line(daily_demand, x='date', y='demand',
                     title="Évolution de la demande quotidienne",
                     color_discrete_sequence=['#00D4AA'])
        fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📊 Demande par heure")
        hourly_demand = df.groupby('hour').size()
        fig = px.bar(x=hourly_demand.index, y=hourly_demand.values,
                    title="Demande moyenne par heure",
                    color_discrete_sequence=['#00D4AA'])
        fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
    
    # Analyse saisonnière
    st.markdown("### 🌟 Analyse saisonnière")
    
    monthly_demand = df.groupby('month').size()
    months = ['Jan', 'Fév', 'Mar', 'Avr', 'Mai', 'Jun', 
              'Jul', 'Aoû', 'Sep', 'Oct', 'Nov', 'Déc']
    
    fig = px.bar(x=months, y=monthly_demand.values,
                title="Demande par mois",
                color_discrete_sequence=['#00D4AA'])
    fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig, use_container_width=True)
    
    # Métriques BO3
    st.markdown("### 📈 Métriques BO3")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("📅 Période couverte", f"{(df['pickup_datetime'].max() - df['pickup_datetime'].min()).days} jours")
    with col2:
        st.metric("⏰ Heure de pointe", f"{df.groupby('hour').size().idxmax()}h")
    with col3:
        st.metric("📊 Demande moyenne/jour", f"{daily_demand['demand'].mean():.0f}")
    
    # Vérifier si Prophet est disponible
    if not PROPHET_AVAILABLE:
        st.error("❌ Prophet n'est pas installé. Veuillez installer Prophet avec: pip install prophet")
        return
    
    # Bouton pour entraîner Prophet
    if st.button("🚀 Entraîner Prophet BO3 (code exact du notebook)"):
        with st.spinner("🔄 Entraînement de Prophet en cours..."):
            prophet_results = train_bo3_prophet_exact(df)
        
        if prophet_results is not None:
            st.markdown("## 📊 Résultats Prophet")
            
            # Métriques
            metrics = prophet_results['metrics']
            st.markdown(f"""
            ### 📈 Métriques de performance
            - **MAPE**: {metrics['mape']:.2f}%
            - **MAE**: {metrics['mae']:.2f}
            - **RMSE**: {metrics['rmse']:.2f}
            """)
            
            # Critères de succès
            st.markdown("## ✅ Critères de succès")
            col1, col2 = st.columns(2)
            
            with col1:
                if metrics['mape'] < 15:
                    st.success(f"✅ MAPE < 15% : {metrics['mape']:.2f}%")
                else:
                    st.warning(f"⚠️ MAPE >= 15% : {metrics['mape']:.2f}%")
            
            with col2:
                st.info(f"📊 MAE : {metrics['mae']:.2f}")
            
            # Visualisation des prévisions
            st.markdown("## 📈 Visualisation des prévisions")
            
            forecast_df = prophet_results['forecast']
            historical_df = prophet_results['historical']
            
            # Graphique des prévisions
            fig = go.Figure()
            
            # Données historiques
            fig.add_trace(go.Scatter(
                x=historical_df['ds'],
                y=historical_df['y'],
                mode='lines',
                name='Données historiques',
                line=dict(color='#00D4AA', width=2)
            ))
            
            # Prévisions
            fig.add_trace(go.Scatter(
                x=forecast_df['ds'],
                y=forecast_df['yhat'],
                mode='lines',
                name='Prévisions',
                line=dict(color='#FF6B6B', width=2)
            ))
            
            # Intervalle de confiance
            fig.add_trace(go.Scatter(
                x=forecast_df['ds'],
                y=forecast_df['yhat_upper'],
                mode='lines',
                line=dict(width=0),
                showlegend=False
            ))
            
            fig.add_trace(go.Scatter(
                x=forecast_df['ds'],
                y=forecast_df['yhat_lower'],
                mode='lines',
                line=dict(width=0),
                fill='tonexty',
                fillcolor='rgba(255, 107, 107, 0.2)',
                name='Intervalle de confiance'
            ))
            
            fig.update_layout(
                title="Prévision de la demande avec Prophet",
                xaxis_title="Date",
                yaxis_title="Demande",
                height=500,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Composantes
            st.markdown("### 🔍 Composantes de la prévision")
            
            components_df = prophet_results['components']
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Tendance
                fig = px.line(components_df, x='ds', y='trend',
                             title="Tendance",
                             color_discrete_sequence=['#00D4AA'])
                fig.update_layout(height=300, plot_bgcolor='rgba(0,0,0,0)', 
                                 paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Saisonnalité hebdomadaire
                if 'weekly' in components_df.columns:
                    fig = px.line(components_df, x='ds', y='weekly',
                                 title="Saisonnalité hebdomadaire",
                                 color_discrete_sequence=['#00D4AA'])
                    fig.update_layout(height=300, plot_bgcolor='rgba(0,0,0,0)', 
                                     paper_bgcolor='rgba(0,0,0,0)')
                    st.plotly_chart(fig, use_container_width=True)
            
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
                             title="Évolution de la demande quotidienne",
                             color_discrete_sequence=['#00D4AA'])
                fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', 
                                 paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("### 📊 Demande par heure")
                hourly_demand = df.groupby('hour').size()
                fig = px.bar(x=hourly_demand.index, y=hourly_demand.values,
                            title="Demande moyenne par heure",
                            color_discrete_sequence=['#00D4AA'])
                fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', 
                                 paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig, use_container_width=True)
            
            # Analyse saisonnière
            st.markdown("### 🌟 Analyse saisonnière")
            
            monthly_demand = df.groupby('month').size()
            months = ['Jan', 'Fév', 'Mar', 'Avr', 'Mai', 'Jun', 
                      'Jul', 'Aoû', 'Sep', 'Oct', 'Nov', 'Déc']
            
            fig = px.bar(x=months, y=monthly_demand.values,
                        title="Demande par mois",
                        color_discrete_sequence=['#00D4AA'])
            fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', 
                             paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)

@st.cache_data
def train_bo3_prophet_exact(df):
    """Entraîne Prophet BO3 avec le code exact du notebook"""
    
    if not PROPHET_AVAILABLE:
        return None
    
    try:
        # Préparation des données pour Prophet (exactement comme dans le notebook)
        # Créer la colonne pickup_date
        data = df.copy()
        data['pickup_date'] = pd.to_datetime(data['pickup_datetime']).dt.date
        
        # Grouper par jour
        ts_df = data.groupby('pickup_date')['fare_amount'].mean().reset_index()
        ts_df.columns = ['ds','y']
        
        # Convertir ds en datetime sans timezone (exactement comme dans le notebook)
        ts_df['ds'] = pd.to_datetime(ts_df['ds']).dt.tz_localize(None)
        
        # Diviser en train/test
        train_size = int(len(ts_df) * 0.8)
        train_df = ts_df[:train_size]
        test_df = ts_df[train_size:]
        
        # Entraîner Prophet (exactement comme dans le notebook)
        model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=True)
        model.fit(train_df)
        
        # Faire des prévisions
        future = model.make_future_dataframe(periods=len(test_df))
        forecast = model.predict(future)
        
        # Calculer les métriques
        y_true = test_df['y'].values
        y_pred = forecast['yhat'][train_size:].values
        
        mae = np.mean(np.abs(y_true - y_pred))
        rmse = np.sqrt(np.mean((y_true - y_pred)**2))
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        metrics = {
            'mae': mae,
            'rmse': rmse,
            'mape': mape
        }
        
        # Préparer les composantes
        components_df = forecast[['ds', 'trend']].copy()
        if 'weekly' in forecast.columns:
            components_df['weekly'] = forecast['weekly']
        if 'yearly' in forecast.columns:
            components_df['yearly'] = forecast['yearly']
        
        return {
            'model': model,
            'forecast': forecast,
            'historical': ts_df,
            'metrics': metrics,
            'components': components_df
        }
        
    except Exception as e:
        st.error(f"❌ Erreur lors de l'entraînement de Prophet: {str(e)}")
        return None
