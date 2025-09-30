# 🚕 Uber ML Analytics Dashboard

## 📋 Description

Application Streamlit complète pour l'analyse et la modélisation des données Uber avec la méthodologie CRISP-DM. Cette application utilise **exactement le même code** que le notebook `Uber_ML_Complete_CRISP_DM.ipynb` de vos coéquipiers.

## 🎯 Objectifs Business (BO)

### 💰 BO1 - Optimisation des tarifs
- **Modèles**: Linear Regression, Decision Tree, Random Forest, Gradient Boosting
- **Métrique cible**: RMSE < 3.5 USD, R² > 0.75
- **Impact**: Maximiser les revenus tout en restant compétitif

### 🗺️ BO2 - Réduction du temps d'attente
- **Modèle**: K-Means avec PCA et t-SNE
- **Métrique cible**: Silhouette Score > 0.6
- **Impact**: Optimisation de la répartition géographique des chauffeurs

### 📈 BO3 - Prévision de la demande
- **Modèle**: Prophet pour séries temporelles
- **Métrique cible**: MAPE < 15%
- **Impact**: Optimisation de la flotte et réduction des coûts

### ⏱️ BO4 - Prédiction ETA
- **Modèle**: XGBoost Regressor optimisé
- **Métrique cible**: MAE < 3 minutes, R² > 0.70
- **Impact**: Amélioration de l'expérience client

## 🚀 Installation et Lancement

### Prérequis
- Python 3.8+
- Fichier `datauber.csv` dans le dossier parent

### Installation automatique (Windows)
```bash
run_app.bat
```

### Installation manuelle
```bash
pip install -r requirements.txt
streamlit run main.py
```

## 📁 Structure du Projet

```
streamlit_app/
├── main.py                 # Application principale
├── bo1_models.py          # BO1 - Modèles de tarification
├── bo2_clustering.py       # BO2 - Clustering géographique
├── bo3_prophet.py         # BO3 - Prévision avec Prophet
├── bo4_xgboost.py         # BO4 - Prédiction ETA avec XGBoost
├── requirements.txt        # Dépendances Python
├── .streamlit/
│   └── config.toml        # Configuration Streamlit
├── run_app.bat           # Script de lancement Windows
└── README.md             # Documentation
```

## 🎨 Thème

L'application utilise un thème Uber dark personnalisé avec :
- Couleur principale : #00D4AA (vert Uber)
- Arrière-plan : #0E1117 (noir)
- Interface moderne et professionnelle

## 📊 Fonctionnalités

### 🏠 Page d'accueil
- Métriques principales du dataset
- Graphiques de synthèse
- Vue d'ensemble du projet

### 📈 Business Understanding
- Contexte métier Uber
- Objectifs et critères de succès
- Problématiques identifiées

### 📊 Data Understanding
- Structure du dataset
- Types de données
- Statistiques descriptives

### 💰 BO1: Modèles de Tarification
- Entraînement de 4 modèles
- Comparaison des performances
- Visualisation des prédictions
- Critères de succès

### 🗺️ BO2: Clustering Géographique
- Optimisation du nombre de clusters
- Cartes géospatiales interactives
- Analyse PCA et t-SNE
- Statistiques par cluster

### 📈 BO3: Prévision Demande
- Modélisation Prophet
- Prévisions temporelles
- Composantes de saisonnalité
- Analyse des tendances

### ⏱️ BO4: Prédiction ETA
- Modèle XGBoost optimisé
- Prédictions de temps d'arrivée
- Importance des features
- Métriques de performance

## 🔧 Code Technique

### Nettoyage des données
- Traitement des valeurs manquantes
- Correction des coordonnées géographiques
- Feature engineering (Haversine, temporel, business)
- Winsorisation des outliers

### Modélisation
- **BO1**: Régression avec 4 algorithmes
- **BO2**: Clustering avec optimisation silhouette
- **BO3**: Séries temporelles avec Prophet
- **BO4**: Régression avancée avec XGBoost

### Métriques
- RMSE, MAE, R² pour la régression
- Silhouette Score pour le clustering
- MAPE pour les séries temporelles
- Cross-validation pour la robustesse

## 📱 Accès

L'application est accessible à l'adresse : http://localhost:8501

## ⚠️ Notes Importantes

- Cette application utilise **exactement le même code** que le notebook de vos coéquipiers
- Tous les modèles et techniques sont identiques
- Les métriques et critères de succès sont conservés
- L'interface est optimisée pour la validation technique et commerciale

## 🎓 Validation

Cette application est conçue pour la validation technique et commerciale avec votre professeur, incluant :
- Démonstration des 4 BO
- Résultats et métriques détaillés
- Visualisations interactives
- Interface professionnelle


