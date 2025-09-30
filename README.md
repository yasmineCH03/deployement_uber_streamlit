# 🚕 Uber ML Analytics Dashboard

## 📋 Description

Application Streamlit interactive pour l'analyse des données Uber avec 4 objectifs business (BO) :

- **BO1** - Optimisation des tarifs
- **BO2** - Segmentation géographique pour réduire les temps d'attente
- **BO3** - Prévision de la demande
- **BO4** - Prédiction du temps estimé d'arrivée (ETA)

## 🚀 Installation et lancement

### Prérequis
- Python 3.8+
- Fichier `datauber.csv` dans le même dossier

### Installation
```bash
pip install -r requirements.txt
```

### Lancement local
```bash
streamlit run app.py
```

L'application sera accessible à l'adresse : http://localhost:8501

## 📊 Fonctionnalités

### 🏠 Page d'accueil
- Vue d'ensemble des métriques principales
- Graphiques de synthèse
- Présentation des 4 objectifs business

### 📈 Business Understanding
- Contexte métier Uber
- Définition des 4 BO
- Critères de succès et métriques

### 📊 Data Understanding
- Analyse de la structure des données
- Statistiques descriptives
- Détection des valeurs manquantes
- Visualisations exploratoires

### 💰 BO1: Optimisation des tarifs
- Analyse des tarifs par facteurs (heure, jour, distance)
- Relation distance-tarif
- Métriques de performance

### 🗺️ BO2: Segmentation géographique
- Carte interactive des points de pickup
- Analyse par zones géographiques
- Patterns temporels par zone

### 📈 BO3: Prévision de la demande
- Analyse temporelle de la demande
- Patterns saisonniers
- Comparaison week-end vs semaine

### ⏱️ BO4: Prédiction ETA
- Analyse des distances de trajet
- Estimation des temps de trajet
- Métriques de performance ETA

## 🛠️ Technologies utilisées

- **Streamlit** - Interface web interactive
- **Pandas** - Manipulation des données
- **Plotly** - Visualisations interactives
- **NumPy** - Calculs numériques
- **Scikit-learn** - Machine Learning (préparé pour l'extension)

## 📁 Structure des fichiers

```
├── app.py                 # Application Streamlit principale
├── requirements.txt       # Dépendances Python
├── .streamlit/
│   └── config.toml       # Configuration Streamlit
├── README.md             # Documentation
└── datauber.csv          # Dataset Uber (à fournir)
```

## 🔧 Configuration

Le fichier `.streamlit/config.toml` contient la configuration de l'application :
- Thème personnalisé
- Configuration du serveur
- Paramètres de sécurité

## 📈 Extensions possibles

- Intégration des modèles ML du notebook
- Prédictions en temps réel
- Export des analyses
- Authentification utilisateur
- Base de données pour la persistance

## 🤝 Contribution

Pour contribuer au projet :
1. Fork le repository
2. Créer une branche feature
3. Commiter les changements
4. Pousser vers la branche
5. Créer une Pull Request

## 📄 Licence

Ce projet est sous licence MIT.
