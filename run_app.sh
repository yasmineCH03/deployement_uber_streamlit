#!/bin/bash

echo "🚕 Lancement de l'application Uber ML Analytics Dashboard..."
echo ""
echo "📋 Vérification des prérequis..."

# Vérifier si Python est installé
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 n'est pas installé"
    echo "💡 Veuillez installer Python3"
    exit 1
fi

# Vérifier si le fichier de données existe
if [ ! -f "datauber.csv" ]; then
    echo "❌ Fichier 'datauber.csv' non trouvé"
    echo "💡 Veuillez vous assurer que le fichier de données est dans le même dossier"
    exit 1
fi

echo "✅ Python3 détecté"
echo "✅ Fichier de données trouvé"
echo ""

echo "🔄 Installation des dépendances..."
pip3 install -r requirements.txt

echo ""
echo "🚀 Lancement de l'application Streamlit..."
echo "📱 L'application sera accessible à l'adresse : http://localhost:8501"
echo ""
echo "⏹️  Pour arrêter l'application, appuyez sur Ctrl+C"
echo ""

streamlit run app.py
