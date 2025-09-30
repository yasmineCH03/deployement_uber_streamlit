@echo off
echo 🚕 Lancement de l'application Uber ML Analytics Dashboard...
echo.
echo 📋 Vérification des prérequis...

REM Vérifier si Python est installé
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python n'est pas installé ou pas dans le PATH
    echo 💡 Veuillez installer Python depuis https://python.org
    pause
    exit /b 1
)

REM Vérifier si le fichier de données existe
if not exist "..\datauber.csv" (
    if not exist "datauber.csv" (
        echo ❌ Fichier 'datauber.csv' non trouvé
        echo 💡 Veuillez vous assurer que le fichier de données est dans le dossier parent
        pause
        exit /b 1
    )
)

echo ✅ Python détecté
echo ✅ Fichier de données trouvé
echo.

echo 🔄 Installation des dépendances (incluant Prophet et XGBoost)...
pip install -r requirements.txt

echo.
echo 🚀 Lancement de l'application Streamlit avec modèles ML...
echo 📱 L'application sera accessible à l'adresse : http://localhost:8501
echo.
echo 🤖 Cette version utilise EXACTEMENT le même code que le notebook de vos coéquipiers
echo ⏹️  Pour arrêter l'application, appuyez sur Ctrl+C
echo.

streamlit run main.py

pause
