## 🔬 HistoPath AI : Détection du Cancer par Deep Learning

## 📝 Présentation du projet
Ce projet vise à assister le diagnostic médical en identifiant des cellules cancéreuses à partir d'images histopathologiques. L'enjeu majeur ici est la sensibilité (Recall) : minimiser le risque de ne pas détecter une cellule maligne (Faux Négatifs).

L'application repose sur un réseau de neurones convolutifs (CNN) optimisé pour traiter des images de biopsies et fournir une prédiction en temps réel via une interface web interactive.

## 📊 Performance et Résultats

Après une phase d'expérimentation comparant plusieurs architectures (Simple CNN, Dropout CNN, EfficientNetB0), le modèle Simple CNN a été retenu pour sa stabilité et sa capacité de généralisation.

Chiffres clés (Jeu de test) :
Accuracy Globale : 83.13%

Recall (Classe Cancer) : 92% 🏆 (Indique que 92% des cas de cancer sont correctement identifiés)

AUC-ROC : 0.9159 (Excellente capacité de distinction entre les classes)

Précision (Classe Cancer) : 77%

Note stratégique : Nous avons délibérément utilisé des poids de classe ({0: 1.0, 1: 3.0}) lors de l'entraînement pour pénaliser plus lourdement les erreurs sur la classe cancéreuse, garantissant ainsi un haut niveau de détection.

## 🛠️ Installation et Utilisation

1. Préparation de l'environnement
# Cloner le projet
git clone https://github.com/votre-pseudo/HistoPath-AI.git
cd HistoPath-AI

# Créer un environnement virtuel
python -m venv venv

# Activer l'environnement
# Sur Windows :
.\venv\Scripts\activate
# Sur Mac/Linux :
source venv/bin/activate

# Installer les dépendances
pip install -r requirements.txt

2. Entraînement et Évaluation

Si vous souhaitez réentraîner le modèle ou voir les performances :
python src/train.py
python src/evaluate.py

3. Lancer l'Application (Dashboard)
Pour tester le modèle sur vos propres images :
streamlit run app.py