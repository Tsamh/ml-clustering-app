#  Machine Learning Clustering App

Application Streamlit qui déploie les 4 modèles de clustering de l'examen de Machine Learning 2 (Samba Hama TRAORE).

L'interface est en **français** par défaut ; un sélecteur en haut à droite permet de passer en **anglais**, et un autre de basculer entre le mode **clair** (☀️) et le mode **sombre** (🌙).

| Onglet | Données | Meilleur modèle | Classes |
|---|---|---|---|
|  Graines de blé | Wheat seeds (ML 4) | CAH, 2 classes (silhouette ≈ 0,51) | Petites graines / Grosses graines |
|  Clients télécom | Customer dataset (ML 5) | CAH, 2 classes (silhouette ≈ 0,89) | Client non fidèle / Client fidèle |
|  Facebook Live | [Facebook Live Sellers in Thailand](https://archive.ics.uci.edu/dataset/488/facebook+live+sellers+in+thailand) (UCI) | CAH, 4 classes (silhouette ≈ 0,78) | Peu ou pas d'interaction / Live très engageant / Publication appréciée / Cas isolé |
|  Avis de voyageurs | [Travel Review Ratings](https://archive.ics.uci.edu/dataset/485/tarvel+review+ratings) (UCI) | CAH, 2 classes (silhouette ≈ 0,17) | Ville et culture / Détente et nature |

La CAH ne sait pas prédire la classe d'une nouvelle observation : comme pour le déploiement de ML 5, chaque nouvelle observation est affectée à la classe dont le **centroïde** est le plus proche (`NearestCentroid`).

Chaque onglet propose :
- **Prédiction simple** : un formulaire pour classer une seule observation (pré-rempli avec les médianes) ;
- **Prédiction multiple** : l'upload d'un fichier CSV (un exemple est téléchargeable dans l'app, voir aussi le dossier `samples/`), avec téléchargement des prédictions.

## Structure

```
app.py               # application Streamlit
style.css            # style de l'interface
dark.css             # mode sombre (chargé quand on choisit 🌙)
.streamlit/config.toml  # thème
requirements.txt
images/              # illustrations des cartes
samples/             # fichiers CSV d'exemple pour la prédiction multiple
wheat/  customer/  facebook/  travel/
    best_model.joblib  colonnes.joblib  medianes.joblib
```

## Lancer en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Déployer sur Streamlit Community Cloud

1. Aller sur [share.streamlit.io](https://share.streamlit.io) → **Create app** → **Deploy a public app from GitHub**.
2. Choisir ce dépôt, la branche `main` et le fichier principal `app.py`.
3. Cliquer sur **Deploy**.

## Licence

Distribué sous licence [Apache 2.0](LICENSE).
