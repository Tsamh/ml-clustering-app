# Application Streamlit de déploiement des 4 modèles de clustering de l'examen :
#   - ML 4            : graines de blé (wheat seeds)
#   - ML 5            : clients d'une entreprise de télécommunications
#   - first_notebook  : publications Facebook Live de vendeurs thaïlandais (UCI)
#   - second_notebook : avis de voyageurs sur des attractions en Europe (UCI)
# Le meilleur modèle de chaque notebook est la CAH : une nouvelle observation est affectée
# à la classe dont le centroïde est le plus proche (comme pour le déploiement de ML 5).
# Interface en français par défaut, avec option anglais.
import os
import base64
import streamlit as st
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import normalize

# Dossier de l'application (les chemins marchent quel que soit le dossier de lancement)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Configuration de la page
st.set_page_config(page_title="ML Clustering App", layout="wide")


# Charger le fichier de style (style.css)
def load_css(file_name):
    with open(os.path.join(BASE_DIR, file_name), encoding='utf-8') as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css('style.css')


# =====================================================================
# Langue : français par défaut, anglais en option
# =====================================================================
TEXTS = {
    'fr': {
        'hero_sub': "Examen ML 2 : Samba Hama TRAORE",
        'stat_models': "modèles déployés", 'stat_cah': "CAH (meilleur modèle)",
        'tab_wheat': "🌾 Graines de blé", 'tab_customer': "📶 Clients télécom",
        'tab_facebook': "📺 Facebook Live (UCI)", 'tab_travel': "🧳 Avis de voyageurs (UCI)",
        'mode_label': "Interface", 'simple': "Prédiction simple", 'multiple': "Prédiction multiple",
        'badge': "Clustering · CAH",
        'cols_expected': "Colonnes attendues :",
        'sample_btn': "Télécharger un fichier CSV d'exemple",
        'upload': "Charger un fichier CSV",
        'preview': "Aperçu des données chargées :",
        'predict': "Prédire",
        'results': "Résultats des prédictions :",
        'download': "Télécharger les prédictions (CSV)",
        'spinner': "Prédiction en cours...", 'spinner_multi': "Prédictions en cours...",
        'toast': "Prédiction terminée", 'toast_multi': "Prédictions terminées",
        'error': "Le fichier ne respecte pas le format attendu : ",
        'result': "Classe prédite", 'class': "Classe",
        'footer': "Samba Hama TRAORE · Streamlit & scikit-learn",
        # Blé
        'wheat_title': "Segmentation de graines de blé",
        'wheat_text': """Ce modèle de clustering (CAH, 2 classes) regroupe les graines de blé à partir de 7 mesures
            morphologiques : surface, périmètre, compacité, longueur et largeur du grain, coefficient d'asymétrie
            et longueur du sillon.""",
        # Clients
        'customer_title': "Segmentation des clients d'un opérateur télécom",
        'customer_text': """Ce modèle de clustering (CAH, 2 classes) classe un client à partir de son comportement :
            appels échoués, plaintes, durée d'abonnement, montant facturé, temps et fréquence d'utilisation,
            SMS, numéros appelés, âge, statut et valeur client.""",
        # Facebook
        'facebook_title': "Segmentation de publications Facebook Live",
        'facebook_text': """Ce modèle de clustering (CAH, 4 classes) regroupe les publications de vendeurs thaïlandais
            de mode et de cosmétiques selon l'engagement qu'elles suscitent : commentaires, partages et réactions
            (J'aime, J'adore, Wouah, Haha, Triste, Grrr).""",
        # Voyages
        'travel_title': "Segmentation de voyageurs selon leurs avis",
        'travel_text': """Ce modèle de clustering (CAH, 2 classes) regroupe les voyageurs selon les notes moyennes
            (de 0 à 5) qu'ils donnent sur Google à 24 catégories d'attractions en Europe : églises, plages, musées,
            restaurants, parcs, jardins...""",
    },
    'en': {
        'hero_sub': "ML 2 exam: Samba Hama TRAORE",
        'stat_models': "deployed models", 'stat_cah': "HAC (best model)",
        'tab_wheat': "🌾 Wheat seeds", 'tab_customer': "📶 Telecom customers",
        'tab_facebook': "📺 Facebook Live (UCI)", 'tab_travel': "🧳 Travel reviews (UCI)",
        'mode_label': "Interface", 'simple': "Single prediction", 'multiple': "Multiple prediction",
        'badge': "Clustering · HAC",
        'cols_expected': "Expected columns:",
        'sample_btn': "Download a sample CSV file",
        'upload': "Upload a CSV file",
        'preview': "Preview of the uploaded data:",
        'predict': "Predict",
        'results': "Prediction results:",
        'download': "Download the predictions (CSV)",
        'spinner': "Predicting...", 'spinner_multi': "Running predictions...",
        'toast': "Prediction done", 'toast_multi': "Predictions done",
        'error': "The file does not match the expected format: ",
        'result': "Predicted cluster", 'class': "Cluster",
        'footer': "Samba Hama TRAORE · Streamlit & scikit-learn",
        # Wheat
        'wheat_title': "Wheat Seeds Segmentation",
        'wheat_text': """This clustering model (HAC, 2 clusters) groups wheat seeds from 7 morphological measures:
            area, perimeter, compactness, kernel length and width, asymmetry coefficient and kernel groove length.""",
        # Customers
        'customer_title': "Telecom Customer Segmentation",
        'customer_text': """This clustering model (HAC, 2 clusters) assigns a customer to a segment from their behaviour:
            call failures, complaints, subscription length, charge amount, usage time and frequency, SMS,
            distinct called numbers, age, status and customer value.""",
        # Facebook
        'facebook_title': "Facebook Live Posts Segmentation",
        'facebook_text': """This clustering model (HAC, 4 clusters) groups the posts of Thai fashion and cosmetics
            sellers by the engagement they get: comments, shares and reactions (like, love, wow, haha, sad, angry).""",
        # Travel
        'travel_title': "Traveller Segmentation from Reviews",
        'travel_text': """This clustering model (HAC, 2 clusters) groups travellers by the average Google ratings
            (0 to 5) they give to 24 categories of attractions in Europe: churches, beaches, museums, restaurants,
            parks, gardens...""",
    },
}

# Nom et description de chaque classe (interprétation faite dans les notebooks)
CLASSES = {
    'wheat': {
        0: {'fr': ("Petites graines", "Surface, périmètre et longueur du grain plus faibles."),
            'en': ("Small seeds", "Lower area, perimeter and kernel length.")},
        1: {'fr': ("Grosses graines", "Grains plus grands : surface ≈ 18,4 contre ≈ 13,2."),
            'en': ("Large seeds", "Bigger kernels: area ≈ 18.4 vs ≈ 13.2.")},
    },
    'customer': {
        0: {'fr': ("Client non fidèle", "Client presque inactif : très peu d'appels, de SMS et de valeur client."),
            'en': ("Non-loyal customer", "Almost inactive customer: very few calls, SMS and low customer value.")},
        1: {'fr': ("Client fidèle", "Client actif : utilisation fréquente des services et forte valeur client."),
            'en': ("Loyal customer", "Active customer: frequent use of the services and high customer value.")},
    },
    'facebook': {
        0: {'fr': ("Peu ou pas d'interaction", "Publication sans réaction, ou surtout partagée mais peu aimée."),
            'en': ("Little or no interaction", "Post with no reaction, or mostly shared but rarely liked.")},
        1: {'fr': ("Live très engageant", "Énormément de commentaires et de partages : surtout des vidéos en direct."),
            'en': ("Highly engaging live", "Lots of comments and shares: mostly live videos.")},
        2: {'fr': ("Publication appréciée", "Beaucoup de J'aime, peu de commentaires : surtout des photos."),
            'en': ("Liked post", "Many likes, few comments: mostly photos.")},
        3: {'fr': ("Cas isolé", "Une seule réaction « J'adore » ou un seul commentaire."),
            'en': ("Isolated case", "A single \"love\" reaction or a single comment.")},
    },
    'travel': {
        0: {'fr': ("Ville et culture", "Préfère les centres commerciaux, restaurants, théâtres, musées et pubs."),
            'en': ("City and culture", "Prefers malls, restaurants, theatres, museums and pubs.")},
        1: {'fr': ("Détente et nature", "Préfère les jardins, spas, boulangeries, points de vue et monuments."),
            'en': ("Relaxation and nature", "Prefers gardens, spas, bakeries, view points and monuments.")},
    },
}

# Libellés des variables dans le formulaire
LABELS = {
    'fr': {
        # Blé
        'area A': "Surface", 'perimeter': "Périmètre", 'compactness': "Compacité",
        'length of kernel': "Longueur du grain", 'width of kernel': "Largeur du grain",
        'asymmetry coefficient': "Coefficient d'asymétrie", 'length of kernel groove': "Longueur du sillon",
        # Clients
        'Call  Failure': "Appels échoués", 'Complains': "Plaintes (0 / 1)", 'Subscription  Length': "Durée d'abonnement (mois)",
        'Charge  Amount': "Montant facturé", 'Seconds of Use': "Temps d'utilisation (s)", 'Frequency of use': "Fréquence d'utilisation",
        'Frequency of SMS': "Fréquence des SMS", 'Distinct Called Numbers': "Numéros distincts appelés", 'Age Group': "Tranche d'âge",
        'Status': "Statut", 'Age': "Âge", 'Customer Value': "Valeur client",
        # Facebook
        'num_comments': "Commentaires", 'num_shares': "Partages", 'num_likes': "J'aime", 'num_loves': "J'adore",
        'num_wows': "Wouah", 'num_hahas': "Haha", 'num_sads': "Triste", 'num_angrys': "Grrr",
        # Voyages
        'churches': "Églises", 'resorts': "Stations balnéaires", 'beaches': "Plages", 'parks': "Parcs",
        'theatres': "Théâtres", 'museums': "Musées", 'malls': "Centres commerciaux", 'zoo': "Zoos",
        'restaurants': "Restaurants", 'pubs_bars': "Pubs / bars", 'local_services': "Services locaux",
        'burger_pizza_shops': "Burgers / pizzerias", 'hotels_other_lodgings': "Hôtels / hébergements",
        'juice_bars': "Bars à jus", 'art_galleries': "Galeries d'art", 'dance_clubs': "Boîtes de nuit",
        'swimming_pools': "Piscines", 'gyms': "Salles de sport", 'bakeries': "Boulangeries",
        'beauty_spas': "Beauté et spas", 'cafes': "Cafés", 'view_points': "Points de vue",
        'monuments': "Monuments", 'gardens': "Jardins",
    },
    'en': {
        'area A': "Area", 'perimeter': "Perimeter", 'compactness': "Compactness",
        'length of kernel': "Kernel length", 'width of kernel': "Kernel width",
        'asymmetry coefficient': "Asymmetry coefficient", 'length of kernel groove': "Kernel groove length",
        'Call  Failure': "Call failures", 'Complains': "Complaints (0 / 1)", 'Subscription  Length': "Subscription length (months)",
        'Charge  Amount': "Charge amount", 'Seconds of Use': "Seconds of use", 'Frequency of use': "Frequency of use",
        'Frequency of SMS': "Frequency of SMS", 'Distinct Called Numbers': "Distinct called numbers", 'Age Group': "Age group",
        'Status': "Status", 'Age': "Age", 'Customer Value': "Customer value",
        'num_comments': "Comments", 'num_shares': "Shares", 'num_likes': "Likes", 'num_loves': "Loves",
        'num_wows': "Wows", 'num_hahas': "Hahas", 'num_sads': "Sads", 'num_angrys': "Angrys",
    },
}

# Sélecteurs de langue et de thème (en haut à droite)
_, col_lang, col_theme = st.columns([5.6, 1.4, 1], vertical_alignment='center')
with col_lang:
    st.segmented_control('Langue / Language', ['fr', 'en'], default='fr', key='lang',
                         format_func=lambda l: {'fr': 'Français', 'en': 'English'}[l],
                         label_visibility='collapsed')
with col_theme:
    st.segmented_control('Thème / Theme', ['light', 'dark'], default='light', key='theme',
                         format_func=lambda m: {'light': '☀️', 'dark': '🌙'}[m],
                         label_visibility='collapsed')
LANG = st.session_state.get('lang') or 'fr'

# Mode sombre : on ajoute le fichier dark.css par-dessus style.css
if st.session_state.get('theme') == 'dark':
    load_css('dark.css')


# Texte dans la langue choisie
def t(key):
    return TEXTS[LANG][key]


# Libellé d'une variable dans la langue choisie (nom de la colonne par défaut)
def t_label(col):
    if LANG == 'en' and col in LABELS['en']:
        return LABELS['en'][col]
    if LANG == 'en':
        return col.replace('_', ' ').capitalize()
    return LABELS['fr'].get(col, col)


# Nom et description d'une classe dans la langue choisie
def t_class(dataset, k):
    return CLASSES[dataset][int(k)][LANG]


# Afficher une carte (image + titre + description)
def card(image, title, text, badge, color, bg):
    with open(os.path.join(BASE_DIR, 'images', image), 'rb') as f:
        img = base64.b64encode(f.read()).decode()
    st.markdown(f"""
    <div class="card">
      <div class="card-img" style="background:{bg}"><img src="data:image/svg+xml;base64,{img}"/></div>
      <div class="card-body">
        <span class="badge" style="background:{color}">{badge}</span>
        <h3>{title}</h3>
        <p>{text}</p>
      </div>
    </div>""", unsafe_allow_html=True)


# Bannière d'accueil
def banner():
    st.markdown(f"""
    <div class="hero">
      <div class="hero-title">Machine Learning Clustering App</div>
      <div class="hero-sub">{t('hero_sub')}</div>
      <div class="hero-stats">
        <div><b>4</b><span>{t('stat_models')}</span></div>
        <div><b>4</b><span>{t('stat_cah')}</span></div>
      </div>
    </div>""", unsafe_allow_html=True)


# Carte de résultat d'une prédiction simple
def result_card(label, value, text, color):
    st.markdown(f"""
    <div class="result" style="--accent:{color}">
      <span class="result-label">{label}</span>
      <span class="result-value">{value}</span>
      <span class="result-text">{text}</span>
    </div>""", unsafe_allow_html=True)


# Colonnes attendues pour la prédiction multiple
def cols_hint(cols):
    tags = ''.join(f'<span>{c}</span>' for c in cols)
    st.markdown(f'{t("cols_expected")}<div class="cols-hint">{tags}</div>', unsafe_allow_html=True)


# Pied de page
def footer():
    st.markdown(f'<div class="footer">{t("footer")}</div>', unsafe_allow_html=True)


# Choisir l'interface simple ou multiple
def choose_mode(key):
    mode = st.segmented_control(t('mode_label'), ['simple', 'multiple'], default='simple',
                                format_func=t, key=key)
    return mode if mode is not None else 'simple'


# Bouton de téléchargement d'un fichier csv d'exemple
def sample_button(file_name, key):
    path = os.path.join(BASE_DIR, 'samples', file_name)
    with open(path, 'rb') as f:
        st.download_button(t('sample_btn'), data=f.read(), file_name=file_name,
                           mime='text/csv', key=key)


# Afficher les résultats de la prédiction multiple et le bouton de téléchargement
def show_csv_predictions(df_pred, key):
    st.write(t('results'))
    st.dataframe(df_pred)
    # Télécharger le fichier des prédictions
    st.download_button(label=t('download'),
                       data=df_pred.to_csv(index=False).encode('utf-8'),
                       file_name='predictions.csv',
                       mime='text/csv', key=key)


# Charger les objets sauvegardés (une seule fois grâce au cache)
@st.cache_resource
def load_objects(folder):
    folder = os.path.join(BASE_DIR, folder)
    # importer le best modèle (centroïdes des classes de la CAH)
    best_model = joblib.load(os.path.join(folder, 'best_model.joblib'))
    # importer les colonnes attendues
    colonnes = joblib.load(os.path.join(folder, 'colonnes.joblib'))
    # importer les médianes (valeurs par défaut du formulaire)
    medianes = joblib.load(os.path.join(folder, 'medianes.joblib'))
    return best_model, colonnes, medianes


# Fonction de prédiction
def Pred_func(model, values, normaliser):
    # vecteur des valeurs numériques (même ordre que dans le notebook)
    x_new = np.array(values, dtype=float).reshape(1, -1)  # convertir en un 2D array
    # normaliser (comme dans le notebook : normalize de sklearn)
    if normaliser:
        x_new = normalize(x_new)
    # Prédire la classe (centroïde le plus proche)
    return int(model.predict(x_new)[0])


# Fonction de prédiction multiple
def Pred_func_csv(df, model, colonnes, normaliser, dataset):
    classes, profils = [], []
    # Boucle sur les lignes du dataframe
    for row in df.iloc[:, :len(colonnes)].values:
        k = Pred_func(model, row, normaliser)
        classes.append(k)
        profils.append(t_class(dataset, k)[0])
    df['Classe_Prediction'] = classes
    df['Profil'] = profils
    return df


# Contenu d'un onglet : carte, prédiction simple ou multiple
def model_tab(dataset, folder, normaliser, image, color, bg, n_cols):
    model, colonnes, medianes = load_objects(folder)
    card(image, t(f'{dataset}_title'), t(f'{dataset}_text'), t('badge'), color, bg)
    mode = choose_mode(f'{dataset}_mode')

    # prédiction simple
    if mode == 'simple':
        with st.form(f'{dataset}_form_simple'):
            cols = st.columns(n_cols)
            values = []
            # Un champ par variable, pré-rempli avec la médiane
            for i, col in enumerate(colonnes):
                with cols[i % n_cols]:
                    values.append(st.number_input(t_label(col), min_value=0.0, value=float(medianes[col]),
                                                  step=0.01, format='%.2f', key=f'{dataset}_{i}'))
            submit = st.form_submit_button(t('predict'))

        if submit:
            with st.spinner(t('spinner')):
                k = Pred_func(model, values, normaliser)
            name, text = t_class(dataset, k)
            result_card(t('result'), f"{t('class')} {k} · {name}", text, color)
            st.toast(t('toast'), icon='✅')

    # prédiction multiple
    else:
        cols_hint(colonnes)
        sample_button(f'{dataset}_sample.csv', f'{dataset}_sample')
        file = st.file_uploader(t('upload'), type=['csv'], key=f'{dataset}_file')

        if file is not None:
            # Lire le fichier csv
            df = pd.read_csv(file)
            st.write(t('preview'))
            st.dataframe(df.head())

            if st.button(t('predict'), key=f'{dataset}_predict'):
                try:
                    with st.spinner(t('spinner_multi')):
                        df_pred = Pred_func_csv(df, model, colonnes, normaliser, dataset)
                    show_csv_predictions(df_pred, f'{dataset}_download')
                    st.toast(t('toast_multi'), icon='✅')
                except Exception as e:
                    st.error(f"{t('error')}{e}")


# =====================================================================
# Interface
# =====================================================================
# Titre de l'application
banner()

# Créer les onglets (un par modèle)
tab_wheat, tab_customer, tab_facebook, tab_travel = st.tabs(
    [t('tab_wheat'), t('tab_customer'), t('tab_facebook'), t('tab_travel')])

# ---------------- Onglet 1 : Blé (ML 4, données brutes) ----------------
with tab_wheat:
    model_tab('wheat', 'wheat', False, 'wheat.svg', '#d4a106', '#fff6dc', 2)

# ---------------- Onglet 2 : Clients (ML 5, données normalisées) ----------------
with tab_customer:
    model_tab('customer', 'customer', True, 'customer.svg', '#7b5cd6', '#f2eef9', 3)

# ---------------- Onglet 3 : Facebook Live (données normalisées) ----------------
with tab_facebook:
    model_tab('facebook', 'facebook', True, 'facebook.svg', '#e0457b', '#fdecef', 2)

# ---------------- Onglet 4 : Voyageurs (données normalisées) ----------------
with tab_travel:
    model_tab('travel', 'travel', True, 'travel.svg', '#2e8b57', 'linear-gradient(#7dd3fc, #e0f2fe)', 4)

# Pied de page
footer()

# Quand on clique dans un champ, son contenu est sélectionné : la nouvelle valeur saisie remplace directement l'ancienne
st.iframe("""
<script>
const doc = window.parent.document;
// Ce composant est recréé quand la page change (ex. passage en mode sombre) :
// on retire l'ancien écouteur et on installe le nouveau à chaque chargement
if (doc.selectOnFocusHandler) {
    doc.removeEventListener('focusin', doc.selectOnFocusHandler);
}
doc.selectOnFocusHandler = (e) => {
    const el = e.target;
    if (el.tagName === 'INPUT' && (el.type === 'number' || el.type === 'text')) {
        window.parent.setTimeout(() => el.select(), 0);
    }
};
doc.addEventListener('focusin', doc.selectOnFocusHandler);
</script>""", height=1)
