# app_streamlit.py
# ==========================================
import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ==============================
# Charger le modèle entraîné
# ==============================
model = joblib.load("churn_model.pkl")

# ==============================
# Titre et description
# ==============================
st.title("📊 Prédiction du churn des clients Expresso")
st.write("""
Cette application permet de prédire si un client Expresso est susceptible de **churner** (partir vers un autre opérateur).
Veuillez entrer les informations du client ci-dessous 👇
""")

# ==============================
# Fonction d'entrée utilisateur
# ==============================
def user_input_features():
    REGION = st.selectbox("Région du client (REGION)", [0, 1, 2, 3, 4, 5])
    TENURE = st.number_input("Durée dans le réseau (TENURE)", min_value=0.0)
    MONTANT = st.number_input("Montant de recharge (MONTANT)", min_value=0.0)
    FREQUENCE_RECH = st.number_input("Nombre de recharges (FREQUENCE_RECH)", min_value=0.0)
    REVENUE = st.number_input("Revenu mensuel du client (REVENUE)", min_value=0.0)
    ARPU_SEGMENT = st.number_input("Revenu sur 90 jours / 3 (ARPU_SEGMENT)", min_value=0.0)
    FREQUENCE = st.number_input("Nombre de fois que le client a fait un revenu (FREQUENCE)", min_value=0.0)
    DATA_VOLUME = st.number_input("Volume de données utilisé (DATA_VOLUME)", min_value=0.0)
    ON_NET = st.number_input("Appels inter Expresso (ON_NET)", min_value=0.0)
    ORANGE = st.number_input("Appels vers Orange (ORANGE)", min_value=0.0)
    TIGO = st.number_input("Appels vers Tigo (TIGO)", min_value=0.0)
    ZONE1 = st.number_input("Appels vers Zone 1 (ZONE1)", min_value=0.0)
    ZONE2 = st.number_input("Appels vers Zone 2 (ZONE2)", min_value=0.0)
    MRG = st.selectbox("Client MRG (0 = Non, 1 = Oui)", [0, 1])
    REGULARITY = st.number_input("Régularité du client sur 90 jours (REGULARITY)", min_value=0.0)
    TOP_PACK = st.selectbox("Pack le plus activé (TOP_PACK)", [0, 1, 2, 3, 4, 5])
    FREQ_TOP_PACK = st.number_input("Fréquence d'activation des top packs (FREQ_TOP_PACK)", min_value=0.0)

    # Rassembler toutes les features dans le même ordre que celui du modèle
    data = {
        'REGION': REGION,
        'TENURE': TENURE,
        'MONTANT': MONTANT,
        'FREQUENCE_RECH': FREQUENCE_RECH,
        'REVENUE': REVENUE,
        'ARPU_SEGMENT': ARPU_SEGMENT,
        'FREQUENCE': FREQUENCE,
        'DATA_VOLUME': DATA_VOLUME,
        'ON_NET': ON_NET,
        'ORANGE': ORANGE,
        'TIGO': TIGO,
        'ZONE1': ZONE1,
        'ZONE2': ZONE2,
        'MRG': MRG,
        'REGULARITY': REGULARITY,
        'TOP_PACK': TOP_PACK,
        'FREQ_TOP_PACK': FREQ_TOP_PACK
    }

    features = pd.DataFrame(data, index=[0])
    return features

# ==============================
# Récupération des entrées utilisateur
# ==============================
input_df = user_input_features()

# ==============================
# Affichage des données saisies
# ==============================
st.subheader("🧾 Données saisies :")
st.write(input_df)

# ==============================
# Prédiction
# ==============================
if st.button("🔍 Prédire le churn"):
    prediction = model.predict(input_df)
    prediction_proba = model.predict_proba(input_df)

    st.subheader("Résultat de la prédiction :")

    if prediction[0] == 1:
        st.error("⚠️ Ce client est **susceptible de churner**.")
    else:
        st.success("✅ Ce client n'est **pas susceptible de churner**.")

    st.subheader("Probabilités de churn :")

    # ✅ Gestion sécurisée des cas où le modèle n’a qu’une seule classe
    if prediction_proba.shape[1] == 2:
        st.write(f"Non churn : {prediction_proba[0][0]*100:.2f}%")
        st.write(f"Churn : {prediction_proba[0][1]*100:.2f}%")
    else:
        unique_class = model.classes_[0]
        st.info(f"Le modèle ne contient qu’une seule classe apprise : **{unique_class}**")
        st.write(f"Probabilité associée : {prediction_proba[0][0]*100:.2f}%")

# ==============================
# Fin du script
# ==============================
