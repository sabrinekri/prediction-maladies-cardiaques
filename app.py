import streamlit as st
import pandas as pd
import pickle
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Heart Disease Predictor", page_icon="🫀", layout="centered")

st.markdown("""
<style>
.risk-high {
    background: #450a0a; border: 2px solid #ef4444;
    border-radius: 10px; padding: 20px; text-align: center;
}
.risk-low {
    background: #052e16; border: 2px solid #22c55e;
    border-radius: 10px; padding: 20px; text-align: center;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    with open('logistic_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('feature_names.pkl', 'rb') as f:
        feature_cols = pickle.load(f)
    return model, scaler, feature_cols

try:
    model, scaler, feature_cols = load_model()
except FileNotFoundError as e:
    st.error(f"❌ Fichier introuvable : `{e}`")
    st.info("Lance d'abord le notebook pour générer les fichiers pickle.")
    st.stop()

st.markdown("# 🫀 Heart Disease Predictor")
st.caption("Renseignez les informations du patient pour prédire le risque de maladie cardiaque.")
st.divider()

with st.form("patient_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Informations générales**")
        bmi          = st.number_input("BMI", 10.0, 60.0, 25.0, 0.1)
        sex          = st.selectbox("Sexe", ["Female", "Male"])
        age_category = st.selectbox("Tranche d'âge", [
            "18-24","25-29","30-34","35-39","40-44","45-49",
            "50-54","55-59","60-64","65-69","70-74","75-79","80 or older"
        ])
        race = st.selectbox("Race", [
            "White","Black","Asian","Hispanic",
            "American Indian/Alaskan Native","Other"
        ])

    with col2:
        st.markdown("**Santé & habitudes**")
        smoking      = st.selectbox("Fumeur ?", ["No", "Yes"])
        alcohol      = st.selectbox("Alcool ?", ["No", "Yes"])
        stroke       = st.selectbox("AVC antérieur ?", ["No", "Yes"])
        diabetic     = st.selectbox("Diabétique ?", [
            "No","Yes","No, borderline diabetes","Yes (during pregnancy)"
        ])
        physical_act = st.selectbox("Activité physique ?", ["Yes", "No"])
        gen_health   = st.selectbox("Santé générale", [
            "Excellent","Very good","Good","Fair","Poor"
        ])

    with col3:
        st.markdown("**Santé physique & mentale**")
        physical_health = st.slider("Mauvaise santé physique (jours/30)", 0, 30, 0)
        mental_health   = st.slider("Mauvaise santé mentale (jours/30)", 0, 30, 0)
        sleep_time      = st.slider("Heures de sommeil / nuit", 1, 24, 7)
        diff_walking    = st.selectbox("Difficulté à marcher ?", ["No", "Yes"])
        asthma          = st.selectbox("Asthme ?", ["No", "Yes"])
        kidney          = st.selectbox("Maladie rénale ?", ["No", "Yes"])
        skin_cancer     = st.selectbox("Cancer de la peau ?", ["No", "Yes"])

    submitted = st.form_submit_button("🔍 Prédire le risque cardiaque", use_container_width=True)

if submitted:
    patient = {
        'BMI'             : bmi,
        'Smoking'         : 1 if smoking == "Yes" else 0,
        'AlcoholDrinking' : 1 if alcohol == "Yes" else 0,
        'Stroke'          : 1 if stroke == "Yes" else 0,
        'PhysicalHealth'  : physical_health,
        'MentalHealth'    : mental_health,
        'DiffWalking'     : 1 if diff_walking == "Yes" else 0,
        'PhysicalActivity': 1 if physical_act == "Yes" else 0,
        'SleepTime'       : sleep_time,
        'Asthma'          : 1 if asthma == "Yes" else 0,
        'KidneyDisease'   : 1 if kidney == "Yes" else 0,
        'SkinCancer'      : 1 if skin_cancer == "Yes" else 0,
    }

    for col in feature_cols:
        if col not in patient:
            patient[col] = 0

    if 'Sex_Male' in feature_cols:
        patient['Sex_Male'] = 1 if sex == "Male" else 0

    for age in ["25-29","30-34","35-39","40-44","45-49","50-54",
                "55-59","60-64","65-69","70-74","75-79","80 or older"]:
        key = f'AgeCategory_{age}'
        if key in feature_cols:
            patient[key] = 1 if age_category == age else 0

    for r in ["Black","Hispanic","Other","White","American Indian/Alaskan Native"]:
        key = f'Race_{r}'
        if key in feature_cols:
            patient[key] = 1 if race == r else 0

    for d in ["Yes","No, borderline diabetes","Yes (during pregnancy)"]:
        key = f'Diabetic_{d}'
        if key in feature_cols:
            patient[key] = 1 if diabetic == d else 0

    for g in ["Good","Poor","Very good","Fair"]:
        key = f'GenHealth_{g}'
        if key in feature_cols:
            patient[key] = 1 if gen_health == g else 0

    X_patient = pd.DataFrame([patient])[feature_cols]
    X_sc      = scaler.transform(X_patient)
    prob      = model.predict_proba(X_sc)[0][1]
    pred      = model.predict(X_sc)[0]

    st.divider()

    if pred == 1:
        st.markdown(f"""
        <div class="risk-high">
            <h2 style="color:#ef4444;">⚠️ Risque Élevé</h2>
            <p style="color:#fca5a5;font-size:1.1rem;">Probabilité : <strong>{prob*100:.1f}%</strong></p>
            <p style="color:#fca5a5;">Consultez un cardiologue dès que possible.</p>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="risk-low">
            <h2 style="color:#22c55e;">✅ Risque Faible</h2>
            <p style="color:#86efac;font-size:1.1rem;">Probabilité : <strong>{prob*100:.1f}%</strong></p>
            <p style="color:#86efac;">Continuez à maintenir un mode de vie sain.</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Probabilité", f"{prob*100:.1f}%")
    with c2:
        st.metric("Classification", "Positif" if pred == 1 else "Négatif")
    with c3:
        niveau = "Élevé 🔴" if prob >= 0.7 else "Modéré 🟠" if prob >= 0.5 else "Faible 🟢"
        st.metric("Niveau de risque", niveau)
#🟦 Streamlit — C'est quoi ?
#Streamlit est une bibliothèque Python qui transforme un script Python en application web interactive, sans avoir besoin de connaître HTML, CSS ou JavaScript.
#🟨 Pickle — C'est quoi ?
#Pickle est un module Python qui permet de sauvegarder un objet Python dans un fichier, et de le recharger plus tard exactement dans le même état.
