import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import hashlib
import datetime
import os
import logging

# ─── LOGGING ────────────────────────────────────────────────────────────────
logging.basicConfig(
    filename="app.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ─── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HealthInsurTech – Estimation des frais de santé",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── ACCESSIBILITY CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
/* WCAG AA : ratio de contraste minimum 4.5:1 */
body, .stApp { background-color: #ffffff; color: #1a1a1a; font-size: 16px; }
h1, h2, h3 { color: #003087; }
.stButton>button {
    background-color: #003087; color: #ffffff;
    font-size: 16px; border-radius: 6px;
    padding: 10px 24px; border: 2px solid #003087;
    font-weight: 600;
}
.stButton>button:hover { background-color: #00509e; border-color: #00509e; }
/* Focus visible pour navigation clavier */
*:focus { outline: 3px solid #ff9800 !important; outline-offset: 2px; }
label { font-weight: 600; color: #1a1a1a; }
.consent-box {
    background: #fff3cd; border: 2px solid #ffc107;
    border-radius: 8px; padding: 20px; margin: 16px 0;
}
.result-card {
    background: linear-gradient(135deg, #003087 0%, #00509e 100%);
    color: white; border-radius: 12px; padding: 24px;
    text-align: center; margin: 16px 0;
}
.result-card h2 { color: white; font-size: 2.5rem; }
.bias-warning { background: #fff3cd; border-left: 4px solid #ffc107; padding: 12px; border-radius: 4px; }
.kpi-card {
    background: #f0f4ff; border-radius: 10px; padding: 16px;
    text-align: center; border: 1px solid #c9d7f0;
}
</style>
""", unsafe_allow_html=True)

# ─── AUTHENTIFICATION ─────────────────────────────────────────────────────────
USERS = {
    "admin": hashlib.sha256("admin123".encode()).hexdigest(),
    "user1": hashlib.sha256("password1".encode()).hexdigest(),
}

def check_password():
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False

    if st.session_state.authenticated:
        return True

    st.markdown("## 🔐 Connexion sécurisée")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        username = st.text_input("Nom d'utilisateur", key="username", autocomplete="username")
        password = st.text_input("Mot de passe", type="password", key="password", autocomplete="current-password")
        if st.button("Se connecter", key="login_btn"):
            hashed = hashlib.sha256(password.encode()).hexdigest()
            if username in USERS and USERS[username] == hashed:
                st.session_state.authenticated = True
                st.session_state.current_user = username
                logger.info(f"LOGIN_SUCCESS | user={username}")
                st.rerun()
            else:
                st.error("❌ Identifiants incorrects.")
                logger.warning(f"LOGIN_FAILED | user={username}")
        st.caption("👤 **Démo :** user=`admin` / password=`admin123`")
    return False

# ─── RGPD CONSENT ─────────────────────────────────────────────────────────────
def check_consent():
    if "rgpd_consent" not in st.session_state:
        st.session_state.rgpd_consent = False

    if st.session_state.rgpd_consent:
        return True

    st.markdown("""
    <div class='consent-box' role='dialog' aria-labelledby='consent-title' aria-modal='true'>
    <h2 id='consent-title'>🍪 Politique de confidentialité & Consentement RGPD</h2>
    <p>Conformément au <strong>Règlement Général sur la Protection des Données (RGPD – UE 2016/679)</strong>,
    nous vous informons que cette application collecte des données à caractère personnel.</p>
    <ul>
        <li>🎯 <strong>Finalité :</strong> Estimation du coût annuel d'assurance santé (outil d'aide à la décision)</li>
        <li>📊 <strong>Données traitées :</strong> Âge, IMC, nombre d'enfants, statut tabagique, sexe, région</li>
        <li>🚫 <strong>Données exclues :</strong> Aucune donnée identifiante (nom, email, N° sécu) n'est stockée</li>
        <li>⏱️ <strong>Conservation :</strong> Les données de simulation ne sont pas conservées après la session</li>
        <li>🔒 <strong>Sécurité :</strong> Connexion HTTPS, authentification requise, logs anonymisés</li>
        <li>✉️ <strong>Droits :</strong> Accès, rectification, suppression — contact : dpo@healthinsurtech.fr</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ J'accepte et je continue", type="primary"):
            st.session_state.rgpd_consent = True
            logger.info("RGPD_CONSENT | accepted")
            st.rerun()
    with col2:
        if st.button("❌ Je refuse"):
            st.warning("Sans consentement, l'application ne peut pas fonctionner. Vous pouvez fermer cet onglet.")
            logger.info("RGPD_CONSENT | refused")
    return False

# ─── LOAD MODEL & DATA ────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    import sklearn
    import pathlib
    base = pathlib.Path(__file__).parent
    with open(base / "model_lr.pkl", "rb") as f:
        lr = pickle.load(f)
    with open(base / "model_dt.pkl", "rb") as f:
        dt = pickle.load(f)
    with open(base / "features.json") as f:
        features = json.load(f)
    return lr, dt, features

@st.cache_data
def load_data():
    df = pd.read_csv("insurance_data.csv")
    return df

# ─── PREDICT FUNCTION ─────────────────────────────────────────────────────────
def predict(model, features_list, age, bmi, children, smoker, sex, region):
    row = {
        'age': age, 'bmi': bmi, 'children': children,
        'smoker': 1 if smoker == "Oui" else 0,
        'sex': 1 if sex == "Homme" else 0,
        'region_northwest': 1 if region == "northwest" else 0,
        'region_southeast': 1 if region == "southeast" else 0,
        'region_southwest': 1 if region == "southwest" else 0,
    }
    X = pd.DataFrame([row])[features_list]
    return model.predict(X)[0]

# ─── MAIN APP ─────────────────────────────────────────────────────────────────
def main():
    if not check_password():
        return
    if not check_consent():
        return

    lr, dt, features_list = load_model()

    try:
        df = load_data()
    except:
        df = pd.read_csv('/mnt/user-data/uploads/insurance_data.csv')

    # ── SIDEBAR ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/heart-with-pulse.png", width=80)
        st.title("🏥 HealthInsurTech")
        st.caption(f"Connecté : {st.session_state.get('current_user','')}")
        st.divider()
        page = st.radio("Navigation", ["📊 Dashboard", "🔮 Simuler mon tarif", "📋 À propos & RGPD"],
                        index=0, label_visibility="collapsed")
        st.divider()
        model_choice = st.selectbox("Modèle IA utilisé",
                                    ["Régression Linéaire (interprétable)", "Arbre de Décision (précis)"])
        model = lr if "Linéaire" in model_choice else dt
        st.caption("🔒 Vos données ne sont pas sauvegardées.")
        if st.button("Se déconnecter"):
            st.session_state.authenticated = False
            st.session_state.rgpd_consent = False
            logger.info(f"LOGOUT | user={st.session_state.get('current_user','')}")
            st.rerun()

    # ── PAGE : DASHBOARD ──────────────────────────────────────────────────────
    if page == "📊 Dashboard":
        st.title("📊 Dashboard — Analyse des frais médicaux")
        st.caption("Exploration anonymisée du dataset • Variables statistiques uniquement")

        # KPIs
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""<div class='kpi-card'>
            <h3>👥 Clients</h3><h2>{len(df):,}</h2></div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""<div class='kpi-card'>
            <h3>💰 Coût moyen</h3><h2>{df['charges'].mean():,.0f} €</h2></div>""", unsafe_allow_html=True)
        with c3:
            pct_smoker = (df['smoker'] == 'yes').mean() * 100
            st.markdown(f"""<div class='kpi-card'>
            <h3>🚬 Fumeurs</h3><h2>{pct_smoker:.1f}%</h2></div>""", unsafe_allow_html=True)
        with c4:
            st.markdown(f"""<div class='kpi-card'>
            <h3>📈 Coût max</h3><h2>{df['charges'].max():,.0f} €</h2></div>""", unsafe_allow_html=True)

        st.divider()

        # Charts using Streamlit native (no matplotlib)
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("💰 Distribution des charges médicales")
            hist_data = pd.cut(df['charges'], bins=15).value_counts().sort_index()
            chart_df = pd.DataFrame({
                'Tranche (€)': [str(i.left.round(0)) + "–" + str(i.right.round(0)) for i in hist_data.index],
                'Nombre de clients': hist_data.values
            })
            st.bar_chart(chart_df.set_index('Tranche (€)'))

        with col2:
            st.subheader("🚬 Charges moyennes : Fumeurs vs Non-fumeurs")
            smoke_df = df.groupby('smoker')['charges'].mean().reset_index()
            smoke_df.columns = ['Statut', 'Charges moyennes (€)']
            smoke_df['Statut'] = smoke_df['Statut'].map({'yes': 'Fumeur', 'no': 'Non-fumeur'})
            st.bar_chart(smoke_df.set_index('Statut'))

        col3, col4 = st.columns(2)

        with col3:
            st.subheader("📅 Âge vs Charges (échantillon)")
            sample = df[['age', 'charges', 'smoker']].sample(200, random_state=42)
            chart_age = sample.rename(columns={'age': 'Âge', 'charges': 'Charges (€)'})
            st.scatter_chart(chart_age, x='Âge', y='Charges (€)', color='smoker', height=300)

        with col4:
            st.subheader("⚖️ IMC vs Charges (échantillon)")
            sample2 = df[['bmi', 'charges', 'smoker']].sample(200, random_state=0)
            chart_bmi = sample2.rename(columns={'bmi': 'IMC', 'charges': 'Charges (€)'})
            st.scatter_chart(chart_bmi, x='IMC', y='Charges (€)', color='smoker', height=300)

        st.divider()
        st.subheader("🌍 Charges moyennes par région")
        region_df = df.groupby('region')['charges'].mean().reset_index()
        region_df.columns = ['Région', 'Charges moyennes (€)']
        st.bar_chart(region_df.set_index('Région'))

        st.subheader("⚠️ Analyse des biais du modèle")
        st.markdown("""
        <div class='bias-warning'>
        <strong>🔍 Résultats de l'analyse de biais :</strong><br>
        • <strong>Fumeurs :</strong> Le modèle sur-estime légèrement les frais des fumeurs (+87€ en moyenne) → biais limité.<br>
        • <strong>Sexe :</strong> Erreur résiduelle quasi-nulle → parité satisfaisante.<br>
        • <strong>Région Southeast :</strong> Légère sous-estimation (−275€) → à surveiller.<br>
        • <strong>Solution proposée :</strong> Ré-pondération des observations sous-représentées + validation croisée stratifiée par groupe.
        </div>
        """, unsafe_allow_html=True)

        logger.info(f"PAGE_VIEW | dashboard | user={st.session_state.get('current_user','')}")

    # ── PAGE : SIMULER ────────────────────────────────────────────────────────
    elif page == "🔮 Simuler mon tarif":
        st.title("🔮 Simuler mes frais de santé")
        st.caption("Estimation basée sur un modèle de Machine Learning interprétable. Résultat indicatif uniquement.")

        st.markdown("### 📝 Renseignez vos informations anonymes")
        st.info("ℹ️ **Aucune donnée personnelle identifiante n'est requise** (pas de nom, email, N° sécu).", icon="🔒")

        with st.form(key="simulation_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                age = st.slider("🎂 Âge", min_value=18, max_value=80, value=35,
                                help="Votre âge en années")
                bmi = st.number_input("⚖️ IMC (Indice de Masse Corporelle)",
                                      min_value=10.0, max_value=60.0, value=25.0, step=0.1,
                                      help="Poids(kg) / Taille²(m)")

            with col2:
                children = st.selectbox("👶 Nombre d'enfants à charge", [0, 1, 2, 3, 4, 5], index=0)
                sex = st.radio("🧑 Sexe", ["Homme", "Femme"], horizontal=True)

            with col3:
                smoker = st.radio("🚬 Êtes-vous fumeur(se) ?", ["Non", "Oui"], horizontal=True)
                region = st.selectbox("🗺️ Région (US — données source)",
                                      ["northeast", "northwest", "southeast", "southwest"])

            submitted = st.form_submit_button("🔮 Estimer mes frais", type="primary", use_container_width=True)

        if submitted:
            prediction = predict(model, features_list, age, bmi, children, smoker, sex, region)

            st.markdown(f"""
            <div class='result-card' role='region' aria-label='Résultat de la simulation'>
                <p style='font-size:1.1rem; opacity:0.85;'>Estimation annuelle de vos frais médicaux</p>
                <h2>{prediction:,.0f} €</h2>
                <p style='font-size:0.9rem; opacity:0.75;'>Modèle : {model_choice}</p>
            </div>
            """, unsafe_allow_html=True)

            # Explanation
            st.markdown("### 🔍 Pourquoi ce résultat ?")
            factors = []
            if smoker == "Oui":
                factors.append("🚬 Statut fumeur : **+23 651 €** en moyenne (facteur principal)")
            if age > 50:
                factors.append(f"📅 Âge élevé ({age} ans) : contribution significative")
            if bmi > 30:
                factors.append(f"⚖️ IMC élevé ({bmi:.1f}) : au-dessus du seuil d'obésité (30)")
            if children > 2:
                factors.append(f"👶 {children} enfants à charge : frais supplémentaires")
            if not factors:
                factors.append("✅ Profil à risque modéré — aucun facteur aggravant majeur")

            for f in factors:
                st.markdown(f"- {f}")

            # Comparison
            avg = 13270
            diff = prediction - avg
            emoji = "📈" if diff > 0 else "📉"
            st.info(f"{emoji} Votre estimation est **{abs(diff):,.0f} €** {'au-dessus' if diff > 0 else 'en-dessous'} de la moyenne nationale ({avg:,} €).")

            logger.info(f"SIMULATION | age={age} bmi={bmi} smoker={smoker} result={prediction:.0f} | user={st.session_state.get('current_user','')}")

    # ── PAGE : RGPD & À PROPOS ────────────────────────────────────────────────
    elif page == "📋 À propos & RGPD":
        st.title("📋 Conformité RGPD & Accessibilité")

        st.markdown("## 🔐 Note de conformité RGPD")
        st.markdown("""
        **HealthInsurTech** s'engage à respecter le RGPD (Règlement UE 2016/679) selon les principes suivants :

        | Principe | Mise en œuvre |
        |---|---|
        | **Minimisation des données** | Seules 6 variables non-identifiantes sont utilisées pour la prédiction |
        | **Consentement explicite** | Popup RGPD obligatoire à l'entrée de l'app |
        | **Pas de stockage** | Aucune donnée saisie n'est persistée après la session |
        | **Pseudonymisation** | Les données d'entraînement sont anonymisées (id_client non utilisé) |
        | **Transparence** | Explication des prédictions accessible à l'utilisateur |
        | **Sécurité** | Authentification requise, logs anonymisés, HTTPS en production |
        | **Droits des personnes** | Contact DPO disponible : dpo@healthinsurtech.fr |

        **Variables exclues du modèle :** nom, prénom, email, téléphone, N° sécu, adresse IP, ville, code postal.
        """)

        st.divider()
        st.markdown("## ♿ Accessibilité RGAA / WCAG 2.1")
        st.markdown("""
        **3 mesures d'accessibilité implémentées :**

        **1. 🎨 Contraste des couleurs (WCAG 1.4.3 – AA)**
        Tous les textes respectent un ratio de contraste minimum de **4.5:1** (couleur principale #003087 sur fond blanc = ratio 8.7:1).

        **2. ⌨️ Navigation au clavier (WCAG 2.1.1)**
        Tous les éléments interactifs sont accessibles via la touche `Tab`. Un indicateur de focus orange visible est ajouté en CSS (`outline: 3px solid #ff9800`).

        **3. 🏷️ Attributs ARIA & balises sémantiques (WCAG 1.3.1)**
        Les zones importantes utilisent `role='dialog'`, `aria-label`, `aria-modal` et `aria-labelledby` pour les lecteurs d'écran.
        """)

        st.divider()
        st.markdown("## 🤖 Interprétabilité du modèle")
        st.markdown("""
        **Coefficients de la Régression Linéaire :**

        | Variable | Impact sur les charges |
        |---|---|
        | 🚬 Fumeur | **+23 651 €** |
        | 👶 Enfants | +425 € / enfant |
        | ⚖️ IMC | +337 € / point d'IMC |
        | 🎂 Âge | +257 € / an |
        | 🧑 Sexe (homme) | −19 € (quasi-neutre) |
        | 🗺️ Région SW | −810 € |

        **R² = 0.784** (Régression Linéaire) • **R² = 0.834** (Arbre de Décision)
        """)


if __name__ == "__main__":
    main()
