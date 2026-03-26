import streamlit as st
import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.units import cm
import io
import pandas as pd
from datetime import datetime
import os
import warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
import xgboost as xgb

warnings.filterwarnings('ignore')

st.set_page_config(page_title="MindCheck", page_icon="🧠", layout="centered")

# ── Traductions ───────────────────────────────────────────────────
LANG = {
    "FR": {
        "titre": "🧠 MindCheck",
        "sous_titre": "Évalue ton bien-être mental en quelques secondes",
        "infos": "👤 Informations personnelles",
        "travail": "🏢 Environnement de travail",
        "sante": "💭 Santé mentale",
        "age": "🎂 Âge",
        "genre": "⚧ Genre",
        "genre_opts": ["male", "female", "other"],
        "remote": "🏠 Travail à distance ?",
        "benefits": "💊 Avantages santé mentale ?",
        "seek": "🤝 Employeur encourage l'aide ?",
        "anon": "🔒 Anonymat protégé ?",
        "family": "👨‍👩‍👧 Antécédents familiaux ?",
        "work_impact": "⚡ Impact sur le travail ?",
        "oui_non": ["Yes", "No"],
        "oui_non_nsp": ["Yes", "No", "Don't know"],
        "impact_opts": ["Often", "Sometimes", "Rarely", "Never"],
        "bouton": "🔍 Analyser mon bien-être",
        "resultat": "📊 Résultat",
        "risque": "⚠️ Score de risque",
        "bienetre": "✅ Score de bien-être",
        "reco_titre": "### Recommandations",
        "reco": ["🗣️ Parle à un professionnel", "📞 Contacte une ligne d'écoute", "🧘 Prends du temps pour toi", "💬 Parle à un proche"],
        "conseils_titre": "### Conseils",
        "conseils": ["😴 Dors 7-8h par nuit", "🏃 Fais du sport", "🥗 Mange équilibré", "👥 Entretiens tes liens sociaux"],
        "radar": "🕸️ Ton profil de facteurs de risque",
        "detail": "📋 Détail des facteurs",
        "pourquoi": "🤖 Pourquoi ce résultat ?",
        "pdf_titre": "📄 Télécharger ton bilan",
        "pdf_btn": "⬇️ Télécharger mon rapport PDF",
        "histo_titre": "📜 Historique des analyses",
        "histo_vide": "Aucune analyse enregistrée. Lance une analyse pour commencer !",
        "evolution": "📈 Évolution de ton score de risque",
        "effacer": "🗑️ Effacer l'historique",
        "effacer_ok": "Historique effacé !",
        "footer": "MindCheck © 2025 — Cet outil ne remplace pas un avis médical professionnel.",
        "analyse_info": "💡 Analyse : Principalement influencé par",
        "et": "et",
        "zones": ["Zone risque élevé", "Zone risque moyen", "Zone faible risque"],
        "niveaux": ["Faible", "Moyen", "Élevé"],
        "cat_radar": ["Antécédents\nfamiliaux","Impact\ntravail","Soutien\nemployeur","Avantages\nsanté","Anonymat\nprotégé","Travail\nà distance"],
        "cat_barres": ["👨‍👩‍👧 Antécédents familiaux","⚡ Impact travail","🤝 Soutien employeur","💊 Avantages santé","🔒 Anonymat","🏠 Télétravail"],
        "feature_names": ["Âge","Genre","Antécédents familiaux","Impact travail","Travail à distance","Avantages santé","Soutien employeur","Anonymat"],
        "importance_label": "Importance dans la décision (%)",
        "importance_titre": "Facteurs les plus influents",
        "score_label": "Score de risque (%)",
        "analyses_label": "Analyses",
        "dir": "ltr",
        "modele_erreur": "⚠️ Modèle non trouvé. Vérifie que le fichier model.pkl existe.",
        "modele_success": "✅ Modèle chargé avec succès",
        "comparaison_titre": "📊 Comparaison des modèles",
        "modele_actuel": "🎯 Modèle actuel",
        "precision": "Précision",
        "rapel": "Rappel",
        "f1_score": "Score F1",
        "entrainer": "🚀 Entraîner et comparer les modèles",
        "selection_auto": "✨ Sélection automatique du meilleur modèle",
        "meilleur_modele": "🏆 Meilleur modèle sélectionné",
        "entrainement_success": "✅ Modèles entraînés et comparés avec succès !",
        "metriques": "Métriques de performance",
        "accuracy": "Accuracy",
    },
    "EN": {
        "titre": "🧠 MindCheck",
        "sous_titre": "Assess your mental well-being in seconds",
        "infos": "👤 Personal Information",
        "travail": "🏢 Work Environment",
        "sante": "💭 Mental Health",
        "age": "🎂 Age",
        "genre": "⚧ Gender",
        "genre_opts": ["male", "female", "other"],
        "remote": "🏠 Remote work?",
        "benefits": "💊 Mental health benefits?",
        "seek": "🤝 Employer encourages help?",
        "anon": "🔒 Anonymity protected?",
        "family": "👨‍👩‍👧 Family history?",
        "work_impact": "⚡ Work interference?",
        "oui_non": ["Yes", "No"],
        "oui_non_nsp": ["Yes", "No", "Don't know"],
        "impact_opts": ["Often", "Sometimes", "Rarely", "Never"],
        "bouton": "🔍 Analyze my well-being",
        "resultat": "📊 Result",
        "risque": "⚠️ Risk score",
        "bienetre": "✅ Well-being score",
        "reco_titre": "### Recommendations",
        "reco": ["🗣️ Talk to a mental health professional", "📞 Contact a helpline", "🧘 Take time for yourself", "💬 Talk to someone you trust"],
        "conseils_titre": "### Tips",
        "conseils": ["😴 Sleep 7-8h per night", "🏃 Exercise regularly", "🥗 Eat balanced meals", "👥 Maintain social connections"],
        "radar": "🕸️ Your risk factor profile",
        "detail": "📋 Factor details",
        "pourquoi": "🤖 Why this result?",
        "pdf_titre": "📄 Download your report",
        "pdf_btn": "⬇️ Download PDF report",
        "histo_titre": "📜 Analysis history",
        "histo_vide": "No analyses recorded yet. Run an analysis to get started!",
        "evolution": "📈 Your risk score evolution",
        "effacer": "🗑️ Clear history",
        "effacer_ok": "History cleared!",
        "footer": "MindCheck © 2025 — This tool does not replace professional medical advice.",
        "analyse_info": "💡 Analysis: Mainly influenced by",
        "et": "and",
        "zones": ["High risk zone", "Medium risk zone", "Low risk zone"],
        "niveaux": ["Low", "Medium", "High"],
        "cat_radar": ["Family\nhistory","Work\nimpact","Employer\nsupport","Health\nbenefits","Anonymity\nprotected","Remote\nwork"],
        "cat_barres": ["👨‍👩‍👧 Family history","⚡ Work impact","🤝 Employer support","💊 Health benefits","🔒 Anonymity","🏠 Remote work"],
        "feature_names": ["Age","Gender","Family history","Work impact","Remote work","Health benefits","Employer support","Anonymity"],
        "importance_label": "Importance in decision (%)",
        "importance_titre": "Most influential factors",
        "score_label": "Risk score (%)",
        "analyses_label": "Analyses",
        "dir": "ltr",
        "modele_erreur": "⚠️ Model not found. Make sure model.pkl file exists.",
        "modele_success": "✅ Model loaded successfully",
        "comparaison_titre": "📊 Model Comparison",
        "modele_actuel": "🎯 Current model",
        "precision": "Precision",
        "rapel": "Recall",
        "f1_score": "F1 Score",
        "entrainer": "🚀 Train and compare models",
        "selection_auto": "✨ Automatic best model selection",
        "meilleur_modele": "🏆 Best model selected",
        "entrainement_success": "✅ Models trained and compared successfully!",
        "metriques": "Performance metrics",
        "accuracy": "Accuracy",
    },
    "AR": {
        "titre": "🧠 MindCheck",
        "sous_titre": "قيّم صحتك النفسية في ثوانٍ",
        "infos": "👤 المعلومات الشخصية",
        "travail": "🏢 بيئة العمل",
        "sante": "💭 الصحة النفسية",
        "age": "🎂 العمر",
        "genre": "⚧ الجنس",
        "genre_opts": ["ذكر", "أنثى", "آخر"],
        "remote": "🏠 العمل عن بُعد؟",
        "benefits": "💊 مزايا الصحة النفسية؟",
        "seek": "🤝 هل يشجع صاحب العمل على طلب المساعدة؟",
        "anon": "🔒 هل تتمتع بالسرية؟",
        "family": "👨‍👩‍👧 تاريخ عائلي؟",
        "work_impact": "⚡ التأثير على العمل؟",
        "oui_non": ["نعم", "لا"],
        "oui_non_nsp": ["نعم", "لا", "لا أعرف"],
        "impact_opts": ["غالباً", "أحياناً", "نادراً", "أبداً"],
        "bouton": "🔍 تحليل صحتي النفسية",
        "resultat": "📊 النتيجة",
        "risque": "⚠️ درجة الخطر",
        "bienetre": "✅ درجة الرفاهية",
        "reco_titre": "### التوصيات",
        "reco": ["🗣️ تحدث مع متخصص في الصحة النفسية", "📞 اتصل بخط مساعدة", "🧘 خذ وقتاً لنفسك", "💬 تحدث مع شخص تثق به"],
        "conseils_titre": "### نصائح",
        "conseils": ["😴 نم 7-8 ساعات يومياً", "🏃 مارس الرياضة بانتظام", "🥗 تغذَّ بشكل متوازن", "👥 حافظ على علاقاتك الاجتماعية"],
        "radar": "🕸️ ملف عوامل الخطر",
        "detail": "📋 تفاصيل العوامل",
        "pourquoi": "🤖 لماذا هذه النتيجة؟",
        "pdf_titre": "📄 تحميل تقريرك",
        "pdf_btn": "⬇️ تحميل التقرير PDF",
        "histo_titre": "📜 سجل التحليلات",
        "histo_vide": "لا توجد تحليلات مسجلة. ابدأ تحليلاً الآن!",
        "evolution": "📈 تطور درجة الخطر",
        "effacer": "🗑️ مسح السجل",
        "effacer_ok": "تم مسح السجل!",
        "footer": "MindCheck © 2025 — هذه الأداة لا تغني عن الاستشارة الطبية المتخصصة.",
        "analyse_info": "💡 التحليل: يتأثر بشكل رئيسي بـ",
        "et": "و",
        "zones": ["منطقة خطر مرتفع", "منطقة خطر متوسط", "منطقة خطر منخفض"],
        "niveaux": ["منخفض", "متوسط", "مرتفع"],
        "cat_radar": ["التاريخ\nالعائلي","تأثير\nالعمل","دعم\nصاحب العمل","مزايا\nالصحة","السرية","العمل\nعن بُعد"],
        "cat_barres": ["👨‍👩‍👧 التاريخ العائلي","⚡ تأثير العمل","🤝 دعم صاحب العمل","💊 مزايا الصحة","🔒 السرية","🏠 العمل عن بُعد"],
        "feature_names": ["العمر","الجنس","التاريخ العائلي","تأثير العمل","العمل عن بُعد","مزايا الصحة","دعم صاحب العمل","السرية"],
        "importance_label": "الأهمية في القرار (%)",
        "importance_titre": "أكثر العوامل تأثيراً",
        "score_label": "درجة الخطر (%)",
        "analyses_label": "التحليلات",
        "dir": "rtl",
        "modele_erreur": "⚠️ النموذج غير موجود. تأكد من وجود ملف model.pkl",
        "modele_success": "✅ تم تحميل النموذج بنجاح",
        "comparaison_titre": "📊 مقارنة النماذج",
        "modele_actuel": "🎯 النموذج الحالي",
        "precision": "الدقة",
        "rapel": "الاستدعاء",
        "f1_score": "درجة F1",
        "entrainer": "🚀 تدريب ومقارنة النماذج",
        "selection_auto": "✨ اختيار أفضل نموذج تلقائياً",
        "meilleur_modele": "🏆 أفضل نموذج تم اختياره",
        "entrainement_success": "✅ تم تدريب ومقارنة النماذج بنجاح!",
        "metriques": "مقاييس الأداء",
        "accuracy": "الدقة",
    }
}

# ── Session state ─────────────────────────────────────────────────
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False
if "langue" not in st.session_state:
    st.session_state.langue = "FR"
if "model" not in st.session_state:
    st.session_state.model = None
if "model_name" not in st.session_state:
    st.session_state.model_name = "Aucun"

# ── Fonction pour générer des données synthétiques ─────────────────
def generate_synthetic_data(n_samples=2000):
    """Génère des données synthétiques pour l'entraînement"""
    np.random.seed(42)
    
    age = np.random.randint(18, 65, n_samples)
    gender = np.random.choice([0, 1, 2], n_samples)
    family_history = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    work_interfere = np.random.choice([0, 1, 2, 3], n_samples, p=[0.3, 0.3, 0.25, 0.15])
    remote_work = np.random.choice([0, 1], n_samples)
    benefits = np.random.choice([0, 1, 2], n_samples, p=[0.4, 0.4, 0.2])
    seek_help = np.random.choice([0, 1, 2], n_samples, p=[0.3, 0.5, 0.2])
    anonymity = np.random.choice([0, 1, 2], n_samples, p=[0.2, 0.6, 0.2])
    
    risk_score = (
        family_history * 0.3 +
        (work_interfere / 3) * 0.25 +
        (1 - seek_help / 2) * 0.2 +
        (1 - benefits / 2) * 0.15 +
        (1 - anonymity / 2) * 0.1 +
        remote_work * 0.05 +
        (gender / 2) * 0.05 +
        (age / 65) * 0.1
    )
    
    risk_score += np.random.normal(0, 0.08, n_samples)
    risk_score = np.clip(risk_score, 0, 1)
    target = (risk_score > 0.5).astype(int)
    
    X = np.column_stack([
        age, gender, family_history, work_interfere,
        remote_work, benefits, seek_help, anonymity
    ])
    
    return X, target

# ── Fonction pour entraîner et comparer les modèles ───────────────
def train_and_compare_models():
    """Entraîne plusieurs modèles et retourne le meilleur"""
    
    with st.spinner("🔄 Entraînement des modèles en cours..."):
        X, y = generate_synthetic_data(3000)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
            "XGBoost": xgb.XGBClassifier(
                objective='binary:logistic',
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                use_label_encoder=False
            ),
            "SVM": SVC(kernel='rbf', probability=True, random_state=42)
        }
        
        results = {}
        best_model = None
        best_score = 0
        best_name = ""
        
        for name, model in models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            
            results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'model': model
            }
            
            if f1 > best_score:
                best_score = f1
                best_model = model
                best_name = name
        
        return best_model, best_name, results

# ── Chargement du modèle ────────────────────────────────────────────
@st.cache_resource
def load_or_train_model():
    """Charge le modèle existant ou entraîne le meilleur modèle"""
    
    if os.path.exists("model.pkl"):
        try:
            with open("model.pkl", "rb") as f:
                model = pickle.load(f)
            return model, "Modèle existant"
        except:
            pass
    
    best_model, best_name, _ = train_and_compare_models()
    
    with open("model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    
    return best_model, best_name

# ── Barre supérieure ──────────────────────────────────────────────
col_title, col_lang, col_toggle = st.columns([4, 1, 1])
with col_lang:
    langue = st.selectbox("🌍", ["FR", "EN", "AR"], index=["FR","EN","AR"].index(st.session_state.langue), label_visibility="collapsed")
    st.session_state.langue = langue
with col_toggle:
    if st.button("🌙" if not st.session_state.dark_mode else "☀️"):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()

T = LANG[langue]
dark = st.session_state.dark_mode
rtl = T["dir"] == "rtl"

# ── Couleurs ──────────────────────────────────────────────────────
if dark:
    bg = "#1E1E2E"; text = "#FFFFFF"; subtext = "#AAAACC"; accent = "#7B8CDE"
    radar_bg = "#2A2A3E"; bar_bg = "#2A2A3E"; grid_color = "#444466"; label_color = "#CCCCDD"
else:
    bg = "#F0F4F8"; text = "#2C3E50"; subtext = "#666666"; accent = "#4A90D9"
    radar_bg = "#FAFAFA"; bar_bg = "#FAFAFA"; grid_color = "#CCCCCC"; label_color = "#333333"

align = "right" if rtl else "left"

st.markdown(f"""
    <style>
        .stApp {{ background-color: {bg}; }}
        .titre {{ text-align: center; font-size: 2.5em; font-weight: bold; color: {accent}; margin-bottom: 0; }}
        .sous-titre {{ text-align: center; color: {subtext}; font-size: 1em; margin-bottom: 30px; }}
        .stButton > button {{
            width: 100%; background-color: {accent}; color: white;
            font-size: 1.1em; padding: 12px; border-radius: 10px; border: none; margin-top: 10px;
        }}
        .stButton > button:hover {{ opacity: 0.85; }}
        .stDownloadButton > button {{
            width: 100%; background-color: #27AE60; color: white;
            font-size: 1.1em; padding: 12px; border-radius: 10px; border: none;
        }}
        body {{ direction: {T["dir"]}; }}
    </style>
""", unsafe_allow_html=True)

with col_title:
    st.markdown('<div class="titre">🧠 MindCheck</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sous-titre">{T["sous_titre"]}</div>', unsafe_allow_html=True)

# ── Section de comparaison des modèles ──────────────────
st.markdown("---")
st.markdown(f"<h2 style='color:{text};text-align:{align}'>{T['comparaison_titre']}</h2>", unsafe_allow_html=True)

if st.button(T["entrainer"]):
    best_model, best_name, results = train_and_compare_models()
    
    st.session_state.model = best_model
    st.session_state.model_name = best_name
    
    st.success(f"{T['entrainement_success']}")
    st.markdown(f"### {T['meilleur_modele']}: **{best_name}**")
    
    df_results = pd.DataFrame(results).T
    df_results = df_results[['accuracy', 'precision', 'recall', 'f1']]
    df_results = df_results.round(4) * 100
    
    st.markdown(f"### {T['metriques']} (%)")
    st.dataframe(df_results.style.highlight_max(axis=0, color='lightgreen'), use_container_width=True)
    
    fig_comp, ax_comp = plt.subplots(figsize=(10, 6))
    fig_comp.patch.set_facecolor(bar_bg)
    ax_comp.set_facecolor(bar_bg)
    
    models_names = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    colors = ['#3498DB', '#2ECC71', '#E74C3C', '#F39C12']
    
    x = np.arange(len(models_names))
    width = 0.2
    
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        values = [results[m][metric] * 100 for m in models_names]
        ax_comp.bar(x + i*width, values, width, label=metric.capitalize(), color=color, alpha=0.8)
    
    ax_comp.set_xlabel('Modèles', fontsize=11, color=label_color)
    ax_comp.set_ylabel('Score (%)', fontsize=11, color=label_color)
    ax_comp.set_title('Comparaison des performances des modèles', fontsize=13, pad=15, color=label_color)
    ax_comp.set_xticks(x + width * 1.5)
    ax_comp.set_xticklabels(models_names, rotation=15, ha='right')
    ax_comp.legend(loc='upper right', fontsize=10)
    ax_comp.set_ylim(0, 105)
    ax_comp.grid(axis='y', alpha=0.3, linestyle='--')
    ax_comp.tick_params(colors=label_color)
    
    plt.tight_layout()
    st.pyplot(fig_comp)
    
    st.success(f"✨ {T['selection_auto']}: **{best_name}** a été sauvegardé et sera utilisé pour les analyses.")
    st.rerun()

# ── Charger le modèle ───────────────────────────────────────────────
if st.session_state.model is None:
    model, model_name = load_or_train_model()
    st.session_state.model = model
    st.session_state.model_name = model_name
    st.info(f"🎯 {T['modele_actuel']}: **{model_name}**")
else:
    model = st.session_state.model
    st.info(f"🎯 {T['modele_actuel']}: **{st.session_state.model_name}**")

# ── Formulaire ────────────────────────────────────────────────────
st.markdown(f"<h3 style='color:{text};text-align:{align}'>{T['infos']}</h3>", unsafe_allow_html=True)
col1, col2 = st.columns(2)
with col1:
    age = st.slider(T["age"], 18, 65, 25)
with col2:
    gender = st.selectbox(T["genre"], T["genre_opts"])

st.markdown(f"<h3 style='color:{text};text-align:{align}'>{T['travail']}</h3>", unsafe_allow_html=True)
col3, col4 = st.columns(2)
with col3:
    remote_work = st.selectbox(T["remote"], T["oui_non"])
    benefits    = st.selectbox(T["benefits"], T["oui_non_nsp"])
with col4:
    seek_help  = st.selectbox(T["seek"], T["oui_non_nsp"])
    anonymity  = st.selectbox(T["anon"], T["oui_non_nsp"])

st.markdown(f"<h3 style='color:{text};text-align:{align}'>{T['sante']}</h3>", unsafe_allow_html=True)
col5, col6 = st.columns(2)
with col5:
    family_history = st.selectbox(T["family"], T["oui_non"])
with col6:
    work_interfere = st.selectbox(T["work_impact"], T["impact_opts"])

# Encodage
gender_enc   = T["genre_opts"].index(gender)
family_enc   = T["oui_non"].index(family_history)
work_enc     = T["impact_opts"].index(work_interfere)
remote_enc   = T["oui_non"].index(remote_work)
benefits_enc = T["oui_non_nsp"].index(benefits)
seek_enc     = T["oui_non_nsp"].index(seek_help)
anon_enc     = T["oui_non_nsp"].index(anonymity)

# ── Sauvegarde historique ─────────────────────────────────────────
HISTORIQUE_FILE = "historique.csv"

def sauvegarder(age, gender, family_history, work_interfere, score_risque, résultat, langue):
    date  = datetime.now().strftime("%d/%m/%Y %H:%M")
    label = T["risque"] if résultat == 1 else T["bienetre"]
    ligne = {"Date": date, "Langue": langue, "Âge": age, "Genre": gender,
             "Antécédents": family_history, "Impact travail": work_interfere,
             "Score risque": f"{score_risque}%", "Résultat": label}
    if os.path.exists(HISTORIQUE_FILE):
        df = pd.read_csv(HISTORIQUE_FILE)
        df = pd.concat([df, pd.DataFrame([ligne])], ignore_index=True)
    else:
        df = pd.DataFrame([ligne])
    df.to_csv(HISTORIQUE_FILE, index=False)

# ── Fonction PDF ──────────────────────────────────────────────────
def generer_pdf(age, gender, family_history, work_interfere, remote_work,
                benefits, seek_help, anonymity, score_risque, score_bienetre,
                résultat, valeurs, importances, feature_names, indices):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=2*cm, leftMargin=2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)
    styles  = getSampleStyleSheet()
    contenu = []
    ts = ParagraphStyle('t', parent=styles['Title'], fontSize=22,
                         textColor=colors.HexColor("#4A90D9"), spaceAfter=6)
    ss = ParagraphStyle('s', parent=styles['Normal'], fontSize=11,
                         textColor=colors.gray, spaceAfter=20)
    hs = ParagraphStyle('h', parent=styles['Heading2'], fontSize=13,
                         textColor=colors.HexColor("#2C3E50"), spaceBefore=14, spaceAfter=8)
    bs = ParagraphStyle('b', parent=styles['Normal'], fontSize=10,
                         leading=16, textColor=colors.HexColor("#333333"))
    contenu.append(Paragraph("MindCheck — Mental Health Report", ts))
    contenu.append(Paragraph(f"Generated: {datetime.now().strftime('%d/%m/%Y %H:%M')}", ss))
    contenu.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#4A90D9")))
    contenu.append(Spacer(1, 0.4*cm))
    cl  = "#E74C3C" if résultat == 1 else "#2ECC71"
    lbl = f"Risk score: {score_risque}%" if résultat == 1 else f"Well-being score: {score_bienetre}%"
    contenu.append(Paragraph("Result", hs))
    contenu.append(Paragraph(lbl, ParagraphStyle('r', parent=styles['Normal'],
                              fontSize=14, textColor=colors.HexColor(cl), fontName="Helvetica-Bold")))
    contenu.append(Spacer(1, 0.3*cm))
    contenu.append(Paragraph("Input information", hs))
    data = [["Criterion","Value"],["Age",str(age)],["Gender",gender],
            ["Family history",family_history],["Work impact",work_interfere],
            ["Remote work",remote_work],["Health benefits",benefits],
            ["Employer support",seek_help],["Anonymity",anonymity]]
    t = Table(data, colWidths=[8*cm, 8*cm])
    t.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),colors.HexColor("#4A90D9")),
        ('TEXTCOLOR',(0,0),(-1,0),colors.white),
        ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),
        ('FONTSIZE',(0,0),(-1,-1),10),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor("#F8F9FA"),colors.white]),
        ('GRID',(0,0),(-1,-1),0.5,colors.HexColor("#DDDDDD")),
        ('PADDING',(0,0),(-1,-1),8),
    ]))
    contenu.append(t)
    contenu.append(Spacer(1, 0.4*cm))
    f1,f2 = feature_names[indices[0]], feature_names[indices[1]]
    p1,p2 = importances[indices[0]]*100, importances[indices[1]]*100
    contenu.append(Paragraph("Key AI factors", hs))
    contenu.append(Paragraph(f"Mainly influenced by <b>{f1}</b> ({p1:.1f}%) and <b>{f2}</b> ({p2:.1f}%).", bs))
    contenu.append(Spacer(1, 0.4*cm))
    contenu.append(Paragraph("Recommendations", hs))
    recs = ["Consult a mental health professional.", "Take time for yourself daily.",
            "Talk to someone you trust."] if résultat == 1 else \
           ["Maintain good sleep habits.", "Exercise regularly.", "Stay socially connected."]
    for r in recs:
        contenu.append(Paragraph(f"• {r}", bs))
    contenu.append(Spacer(1, 0.6*cm))
    contenu.append(HRFlowable(width="100%", thickness=0.5, color=colors.gray))
    contenu.append(Paragraph("MindCheck © 2025 — This tool does not replace professional medical advice.",
                              ParagraphStyle('f', parent=styles['Normal'],
                                             fontSize=8, textColor=colors.gray, alignment=1)))
    doc.build(contenu)
    buffer.seek(0)
    return buffer

# ── Bouton Analyse ────────────────────────────────────────────────
st.markdown("---")
if st.button(T["bouton"]):
    données = [[age, gender_enc, family_enc, work_enc, remote_enc, benefits_enc, seek_enc, anon_enc]]
    
    try:
        résultat = model.predict(données)[0]
        proba = model.predict_proba(données)[0]
        score_risque = int(proba[1] * 100)
        score_bienetre = 100 - score_risque
    except Exception as e:
        st.error(f"Erreur lors de la prédiction: {e}")
        st.stop()

    sauvegarder(age, gender, family_history, work_interfere, score_risque, résultat, langue)

    st.markdown(f"<h2 style='color:{text};text-align:{align}'>{T['resultat']}</h2>", unsafe_allow_html=True)
    if résultat == 1:
        st.error(f"{T['risque']} : **{score_risque}%**")
        st.markdown(T["reco_titre"])
        for r in T["reco"]:
            st.markdown(f"- {r}")
        st.progress(score_risque / 100)
    else:
        st.success(f"{T['bienetre']} : **{score_bienetre}%**")
        st.markdown(T["conseils_titre"])
        for c in T["conseils"]:
            st.markdown(f"- {c}")
        st.progress(score_bienetre / 100)

    # Radar
    st.markdown(f"<h3 style='color:{text};text-align:{align}'>{T['radar']}</h3>", unsafe_allow_html=True)
    categories = T["cat_radar"]
    N = len(categories)
    valeurs = [float(family_enc), work_enc/3, 1-(seek_enc/2),
               1-(benefits_enc/2), 1-(anon_enc/2), float(remote_enc)]
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles_closed = angles + [angles[0]]
    valeurs_closed = valeurs + [valeurs[0]]
    couleur_principale = "#E74C3C" if résultat == 1 else "#2ECC71"

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor(radar_bg)
    ax.set_facecolor(radar_bg)
    for level, color, alpha in [(1.0,"#FFE5E5",0.4),(0.66,"#FFF3CD",0.4),(0.33,"#D4EDDA",0.4)]:
        ax.fill(angles_closed, [level]*(N+1), color=color, alpha=alpha)
    ax.fill(angles_closed, valeurs_closed, color=couleur_principale, alpha=0.3)
    ax.plot(angles_closed, valeurs_closed, color=couleur_principale, linewidth=2.5)
    ax.scatter(angles, valeurs, color=couleur_principale, s=60, zorder=5)
    for angle, val in zip(angles, valeurs):
        ax.annotate(f"{int(val*100)}%", xy=(angle, val), xytext=(angle, val+0.12),
                    ha='center', va='center', fontsize=8, color=couleur_principale, fontweight='bold')
    ax.set_xticks(angles)
    ax.set_xticklabels(categories, size=9, color=label_color)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.33, 0.66, 1.0])
    ax.set_yticklabels(T["niveaux"], size=7, color="gray")
    ax.grid(color=grid_color, linestyle="--", linewidth=0.6, alpha=0.7)
    patch_r = mpatches.Patch(color="#FFE5E5", label=T["zones"][0])
    patch_y = mpatches.Patch(color="#FFF3CD", label=T["zones"][1])
    patch_g = mpatches.Patch(color="#D4EDDA", label=T["zones"][2])
    ax.legend(handles=[patch_r,patch_y,patch_g], loc='upper right',
              bbox_to_anchor=(1.35,1.15), fontsize=8, framealpha=0.8)
    plt.tight_layout()
    st.pyplot(fig)

    # Barres
    st.markdown(f"<h3 style='color:{text};text-align:{align}'>{T['detail']}</h3>", unsafe_allow_html=True)
    for nom, val in zip(T["cat_barres"], valeurs):
        pct   = int(val * 100)
        emoji = "🔴" if pct >= 66 else ("🟡" if pct >= 33 else "🟢")
        st.markdown(f"<span style='color:{text}'><b>{nom}</b> {emoji} <code>{pct}%</code></span>", unsafe_allow_html=True)
        st.progress(val)

    # Explication IA
    st.markdown("---")
    st.markdown(f"<h3 style='color:{text};text-align:{align}'>{T['pourquoi']}</h3>", unsafe_allow_html=True)
    
    if hasattr(model, 'feature_importances_'):
        feature_names = T["feature_names"]
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        fig2.patch.set_facecolor(bar_bg)
        ax2.set_facecolor(bar_bg)
        couleurs_bars = ["#E74C3C" if importances[i] >= 0.15 else
                         ("#F39C12" if importances[i] >= 0.08 else "#3498DB") for i in indices]
        bars = ax2.barh([feature_names[i] for i in indices],
                        [importances[i] for i in indices],
                        color=couleurs_bars, edgecolor="white", height=0.6)
        for bar, val in zip(bars, [importances[i] for i in indices]):
            ax2.text(val+0.003, bar.get_y()+bar.get_height()/2,
                     f"{val*100:.1f}%", va='center', fontsize=9, color=label_color)
        ax2.set_xlabel(T["importance_label"], fontsize=10, color=label_color)
        ax2.set_title(T["importance_titre"], fontsize=11, pad=12, color=label_color)
        ax2.tick_params(colors=label_color)
        ax2.set_xlim(0, max(importances) + 0.08)
        ax2.grid(axis='x', linestyle='--', alpha=0.4, color=grid_color)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.spines['left'].set_color(grid_color)
        ax2.spines['bottom'].set_color(grid_color)
        plt.tight_layout()
        st.pyplot(fig2)
        
        st.info(f"{T['analyse_info']} **{feature_names[indices[0]]}** "
                f"({importances[indices[0]]*100:.1f}%) {T['et']} **{feature_names[indices[1]]}** "
                f"({importances[indices[1]]*100:.1f}%).")
    else:
        st.info("ℹ️ Ce modèle ne fournit pas d'importance des caractéristiques.")
        importances = np.ones(8) / 8
        indices = [0, 1, 2]

    # PDF
    st.markdown("---")
    st.markdown(f"<h3 style='color:{text};text-align:{align}'>{T['pdf_titre']}</h3>", unsafe_allow_html=True)
    
    pdf = generer_pdf(age, gender, family_history, work_interfere, remote_work,
                      benefits, seek_help, anonymity, score_risque, score_bienetre,
                      résultat, valeurs, importances, T["feature_names"], indices)
    
    st.download_button(label=T["pdf_btn"], data=pdf,
                       file_name=f"mindcheck_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                       mime="application/pdf")

# ── Historique ────────────────────────────────────────────────────
st.markdown("---")
st.markdown(f"<h3 style='color:{text};text-align:{align}'>{T['histo_titre']}</h3>", unsafe_allow_html=True)

if os.path.exists(HISTORIQUE_FILE):
    df_hist = pd.read_csv(HISTORIQUE_FILE)
    st.dataframe(df_hist.tail(10).iloc[::-1], use_container_width=True)
    if len(df_hist) >= 2:
        st.markdown(f"<h4 style='color:{text};text-align:{align}'>{T['evolution']}</h4>", unsafe_allow_html=True)
        scores = df_hist["Score risque"].str.replace("%","").astype(int)
        fig3, ax3 = plt.subplots(figsize=(7, 3))
        fig3.patch.set_facecolor(bar_bg)
        ax3.set_facecolor(bar_bg)
        ax3.plot(range(len(scores)), scores, color=accent, linewidth=2, marker='o', markersize=6)
        ax3.fill_between(range(len(scores)), scores, alpha=0.15, color=accent)
        ax3.set_ylabel(T["score_label"], color=label_color, fontsize=10)
        ax3.set_xlabel(T["analyses_label"], color=label_color, fontsize=10)
        ax3.tick_params(colors=label_color)
        ax3.set_ylim(0, 100)
        ax3.grid(axis='y', linestyle='--', alpha=0.4, color=grid_color)
        ax3.spines['top'].set_visible(False)
        ax3.spines['right'].set_visible(False)
        ax3.spines['left'].set_color(grid_color)
        ax3.spines['bottom'].set_color(grid_color)
        plt.tight_layout()
        st.pyplot(fig3)
    if st.button(T["effacer"]):
        os.remove(HISTORIQUE_FILE)
        st.success(T["effacer_ok"])
        st.rerun()
else:
    st.info(T["histo_vide"])

# ── Footer ────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(f'<p style="text-align:center;color:{subtext};font-size:0.8em;">{T["footer"]}</p>', unsafe_allow_html=True)