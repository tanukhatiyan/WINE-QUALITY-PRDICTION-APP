import numpy as np
import pickle
import streamlit as st

# ---------- Page Configuration ----------
st.set_page_config(
    page_title="🍷 Wine Quality Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- Load model and scaler ----------
with open("WQ_model.pkl", "rb") as model_file:
    model = pickle.load(model_file)

with open("scaler.pkl", "rb") as scaler_file:
    scaler = pickle.load(scaler_file)

# ---------- Custom CSS + Animations ----------
st.markdown("""
<style>
/* Background with gradient and image */
body {
    background: linear-gradient(135deg, rgba(47,23,15,0.85), rgba(81,45,25,0.85)), 
                url('https://images.unsplash.com/photo-1570921268060-0b5f6a73f5be?auto=format&fit=crop&w=1470&q=80');
    background-size: cover;
    background-attachment: fixed;
    color: white;
    font-family: 'Segoe UI', sans-serif;
}

/* Hide streamlit menu and footer */
#MainMenu, footer {visibility: hidden;}

/* Glowing title */
h1 {
    text-align: center;
    font-size: 4rem;
    animation: glow 2s ease-in-out infinite alternate;
    margin-bottom: 0;
}
@keyframes glow {
    from { text-shadow: 0 0 10px #a83232; }
    to { text-shadow: 0 0 20px #ff4c4c, 0 0 30px #e60000; }
}

.subtext {
    text-align: center;
    font-size: 1.2rem;
    color: #f4f4f4;
    margin-bottom: 2rem;
    font-style: italic;
}

/* Result card styling */
.card {
    background: rgba(255, 255, 255, 0.15);
    border-radius: 20px;
    padding: 35px;
    max-width: 600px;
    margin: 2rem auto;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 2px solid rgba(255, 255, 255, 0.1);
    box-shadow: 0 0 30px rgba(0,0,0,0.3);
    text-align: center;
    color: #fff;
    font-size: 1.6rem;
}

/* Quality color borders */
.card.high { border-left: 8px solid limegreen; }
.card.medium { border-left: 8px solid orange; }
.card.low { border-left: 8px solid red; }

/* Custom button */
button[kind="primary"] {
    background-color: #a83232;
    color: white;
    font-size: 1.1rem;
    border-radius: 12px;
    padding: 10px 20px;
    transition: all 0.3s ease;
}
button[kind="primary"]:hover {
    background-color: #ff4c4c;
    transform: scale(1.03);
}
</style>
""", unsafe_allow_html=True)

# ---------- Title ----------
st.markdown("<h1>🍷 Wine Quality Intelligence</h1>", unsafe_allow_html=True)
st.markdown('<div class="subtext">Smarter Tasting – Powered by AI</div>', unsafe_allow_html=True)

# ---------- Sidebar Inputs ----------
st.sidebar.markdown("## 🎛️ Tune the Wine Profile")

fixed_acidity = st.sidebar.slider("Fixed Acidity", 4.0, 16.0, 7.4)
volatile_acidity = st.sidebar.slider("Volatile Acidity", 0.1, 1.5, 0.7)
citric_acid = st.sidebar.slider("Citric Acid", 0.0, 1.0, 0.0)
residual_sugar = st.sidebar.slider("Residual Sugar", 0.5, 15.0, 1.9)
chlorides = st.sidebar.slider("Chlorides", 0.01, 0.2, 0.076)
free_sulfur_dioxide = st.sidebar.slider("Free Sulfur Dioxide", 1, 72, 11)
total_sulfur_dioxide = st.sidebar.slider("Total Sulfur Dioxide", 6, 289, 34)
density = st.sidebar.slider("Density", 0.9900, 1.0050, 0.9978)
pH = st.sidebar.slider("pH", 2.5, 4.5, 3.51)
sulphates = st.sidebar.slider("Sulphates", 0.3, 2.0, 0.56)
alcohol = st.sidebar.slider("Alcohol", 8.0, 15.0, 9.4)

# ---------- Predict Button ----------
# ---------- Centered Predict Button ----------
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_now = st.button("🚀 Predict Now", use_container_width=True)

if predict_now:
    input_data = np.array([[fixed_acidity, volatile_acidity, citric_acid, residual_sugar,
                            chlorides, free_sulfur_dioxide, total_sulfur_dioxide, density,
                            pH, sulphates, alcohol]])
    
    scaled_input = scaler.transform(input_data)
    prediction = model.predict(scaled_input)
    quality = int(prediction[0])

  
   
    

    # ---------- Show Result ----------
    if quality >= 7:
        st.markdown(f"""
            <div class="card high">
                🏆 <strong>Excellent Vintage!</strong><br>
                Predicted Wine Quality Score: <strong>{quality}</strong>
            </div>
        """, unsafe_allow_html=True)
    elif 5 <= quality < 7:
        st.markdown(f"""
            <div class="card medium">
                🍷 <strong>Average Bottle</strong><br>
                Predicted Wine Quality Score: <strong>{quality}</strong>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
            <div class="card low">
                ⚠️ <strong>Below Standard</strong><br>
                Predicted Wine Quality Score: <strong>{quality}</strong>
            </div>
        """, unsafe_allow_html=True)
