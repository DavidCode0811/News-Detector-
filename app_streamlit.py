import streamlit as st
import joblib
import pandas as pd
import random
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Page configuration
st.set_page_config(
    page_title="News Detector",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        text-align: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .accuracy-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-fake {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a6f 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        font-size: 2rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    .prediction-real {
        background: linear-gradient(135deg, #51cf66 0%, #40c057 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        font-size: 2rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    </style>
""", unsafe_allow_html=True)

# Load model and vectorizer
@st.cache_resource
def load_model():
    try:
        model = joblib.load('model.pkl')
        vectorizer = joblib.load('vectorizer.pkl')
        return model, vectorizer, True
    except FileNotFoundError:
        return None, None, False

# Load dataset for examples
@st.cache_data
def load_dataset():
    try:
        df = pd.read_csv('news.csv')
        return df, True
    except FileNotFoundError:
        return None, False

# Get random REAL news
def get_random_real_news(df):
    real_news = df[df['label'] == 'REAL']['text'].tolist()
    if real_news:
        return random.choice(real_news)
    return ""

# Get random FAKE news
def get_random_fake_news(df):
    fake_news = df[df['label'] == 'FAKE']['text'].tolist()
    if fake_news:
        return random.choice(fake_news)
    return ""

# Model accuracy (from training)
MODEL_ACCURACY = 92.74

# Load model
model, vectorizer, model_loaded = load_model()

# Header
st.markdown('<h1 class="main-header">📰 News Detector</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">AI-Powered Fake News Classification System</p>', unsafe_allow_html=True)

# Accuracy display
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.markdown(f"""
    <div class="accuracy-card">
        <h2 style="margin:0; font-size: 1rem; opacity: 0.9;">MODEL ACCURACY</h2>
        <h1 style="margin:0.5rem 0; font-size: 3rem; font-weight: 700;">{MODEL_ACCURACY}%</h1>
        <div style="background: rgba(255,255,255,0.3); height: 10px; border-radius: 5px; margin-top: 1rem;">
            <div style="background: white; height: 100%; width: {MODEL_ACCURACY}%; border-radius: 5px;"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Main content
st.markdown("---")

if not model_loaded:
    st.error("⚠️ Model files not found! Please run the notebook to train and save the model first.")
    st.stop()

# Initialize session state for example text
if 'news_input' not in st.session_state:
    st.session_state.news_input = ""

# Input section
st.markdown("### Enter News Article")
news_text = st.text_area(
    "Paste the news article text below:",
    value=st.session_state.news_input,
    height=200,
    placeholder="Paste the news article text here...",
    help="Enter the full text of the news article you want to classify"
)

# Update session state with widget value
st.session_state.news_input = news_text

# Prediction button
col1, col2, col3 = st.columns([1, 1, 1])
with col2:
    predict_button = st.button(
        "🔍 Analyze News",
        use_container_width=True,
        type="primary"
    )

# Prediction logic
if predict_button:
    if not news_text.strip():
        st.warning("⚠️ Please enter some text to analyze.")
    else:
        try:
            # Transform and predict
            text_vectorized = vectorizer.transform([news_text])
            prediction = model.predict(text_vectorized)[0]
            
            # Get confidence if available
            try:
                prediction_proba = model.predict_proba(text_vectorized)[0]
                confidence = max(prediction_proba) * 100
            except:
                confidence = None
            
            # Display result
            st.markdown("---")
            st.markdown("### Prediction Result")
            
            # Prediction badge
            if prediction.upper() == 'FAKE':
                st.markdown(f'<div class="prediction-fake">🔴 {prediction}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="prediction-real">✅ {prediction}</div>', unsafe_allow_html=True)
            
            # Confidence score
            if confidence is not None:
                st.markdown(f"**Confidence:** {confidence:.2f}%")
            
            # Some spacing
            st.markdown("<br>", unsafe_allow_html=True)
            
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

# Sidebar with example news
with st.sidebar:
    st.markdown("### 📝 Example News Articles")
    st.markdown("Click below to load random example articles for testing:")
    
    # Load dataset
    df, dataset_loaded = load_dataset()
    
    if dataset_loaded and df is not None:
        if st.button("📰 Load REAL News Example", use_container_width=True):
            random_real = get_random_real_news(df)
            if random_real:
                st.session_state.news_input = random_real
                st.rerun()
        
        if st.button("🔴 Load FAKE News Example", use_container_width=True):
            random_fake = get_random_fake_news(df)
            if random_fake:
                st.session_state.news_input = random_fake
                st.rerun()
    else:
        st.warning("⚠️ Dataset not found. Cannot load random examples.")
    
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown(f"""
    **Model Accuracy:** {MODEL_ACCURACY}%
    
    **Algorithm:** Passive Aggressive Classifier
    
    **Features:** TF-IDF Vectorization
    
    This model classifies news articles as either **REAL** or **FAKE** based on the text content.
    """)
