import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import os

# --- 1. CONFIGURATION (Dark Mode) ---
st.set_page_config(
    page_title="Churn Guard Pro",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. CUSTOM CSS ---
st.markdown("""
<style>
    /* Dark Theme Colors */
    .stApp { background-color: #0e1117; color: #fafafa; }
    section[data-testid="stSidebar"] { background-color: #262730; }
    
    /* Metrics & Cards */
    div[data-testid="metric-container"] { 
        background-color: #1f2937; 
        border: 1px solid #374151; 
        padding: 10px; 
        border-radius: 8px; 
        color: white; 
    }
    
    /* KPI Card Style */
    .kpi-card {
        background-color: #1f2937;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        border-left: 5px solid #3b82f6;
        margin-bottom: 10px;
    }
    .kpi-title { font-size: 14px; color: #9ca3af; font-weight: bold; text-transform: uppercase; }
    .kpi-value { font-size: 28px; font-weight: 800; color: #f3f4f6; margin: 5px 0; }
    .kpi-subtext { font-size: 12px; color: #6b7280; }
    
    /* Spacing for main content so footer doesn't cover it */
    .block-container { padding-bottom: 70px; }

    /* FIXED FOOTER STYLE */
    .footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background-color: #1f2937; /* Matches card color */
        color: #9ca3af;
        text-align: center;
        padding: 15px;
        font-size: 14px;
        border-top: 1px solid #374151;
        z-index: 999;
    }
</style>
""", unsafe_allow_html=True)

# --- 3. DATA LOADING ---
@st.cache_data
def load_data():
    if not os.path.exists("WA_Fn-UseC_-Telco-Customer-Churn.csv"): return None
    df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].mean(), inplace=True)
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    return df

def prepare_features(df):
    features = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges', 
                'Contract', 'InternetService', 'PaymentMethod']
    data = df[features].copy()
    data['Contract'] = data['Contract'].map({'Month-to-month': 0, 'One year': 1, 'Two year': 2})
    data['InternetService'] = data['InternetService'].map({'DSL': 0, 'Fiber optic': 1, 'No': 2})
    data['PaymentMethod'] = data['PaymentMethod'].map({
        'Electronic check': 0, 'Mailed check': 1, 
        'Bank transfer (automatic)': 2, 'Credit card (automatic)': 3
    })
    return data, df['Churn']

raw_df = load_data()

# --- 4. SIDEBAR ---
st.sidebar.header("🛡️ Churn Guard Pro")
page = st.sidebar.radio("Navigate", ["📊 Dashboard", "🧠 Model Insights", "🧪 Simulator", "🎯 Strategy"])
st.sidebar.markdown("---")
# REMOVED THE DEV INFO FROM HERE

# --- HELPER FUNCTIONS ---
def kpi_card(title, value, subtext, icon, color="#3b82f6"):
    st.markdown(f"""
    <div class="kpi-card" style="border-left: 5px solid {color}">
        <span style="float:right; font-size:24px; opacity:0.5; color:white;">{icon}</span>
        <div class="kpi-title">{title}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-subtext">{subtext}</div>
    </div>
    """, unsafe_allow_html=True)

# NEW FOOTER FUNCTION
def add_footer():
    st.markdown("""
    <div class="footer">
        Built by <b>Nitesh Reddy</b> | Libraries: Streamlit, Pandas, Scikit-learn, Plotly, XGBoost
    </div>
    """, unsafe_allow_html=True)

# --- 5. MAIN PAGES ---
if raw_df is None: st.error("🚨 Dataset Not Found!"); st.stop()

# PAGE 1: DASHBOARD
if page == "📊 Dashboard":
    st.title("📊 Churn Guard Pro: Executive Dashboard")
    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card("Total Customers", f"{len(raw_df):,}", "Active Database", "👥", "#3b82f6")
    with c2: kpi_card("Churn Rate", f"{raw_df['Churn'].mean()*100:.1f}%", "Industry Avg: ~20%", "📉", "#ef4444")
    with c3:
        risk_ct = len(raw_df[(raw_df['Contract']=='Month-to-month') & (raw_df['InternetService']=='Fiber optic')])
        kpi_card("High Risk Users", f"{risk_ct:,}", "Month-to-Month + Fiber", "⚠️", "#f59e0b")
    with c4: kpi_card("Avg Tenure", f"{raw_df['tenure'].mean():.1f} M", "Loyalty Metric", "⏳", "#10b981")
    
    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Churn by Contract Type")
        df_chart = raw_df.groupby('Contract')['Churn'].mean().reset_index()
        fig = px.bar(df_chart, x='Contract', y='Churn', color='Churn', template="plotly_dark", color_continuous_scale="Reds")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.subheader("Risk by Service")
        net_churn = raw_df.groupby('InternetService')['Churn'].mean().reset_index()
        fig2 = px.pie(net_churn, values='Churn', names='InternetService', template="plotly_dark", color_discrete_sequence=px.colors.qualitative.Bold)
        st.plotly_chart(fig2, use_container_width=True)
    
    add_footer() # Add footer to bottom of page

# PAGE 2: MODEL INSIGHTS
elif page == "🧠 Model Insights":
    st.title("🧠 AI Model Lab")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.subheader("Settings")
        model_name = st.selectbox("Algorithm", ["Random Forest", "XGBoost", "Logistic Regression"])
        split = st.slider("Train Split", 50, 90, 80)
        if st.button("🚀 Train Model", type="primary"):
            X, y = prepare_features(raw_df)
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=(100-split)/100, random_state=42)
            if model_name == "Random Forest": model = RandomForestClassifier()
            elif model_name == "XGBoost": model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
            else: model = LogisticRegression(max_iter=1000)
            model.fit(X_train, y_train)
            st.session_state['model'] = model
            st.session_state['acc'] = accuracy_score(y_test, model.predict(X_test))
            st.session_state['algo'] = model_name
            st.success("Trained!")
    with c2:
        if 'model' in st.session_state:
            st.metric("Model Accuracy", f"{st.session_state['acc']:.1%}")
            if st.session_state['algo'] != "Logistic Regression":
                imp = pd.DataFrame({'Feature': prepare_features(raw_df)[0].columns, 'Importance': st.session_state['model'].feature_importances_})
                fig = px.bar(imp.sort_values('Importance'), x='Importance', y='Feature', orientation='h', template="plotly_dark")
                st.plotly_chart(fig, use_container_width=True)
    
    add_footer() # Add footer to bottom of page

# PAGE 3: SIMULATOR
elif page == "🧪 Simulator":
    st.title("🧪 Risk Simulator")
    if 'model' not in st.session_state: st.warning("Train a model first!"); st.stop()
    
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Customer Profile")
        tenure = st.slider("Tenure", 0, 72, 12)
        monthly = st.number_input("Monthly Charges", 0, 200, 80)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        internet = st.selectbox("Internet", ["Fiber optic", "DSL", "No"])
        payment = st.selectbox("Payment", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
        senior = st.checkbox("Senior Citizen")
        
        btn = st.button("Predict Risk", type="primary")

    with c2:
        st.subheader("Result")
        if btn:
            row = [1 if senior else 0, tenure, monthly, tenure*monthly,
                   0 if contract=="Month-to-month" else 1 if contract=="One year" else 2,
                   0 if internet=="DSL" else 1 if internet=="Fiber optic" else 2,
                   0 if payment=="Electronic check" else 1 if payment=="Mailed check" else 2 if payment=="Bank transfer" else 3]
            prob = st.session_state['model'].predict_proba([row])[0][1]
            
            # Risk Logic
            if prob < 0.4:
                status = "🟢 Low Risk"
                color = "#10b981"
                msg = "This customer is happy! Keep doing what you're doing."
            elif prob < 0.7:
                status = "🟡 Moderate Risk"
                color = "#f59e0b"
                msg = "Warning signs detected. Consider offering a small discount."
            else:
                status = "🔴 High Risk"
                color = "#ef4444"
                msg = "Danger! This customer is highly likely to leave. Action needed!"
            
            fig = go.Figure(go.Indicator(mode="gauge+number", value=prob*100, 
                gauge={'axis':{'range':[None,100]}, 'bar':{'color':"white"}, 
                       'steps':[{'range':[0,40], 'color':"#10b981"}, {'range':[40,70], 'color':"#f59e0b"}, {'range':[70,100], 'color':"#ef4444"}]}))
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={'color': "white"}, height=300)
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown(f"<h3 style='color: {color}; text-align: center;'>{status}</h3>", unsafe_allow_html=True)
            st.info(f"{msg}")
    
    add_footer() # Add footer to bottom of page

# PAGE 4: STRATEGY
elif page == "🎯 Strategy":
    st.title("🎯 Retention Strategy")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("💰 Revenue Saver")
        loss = raw_df[raw_df['Churn']==1]['MonthlyCharges'].sum()
        st.metric("Total Monthly Loss", f"${loss:,.0f}")
        
        target = st.slider("Target Churn Reduction (%)", 0, 50, 15)
        saved = loss * (target/100)
        st.success(f"You could save: **${saved:,.0f}** per month!")
        
    with col2:
        st.subheader("💡 Strategic Actions")
        st.info("1️⃣ **Fiber Users:** Check technical stability in their area.")
        st.info("2️⃣ **Month-to-Month:** Offer 10% off for annual commitment.")
        st.info("3️⃣ **Senior Citizens:** Create a simpler, dedicated support line.")
        
        data_csv = "Customer,Risk\nC001,High\nC002,Low"
        st.download_button("📥 Download Action List", data_csv, "action_plan.csv", "text/csv")

    add_footer() # Add footer to bottom of page