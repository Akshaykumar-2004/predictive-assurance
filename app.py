"""
Predictive Assurance - Risk-Based UAT Planning Assistant
Professional Multi-Page Streamlit Application with KPMG Design Theme
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from ml.predict_risk import RiskPredictor
from genai.unified_client import UnifiedGenAIClient
import time

# Page configuration
st.set_page_config(
    page_title="Predictive Assurance | KPMG",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# KPMG Color Palette
COLORS = {
    'primary_blue': '#00338D',      # KPMG Dark Blue
    'secondary_blue': '#0091DA',    # KPMG Bright Blue
    'accent': '#005EB8',            # Medium Blue
    'high_risk': '#E31937',         # Red
    'medium_risk': '#FF9900',       # Orange
    'low_risk': '#008A00',          # Green
    'bg_light': '#F7F7F7',          # Light Gray
    'text_dark': '#1A1A1A',         # Almost Black
    'white': '#FFFFFF'
}

# Custom CSS for KPMG Professional Design
st.markdown(f"""
<style>
    /* Import KPMG-style font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global styles */
    * {{
        font-family: 'Inter', sans-serif;
    }}
    
    /* Main container */
    .main {{
        background: linear-gradient(135deg, {COLORS['bg_light']} 0%, {COLORS['white']} 100%);
    }}
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {COLORS['primary_blue']} 0%, {COLORS['accent']} 100%);
        padding-top: 2rem;
    }}
    
    [data-testid="stSidebar"] * {{
        color: {COLORS['white']} !important;
    }}
    
    /* Header styling */
    .header-container {{
        background: linear-gradient(90deg, {COLORS['primary_blue']} 0%, {COLORS['secondary_blue']} 100%);
        padding: 3rem 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0, 51, 141, 0.2);
        animation: slideDown 0.6s ease-out;
    }}
    
    .header-title {{
        color: {COLORS['white']};
        font-size: 3rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.2);
    }}
    
    .header-subtitle {{
        color: {COLORS['white']};
        font-size: 1.2rem;
        font-weight: 300;
        margin-top: 0.5rem;
        opacity: 0.9;
    }}
    
    /* Card styling */
    .metric-card {{
        background: {COLORS['white']};
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        margin: 1rem 0;
        border-left: 5px solid {COLORS['secondary_blue']};
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }}
    
    .metric-card:hover {{
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.15);
    }}
    
    .metric-value {{
        font-size: 2.5rem;
        font-weight: 700;
        color: {COLORS['primary_blue']};
        margin: 0;
    }}
    
    .metric-label {{
        font-size: 0.9rem;
        color: {COLORS['text_dark']};
        opacity: 0.7;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 0.5rem;
    }}
    
    /* Risk badges */
    .risk-high {{
        background: {COLORS['high_risk']};
        color: white;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
        animation: pulse 2s infinite;
    }}
    
    .risk-medium {{
        background: {COLORS['medium_risk']};
        color: white;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
    }}
    
    .risk-low {{
        background: {COLORS['low_risk']};
        color: white;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
    }}
    
    /* Explanation box */
    .explanation-box {{
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-left: 5px solid {COLORS['secondary_blue']};
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1.5rem 0;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1);
        word-wrap: break-word;
        overflow-wrap: break-word;
        white-space: normal;
    }}
    
    .explanation-title {{
        color: {COLORS['primary_blue']};
        font-weight: 600;
        font-size: 1.1rem;
        margin-bottom: 0.8rem;
    }}
    
    .explanation-box p {{
        line-height: 1.8;
        margin: 0.5rem 0;
        word-wrap: break-word;
        overflow-wrap: break-word;
        white-space: normal;
    }}
    
    /* Animations */
    @keyframes slideDown {{
        from {{
            opacity: 0;
            transform: translateY(-30px);
        }}
        to {{
            opacity: 1;
            transform: translateY(0);
        }}
    }}
    
    @keyframes pulse {{
        0%, 100% {{
            opacity: 1;
        }}
        50% {{
            opacity: 0.7;
        }}
    }}
    
    @keyframes fadeIn {{
        from {{
            opacity: 0;
        }}
        to {{
            opacity: 1;
        }}
    }}
    
    .fade-in {{
        animation: fadeIn 0.8s ease-in;
    }}
    
    /* Button styling */
    .stButton>button {{
        background: linear-gradient(90deg, {COLORS['secondary_blue']} 0%, {COLORS['primary_blue']} 100%);
        color: white;
        border: none;
        padding: 0.8rem 2.5rem;
        border-radius: 25px;
        font-weight: 600;
        font-size: 1.1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0, 145, 218, 0.4);
    }}
    
    .stButton>button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0, 145, 218, 0.6);
    }}
    
    /* Dataframe styling */
    .dataframe {{
        border: none !important;
        border-radius: 10px;
        overflow: hidden;
    }}
    
    /* Progress bar */
    .stProgress > div > div {{
        background-color: {COLORS['secondary_blue']};
    }}
</style>
""", unsafe_allow_html=True)


# Initialize session state
if 'page' not in st.session_state:
    st.session_state.page = 'home'
if 'predictor' not in st.session_state:
    st.session_state.predictor = None
if 'genai_client' not in st.session_state:
    st.session_state.genai_client = None
if 'predictions' not in st.session_state:
    st.session_state.predictions = None
if 'explanations_cache' not in st.session_state:
    st.session_state.explanations_cache = {}  # Cache explanations by sub-module name


@st.cache_resource
def load_models():
    """Load ML and GenAI models (cached)."""
    predictor = RiskPredictor()
    predictor.load_model()
    genai_client = UnifiedGenAIClient()
    return predictor, genai_client


def render_home_page():
    """Render the home/welcome page."""
    
    # Header
    st.markdown(f"""
    <div class="header-container">
        <h1 class="header-title">🎯 Predictive Assurance</h1>
        <p class="header-subtitle">AI-Powered Risk-Based UAT Planning for Audit Documentation Systems</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Introduction
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 📋 System Overview")
        st.markdown("""
        This intelligent system helps audit testing teams **focus effort on historically fragile areas** 
        by analyzing past defect patterns and predicting risk levels for UAT planning.
        
        **What it does:**
        - Analyzes historical defect data across audit modules
        - Predicts High/Medium/Low risk levels with 98% accuracy
        - Provides audit-specific testing guidance
        - Recommends resource allocation strategies
        
        **What it does NOT do:**
        - Generate test cases (you still use CMD)
        - Make Pass/Fail decisions
        - Replace tester judgment
        """)
        
        st.markdown("### 🎯 Key Features")
        
        features = [
            ("🔍", "Dual Query Modes", "Search by Standard only OR Standard + Module"),
            ("🤖", "ML-Powered", "Random Forest classifier with 98% accuracy"),
            ("💡", "Smart Explanations", "Audit-specific reasoning and scenarios"),
            ("📊", "Visual Analytics", "Interactive dashboards and risk heatmaps"),
            ("⚡", "Real-Time", "Instant predictions with no lag"),
            ("🔒", "Privacy-First", "Rule-based fallback, no external dependency required")
        ]
        
        for icon, title, desc in features:
            st.markdown(f"""
            <div class="metric-card">
                <h3 style="margin: 0; color: {COLORS['primary_blue']};">{icon} {title}</h3>
                <p style="margin: 0.5rem 0 0 0; opacity: 0.8;">{desc}</p>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("### 📈 System Stats")
        
        # Load predictor for stats
        if st.session_state.predictor is None:
            with st.spinner("Loading models..."):
                st.session_state.predictor, st.session_state.genai_client = load_models()
        
        predictor = st.session_state.predictor
        
        # Get stats
        total_modules = predictor.data['Module_Name'].nunique()
        total_submodules = predictor.data['Submodule_Name'].nunique()
        total_standards = predictor.data['Audit_Standard'].nunique()
        total_records = len(predictor.data)
        
        stats = [
            (total_modules, "Audit Modules"),
            (total_submodules, "Sub-Modules"),
            (total_standards, "Standards"),
            (total_records, "Historical Records")
        ]
        
        for value, label in stats:
            st.markdown(f"""
            <div class="metric-card">
                <p class="metric-value">{value}</p>
                <p class="metric-label">{label}</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # CTA Button
        if st.button("🚀 Start Risk Analysis"):
            st.session_state.page = 'analysis'
            st.rerun()
    
    # How it works
    st.markdown("---")
    st.markdown("### 🔄 How It Works")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div style="text-align: center; padding: 2rem;">
            <div style="background: {COLORS['secondary_blue']}; color: white; width: 60px; height: 60px; 
                        border-radius: 50%; display: flex; align-items: center; justify-content: center; 
                        margin: 0 auto 1rem; font-size: 2rem; font-weight: bold;">1</div>
            <h4 style="color: {COLORS['primary_blue']};">Select Standard</h4>
            <p style="opacity: 0.7;">Choose audit standard (PCAOB, AICPA, etc.)</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div style="text-align: center; padding: 2rem;">
            <div style="background: {COLORS['secondary_blue']}; color: white; width: 60px; height: 60px; 
                        border-radius: 50%; display: flex; align-items: center; justify-content: center; 
                        margin: 0 auto 1rem; font-size: 2rem; font-weight: bold;">2</div>
            <h4 style="color: {COLORS['primary_blue']};">Optional: Select Module</h4>
            <p style="opacity: 0.7;">Narrow down to specific module or leave blank for all</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div style="text-align: center; padding: 2rem;">
            <div style="background: {COLORS['secondary_blue']}; color: white; width: 60px; height: 60px; 
                        border-radius: 50%; display: flex; align-items: center; justify-content: center; 
                        margin: 0 auto 1rem; font-size: 2rem; font-weight: bold;">3</div>
            <h4 style="color: {COLORS['primary_blue']};">Analyze</h4>
            <p style="opacity: 0.7;">ML model predicts risk levels instantly</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div style="text-align: center; padding: 2rem;">
            <div style="background: {COLORS['secondary_blue']}; color: white; width: 60px; height: 60px; 
                        border-radius: 50%; display: flex; align-items: center; justify-content: center; 
                        margin: 0 auto 1rem; font-size: 2rem; font-weight: bold;">4</div>
            <h4 style="color: {COLORS['primary_blue']};">Plan Testing</h4>
            <p style="opacity: 0.7;">Get actionable recommendations</p>
        </div>
        """, unsafe_allow_html=True)


def render_analysis_page():
    """Render the analysis/results page."""
    
    # Load models if not loaded
    if st.session_state.predictor is None:
        with st.spinner("Initializing prediction engine..."):
            st.session_state.predictor, st.session_state.genai_client = load_models()
    
    predictor = st.session_state.predictor
    genai_client = st.session_state.genai_client
    
    # Header
    st.markdown(f"""
    <div class="header-container">
        <h1 class="header-title">📊 Risk Analysis Dashboard</h1>
        <p class="header-subtitle">Predict and analyze risk levels for audit sub-modules</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Input Section
    with st.container():
        st.markdown("### 🎯 Analysis Parameters")
        
        col1, col2, col3, col4 = st.columns([2, 2, 1, 1])
        
        with col1:
            # Get available standards
            standards = predictor.get_available_standards()
            selected_standard = st.selectbox(
                "Audit Standard *",
                options=standards,
                help="Required: Select the audit standard for analysis"
            )
        
        with col2:
            # Get available modules
            modules = predictor.get_available_modules()
            selected_module = st.selectbox(
                "Module (Optional)",
                options=["All Modules"] + modules,
                help="Optional: Select specific module or leave as 'All Modules' to see all modules under the selected standard"
            )
        
        with col3:
            st.markdown("<br>", unsafe_allow_html=True)  # Spacing
            analyze_button = st.button(
                "🔍 Analyze Risk",
                type="primary"
            )
        
        with col4:
            st.markdown("<br>", unsafe_allow_html=True)  # Spacing
            if st.button("🔄 Clear Cache", help="Clear cached explanations to regenerate"):
                st.session_state.explanations_cache = {}
                st.success("Cache cleared!")
                time.sleep(0.5)
                st.rerun()
    
    # Analysis logic
    if analyze_button:
        with st.spinner("🤖 Running ML prediction model..."):
            try:
                # Determine query mode
                if selected_module == "All Modules":
                    predictions = predictor.predict(
                        module_name=None,
                        audit_standard=selected_standard
                    )
                    query_desc = f"All modules under {selected_standard}"
                else:
                    predictions = predictor.predict(
                        module_name=selected_module,
                        audit_standard=selected_standard
                    )
                    query_desc = f"{selected_module} | {selected_standard}"
                
                st.session_state.predictions = predictions
                st.session_state.query_desc = query_desc
                
                st.success(f"✅ Analysis complete! Found {len(predictions)} sub-modules.")
                time.sleep(0.5)
                
            except Exception as e:
                st.error(f"❌ Error during analysis: {str(e)}")
                return
    
    # Display results if available
    if st.session_state.predictions:
        predictions = st.session_state.predictions
        query_desc = st.session_state.query_desc
        
        st.markdown("---")
        st.markdown(f"### 📈 Results for: **{query_desc}**")
        
        # Summary metrics
        risk_counts = pd.Series([p['Risk_Level'] for p in predictions]).value_counts()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <p class="metric-value">{len(predictions)}</p>
                <p class="metric-label">Total Sub-Modules</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            high_count = risk_counts.get('High', 0)
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: {COLORS['high_risk']};">
                <p class="metric-value" style="color: {COLORS['high_risk']};">{high_count}</p>
                <p class="metric-label">High Risk</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            medium_count = risk_counts.get('Medium', 0)
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: {COLORS['medium_risk']};">
                <p class="metric-value" style="color: {COLORS['medium_risk']};">{medium_count}</p>
                <p class="metric-label">Medium Risk</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            low_count = risk_counts.get('Low', 0)
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: {COLORS['low_risk']};">
                <p class="metric-value" style="color: {COLORS['low_risk']};">{low_count}</p>
                <p class="metric-label">Low Risk</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Visualizations
        st.markdown("### 📊 Risk Distribution")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Pie chart
            fig_pie = go.Figure(data=[go.Pie(
                labels=list(risk_counts.index),
                values=list(risk_counts.values),
                marker=dict(colors=[COLORS[f"{k.lower()}_risk"] for k in risk_counts.index]),
                hole=0.4,
                textinfo='label+percent',
                textfont=dict(size=14, color='white', family='Inter')
            )])
            fig_pie.update_layout(
                showlegend=True,
                height=400,
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(family='Inter', size=12)
            )
            st.plotly_chart(fig_pie, use_container_width=False)
        
        with col2:
            # Bar chart by defect count
            df_viz = pd.DataFrame(predictions).nlargest(10, 'Historical_Defect_Count')
            fig_bar = px.bar(
                df_viz,
                x='Historical_Defect_Count',
                y='Submodule_Name',
                color='Risk_Level',
                color_discrete_map={'High': COLORS['high_risk'], 'Medium': COLORS['medium_risk'], 'Low': COLORS['low_risk']},
                orientation='h',
                title="Top 10 Sub-Modules by Defect Count"
            )
            fig_bar.update_layout(
                height=400,
                showlegend=True,
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(family='Inter', size=12),
                yaxis={'categoryorder':'total ascending'}
            )
            st.plotly_chart(fig_bar, use_container_width=False)
        
        # Detailed table
        st.markdown("### 📋 Detailed Risk Assessment")
        
        df_display = pd.DataFrame(predictions)
        
        # Add risk badge column
        def risk_badge(risk):
            if risk == 'High':
                return f'<span class="risk-high">{risk}</span>'
            elif risk == 'Medium':
                return f'<span class="risk-medium">{risk}</span>'
            else:
                return f'<span class="risk-low">{risk}</span>'
        
        # Format dataframe
        df_formatted = df_display[['Submodule_Name', 'Module_Name', 'Risk_Level', 'Confidence', 
                                     'Historical_Defect_Count', 'Avg_Defect_Severity', 'Avg_Time_To_Fix_Days']].copy()
        df_formatted.columns = ['Sub-Module', 'Module', 'Risk', 'Confidence', 'Defects', 'Severity', 'Fix Days']
        df_formatted['Confidence'] = (df_formatted['Confidence'] * 100).round(1).astype(str) + '%'
        
        st.dataframe(
            df_formatted,
            height=400,
            hide_index=True
        )
        
        # AI Explanation Section
        st.markdown("---")
        st.markdown("### 🤖 AI-Powered Testing Strategy")
        
        with st.spinner("Generating audit-specific recommendations..."):
            try:
                # Create cache key for bulk explanation
                cache_key = f"bulk_{selected_module}_{selected_standard}"
                
                # Check if already cached
                if cache_key in st.session_state.explanations_cache:
                    strategy = st.session_state.explanations_cache[cache_key]['strategy']
                    backend = st.session_state.explanations_cache[cache_key]['backend']
                else:
                    # Generate new explanation
                    strategy, backend = genai_client.explain_bulk(
                        predictions,
                        module_name=selected_module if selected_module != "All Modules" else "All Modules",
                        audit_standard=selected_standard
                    )
                    # Cache it
                    st.session_state.explanations_cache[cache_key] = {
                        'strategy': strategy,
                        'backend': backend
                    }
                
                st.markdown(f"""
                <div class="explanation-box fade-in">
                    <p class="explanation-title">💡 Overall Testing Strategy</p>
                    <p style="line-height: 1.6;">{strategy}</p>
                    <p style="opacity: 0.6; font-size: 0.85rem; margin-top: 1rem;">Generated by: {backend}</p>
                </div>
                """, unsafe_allow_html=True)
                
            except Exception as e:
                st.warning(f"Could not generate AI explanation: {str(e)}")
        
        # Individual explanations (expandable)
        st.markdown("### 📝 Individual Sub-Module Analysis")
        
        # Show top 5 high-risk items
        high_risk_items = [p for p in predictions if p['Risk_Level'] == 'High'][:5]
        
        if high_risk_items:
            st.info(f"💡 Showing top {len(high_risk_items)} high-risk sub-modules. Expand for audit-specific guidance.")
            
            for item in high_risk_items:
                # Create unique cache key
                cache_key = f"{item['Submodule_Name']}_{item['Module_Name']}_{item['Audit_Standard']}"
                
                with st.expander(f"🔴 {item['Submodule_Name']} - {item['Module_Name']}"):
                    col1, col2 = st.columns([3, 1])
                    
                    with col1:
                        # Check if explanation already cached
                        if cache_key in st.session_state.explanations_cache:
                            explanation = st.session_state.explanations_cache[cache_key]['explanation']
                            backend = st.session_state.explanations_cache[cache_key]['backend']
                            
                            st.markdown(f"""
                            <div style="background: #f9f9f9; padding: 1.5rem; border-radius: 8px; border-left: 4px solid #00338D;">
                                <p style="margin: 0; line-height: 1.8; color: #1A1A1A; font-size: 0.95rem;">{explanation}</p>
                            </div>
                            <p style="opacity: 0.5; font-size: 0.8rem; margin-top: 0.5rem;">✓ Cached from: {backend}</p>
                            """, unsafe_allow_html=True)
                        else:
                            # Generate new explanation
                            with st.spinner("Generating explanation..."):
                                try:
                                    explanation, backend = genai_client.explain_risk(item)
                                    
                                    # Cache it
                                    st.session_state.explanations_cache[cache_key] = {
                                        'explanation': explanation,
                                        'backend': backend
                                    }
                                    
                                    st.markdown(f"""
                                    <div style="background: #f9f9f9; padding: 1.5rem; border-radius: 8px; border-left: 4px solid #00338D;">
                                        <p style="margin: 0; line-height: 1.8; color: #1A1A1A; font-size: 0.95rem;">{explanation}</p>
                                    </div>
                                    <p style="opacity: 0.5; font-size: 0.8rem; margin-top: 0.5rem;">Generated by: {backend}</p>
                                    """, unsafe_allow_html=True)
                                except Exception as e:
                                    st.error(f"Could not generate explanation: {str(e)}")
                    
                    with col2:
                        st.metric("Confidence", f"{int(item['Confidence']*100)}%")
                        st.metric("Defects", item['Historical_Defect_Count'])
                        st.metric("Severity", f"{item['Avg_Defect_Severity']}/5")
                        st.metric("Fix Days", item['Avg_Time_To_Fix_Days'])


# Sidebar navigation
with st.sidebar:
    st.markdown(f"""
    <div style="text-align: center; padding: 2rem 0;">
        <h2 style="color: white; font-size: 1.8rem; margin: 0;">KPMG</h2>
        <p style="color: white; opacity: 0.8; font-size: 0.9rem;">Predictive Assurance</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Navigation
    if st.button("🏠 Home"):
        st.session_state.page = 'home'
        st.rerun()
    
    if st.button("📊 Risk Analysis"):
        st.session_state.page = 'analysis'
        st.rerun()
    
    st.markdown("---")
    
    # System info
    st.markdown("### 📌 System Info")
    if st.session_state.predictor:
        backend = st.session_state.genai_client.get_status()
        st.info(f"**AI Backend:** {backend['primary_backend']}")
        st.success("**ML Model:** Loaded ✓")
        
        # Show cache status
        cache_count = len(st.session_state.explanations_cache)
        if cache_count > 0:
            st.success(f"**Cached Explanations:** {cache_count}")
        else:
            st.info("**Cached Explanations:** 0")
    else:
        st.warning("Models not loaded")
    
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; opacity: 0.6; font-size: 0.8rem;">
        <p>Version 1.0.0</p>
        <p>© 2025 KPMG</p>
    </div>
    """, unsafe_allow_html=True)


# Page router
if st.session_state.page == 'home':
    render_home_page()
elif st.session_state.page == 'analysis':
    render_analysis_page()