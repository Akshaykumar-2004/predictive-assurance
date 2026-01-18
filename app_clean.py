import streamlit as st
import pandas as pd
import altair as alt
from ml.predict_risk import RiskPredictor
from genai.unified_client import UnifiedGenAIClient
from config import PAGE_TITLE, PAGE_ICON

st.set_page_config(page_title=PAGE_TITLE or "Orion Assurance Platform", page_icon=PAGE_ICON, layout="wide")

_CSS = '''
/* KPMG blue + white theme */
.stApp { background-color: #ffffff; color: #000000; }
.card {
  background: #ffffff;
  padding: 18px;
  border-radius: 10px;
  box-shadow: 0 8px 24px rgba(0,0,0,0.04);
  border: 1px solid #e6eef8;
}
.metric {font-size:28px; font-weight:700; color:#00338D}
.muted {color:#4b5563}
.small {font-size:12px}
.top-row {display:flex; gap:16px; align-items:center}
section[data-testid="stSidebar"] { background-color: #00338D; }
section[data-testid="stSidebar"] * { color: white !important; }
'''

@st.cache_resource
def load_resources():
    predictor = RiskPredictor()
    predictor.load_model()
    genai_client = UnifiedGenAIClient()
    return predictor, genai_client


def get_explanation_cached(key, fetcher):
    if 'explanations' not in st.session_state:
        st.session_state['explanations'] = {}
    if key in st.session_state['explanations']:
        return st.session_state['explanations'][key]
    val = fetcher()
    st.session_state['explanations'][key] = val
    return val


def main():
    st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)
    predictor, genai_client = load_resources()

    with st.sidebar:
        st.markdown("## Orion Assurance")
        st.markdown("---")
        modules = predictor.get_available_modules()
        selected_module = st.selectbox("Business Module", modules, key="module_select_clean")

        standards = predictor.get_available_standards()
        selected_standard = st.selectbox("Regulatory Standard", standards, key="standard_select_clean")

        st.markdown("---")
        st.markdown("**AI Controls**")
        fast_mode = st.checkbox("Fast mode (lower latency)", value=True, help="Use faster/fallback model when available", key="fast_mode_clean")
        sample_limit = st.slider("Max shown rows", min_value=10, max_value=200, value=50, key="sample_limit_clean")

        st.markdown("\n")
        run_btn = st.button("Run Assessment", key="run_assess_clean")

        st.markdown("---")
        status = genai_client.get_status()
        st.caption(f"AI Engine: {status.get('primary_backend','unknown').upper()} | Latency: {status.get('latency','N/A')}")

    if 'results' not in st.session_state:
        st.session_state['results'] = None

    if run_btn:
        with st.spinner("Running assessment — this may take a few seconds"):
            results = predictor.predict(selected_module, selected_standard)
            st.session_state['results'] = results
            st.session_state['df'] = pd.DataFrame(results)
            try:
                strategy = get_explanation_cached(
                    f"bulk::{selected_module}::{selected_standard}",
                    lambda: genai_client.explain_bulk(results, selected_module, selected_standard)
                )
                if isinstance(strategy, tuple) and len(strategy) == 2:
                    st.session_state['strategy'], st.session_state['src'] = strategy
                else:
                    st.session_state['strategy'] = strategy
                    st.session_state['src'] = status.get('primary_backend','ai')
            except Exception as e:
                st.error(f"AI strategy generation failed: {e}")

    if not st.session_state.get('results'):
        st.markdown("# Welcome")
        st.markdown("Use the sidebar to run a new assessment.\n\nRun the assessment to see KPIs, charts and AI guidance.")
        st.stop()

    df = st.session_state['df']
    df = df.head(sample_limit).copy()

    col1, col2 = st.columns([3,1])
    with col1:
        st.markdown(f"## {selected_module} — Assessment Results")
        st.markdown(f"**Standard:** {selected_standard}")
    with col2:
        st.button("Refresh UI", key='refresh_clean')

    total = len(df)
    high = len(df[df['Risk_Level']=='High'])
    med = len(df[df['Risk_Level']=='Medium'])
    low = len(df[df['Risk_Level']=='Low'])

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown("<div class='card small'><div class='muted'>TOTAL SCOPE</div><div class='metric'>"+str(total)+"</div></div>", unsafe_allow_html=True)
    with k2:
        st.markdown("<div class='card small'><div class='muted'>CRITICAL</div><div class='metric' style='color:#d6362a'>"+str(high)+"</div></div>", unsafe_allow_html=True)
    with k3:
        st.markdown("<div class='card small'><div class='muted'>ELEVATED</div><div class='metric' style='color:#f68d2e'>"+str(med)+"</div></div>", unsafe_allow_html=True)
    with k4:
        st.markdown("<div class='card small'><div class='muted'>AVG DEFECTS</div><div class='metric'>"+f"{df['Historical_Defect_Count'].mean():.1f}"+"</div></div>", unsafe_allow_html=True)

    st.markdown("---")

    left, right = st.columns([2,1])
    with left:
        st.markdown("### Risk Distribution")
        chart_df = df.groupby('Risk_Level').size().reset_index(name='count')
        chart = alt.Chart(chart_df).mark_bar().encode(x='Risk_Level:N', y='count:Q', color='Risk_Level:N')
        st.altair_chart(chart, use_container_width=True)

        st.markdown("### Top 10 Submodules by Confidence")
        top10 = df.sort_values('Confidence', ascending=False).head(10)
        bar = alt.Chart(top10).mark_bar().encode(x='Confidence:Q', y=alt.Y('Submodule_Name:N', sort='-x'))
        st.altair_chart(bar, use_container_width=True)

    with right:
        st.markdown("### Strategic Guidance")
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.write(st.session_state.get('strategy','(no strategy)'))
        st.markdown(f"<div class='small muted'>Generated by: {st.session_state.get('src','AI')}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### Detailed Registry")
    st.dataframe(df.reset_index(drop=True))

    st.markdown("### Expand rows for details & AI explanation")
    for i, row in df.iterrows():
        with st.expander(f"{row['Submodule_Name']} — {row['Risk_Level']}"):
            cols = st.columns([2,1,1,1])
            cols[0].write(f"**Defects:** {row['Historical_Defect_Count']} — **Avg Fix:** {row['Avg_Time_To_Fix_Days']} days")
            cols[1].write(f"**Severity:** {row['Avg_Defect_Severity']}")
            cols[2].write(f"**Confidence:** {row['Confidence']:.2f}")

            key = f"expl::{row['Submodule_Name']}::{row['Risk_Level']}::{int(row.get('Confidence',0)*100)}"
            if st.button("Generate Explanation", key=key):
                with st.spinner("Generating explanation..."):
                    try:
                        expl = get_explanation_cached(key, lambda: genai_client.explain_risk(row.to_dict()))
                        st.success(expl if isinstance(expl, str) else expl[0])
                    except Exception as e:
                        st.error(f"AI explanation failed: {e}")

    csv = st.session_state['df'].to_csv(index=False).encode('utf-8')
    st.download_button("Download results (CSV)", data=csv, file_name=f"{selected_module}_results.csv", mime='text/csv', key='download_csv_clean')


if __name__ == '__main__':
    main()
