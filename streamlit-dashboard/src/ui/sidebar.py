"""
Sidebar configuration and information.
"""

import streamlit as st
import os


def render_sidebar():
    """Render sidebar with configuration and information."""
    
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        
        # Backend endpoint
        st.markdown("### 🔗 Unified Backend API")
        backend_url = os.environ.get("BACKEND_API_URL") or os.environ.get("LOGPIPELINE_URL") or "http://127.0.0.1:8000"
        
        col1, col2 = st.columns([3, 1])
        with col1:
            st.text_input(
                "Backend URL",
                value=backend_url,
                disabled=True,
                help="Unified FastAPI Backend (serves Workflow 1 & 2 on port 8000)"
            )
        with col2:
            test_clicked = st.button("Test", key="btn_test_backend")
            
        if test_clicked:
            try:
                import requests
                r = requests.get(f"{backend_url.rstrip('/')}/health", timeout=3)
                if r.status_code == 200:
                    d = r.json()
                    st.success(f"Connected: {d.get('service', 'API')} v{d.get('version', '2.0.0')}")
                else:
                    st.error(f"HTTP {r.status_code}")
            except Exception as e:
                st.error(f"Offline: {e}")
        
        st.divider()
        
        # Auto-refresh settings
        st.markdown("### 🔄 Auto-Refresh Settings")
        
        refresh_interval = st.slider(
            "Refresh interval (seconds)",
            min_value=5,
            max_value=60,
            value=st.session_state.auto_refresh_interval,
            step=5,
            key="slider_refresh_interval"
        )
        st.session_state.auto_refresh_interval = refresh_interval
        
        st.caption("⏱️ Dashboard will check for new results at this interval when analysis is running.")
        
        st.divider()
        
        # Information
        st.markdown("## 📖 About")
        
        st.markdown("""
**CI/CD Failure Predictor & RCA Dashboard v1.0**

Integrated analysis platform combining:
- **ORC** for commit analysis
- **Metadata-Pipeline** for failure prediction
- **graph-doc-gen** for code relationships
- **Log Pipeline** for CI log analysis

### Workflows:

**Workflow 1** — Metadata Prediction + Graph RCA
- Analyzes commits with LightGBM
- Explains predictions with SHAP
- Provides graph-based root cause analysis

**Workflow 2** — Automatic CI Log Analysis
- Monitors GitHub Actions workflows
- Analyzes logs when available
- Provides remediation suggestions
        """)
        
        st.divider()
        
        # Status
        st.markdown("## 📊 Status")
        
        if st.button("🔄 Check Backend Status", key="btn_check_status", use_container_width=True):
            with st.spinner("Checking backends..."):
                st.info("Backend status check (not yet implemented)")
        
        st.divider()
        
        # Developer info
        st.markdown("""
**Developer Notes:**

- This dashboard does not modify ORC, Metadata-Pipeline, graph-doc-gen, or Log Pipeline
- All implementations are separated and called via their existing APIs
- GitHub Actions workflow forwarding to Log Pipeline is unchanged
- All results are from actual backend analysis, no mock data
        """)
