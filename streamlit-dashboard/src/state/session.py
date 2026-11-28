"""
Session state management for Streamlit dashboard.
Maintains user input and workflow states across page reruns.
"""

import streamlit as st
from datetime import datetime


def initialize_session_state():
    """Initialize session state variables."""
    
    # User Input
    if "github_repo" not in st.session_state:
        st.session_state.github_repo = ""
    
    if "commit_sha" not in st.session_state:
        st.session_state.commit_sha = ""
    
    # Workflow 1: Metadata Prediction + Graph RCA
    if "wf1_status" not in st.session_state:
        st.session_state.wf1_status = "idle"  # idle, analyzing, completed, failed
    
    if "wf1_results" not in st.session_state:
        st.session_state.wf1_results = None
    
    if "wf1_error" not in st.session_state:
        st.session_state.wf1_error = None
    
    if "wf1_last_analyzed" not in st.session_state:
        st.session_state.wf1_last_analyzed = None
    
    # Workflow 2: CI Log Analysis
    if "wf2_status" not in st.session_state:
        st.session_state.wf2_status = "idle"
    
    if "wf2_runs" not in st.session_state:
        st.session_state.wf2_runs = []
    
    if "wf2_results" not in st.session_state:
        st.session_state.wf2_results = None
    
    if "wf2_error" not in st.session_state:
        st.session_state.wf2_error = None
    
    if "wf2_last_refresh" not in st.session_state:
        st.session_state.wf2_last_refresh = None
    
    if "wf2_selected_run" not in st.session_state:
        st.session_state.wf2_selected_run = None
    
    # Polling state tracking
    if "wf2_last_discovery_repo" not in st.session_state:
        st.session_state.wf2_last_discovery_repo = None
    
    if "wf2_last_discovery_sha" not in st.session_state:
        st.session_state.wf2_last_discovery_sha = None
    
    if "wf2_last_discovery_time" not in st.session_state:
        st.session_state.wf2_last_discovery_time = None
    
    if "wf2_polling_active" not in st.session_state:
        st.session_state.wf2_polling_active = False
    
    if "wf2_selected_run_id" not in st.session_state:
        st.session_state.wf2_selected_run_id = None

    # Monitored Repository Configuration (Workflow 2 Live Monitoring)
    if "monitored_repo" not in st.session_state:
        st.session_state.monitored_repo = "Aditya-C-S/demo-order-service"

    if "monitored_repos_list" not in st.session_state:
        st.session_state.monitored_repos_list = [
            "Aditya-C-S/demo-order-service",
            "Aditya-C-S/flask",
            "Aditya-C-S/CI-CD-Failure-Predictor-",
        ]

    if "wf2_auto_select_live" not in st.session_state:
        st.session_state.wf2_auto_select_live = True

    if "wf2_user_locked_run_id" not in st.session_state:
        st.session_state.wf2_user_locked_run_id = None

    if "wf2_github_discovered_runs" not in st.session_state:
        st.session_state.wf2_github_discovered_runs = []

    if "wf2_monitoring_active" not in st.session_state:
        st.session_state.wf2_monitoring_active = True
    
    # Graph Viewer state
    if "show_graph_viewer" not in st.session_state:
        st.session_state.show_graph_viewer = False
    
    # Auto-refresh configuration
    if "auto_refresh_enabled" not in st.session_state:
        st.session_state.auto_refresh_enabled = True
    
    if "auto_refresh_interval" not in st.session_state:
        st.session_state.auto_refresh_interval = 5  # seconds (changed from 10 to 5)
    
    # Live Progress Monitoring (Workflow 2)
    if "wf2_live_run_data" not in st.session_state:
        st.session_state.wf2_live_run_data = None
    
    if "wf2_live_polling_active" not in st.session_state:
        st.session_state.wf2_live_polling_active = False
    
    if "wf2_live_last_poll_time" not in st.session_state:
        st.session_state.wf2_live_last_poll_time = None
    
    if "wf2_live_predictions_seen" not in st.session_state:
        st.session_state.wf2_live_predictions_seen = set()
    
    if "wf2_live_warnings_seen" not in st.session_state:
        st.session_state.wf2_live_warnings_seen = set()
    
    if "wf2_live_poll_interval" not in st.session_state:
        st.session_state.wf2_live_poll_interval = 3  # seconds during active run


def get_wf1_status_display(status: str) -> str:
    """Convert workflow 1 status to display string."""
    status_map = {
        "idle": "⏹️ Waiting for input",
        "analyzing": "🔄 Analyzing commit...",
        "completed": "✅ Analysis completed",
        "failed": "❌ Analysis failed"
    }
    return status_map.get(status, status)


def get_wf2_status_display(status: str) -> str:
    """Convert workflow 2 status to display string."""
    status_map = {
        "idle": "⏹️ Ready",
        "discovering": "🔍 Discovering runs...",
        "waiting": "⏳ Waiting for CI run...",
        "running": "🔄 Workflow running...",
        "logs_received": "📋 Logs received, processing...",
        "analyzing": "🔍 Analysis in progress...",
        "completed": "✅ Analysis completed",
        "failed": "❌ Workflow failed",
        "unavailable": "⚠️ Backend unavailable"
    }
    return status_map.get(status, status)


def _set_state(key: str, val: any):
    """Safely set a key in session_state whether it's a dict or object."""
    if isinstance(st.session_state, dict):
        st.session_state[key] = val
    else:
        try:
            setattr(st.session_state, key, val)
        except Exception:
            try:
                st.session_state[key] = val
            except Exception:
                pass


def reset_wf1_state():
    """Reset Workflow 1 state."""
    _set_state("wf1_status", "idle")
    _set_state("wf1_results", None)
    _set_state("wf1_error", None)
    _set_state("wf1_last_analyzed", None)
    _set_state("show_graph_viewer", False)


def reset_wf2_state():
    """Reset Workflow 2 state."""
    _set_state("wf2_status", "idle")
    _set_state("wf2_runs", [])
    _set_state("wf2_results", None)
    _set_state("wf2_error", None)
    _set_state("wf2_last_refresh", None)
    _set_state("wf2_selected_run", None)
    _set_state("wf2_selected_run_id", None)
    _set_state("wf2_user_locked_run_id", None)
    _set_state("wf2_polling_active", False)
    _set_state("wf2_last_discovery_repo", None)
    _set_state("wf2_last_discovery_sha", None)
    _set_state("wf2_last_discovery_time", None)
    _set_state("wf2_live_run_data", None)
    _set_state("wf2_live_last_poll_time", 0)
    if isinstance(st.session_state, dict):
        if "_cached_terminal_runs" in st.session_state:
            st.session_state["_cached_terminal_runs"] = {}
    elif hasattr(st.session_state, "_cached_terminal_runs"):
        _set_state("_cached_terminal_runs", {})
