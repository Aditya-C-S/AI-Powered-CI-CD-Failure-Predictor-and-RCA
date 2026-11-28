"""
User input section for GitHub repository and commit SHA.
SINGLE INPUT SECTION for both workflows.
"""

import streamlit as st
from src.state.session import reset_wf1_state, reset_wf2_state


def render_input_section():
    """Render the single user input section for both workflows."""
    
    # Create two columns for input fields
    col1, col2 = st.columns([2, 1], gap="small")
    
    with col1:
        repo_input = st.text_input(
            label="GitHub Repository",
            value=st.session_state.github_repo,
            placeholder="e.g., owner/repository-name",
            help="Full GitHub repository in format: owner/repo",
            key="repo_input"
        )
        # Update session state
        if repo_input != st.session_state.github_repo:
            st.session_state.github_repo = repo_input
            reset_wf1_state()
            reset_wf2_state()
    
    with col2:
        sha_input = st.text_input(
            label="Commit SHA",
            value=st.session_state.commit_sha,
            placeholder="Full SHA or short hash",
            help="Full commit SHA (40 chars) or short hash (7+ chars)",
            key="sha_input"
        )
        # Update session state
        if sha_input != st.session_state.commit_sha:
            st.session_state.commit_sha = sha_input
            reset_wf1_state()
            reset_wf2_state()
    
    # Input validation indicator
    is_valid = (
        st.session_state.github_repo.strip() != "" and
        "/" in st.session_state.github_repo and
        st.session_state.commit_sha.strip() != "" and
        len(st.session_state.commit_sha.strip()) >= 7
    )
    
    if is_valid:
        st.success(
            f"✅ Ready: {st.session_state.github_repo} @ {st.session_state.commit_sha[:8]}...",
            icon="✅"
        )
    elif st.session_state.github_repo or st.session_state.commit_sha:
        st.warning(
            "⚠️ Please provide valid GitHub repository (owner/repo) and commit SHA (7+ chars)",
            icon="⚠️"
        )


def render_monitored_repo_sidebar():
    """Render repository monitoring configuration for Workflow 2 (Log Pipeline)."""
    repos_list = list(st.session_state.get("monitored_repos_list", [
        "Aditya-C-S/demo-order-service",
        "Aditya-C-S/CI-CD-Failure-Predictor-",
    ]))
    current_repo = st.session_state.get("monitored_repo", "Aditya-C-S/demo-order-service")

    options = repos_list + ["➕ Add New Repository..."]
    default_idx = repos_list.index(current_repo) if current_repo in repos_list else 0

    selected_option = st.selectbox(
        "Select Repository to Monitor:",
        options=options,
        index=default_idx,
        key="sb_monitored_repo_select",
        help="Select any repository to monitor active live runs or historical analyses."
    )

    if selected_option == "➕ Add New Repository...":
        new_repo = st.text_input(
            "Enter GitHub Repository:",
            placeholder="e.g., owner/repository-name",
            key="sb_new_repo_input"
        )
        if st.button("➕ Add & Monitor", key="btn_add_monitored_repo", use_container_width=True):
            if new_repo and "/" in new_repo:
                cleaned = new_repo.strip()
                if cleaned not in st.session_state.monitored_repos_list:
                    st.session_state.monitored_repos_list.append(cleaned)
                st.session_state.monitored_repo = cleaned
                reset_wf2_state()
                st.rerun()
            else:
                st.error("Please enter a valid repository format: owner/repo")
    else:
        if selected_option != st.session_state.monitored_repo:
            st.session_state.monitored_repo = selected_option
            reset_wf2_state()
            st.rerun()

    # Repository capability / streaming status badge
    mon_repo = st.session_state.monitored_repo.lower()
    has_verified_run = any(
        (r.get("repo_id") or "").lower() == mon_repo and r.get("data_source") == "AUTHENTIC GITHUB ACTIONS"
        for r in st.session_state.get("wf2_runs", [])
    )
    if "demo-order-service" in mon_repo or has_verified_run:
        st.success("🟢 **Live Streaming (Verified Runner)**", icon="🟢")
    elif "flask" in mon_repo and "pallets" not in mon_repo:
        st.warning("🟡 **Integration Configured** (Awaiting Live Run)", icon="🟡")
    else:
        st.info("🔵 **Post-Run API Fallback Only** (GitHub REST API)", icon="🔵")

    st.checkbox(
        "Auto-Select Active Live Runs",
        value=st.session_state.get("wf2_auto_select_live", True),
        key="wf2_auto_select_live",
        help="Automatically switch view to newly arriving live streaming runs without overwriting manual selections."
    )
