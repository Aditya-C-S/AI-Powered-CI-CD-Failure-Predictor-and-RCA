"""
Live Progress Monitoring Display for Log Analysis Workflow.

Displays real-time progress updates during workflow execution:
- Current processing stage
- Log ingestion progress
- Intermediate predictions
- Early warnings
- Parser and RCA status
"""

import streamlit as st
import time
from typing import Dict, Any, Optional, Set
from datetime import datetime

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.logpipeline_handler import LogPipelineHandler


def safe_prob_pct(pred: Any) -> Optional[float]:
    """Safely extract failure probability percentage from a prediction dictionary."""
    if not isinstance(pred, dict):
        return None
    pct = pred.get("failure_probability_pct")
    if pct is not None:
        try:
            v = float(str(pct).replace("%", "").strip())
            return max(0.0, min(100.0, v))
        except (TypeError, ValueError):
            pass
    raw = pred.get("failure_probability")
    if raw is None:
        return None
    try:
        val = float(str(raw).replace("%", "").strip())
        res = val * 100.0 if val <= 1.0 else val
        return max(0.0, min(100.0, res))
    except (TypeError, ValueError):
        return None


def get_stage_display_name(stage_key: str) -> str:
    """Convert stage key to human-readable display name."""
    stage_names = {
        "commit_metadata": "📋 Commit Metadata",
        "metadata_prediction": "🤖 Pre-Build Prediction",
        "neo4j_blast_radius": "🔗 Code Graph Analysis",
        "ci_execution": "🏃 CI Pipeline Execution",
        "live_log_ingestion": "📥 Log Ingestion & Predictions",
        "parser_v2": "📖 Evidence Parser",
        "rca_remediation": "🔎 Root Cause & Remediation"
    }
    return stage_names.get(stage_key, stage_key)


def get_stage_icon(status: str) -> str:
    """Get icon for stage status."""
    icons = {
        "pending": "⏳",
        "in_progress": "🔄",
        "completed": "✅",
        "failed": "❌",
        "skipped": "⏭️"
    }
    return icons.get(status, "◯")


def reconcile_stage_statuses(
    stages: Dict[str, Dict[str, Any]],
    run_status: str = "",
    actual_outcome: str = ""
) -> Dict[str, str]:
    """
    Derive stage statuses with internal consistency guarantees:
    Stages: ci_execution -> live_log_ingestion -> parser_v2 -> rca_remediation
    Rules:
      1. If downstream stage is completed or in_progress, upstream stages MUST NOT be pending.
         They must be marked completed (or failed if outcome == 'failure' and it's ci_execution).
      2. If run is terminal (completed / failed / cancelled):
         - ci_execution is 'failed' if actual_outcome == 'failure' else 'completed'
         - live_log_ingestion is 'completed'
         - parser_v2 is 'completed'
         - rca_remediation is 'completed'
      3. If run is active/running (run_status == 'running'):
         - ci_execution is 'in_progress'
         - live_log_ingestion is 'in_progress'
         - parser_v2 can be 'in_progress' or 'completed'
         - rca_remediation is 'pending' unless actively generating
      4. Distinguish completed, in_progress, pending, skipped, and failed stages.
    """
    run_status = (run_status or "").lower()
    actual_outcome = (actual_outcome or "").lower()
    is_terminal = run_status in ("completed", "failed", "cancelled") or actual_outcome in ("success", "failure")

    raw_statuses: Dict[str, str] = {}
    stage_keys = ["ci_execution", "live_log_ingestion", "parser_v2", "rca_remediation"]
    for k in stage_keys:
        if isinstance(stages, dict) and k in stages and isinstance(stages[k], dict):
            raw_statuses[k] = str(stages[k].get("status") or "pending").lower()
        else:
            raw_statuses[k] = "pending"

    # Terminal run adjustments
    if is_terminal:
        if raw_statuses["ci_execution"] in ("pending", "in_progress", "unknown"):
            raw_statuses["ci_execution"] = "failed" if actual_outcome == "failure" else "completed"
        if raw_statuses["live_log_ingestion"] in ("pending", "in_progress", "unknown"):
            raw_statuses["live_log_ingestion"] = "completed"
        if raw_statuses["parser_v2"] in ("pending", "in_progress", "unknown"):
            raw_statuses["parser_v2"] = "completed"
        if raw_statuses["rca_remediation"] in ("pending", "in_progress", "unknown"):
            raw_statuses["rca_remediation"] = "completed"

        # Downstream propagation for terminal runs:
        if raw_statuses["rca_remediation"] in ("completed", "in_progress"):
            for up in ["ci_execution", "live_log_ingestion", "parser_v2"]:
                if raw_statuses[up] in ("pending", "in_progress"):
                    raw_statuses[up] = "failed" if (up == "ci_execution" and actual_outcome == "failure") else "completed"

        if raw_statuses["parser_v2"] in ("completed", "in_progress"):
            for up in ["ci_execution", "live_log_ingestion"]:
                if raw_statuses[up] in ("pending", "in_progress"):
                    raw_statuses[up] = "failed" if (up == "ci_execution" and actual_outcome == "failure") else "completed"

        return raw_statuses

    # Active streaming run adjustments (run_status == "running"):
    if run_status == "running":
        # 1. CI Execution is actively running on runner
        if raw_statuses["ci_execution"] in ("pending", "unknown"):
            raw_statuses["ci_execution"] = "in_progress"
        # 2. Ingestion & runtime prediction is actively processing
        if raw_statuses["live_log_ingestion"] in ("pending", "unknown"):
            raw_statuses["live_log_ingestion"] = "in_progress"
        # 3. If parser has completed on a partial chunk, Parser can show in_progress or completed,
        # but execution and predictions must be in_progress, NOT pending!
        if raw_statuses["parser_v2"] in ("completed", "in_progress"):
            if raw_statuses["ci_execution"] == "pending":
                raw_statuses["ci_execution"] = "in_progress"
            if raw_statuses["live_log_ingestion"] == "pending":
                raw_statuses["live_log_ingestion"] = "in_progress"
        # 4. Remediation is pending during live execution unless actively generating
        if raw_statuses["rca_remediation"] not in ("in_progress", "completed"):
            raw_statuses["rca_remediation"] = "pending"
    else:
        # Non-terminal, non-running (e.g. pending/waiting)
        if raw_statuses["live_log_ingestion"] in ("completed", "in_progress"):
            if raw_statuses["ci_execution"] == "pending":
                raw_statuses["ci_execution"] = "in_progress"

    return raw_statuses


def render_stage_progress(stages: Dict[str, Dict[str, Any]], current_stage: str) -> None:
    """Render current processing stage indicator."""
    with st.container():
        cols = st.columns([3, 1])
        
        with cols[0]:
            # Display current stage
            if current_stage in stages:
                stage_info = stages[current_stage]
                status = stage_info.get("status", "pending")
                icon = get_stage_icon(status)
                display_name = get_stage_display_name(current_stage)
                st.markdown(f"### {icon} {display_name}")
            else:
                st.markdown("### 🤔 Processing...")
        
        with cols[1]:
            # Stage status badge
            status_colors = {
                "pending": "#FFB84D",      # Orange
                "in_progress": "#4A90E2",  # Blue
                "completed": "#50C878",    # Green
                "failed": "#E74C3C"        # Red
            }
            if current_stage in stages:
                status = stages[current_stage].get("status", "pending")
                color = status_colors.get(status, "#777777")
                badge_text = status.replace("_", " ").upper()
                st.markdown(
                    f"<div style='background-color: {color}; color: white; padding: 8px 12px; "
                    f"border-radius: 4px; text-align: center; font-weight: bold;'>{badge_text}</div>",
                    unsafe_allow_html=True
                )


def render_stage_timeline(stages: Dict[str, Dict[str, Any]], run_data: Optional[Dict[str, Any]] = None) -> None:
    """Render timeline of log analysis stages only (exclude metadata stages)."""
    st.subheader("📊 Processing Timeline")
    
    run_status = ""
    actual_outcome = ""
    if isinstance(run_data, dict):
        run_status = str(run_data.get("status") or "")
        ci_exec = run_data.get("ci_execution") if isinstance(run_data.get("ci_execution"), dict) else {}
        actual_outcome = str(ci_exec.get("workflow_outcome") or run_data.get("actual_outcome") or "")
        
    reconciled = reconcile_stage_statuses(stages, run_status=run_status, actual_outcome=actual_outcome)
    
    timeline_html = "<div style='display: flex; gap: 8px; flex-wrap: wrap; margin: 10px 0;'>"
    
    # Only show log analysis related stages, exclude metadata stages
    stage_displays = {
        "ci_execution": "Execution",
        "live_log_ingestion": "Predictions",
        "parser_v2": "Parser",
        "rca_remediation": "Remediation"
    }
    
    for stage_key, display_name in stage_displays.items():
        status = reconciled.get(stage_key, "pending")
        icon = get_stage_icon(status)
        colors = {
            "pending": "#64748b",
            "in_progress": "#4A90E2",
            "completed": "#50C878",
            "failed": "#E74C3C",
            "skipped": "#94a3b8"
        }
        color = colors.get(status, "#64748b")
        
        timeline_html += f"<div style='background-color: {color}; color: white; padding: 6px 10px; border-radius: 4px; font-size: 12px; white-space: nowrap; font-weight: bold;'>{icon} {display_name}</div>"
    
    timeline_html += "</div>"
    st.markdown(timeline_html, unsafe_allow_html=True)


def render_log_ingestion_progress(
    log_lines_count: int,
    estimated_log_size: Optional[int],
    log_chunks_count: int,
    is_terminal: bool = False,
    is_authentic: bool = False
) -> None:
    """Render log ingestion progress."""
    st.subheader("📥 Log Ingestion Progress")
    
    cols = st.columns([2, 1, 1])
    lines_val = log_lines_count or 0
    try:
        lines_val = int(lines_val)
    except (TypeError, ValueError):
        lines_val = 0
        
    chunks_val = log_chunks_count or 0
    try:
        chunks_val = int(chunks_val)
    except (TypeError, ValueError):
        chunks_val = 0

    has_genuine_estimate = (
        estimated_log_size is not None
        and estimated_log_size > 0
        and estimated_log_size != 1000
    )
    
    with cols[0]:
        if is_terminal:
            st.progress(1.0, text=f"100% ({lines_val:,} lines ingested)")
        elif has_genuine_estimate and estimated_log_size > 0:
            progress = min(99, max(0, int((lines_val / estimated_log_size) * 100)))
            st.progress(progress / 100.0, text=f"{progress}% ({lines_val:,}/{estimated_log_size:,} lines)")
        else:
            st.metric("Log Lines Received", f"{lines_val:,} lines")
    
    with cols[1]:
        st.metric("Chunks Received", chunks_val)
    
    with cols[2]:
        if is_terminal:
            st.metric("Total Lines Ingested", f"{lines_val:,} lines")
        elif has_genuine_estimate:
            st.metric("Total Expected", f"{estimated_log_size:,} lines")
        else:
            st.metric("Expected Lines", "N/A")


def render_live_predictions(
    runtime_predictions: list,
    current_runtime_prediction: Optional[Dict[str, Any]],
    seen_predictions: Set[str]
) -> None:
    """Render live runtime predictions."""
    st.subheader("🧠 Live Predictions")
    
    if not runtime_predictions:
        st.info("⏳ Waiting for first prediction...", icon="ℹ️")
        return
    
    # Show current prediction prominently
    if current_runtime_prediction and isinstance(current_runtime_prediction, dict):
        pred = current_runtime_prediction
        checkpoint = pred.get("checkpoint") or pred.get("depth_percentage")
        prob_pct = safe_prob_pct(pred)
        prob_disp = f"{prob_pct:.1f}%" if prob_pct is not None else "N/A"
        risk_tier = pred.get("risk_tier", "UNKNOWN")
        pred_type = pred.get("prediction_type", "UNKNOWN")
        model = (
            pred.get("model_name")
            or pred.get("model")
            or pred.get("model_id")
            or "Unknown Model"
        )
        evidence_strength = pred.get("evidence_strength", "UNKNOWN")
        pipeline_prog = pred.get("pipeline_progress")

        # Color based on risk tier
        risk_colors = {
            "LOW": "#50C878",
            "MODERATE": "#FFB84D",
            "HIGH": "#FF6B6B",
            "CRITICAL": "#E74C3C"
        }
        color = risk_colors.get(risk_tier, "#777777")

        if pred_type == "STREAMING":
            metric_label = f"⚡ Live Stream (Milestone {pipeline_prog}%)" if pipeline_prog else "⚡ Live In-Flight Stream"
            type_icon = "⚡"
        elif pred_type in ("ACTUAL", "FINAL_ACTUAL"):
            metric_label = f"📊 Checkpoint {checkpoint or 100}%"
            type_icon = "✅"
        elif pred_type == "PROJECTED":
            metric_label = f"📊 Checkpoint {checkpoint}%"
            type_icon = "📊"
        else:
            metric_label = f"📊 Progress {checkpoint or '?'}%"
            type_icon = "⏳"

        cols = st.columns([2, 1, 1, 1])

        with cols[0]:
            st.metric(
                metric_label,
                prob_disp,
                delta=None
            )

        with cols[1]:
            st.markdown(f"<div style='background-color: {color}; color: white; padding: 8px; "
                       f"border-radius: 4px; text-align: center; font-weight: bold;'>{risk_tier}</div>",
                       unsafe_allow_html=True)

        with cols[2]:
            st.markdown(f"**{type_icon} {pred_type}**")

        with cols[3]:
            st.markdown(f"**{evidence_strength}** evidence")
        
        lines_analyzed = (
            pred.get("log_lines_count")
            or pred.get("total_lines")
            or pred.get("lines_count")
            or "?"
        )
        st.caption(f"Model: {model} • Lines analyzed: {lines_analyzed}")
        
        # Mark as seen
        pred_id = f"{checkpoint}_{prob_disp}"
        seen_predictions.add(pred_id)
    
    # Show history of checkpoints
    if isinstance(runtime_predictions, list) and len(runtime_predictions) > 1:
        st.markdown("**Checkpoint History:**")
        
        checkpoint_rows = []
        for pred in runtime_predictions:
            if not isinstance(pred, dict):
                continue
            if pred.get("prediction_type") in ("ACTUAL", "FINAL_ACTUAL", "STREAMING"):
                cp = pred.get("checkpoint", pred.get("depth_percentage")) or "?"
                prob = safe_prob_pct(pred)
                prob_str = f"{prob:.1f}%" if prob is not None else "N/A"
                tier = pred.get("risk_tier", "?")
                timestamp = pred.get("timestamp", "")
                checkpoint_rows.append({
                    "Checkpoint": f"{cp}%",
                    "Probability": prob_str,
                    "Risk Tier": tier,
                    "Time": timestamp[-8:] if timestamp else ""  # HH:MM:SS
                })
        
        if checkpoint_rows:
            # Display as compact table
            for row in checkpoint_rows[-4:]:  # Last 4 checkpoints
                cols = st.columns([1, 1, 1, 1])
                with cols[0]:
                    st.caption(row["Checkpoint"])
                with cols[1]:
                    st.caption(row["Probability"])
                with cols[2]:
                    st.caption(row["Risk Tier"])
                with cols[3]:
                    st.caption(row["Time"])


def _format_warning_checkpoint(warning: Dict[str, Any]) -> Optional[int]:
    """Safely extract valid checkpoint depth percentage (25, 50, 75, 100), or None."""
    if not isinstance(warning, dict):
        return None
    raw_cp = warning.get("checkpoint")
    if raw_cp is None:
        raw_cp = warning.get("depth_percentage")
    if raw_cp is None:
        return None
    try:
        val = int(float(raw_cp))
        if val in (25, 50, 75, 100) or val > 0:
            return val
        return None
    except (TypeError, ValueError):
        return None


def render_early_warnings(
    early_warning: Optional[Dict[str, Any]],
    warning_history: list,
    seen_warnings: Set[str]
) -> None:
    """Render early warning alerts."""
    if not early_warning and not warning_history:
        return
    
    st.subheader("⚠️ Early Warnings")
    
    # Show current active warning prominently
    if early_warning and isinstance(early_warning, dict):
        warning = early_warning
        event_id = warning.get("event_id", "")
        prob_pct_raw = warning.get("failure_probability_pct")
        try:
            prob_pct = float(str(prob_pct_raw).replace("%", "").strip()) if prob_pct_raw is not None else 0.0
        except (TypeError, ValueError):
            prob_pct = 0.0
        thresh_raw = warning.get("threshold_pct")
        try:
            threshold_pct = float(thresh_raw) if thresh_raw is not None else 70.0
        except (TypeError, ValueError):
            threshold_pct = 70.0
        risk_tier = warning.get("risk_tier", "HIGH RISK")
        
        cp_val = _format_warning_checkpoint(warning)
        if cp_val is not None:
            alert_header = f"🚨 **{risk_tier}** at {cp_val}% checkpoint!"
            repeat_header = f"⚠️ **{risk_tier}** at {cp_val}% checkpoint"
        else:
            alert_header = f"🚨 **{risk_tier}** Early Warning detected!"
            repeat_header = f"⚠️ **{risk_tier}** Early Warning detected"
        
        if event_id not in seen_warnings:
            seen_warnings.add(event_id)
            # New warning - show it prominently
            st.error(
                f"{alert_header}\n\n"
                f"Failure probability: **{prob_pct:.1f}%** (Threshold: {threshold_pct:.1f}%)\n\n"
                f"{warning.get('message', '')}"
            )
        else:
            # Already shown - display as info
            st.warning(
                f"{repeat_header}\n"
                f"Failure probability: {prob_pct:.1f}% (Threshold: {threshold_pct:.1f}%)"
            )
    
    # Show warning history
    if isinstance(warning_history, list) and len(warning_history) > 1:
        with st.expander(f"📋 Warning History ({len(warning_history)})"):
            for warning in warning_history[-5:]:
                if not isinstance(warning, dict):
                    continue
                cp_val = _format_warning_checkpoint(warning)
                cp_label = f"Checkpoint {cp_val}%" if cp_val is not None else "Pipeline Alert"
                prob_raw = warning.get("failure_probability_pct")
                try:
                    prob_str = f"{float(prob_raw):.1f}%" if prob_raw is not None else "N/A"
                except (TypeError, ValueError):
                    prob_str = "N/A"
                tier = warning.get("risk_tier", "?")
                st.caption(f"{cp_label}: {prob_str} ({tier})")


def render_parser_status(parser_v2_result: Optional[Dict[str, Any]]) -> None:
    """Render parser V2 status."""
    if not parser_v2_result or not isinstance(parser_v2_result, dict):
        return
    
    status = parser_v2_result.get("status", "pending")
    
    if status == "pending":
        st.info("⏳ Parser V2: Waiting to process logs...", icon="ℹ️")
    elif status == "processing":
        st.info("🔍 Parser V2: Processing and extracting evidence...", icon="ℹ️")
    elif status == "completed":
        extracted = parser_v2_result.get("extracted_evidence") or []
        failures = parser_v2_result.get("failure_indicators") or []
        st.success(f"✅ Parser V2: Completed - {len(extracted)} evidence items, {len(failures)} failure indicators", icon="✅")
    elif status == "error":
        error_msg = parser_v2_result.get("error_summary", "Unknown error")
        st.error(f"❌ Parser V2: {error_msg}", icon="❌")


def render_rca_status(rca_result: Optional[Dict[str, Any]], remediation_result: Optional[Dict[str, Any]]) -> None:
    """Render RCA and remediation status."""
    if not rca_result and not remediation_result:
        return
    
    st.subheader("🔎 Root Cause Analysis")
    
    cols = st.columns(2)
    
    with cols[0]:
        if isinstance(rca_result, dict):
            status = rca_result.get("status", "pending")
            if status == "pending":
                st.info("⏳ RCA: Pending", icon="ℹ️")
            elif status == "in_progress":
                st.info("🔍 RCA: Analyzing...", icon="ℹ️")
            elif status == "completed":
                root_causes = rca_result.get("root_causes") or []
                st.success(f"✅ RCA: Found {len(root_causes)} root cause(s)", icon="✅")
            elif status == "no_failure_detected":
                st.success("✅ RCA: No failure detected", icon="✅")
            elif status == "insufficient_evidence":
                st.warning("⚠️ RCA: Insufficient evidence", icon="⚠️")
    
    with cols[1]:
        if isinstance(remediation_result, dict):
            status = remediation_result.get("status", "pending")
            if status == "pending":
                st.info("⏳ Remediation: Pending", icon="ℹ️")
            elif status == "generated":
                recommendations = remediation_result.get("recommendations") or []
                st.success(f"✅ Remediation: {len(recommendations)} recommendations", icon="✅")
            elif status == "not_applicable":
                st.info("ℹ️ Remediation: Not applicable", icon="ℹ️")


def render_live_progress_section(run_data: Dict[str, Any]) -> None:
    """
    Render complete live progress monitoring section.
    
    Shows real-time updates during workflow execution:
    - Current stage
    - Live predictions
    - Early warnings
    - Parser and RCA status
    """
    if not isinstance(run_data, dict):
        return

    # Check if run is already terminal
    run_status = str(run_data.get("status") or "").lower()
    ci_exec = run_data.get("ci_execution") if isinstance(run_data.get("ci_execution"), dict) else {}
    actual_outcome = str(ci_exec.get("workflow_outcome") or run_data.get("actual_outcome") or "").lower()
    stages = run_data.get("stages") if isinstance(run_data.get("stages"), dict) else {}
    rca_stage = stages.get("rca_remediation") if isinstance(stages.get("rca_remediation"), dict) else {}
    
    is_terminal = (
        run_status in ("completed", "failed", "cancelled")
        or actual_outcome in ("success", "failure")
        or rca_stage.get("status") == "completed"
    )

    # Never render live monitoring for terminal runs
    if is_terminal:
        return

    st.markdown("---")
    st.markdown("## 🔴 LIVE MONITORING")
    
    # Current status and stage
    current_stage = run_data.get("current_stage", "unknown")
    
    # Show LIVE indicator if still running
    if run_status == "running":
        st.markdown(
            "<div style='background-color: #ff4444; color: white; padding: 4px 8px; "
            "border-radius: 3px; display: inline-block; font-weight: bold; margin-bottom: 10px;'>"
            "🔴 LIVE</div>",
            unsafe_allow_html=True
        )
    
    # Render stage progress
    render_stage_progress(stages, current_stage)
    render_stage_timeline(stages, run_data=run_data)
    
    st.divider()

    # Log ingestion progress
    lines_count = run_data.get("log_lines_count") or run_data.get("total_lines") or 0
    try:
        lines_count = int(lines_count)
    except (TypeError, ValueError):
        lines_count = 0
    chunks_count = run_data.get("log_chunks_count") or 0
    try:
        chunks_count = int(chunks_count)
    except (TypeError, ValueError):
        chunks_count = 0
    estimated_size = run_data.get("estimated_log_size")
    try:
        estimated_size = int(estimated_size) if estimated_size is not None else None
    except (TypeError, ValueError):
        estimated_size = None
        
    prov = run_data.get("provenance_info") or {}
    is_auth = bool(prov.get("is_authentic") or run_data.get("data_source") == "AUTHENTIC GITHUB ACTIONS")
    
    render_log_ingestion_progress(
        lines_count, estimated_size, chunks_count,
        is_terminal=False,
        is_authentic=is_auth
    )

    st.divider()
    
    # Live predictions
    runtime_predictions = run_data.get("runtime_predictions", [])
    current_runtime_prediction = run_data.get("current_runtime_prediction")
    
    if runtime_predictions or current_runtime_prediction:
        if "wf2_live_predictions_seen" not in st.session_state:
            st.session_state.wf2_live_predictions_seen = set()
        
        render_live_predictions(
            runtime_predictions,
            current_runtime_prediction,
            st.session_state.wf2_live_predictions_seen
        )
        st.divider()
    
    # Early warnings
    early_warning = run_data.get("early_warning")
    warning_history = run_data.get("warning_history", [])
    
    if early_warning or warning_history:
        if "wf2_live_warnings_seen" not in st.session_state:
            st.session_state.wf2_live_warnings_seen = set()
        
        render_early_warnings(
            early_warning,
            warning_history,
            st.session_state.wf2_live_warnings_seen
        )
        st.divider()
    
    # Parser status
    parser_v2_result = run_data.get("parser_v2_result")
    render_parser_status(parser_v2_result)
    
    # RCA and remediation status
    rca_result = run_data.get("rca_result")
    remediation_result = run_data.get("remediation_result")
    render_rca_status(rca_result, remediation_result)
    
    st.markdown("---")
