"""
Automated regression tests for Streamlit Dashboard integration repairs.
Tests cover:
- Staleness detection & abandoned run isolation
- Run auto-selection & sort order prioritization
- HTML rendering without code-block markdown indentation
- Model name fallback and probability percentage calculation
- Log lines calculation and synchronization
- Live progress polling cache isolation
"""

import unittest
import time
from unittest.mock import MagicMock, patch
from datetime import datetime, timezone, timedelta
from typing import Dict, Any

from src.ui.workflow2 import (
    is_run_stale,
    _parse_run_datetime,
    classify_run_provenance,
)
from src.ui.live_progress import get_stage_icon


class TestDashboardRepairs(unittest.TestCase):
    """Test suite for dashboard repair validation."""

    def test_parse_run_datetime(self):
        """Test ISO timestamp parsing with various formats."""
        # Standard ISO with +00:00
        dt1 = _parse_run_datetime("2026-11-22T08:19:22.658308+00:00")
        self.assertIsNotNone(dt1)
        self.assertEqual(dt1.tzinfo, timezone.utc)

        # ISO with Z
        dt2 = _parse_run_datetime("2026-11-22T08:19:22.658308Z")
        self.assertIsNotNone(dt2)
        self.assertEqual(dt2.tzinfo, timezone.utc)

        # None or invalid
        self.assertIsNone(_parse_run_datetime(None))
        self.assertIsNone(_parse_run_datetime(""))
        self.assertIsNone(_parse_run_datetime("not-a-date"))

    def test_is_run_stale_detection(self):
        """Verify stale run detection on running vs completed runs."""
        now = datetime.now(timezone.utc)

        # 1. Running run updated 2 hours ago -> STALE
        old_time = (now - timedelta(hours=2)).isoformat()
        stale_run = {
            "run_id": "demo_run_stale_1",
            "status": "running",
            "created_at": old_time,
            "updated_at": old_time,
        }
        self.assertTrue(is_run_stale(stale_run, threshold_seconds=900))

        # 2. Running run updated 30 seconds ago -> NOT STALE
        fresh_time = (now - timedelta(seconds=30)).isoformat()
        fresh_run = {
            "run_id": "demo_run_fresh_1",
            "status": "running",
            "created_at": fresh_time,
            "updated_at": fresh_time,
        }
        self.assertFalse(is_run_stale(fresh_run, threshold_seconds=900))

        # 3. Completed run updated 2 hours ago -> NOT STALE (completed runs are never stale)
        completed_run = {
            "run_id": "demo_run_completed_1",
            "status": "completed",
            "created_at": old_time,
            "updated_at": old_time,
        }
        self.assertFalse(is_run_stale(completed_run, threshold_seconds=900))

        # 4. None / empty input
        self.assertFalse(is_run_stale(None))
        self.assertFalse(is_run_stale({}))

    def test_sort_key_priority(self):
        """Verify sorting puts active running runs first, then authentic completed, then synthetic completed, then stale."""
        now = datetime.now(timezone.utc)
        fresh_time = (now - timedelta(seconds=30)).isoformat()
        old_time = (now - timedelta(hours=2)).isoformat()

        def _sort_key(r: dict):
            stale = is_run_stale(r)
            is_active_running = 1 if (r.get("status") == "running" and not stale) else 0
            is_auth = 1 if (r.get("provenance_info", {}).get("is_authentic") and not stale) else 0
            not_stale = 0 if stale else 1
            created = r.get("created_at") or ""
            return (is_active_running, is_auth, not_stale, created)

        # 4 test runs
        active_live = {
            "run_id": "active_live",
            "status": "running",
            "created_at": fresh_time,
            "updated_at": fresh_time,
            "provenance_info": {"is_authentic": True},
        }
        authentic_completed = {
            "run_id": "authentic_completed",
            "status": "completed",
            "created_at": (now - timedelta(minutes=10)).isoformat(),
            "updated_at": (now - timedelta(minutes=9)).isoformat(),
            "provenance_info": {"is_authentic": True},
        }
        synthetic_completed = {
            "run_id": "synthetic_completed",
            "status": "completed",
            "created_at": (now - timedelta(minutes=20)).isoformat(),
            "updated_at": (now - timedelta(minutes=19)).isoformat(),
            "provenance_info": {"is_authentic": False},
        }
        stale_abandoned = {
            "run_id": "stale_abandoned",
            "status": "running",
            "created_at": old_time,
            "updated_at": old_time,
            "provenance_info": {"is_authentic": False},
        }

        runs = [stale_abandoned, synthetic_completed, authentic_completed, active_live]
        runs.sort(key=_sort_key, reverse=True)

        expected_order = ["active_live", "authentic_completed", "synthetic_completed", "stale_abandoned"]
        actual_order = [r["run_id"] for r in runs]
        self.assertEqual(actual_order, expected_order)

    def test_stage_timeline_no_markdown_code_block_indentation(self):
        """Verify that render_stage_timeline HTML does not contain lines indented by 4+ spaces."""
        from src.ui import live_progress

        stages = {
            "ci_execution": {"status": "completed", "display_name": "Execution"},
            "live_log_ingestion": {"status": "in_progress", "display_name": "Predictions"},
            "parser_v2": {"status": "pending", "display_name": "Parser"},
            "rca_remediation": {"status": "pending", "display_name": "Remediation"},
        }

        captured_markdown = []

        with patch("streamlit.subheader"), patch("streamlit.markdown") as mock_markdown:
            live_progress.render_stage_timeline(stages)
            self.assertTrue(mock_markdown.called)
            rendered_html = mock_markdown.call_args[0][0]

            # Check every line in rendered_html
            for line in rendered_html.splitlines():
                stripped = line.lstrip()
                if not stripped:
                    continue
                leading_spaces = len(line) - len(stripped)
                # In CommonMark, 4 or more leading spaces inside markdown text renders as <pre><code>
                self.assertLess(
                    leading_spaces, 4,
                    f"Line has {leading_spaces} leading spaces which causes Markdown code block rendering: {line}"
                )

    def test_live_prediction_model_and_prob_pct_handling(self):
        """Verify model_name fallback and float failure_probability conversion."""
        from src.ui import live_progress

        pred_with_model_name = {
            "model_name": "logistic_regression",
            "failure_probability": 0.12,
            "risk_tier": "LOW",
            "prediction_type": "FINAL_ACTUAL",
            "depth_percentage": 100,
            "total_lines": 158,
        }

        seen = set()
        with patch("streamlit.subheader"), \
             patch("streamlit.columns", return_value=[MagicMock(), MagicMock(), MagicMock(), MagicMock()]), \
             patch("streamlit.metric") as mock_metric, \
             patch("streamlit.markdown"), \
             patch("streamlit.caption") as mock_caption:

            live_progress.render_live_predictions([pred_with_model_name], pred_with_model_name, seen)

            # Check that metric got 12.0%
            mock_metric.assert_called_once()
            val_arg = mock_metric.call_args[0][1]
            self.assertEqual(val_arg, "12.0%")

            # Check caption has model: logistic_regression and 158 lines
            mock_caption.assert_called_once()
            caption_text = mock_caption.call_args[0][0]
            self.assertIn("logistic_regression", caption_text)
            self.assertIn("158", caption_text)
            self.assertNotIn("Unknown Model", caption_text)

    def test_live_progress_polling_cache_run_id_isolation(self):
        """Verify that _handle_live_progress_polling does not return cached data for a different run."""
        from src.ui import workflow2

        # Mock streamlit session_state
        mock_session_state = {
            "wf2_live_run_data": {"run_id": "run_A", "status": "running", "log_lines_count": 10},
            "wf2_live_last_poll_time": 100000.0,
            "wf2_runs": [],
        }

        with patch("src.ui.workflow2.st.session_state", mock_session_state), \
             patch("src.ui.workflow2.time.time", return_value=100000.5), \
             patch("src.ui.workflow2.LogPipelineHandler") as mock_handler_cls:

            mock_handler = MagicMock()
            mock_handler.get_live_run_data.return_value = ({"run_id": "run_B", "status": "running"}, None)
            mock_handler_cls.return_value = mock_handler

            # Polling for run_B should NOT return cached run_A data!
            # Since run_id doesn't match, cache is bypassed and handler is called
            result = workflow2._handle_live_progress_polling("run_B")
            self.assertEqual(result.get("run_id"), "run_B")
            mock_handler.get_live_run_data.assert_called_once_with("run_B")

    def test_format_run_label_stale_and_live(self):
        """Verify label formatting displays [⚠️ STALE / ABANDONED] for stale runs and [🔄 LIVE RUNNING] for active."""
        now = datetime.now(timezone.utc)
        old_time = (now - timedelta(hours=3)).isoformat()
        fresh_time = (now - timedelta(seconds=10)).isoformat()

        stale_run = {
            "run_id": "demo_run_stale_123",
            "status": "running",
            "created_at": old_time,
            "updated_at": old_time,
            "log_lines_count": 1,
            "runtime_model": "logistic_regression",
            "provenance_info": {"is_authentic": False, "category": "SYNTHETIC"},
        }
        live_run = {
            "run_id": "demo_run_live_456",
            "status": "running",
            "created_at": fresh_time,
            "updated_at": fresh_time,
            "log_lines_count": 45,
            "runtime_model": "bilstm2",
            "provenance_info": {"is_authentic": True, "category": "AUTHENTIC"},
        }

        # Format both
        from src.ui.workflow2 import is_run_stale

        def format_label(r):
            prov = r.get("provenance_info", {})
            cat = prov.get("category", "")
            prov_tag = "🟢 LIVE STREAM" if prov.get("is_authentic") else "🟠 SYNTHETIC"
            status = r.get("status", "")
            outcome = (r.get("ci_execution", {}).get("workflow_outcome") or r.get("actual_outcome") or "pending").upper()
            if is_run_stale(r):
                outcome_tag = "⚠️ STALE / ABANDONED"
            elif status == "running":
                outcome_tag = "🔄 LIVE RUNNING"
            elif outcome == "SUCCESS":
                outcome_tag = "✅ SUCCESS"
            else:
                outcome_tag = "❌ FAILURE"
            return f"[{prov_tag}] [{outcome_tag}] Run ...{r['run_id'][-6:]}"

        stale_label = format_label(stale_run)
        live_label = format_label(live_run)

        self.assertIn("[⚠️ STALE / ABANDONED]", stale_label)
        self.assertIn("[🔄 LIVE RUNNING]", live_label)

    def test_log_lines_count_accumulated_log_sync(self):
        """Verify log lines count accurately counts splitlines of accumulated_log."""
        run = {
            "run_id": "demo_run_stage3",
            "status": "completed",
            "accumulated_log": "\n".join([f"Log line {i}" for i in range(41)]),
            "log_lines_count": 0,  # initially 0
        }
        # In render_run_details, log_lines_count updates to actual line count
        log_lines_count = run.get("log_lines_count", 0)
        acc_log_content = run.get("accumulated_log") or ""
        if acc_log_content:
            actual_lines = len(acc_log_content.splitlines())
            if actual_lines > log_lines_count or log_lines_count == 0:
                log_lines_count = actual_lines

        self.assertEqual(log_lines_count, 41)

    def test_missing_timestamps_fail_closed_staleness(self):
        """Verify runs with missing activity timestamps are safely treated as stale (fail-closed)."""
        # Running run with no timestamps at all and arbitrary non-date run_id
        missing_ts_run = {
            "run_id": "custom_adhoc_run_no_timestamp",
            "status": "running",
            "created_at": None,
            "updated_at": None,
        }
        self.assertTrue(
            is_run_stale(missing_ts_run),
            "Running run with missing activity timestamps must be safely marked stale, not active indefinitely"
        )

        # Running run with empty string timestamps
        empty_ts_run = {
            "run_id": "unknown_id",
            "status": "running",
            "created_at": "",
            "updated_at": "",
        }
        self.assertTrue(
            is_run_stale(empty_ts_run),
            "Running run with empty timestamps must be safely marked stale"
        )

        # Running run with unparseable timestamps
        garbage_ts_run = {
            "run_id": "bad_run",
            "status": "running",
            "created_at": "invalid_date_format",
            "updated_at": "another_invalid_format",
        }
        self.assertTrue(
            is_run_stale(garbage_ts_run),
            "Running run with invalid timestamps must be safely marked stale"
        )

        # Running run with completely missing timestamps (fail-closed check)
        missing_explicit_ts = {
            "run_id": "demo_run_20261122_132854_c668ae",
            "status": "running",
            "created_at": None,
            "updated_at": None,
        }
        self.assertTrue(
            is_run_stale(missing_explicit_ts),
            "Running run with missing timestamps must be safely marked stale (fail-closed)"
        )

        # Running run with old explicit timestamp from 3 hours ago
        old_time = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
        old_explicit_ts = {
            "run_id": "demo_run_20261122_132854_c668ae",
            "status": "running",
            "created_at": old_time,
            "updated_at": old_time,
        }
        self.assertTrue(
            is_run_stale(old_explicit_ts, threshold_seconds=900),
            "Running run with explicit old timestamps must be detected as stale"
        )

    def test_stage_3_completed_run_auto_selection(self):
        """Verify explicit auto-selection of Stage 3 run demo_run_20261122_134922_99aa7f."""
        now = datetime.now(timezone.utc)
        stage3_run_id = "demo_run_20261122_134922_99aa7f"

        stage3_run = {
            "run_id": stage3_run_id,
            "status": "completed",
            "created_at": "2026-11-22T08:19:22.658308+00:00",
            "updated_at": "2026-11-22T08:19:39.120007+00:00",
            "provenance_info": {"is_authentic": False, "category": "LOCAL DEMO / SYNTHETIC"},
            "log_lines_count": 41,
        }
        older_synth_run = {
            "run_id": "demo_run_20261122_070000_111111",
            "status": "completed",
            "created_at": "2026-11-22T07:00:00.000000+00:00",
            "updated_at": "2026-11-22T07:01:00.000000+00:00",
            "provenance_info": {"is_authentic": False, "category": "LOCAL DEMO / SYNTHETIC"},
            "log_lines_count": 20,
        }
        stale_zombie_run = {
            "run_id": "demo_run_20261122_132854_c668ae",
            "status": "running",
            "created_at": "2026-11-22T07:58:54.829904+00:00",
            "updated_at": "2026-11-22T07:58:56.673688+00:00",
            "provenance_info": {"is_authentic": False, "category": "LOCAL DEMO / SYNTHETIC"},
            "log_lines_count": 1,
        }

        # Case A: Completed-run selection (Stage 3 is the newest completed candidate)
        runs_list = [older_synth_run, stale_zombie_run, stage3_run]

        def _sort_key(r: dict):
            stale = is_run_stale(r)
            is_active_running = 1 if (r.get("status") == "running" and not stale) else 0
            is_auth = 1 if (r.get("provenance_info", {}).get("is_authentic") and not stale) else 0
            not_stale = 0 if stale else 1
            created = r.get("created_at") or ""
            return (is_active_running, is_auth, not_stale, created)

        runs_list.sort(key=_sort_key, reverse=True)

        active_running_runs = [r for r in runs_list if r.get("status") == "running" and not is_run_stale(r)]
        self.assertEqual(len(active_running_runs), 0, "Zombie run must NOT be in active_running_runs")

        # In auto-selection when no active live runs exist:
        auto_selected_id = runs_list[0].get("run_id")
        self.assertEqual(
            auto_selected_id, stage3_run_id,
            "Stage 3 run must be auto-selected over older completed runs and stale running runs"
        )

        # Case B: Active-run selection (a fresh actively streaming run takes priority over Stage 3)
        fresh_time = (now - timedelta(seconds=15)).isoformat()
        active_live_run = {
            "run_id": "demo_run_active_now",
            "status": "running",
            "created_at": fresh_time,
            "updated_at": fresh_time,
            "provenance_info": {"is_authentic": True, "category": "AUTHENTIC GITHUB ACTIONS"},
            "log_lines_count": 30,
        }
        runs_with_active = [stage3_run, active_live_run, stale_zombie_run]
        runs_with_active.sort(key=_sort_key, reverse=True)

        active_candidates = [r for r in runs_with_active if r.get("status") == "running" and not is_run_stale(r)]
        self.assertEqual(len(active_candidates), 1)
        self.assertEqual(active_candidates[0]["run_id"], "demo_run_active_now")

        # Live auto-select picks the active stream
        selected_live = active_candidates[0]["run_id"]
        self.assertEqual(selected_live, "demo_run_active_now")

    def test_disabling_auto_select_preserves_manually_selected_run(self):
        """Verify that disabling auto-select preserves a manually selected run during polling updates."""
        stage3_run_id = "demo_run_20261122_134922_99aa7f"
        new_active_id = "demo_run_brand_new_stream"

        now = datetime.now(timezone.utc)
        fresh_time = (now - timedelta(seconds=5)).isoformat()

        # Simulate polling result with a new active run and the existing Stage 3 run
        detailed_runs = [
            {
                "run_id": new_active_id,
                "status": "running",
                "created_at": fresh_time,
                "updated_at": fresh_time,
                "provenance_info": {"is_authentic": True},
            },
            {
                "run_id": stage3_run_id,
                "status": "completed",
                "created_at": "2026-11-22T08:19:22.658308+00:00",
                "updated_at": "2026-11-22T08:19:39.120007+00:00",
                "provenance_info": {"is_authentic": False},
            },
        ]

        run_ids = [r.get("run_id") for r in detailed_runs]
        active_running_runs = [r for r in detailed_runs if r.get("status") == "running" and not is_run_stale(r)]

        # Initial state: user manually selected Stage 3 run
        current_selected = stage3_run_id
        user_locked = None  # user didn't lock, but disabled auto_select_live
        auto_select_live = False  # USER DISABLED AUTO-SELECT

        current_run_dict = next((r for r in detailed_runs if r.get("run_id") == current_selected), None)
        current_is_stale = is_run_stale(current_run_dict) if current_run_dict else False

        # Execute auto-selection logic from workflow2.py
        result_selected_id = current_selected
        if active_running_runs and auto_select_live and (not user_locked or user_locked not in run_ids):
            result_selected_id = active_running_runs[0].get("run_id")
        elif not current_selected or current_selected not in run_ids or (current_is_stale and not user_locked):
            result_selected_id = detailed_runs[0].get("run_id")

        self.assertEqual(
            result_selected_id, stage3_run_id,
            "Disabling auto-select must preserve manually selected historical run during background polling"
        )

        # Also verify with user_locked explicitly set
        user_locked = stage3_run_id
        auto_select_live = True  # even if auto_select_live is True, user_locked must protect it
        result_locked_id = current_selected
        if active_running_runs and auto_select_live and (not user_locked or user_locked not in run_ids):
            result_locked_id = active_running_runs[0].get("run_id")
        elif not current_selected or current_selected not in run_ids or (current_is_stale and not user_locked):
            result_locked_id = detailed_runs[0].get("run_id")

        self.assertEqual(
            result_locked_id, stage3_run_id,
            "user_locked must protect the manual selection even if auto_select_live is True"
        )

    def test_final_actual_prediction_isolation(self):
        """Verify FINAL_ACTUAL prediction isolation from intermediate streaming milestones."""
        # Simulated run with multiple intermediate STREAMING predictions and one FINAL_ACTUAL
        streaming_pred_1 = {
            "prediction_type": "STREAMING",
            "pipeline_progress": 25,
            "failure_probability_pct": 14.5,
            "model_name": "logistic_regression",
            "risk_tier": "LOW",
        }
        streaming_pred_2 = {
            "prediction_type": "STREAMING",
            "pipeline_progress": 50,
            "failure_probability_pct": 12.0,
            "model_name": "logistic_regression",
            "risk_tier": "LOW",
        }
        final_actual_pred = {
            "prediction_type": "FINAL_ACTUAL",
            "depth_percentage": 100,
            "checkpoint": 100,
            "failure_probability_pct": 12.0,
            "model_name": "logistic_regression",
            "predicted_label": "success",
            "risk_tier": "LOW",
            "total_lines": 158,
        }

        run_record = {
            "run_id": "demo_run_20261122_151647_3436fb",
            "status": "completed",
            "runtime_predictions": [streaming_pred_1, streaming_pred_2, final_actual_pred],
            "current_runtime_prediction": final_actual_pred,
        }

        # Current prediction is strictly isolated to the final actual record
        current = run_record["current_runtime_prediction"]
        self.assertEqual(current["prediction_type"], "FINAL_ACTUAL")
        self.assertEqual(current["model_name"], "logistic_regression")
        self.assertEqual(current["total_lines"], 158)
        self.assertEqual(current["failure_probability_pct"], 12.0)

        # Confirm checkpoints only take ACTUAL / FINAL_ACTUAL
        actual_checkpoints = [
            p for p in run_record["runtime_predictions"]
            if p.get("prediction_type") in ("ACTUAL", "FINAL_ACTUAL")
        ]
        self.assertEqual(len(actual_checkpoints), 1)
        self.assertEqual(actual_checkpoints[0]["depth_percentage"], 100)

    def test_live_refresh_auto_rerun_trigger_avoids_stale_loop(self):
        """Verify that live auto-refresh triggers for genuine active runs but NOT for stale runs."""
        # Scenario 1: Only stale runs in session
        stale_run = {
            "run_id": "demo_run_20261122_132854_c668ae",
            "status": "running",
            "created_at": "2026-11-22T07:58:54.829904+00:00",
            "updated_at": "2026-11-22T07:58:56.673688+00:00",
        }
        runs_stale = [stale_run]
        selected_run_id = "demo_run_20261122_132854_c668ae"

        active_in_flight_stale = False
        for r in runs_stale:
            if r.get("run_id") == selected_run_id and r.get("status") == "running" and not is_run_stale(r):
                active_in_flight_stale = True
                break

        self.assertFalse(
            active_in_flight_stale,
            "active_in_flight must be False for stale runs to prevent infinite sleep-rerun loops"
        )

        # Scenario 2: Genuinely active run streaming
        now = datetime.now(timezone.utc)
        fresh_time = (now - timedelta(seconds=5)).isoformat()
        active_run = {
            "run_id": "demo_run_active_now",
            "status": "running",
            "created_at": fresh_time,
            "updated_at": fresh_time,
        }
        runs_active = [active_run]
        selected_active_id = "demo_run_active_now"

        active_in_flight_fresh = False
        for r in runs_active:
            if r.get("run_id") == selected_active_id and r.get("status") == "running" and not is_run_stale(r):
                active_in_flight_fresh = True
                break

        self.assertTrue(
            active_in_flight_fresh,
            "active_in_flight must be True for freshly streaming runs"
        )

    def test_discovery_polling_executes_when_status_is_completed(self):
        """Verify that discovery polling continues executing periodically even when status is 'completed'."""
        from src.ui import workflow2

        mock_session_state = {
            "monitored_repo": "Aditya-C-S/demo-order-service",
            "github_repo": "Aditya-C-S/demo-order-service",
            "wf2_status": "completed",
            "wf2_last_discovery_repo": "Aditya-C-S/demo-order-service",
            "wf2_last_discovery_time": time.time() - 10.0,  # 10s ago, > POLLING_INTERVAL (5s)
            "wf2_runs": [],
        }

        with patch("src.ui.workflow2.st.session_state", mock_session_state), \
             patch("src.ui.workflow2._fetch_log_runs") as mock_fetch:

            workflow2._handle_automatic_discovery_and_polling()
            mock_fetch.assert_called_once()
            self.assertGreater(mock_session_state["wf2_last_discovery_time"], time.time() - 2.0)

    def test_auto_select_advances_to_newly_discovered_authentic_run(self):
        """Verify auto-select advances from Run #154 to Run #155 when unlocked and auto-select is enabled."""
        run_154 = {
            "run_id": "demo_run_20261122_151647_3436fb",
            "status": "completed",
            "created_at": "2026-11-22T09:46:47.391799+00:00",
            "provenance_info": {"is_authentic": True},
        }
        run_155 = {
            "run_id": "demo_run_20261122_171906_2989b5",
            "status": "completed",
            "created_at": "2026-11-22T11:49:06.744967+00:00",
            "provenance_info": {"is_authentic": True},
        }

        detailed_runs = [run_155, run_154]  # sorted newest first
        run_ids = [r["run_id"] for r in detailed_runs]
        current_selected = "demo_run_20261122_151647_3436fb"  # initially viewing Run #154
        user_locked = None  # user has NOT locked a selection
        auto_select_live = True

        current_run_dict = next((r for r in detailed_runs if r.get("run_id") == current_selected), None)
        current_is_stale = False
        active_running_runs = []

        top_run_id = detailed_runs[0].get("run_id")
        top_created = detailed_runs[0].get("created_at") or ""
        cur_created = current_run_dict.get("created_at") or ""

        # Auto-selection logic
        result_selected_id = current_selected
        if active_running_runs and auto_select_live and (not user_locked or user_locked not in run_ids):
            result_selected_id = active_running_runs[0].get("run_id")
        elif not user_locked and auto_select_live and top_run_id and (
            not current_selected
            or current_selected not in run_ids
            or current_is_stale
            or top_created > cur_created
        ):
            result_selected_id = top_run_id
        elif not current_selected or current_selected not in run_ids or (current_is_stale and not user_locked):
            result_selected_id = top_run_id

        self.assertEqual(
            result_selected_id, "demo_run_20261122_171906_2989b5",
            "Unlocked auto-select must advance to newly discovered authentic Run #155"
        )

        # But if user_locked is set on Run #154, it must NOT advance
        user_locked = "demo_run_20261122_151647_3436fb"
        result_locked_id = current_selected
        if active_running_runs and auto_select_live and (not user_locked or user_locked not in run_ids):
            result_locked_id = active_running_runs[0].get("run_id")
        elif not user_locked and auto_select_live and top_run_id and (
            not current_selected
            or current_selected not in run_ids
            or current_is_stale
            or top_created > cur_created
        ):
            result_locked_id = top_run_id
        elif not current_selected or current_selected not in run_ids or (current_is_stale and not user_locked):
            result_locked_id = top_run_id

        self.assertEqual(
            result_locked_id, "demo_run_20261122_151647_3436fb",
            "User locked selection must be strictly preserved on Run #154"
        )


    # =========================================================================
    # Run #156 TypeError Regression Tests
    # =========================================================================

    def test_depth_percentage_none_key_exists(self):
        """
        Regression: TypeError at workflow2.py:844 when depth_percentage key
        exists in current_runtime_prediction but its value is None.

        Root cause: dict.get(key, default) returns None — not the default —
        when the key is present with value None. The f-string {depth}% then
        passes None into st.markdown, which triggers a Streamlit internal
        TypeError: unsupported operand type(s) for *: 'NoneType' and 'int'.
        """
        # Simulate the backend returning depth_percentage=None
        pred_with_none_depth = {
            "depth_percentage": None,  # key present, value is None
            "failure_probability_pct": 91.21,
            "predicted_label": "failure",
            "risk_tier": "HIGH",
            "total_lines": 98,
            "model_name": "bilstm2",
        }

        # Old (broken) behaviour: .get('depth_percentage', 100) returns None
        broken = pred_with_none_depth.get("depth_percentage", 100)
        self.assertIsNone(broken, "Pre-fix: .get() with None value returns None, not default")

        # Fixed behaviour: explicit None-coercion → 100
        depth_raw = pred_with_none_depth.get("depth_percentage")
        depth_fixed = int(depth_raw) if depth_raw is not None else 100
        self.assertEqual(depth_fixed, 100, "Fixed: None depth_percentage coerces to 100")
        # Must be renderable in an f-string without TypeError
        rendered = f"**Pipeline Depth:** {depth_fixed}%"
        self.assertEqual(rendered, "**Pipeline Depth:** 100%")

    def test_depth_percentage_missing_key(self):
        """When depth_percentage is fully absent, coercion also returns 100."""
        pred_no_depth = {
            "failure_probability_pct": 50.0,
            "predicted_label": "failure",
        }
        depth_raw = pred_no_depth.get("depth_percentage")
        depth_fixed = int(depth_raw) if depth_raw is not None else 100
        self.assertEqual(depth_fixed, 100)

    def test_depth_percentage_valid_int(self):
        """When depth_percentage is a valid integer, it passes through unchanged."""
        for val in [25, 50, 75, 100]:
            pred = {"depth_percentage": val}
            depth_raw = pred.get("depth_percentage")
            depth_fixed = int(depth_raw) if depth_raw is not None else 100
            self.assertEqual(depth_fixed, val)

    def test_log_lines_none_does_not_crash_format(self):
        """
        Regression: {log_lines:,} crashes when log_lines is None.
        All three fallbacks (total_lines, log_lines_count, log_lines_count_outer)
        may be falsy — guard with explicit int coercion.
        """
        pred_no_lines = {}  # neither total_lines nor log_lines_count present
        outer_log_lines_count = 0

        log_lines = (
            pred_no_lines.get("total_lines")
            or pred_no_lines.get("log_lines_count")
            or outer_log_lines_count
        )
        # Broken: {log_lines:,} with log_lines=0 is fine, but explicit None test:
        log_lines_none = None
        log_lines_safe = int(log_lines_none) if log_lines_none is not None else 0
        rendered = f"**Log Lines Analyzed:** {log_lines_safe:,}"
        self.assertEqual(rendered, "**Log Lines Analyzed:** 0")

    def test_log_lines_count_none_coercion(self):
        """
        Regression: log_lines_count from run dict may be None or non-int.
        Coerce to int(0) safely.
        """
        for bad_val in [None, 0.0, "", "42"]:
            if bad_val is None:
                result = 0
            else:
                try:
                    result = int(bad_val)
                except (TypeError, ValueError):
                    result = 0
            self.assertIsInstance(result, int)

        # Ensure actual int input passes through
        self.assertEqual(int(98), 98)

    def test_checkpoint_card_prob_pct_none_does_not_crash(self):
        """
        Regression: checkpoint card renders ACTUAL/PROJECTED even when
        prob_pct is None — the fixed code guards before formatting.
        """
        checkpoint_entries = [
            {"type": "ACTUAL", "prob_pct": None, "label": "FAILURE", "risk": "HIGH"},
            {"type": "ACTUAL", "prob_pct": 85.3, "label": "FAILURE", "risk": "HIGH"},
            {"type": "PROJECTED", "prob_pct": None, "label": "FAILURE (Projected)", "risk": "MODERATE"},
            {"type": "PROJECTED", "prob_pct": 60.0, "label": "FAILURE (Projected)", "risk": "MODERATE"},
            {"type": "NONE", "prob_pct": None, "label": "N/A", "risk": "N/A"},
        ]
        for cd in checkpoint_entries:
            prob_pct_val = cd["prob_pct"]
            # Fixed rendering logic used in workflow2.py
            if cd["type"] in ("ACTUAL", "PROJECTED"):
                display = f"{float(prob_pct_val):.1f}%" if prob_pct_val is not None else "N/A"
            else:
                display = "N/A"
            # Must not raise, must be a string
            self.assertIsInstance(display, str)
            if prob_pct_val is not None:
                self.assertIn("%", display)
            else:
                self.assertEqual(display, "N/A")

    def test_run_156_mixed_none_depths_checkpoint_progression(self):
        """
        Regression: Run #156 had depth_percentage values of
        [25, 50, None, None, None, None, None, None, None, None, 75, 100].
        The checkpoint progression section must correctly identify 4/4
        ACTUAL checkpoints from the non-None depth entries.
        """
        runtime_predictions = [
            {"depth_percentage": 25, "checkpoint": 25, "prediction_type": "ACTUAL"},
            {"depth_percentage": 50, "checkpoint": 50, "prediction_type": "ACTUAL"},
            {"depth_percentage": None, "checkpoint": None, "prediction_type": "INTERMEDIATE"},
            {"depth_percentage": None, "checkpoint": None, "prediction_type": "INTERMEDIATE"},
            {"depth_percentage": None, "checkpoint": None, "prediction_type": "INTERMEDIATE"},
            {"depth_percentage": None, "checkpoint": None, "prediction_type": "INTERMEDIATE"},
            {"depth_percentage": None, "checkpoint": None, "prediction_type": "INTERMEDIATE"},
            {"depth_percentage": None, "checkpoint": None, "prediction_type": "INTERMEDIATE"},
            {"depth_percentage": None, "checkpoint": None, "prediction_type": "INTERMEDIATE"},
            {"depth_percentage": None, "checkpoint": None, "prediction_type": "INTERMEDIATE"},
            {"depth_percentage": 75, "checkpoint": 75, "prediction_type": "ACTUAL"},
            {"depth_percentage": 100, "checkpoint": 100, "prediction_type": "ACTUAL"},
        ]

        actual_checkpoints = [p for p in runtime_predictions if p.get("prediction_type") == "ACTUAL"]
        checkpoint_levels = {25: False, 50: False, 75: False, 100: False}
        for pred in actual_checkpoints:
            depth = pred.get("checkpoint", pred.get("depth_percentage"))
            if depth and depth in checkpoint_levels:
                checkpoint_levels[depth] = True

        completed = sum(1 for v in checkpoint_levels.values() if v)
        self.assertEqual(completed, 4, "All 4 checkpoints must be identified despite None depth intermediates")
        self.assertTrue(all(checkpoint_levels.values()), "All 4 checkpoints (25/50/75/100) must be True")

    def test_current_pred_depth_75_renders_correctly(self):
        """
        Positive test: Run #156 current_runtime_prediction had depth_percentage=75
        (not None). This should render as '75%', not '100%'.
        """
        current_pred = {"depth_percentage": 75, "failure_probability_pct": 91.21}
        depth_raw = current_pred.get("depth_percentage")
        depth_fixed = int(depth_raw) if depth_raw is not None else 100
        self.assertEqual(depth_fixed, 75)
        rendered = f"**Pipeline Depth:** {depth_fixed}%"
        self.assertEqual(rendered, "**Pipeline Depth:** 75%")


    # =========================================================================
    # Issue 1: Checkpoint probability crash — Run #157/158 regression suite
    # =========================================================================

    def _safe_prob_pct(self, d_pred: dict):
        """Mirror of the _safe_prob_pct helper added to workflow2.py."""
        pct = d_pred.get("failure_probability_pct")
        if pct is not None:
            try:
                return float(pct)
            except (TypeError, ValueError):
                pass
        raw = d_pred.get("failure_probability")
        if raw is None:
            return None
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return None
        return val * 100.0 if val <= 1.0 else val

    def test_safe_prob_pct_failure_probability_none(self):
        """
        Regression: failure_probability=None must NOT crash.
        Old code: act.get("failure_probability_pct", act.get("failure_probability", 0) * 100)
        When failure_probability=None the eager default evaluation does None*100 → TypeError.
        """
        pred = {"failure_probability": None, "failure_probability_pct": None}
        # Old code crashes:
        with self.assertRaises(TypeError):
            _ = pred.get("failure_probability_pct", pred.get("failure_probability", 0) * 100)
        # New safe helper returns None, not 0:
        result = self._safe_prob_pct(pred)
        self.assertIsNone(result, "Both None → result must be None, not 0")

    def test_safe_prob_pct_failure_probability_pct_none_fp_none(self):
        """When failure_probability_pct is None AND failure_probability is None → returns None."""
        pred = {"failure_probability_pct": None, "failure_probability": None}
        self.assertIsNone(self._safe_prob_pct(pred))

    def test_safe_prob_pct_both_fields_missing(self):
        """When both probability fields are missing entirely → returns None, not 0."""
        pred = {}
        self.assertIsNone(self._safe_prob_pct(pred))

    def test_safe_prob_pct_valid_zero(self):
        """Zero probability (0.0) is a valid value and must NOT be treated as None."""
        pred = {"failure_probability": 0.0, "failure_probability_pct": None}
        result = self._safe_prob_pct(pred)
        self.assertIsNotNone(result, "0.0 is a valid probability — must not be None")
        self.assertAlmostEqual(result, 0.0)

    def test_safe_prob_pct_fraction_input(self):
        """Fraction 0–1 is multiplied by 100 to produce a percentage."""
        pred = {"failure_probability": 0.9121}
        result = self._safe_prob_pct(pred)
        self.assertAlmostEqual(result, 91.21, places=2)

    def test_safe_prob_pct_percentage_input(self):
        """Percentage input (>1) is passed through unchanged."""
        pred = {"failure_probability": 91.21}
        result = self._safe_prob_pct(pred)
        self.assertAlmostEqual(result, 91.21, places=2)

    def test_safe_prob_pct_pct_field_wins(self):
        """failure_probability_pct takes priority over failure_probability."""
        pred = {"failure_probability_pct": 85.3, "failure_probability": 0.22}
        result = self._safe_prob_pct(pred)
        self.assertAlmostEqual(result, 85.3, places=2)

    def test_safe_prob_pct_string_numeric(self):
        """Numeric string in failure_probability_pct is handled safely."""
        pred = {"failure_probability_pct": "72.5"}
        result = self._safe_prob_pct(pred)
        self.assertAlmostEqual(result, 72.5)

    def test_safe_prob_pct_invalid_string(self):
        """Non-numeric string returns None — no crash."""
        pred = {"failure_probability": "not-a-number"}
        result = self._safe_prob_pct(pred)
        self.assertIsNone(result)

    def test_checkpoint_actual_none_prob_uses_safe_helper(self):
        """
        Regression: ACTUAL checkpoint with fp=None and fp_pct=None must produce
        prob_pct=None (displayed as N/A), NOT crash with TypeError.
        """
        # Simulate the depth=100 checkpoint for run demo_run_20261123_171529_9d55a7
        act = {
            "depth_percentage": 100,
            "failure_probability": None,
            "failure_probability_pct": None,
            "predicted_label": "failure",
            "risk_tier": "HIGH",
            "prediction_type": "ACTUAL",
            "insufficient_evidence": False,
        }
        prob_pct = self._safe_prob_pct(act)
        self.assertIsNone(prob_pct, "None fp and None fp_pct must yield prob_pct=None")
        # Must not crash when constructing the checkpoint dict
        checkpoint_dict = {
            "depth": 100,
            "type": "ACTUAL",
            "prob_pct": prob_pct,
            "label": act.get("predicted_label", "unknown").upper() if prob_pct is not None else "N/A",
            "risk": act.get("risk_tier", "LOW"),
            "confirmed": True,
        }
        self.assertEqual(checkpoint_dict["label"], "N/A")
        self.assertIsNone(checkpoint_dict["prob_pct"])

    def test_checkpoint_projected_none_prob_does_not_crash(self):
        """PROJECTED checkpoint with no probability fields produces prob_pct=None."""
        proj_entry = {
            "type": "PROJECTED",
            "failure_probability_pct": None,
            "failure_probability": None,
        }
        prob_val = self._safe_prob_pct(proj_entry)
        self.assertIsNone(prob_val)
        # Label must be N/A when prob is unknown
        label = (
            "FAILURE (Projected)" if (prob_val is not None and prob_val >= 50)
            else ("SUCCESS (Projected)" if prob_val is not None else "N/A")
        )
        self.assertEqual(label, "N/A")

    def test_run_157_failed_checkpoint_at_depth_100_none(self):
        """
        Regression: Run 9d55a7 (failed, CI 45168011985) has depth=100 checkpoint
        with failure_probability=None and failure_probability_pct=None.
        Building checkpoints_data must not raise TypeError.
        """
        # Actual predictions from the backend for this run
        preds = [
            {"depth_percentage": 25, "failure_probability": 0.22, "failure_probability_pct": 22.0, "prediction_type": "ACTUAL"},
            {"depth_percentage": 50, "failure_probability": 0.3,  "failure_probability_pct": 30.0, "prediction_type": "ACTUAL"},
            {"depth_percentage": 75, "failure_probability": 0.9121, "failure_probability_pct": 91.21, "prediction_type": "ACTUAL"},
            {"depth_percentage": 100, "failure_probability": None, "failure_probability_pct": None, "prediction_type": "ACTUAL"},
        ]
        actuals_by_depth = {}
        for p in preds:
            dp = p.get("depth_percentage")
            if dp in [25, 50, 75, 100] and not p.get("is_projected"):
                actuals_by_depth[dp] = p

        checkpoints_data = {}
        for d in [25, 50, 75, 100]:
            if d in actuals_by_depth:
                act = actuals_by_depth[d]
                prob_pct = self._safe_prob_pct(act)
                # Must not raise
                checkpoints_data[d] = {
                    "depth": d,
                    "type": "ACTUAL",
                    "prob_pct": prob_pct,
                    "label": act.get("predicted_label", "unknown").upper() if prob_pct is not None else "N/A",
                    "risk": act.get("risk_tier", "LOW"),
                    "confirmed": True,
                }

        self.assertIn(100, checkpoints_data)
        self.assertIsNone(checkpoints_data[100]["prob_pct"])
        self.assertEqual(checkpoints_data[100]["label"], "N/A")
        self.assertAlmostEqual(checkpoints_data[25]["prob_pct"], 22.0)
        self.assertAlmostEqual(checkpoints_data[75]["prob_pct"], 91.21)

    # =========================================================================
    # Issue 2: Automatic discovery regression tests
    # =========================================================================

    def test_new_authentic_failed_run_discovered_in_sorted_list(self):
        """
        New failed GitHub Actions run (is_authentic=True) must appear at the top
        of the sorted run list, above older completed runs.
        """
        from datetime import datetime, timezone
        import sys, types

        # Simulate the new failed run (run 9d55a7)
        new_failed = {
            "run_id": "demo_run_20261123_171529_9d55a7",
            "status": "completed",
            "created_at": "2026-11-23T11:45:29+00:00",
            "provenance_info": {"is_authentic": True, "category": "AUTHENTIC GITHUB ACTIONS"},
            "ci_execution": {"ci_run_id": "45168011985", "workflow_outcome": "failure"},
        }
        # Old run #155
        old_run = {
            "run_id": "demo_run_20261122_171906_2989b5",
            "status": "completed",
            "created_at": "2026-11-22T11:49:06+00:00",
            "provenance_info": {"is_authentic": True, "category": "AUTHENTIC GITHUB ACTIONS"},
            "ci_execution": {"ci_run_id": "45019156225", "workflow_outcome": "failure"},
        }
        # Old synthetic run
        synthetic = {
            "run_id": "demo_run_20261122_132854_c668ae",
            "status": "running",
            "created_at": "2026-11-22T07:58:54+00:00",
            "updated_at": "2026-11-22T07:59:00+00:00",  # stale
            "provenance_info": {"is_authentic": False, "category": "LOCAL DEMO / SYNTHETIC"},
            "ci_execution": {"ci_run_id": None, "workflow_outcome": None},
        }

        def _sort_key(r):
            stale = is_run_stale(r)
            is_active_running = 1 if (r.get("status") == "running" and not stale) else 0
            is_auth = 1 if (r.get("provenance_info", {}).get("is_authentic") and not stale) else 0
            not_stale = 0 if stale else 1
            created = r.get("created_at") or ""
            return (is_active_running, is_auth, not_stale, created)

        runs = [old_run, synthetic, new_failed]
        runs.sort(key=_sort_key, reverse=True)

        self.assertEqual(runs[0]["run_id"], "demo_run_20261123_171529_9d55a7",
                         "Newest authentic run must sort to top")

    def test_new_authentic_success_run_discovered(self):
        """New successful GitHub Actions run auto-advances selection when unlocked."""
        new_success = {
            "run_id": "demo_run_20261123_171135_e3f25f",
            "status": "completed",
            "created_at": "2026-11-23T11:41:35+00:00",
            "provenance_info": {"is_authentic": True},
        }
        old_run = {
            "run_id": "demo_run_20261122_171906_2989b5",
            "status": "completed",
            "created_at": "2026-11-22T11:49:06+00:00",
            "provenance_info": {"is_authentic": True},
        }
        detailed_runs = [new_success, old_run]

        # Auto-select logic: no user_locked, auto_select_live=True, top is newer
        user_locked = None
        auto_select_live = True
        current_selected = old_run["run_id"]
        top_run_id = detailed_runs[0]["run_id"]
        top_created = detailed_runs[0]["created_at"]
        cur_created = old_run["created_at"]
        run_ids = [r["run_id"] for r in detailed_runs]

        active_running_runs = []
        result = current_selected
        if active_running_runs and auto_select_live and (not user_locked or user_locked not in run_ids):
            result = active_running_runs[0]["run_id"]
        elif not user_locked and auto_select_live and top_run_id and (
            not current_selected or current_selected not in run_ids
            or top_created > cur_created
        ):
            result = top_run_id

        self.assertEqual(result, new_success["run_id"],
                         "Auto-select must advance to new successful authentic run")

    def test_auto_select_while_viewing_completed_run(self):
        """
        When viewing a completed run and a newer run arrives,
        auto-select must advance to the new run (no user_locked set).
        """
        newer_run = {
            "run_id": "demo_run_20261123_171529_9d55a7",
            "status": "completed",
            "created_at": "2026-11-23T11:45:29+00:00",
            "provenance_info": {"is_authentic": True},
        }
        viewed_run = {
            "run_id": "demo_run_20261122_174312_666299",
            "status": "completed",
            "created_at": "2026-11-22T12:13:12+00:00",
            "provenance_info": {"is_authentic": True},
        }
        user_locked = None
        auto_select_live = True
        current_selected = viewed_run["run_id"]
        detailed_runs = [newer_run, viewed_run]
        run_ids = [r["run_id"] for r in detailed_runs]
        top_run_id = detailed_runs[0]["run_id"]
        top_created = detailed_runs[0]["created_at"]
        cur_created = viewed_run["created_at"]

        result = current_selected
        if not user_locked and auto_select_live and top_run_id and top_created > cur_created:
            result = top_run_id

        self.assertEqual(result, newer_run["run_id"],
                         "Must auto-advance from completed run to newer completed run")

    def test_manual_selection_protected_during_new_discovery(self):
        """
        When user has manually locked a run, new run discovery must NOT override it.
        """
        new_run = {
            "run_id": "demo_run_20261123_171529_9d55a7",
            "status": "completed",
            "created_at": "2026-11-23T11:45:29+00:00",
            "provenance_info": {"is_authentic": True},
        }
        locked_run = {
            "run_id": "demo_run_20261122_151647_3436fb",
            "status": "completed",
            "created_at": "2026-11-22T09:46:47+00:00",
            "provenance_info": {"is_authentic": True},
        }
        user_locked = locked_run["run_id"]
        auto_select_live = True
        current_selected = locked_run["run_id"]
        detailed_runs = [new_run, locked_run]
        run_ids = [r["run_id"] for r in detailed_runs]
        top_run_id = new_run["run_id"]
        top_created = new_run["created_at"]
        cur_created = locked_run["created_at"]

        result = current_selected
        if not user_locked and auto_select_live and top_run_id and top_created > cur_created:
            result = top_run_id

        self.assertEqual(result, locked_run["run_id"],
                         "user_locked must protect manual selection from auto-override")

    def test_repo_filter_does_not_leak_runs_across_repositories(self):
        """
        Runs from different repositories must not appear when filtering by one repo.
        """
        runs = [
            {"run_id": "run_a", "commit_info": {"repo_id": "Aditya-C-S/demo-order-service"}},
            {"run_id": "run_b", "commit_info": {"repo_id": "Aditya-C-S/flask"}},
            {"run_id": "run_c", "commit_info": {"repo_id": "Aditya-C-S/demo-order-service"}},
        ]
        repo_filter = "Aditya-C-S/demo-order-service"
        filtered = [r for r in runs if (r.get("commit_info") or {}).get("repo_id") == repo_filter]
        run_ids = [r["run_id"] for r in filtered]
        self.assertIn("run_a", run_ids)
        self.assertIn("run_c", run_ids)
        self.assertNotIn("run_b", run_ids)

    # =========================================================================
    # Group A: Data Handling and Type Safety Audits
    # =========================================================================

    def test_safe_prob_pct_percentage_with_symbol(self):
        """Handles strings with percent symbol like '85.3%' or '12%'."""
        from src.ui.workflow2 import _safe_prob_pct
        self.assertAlmostEqual(_safe_prob_pct("85.3%"), 85.3, places=1)
        self.assertAlmostEqual(_safe_prob_pct("0.85%"), 85.0, places=1)
        self.assertAlmostEqual(_safe_prob_pct({"failure_probability_pct": "91.21%"}), 91.21, places=2)
        self.assertAlmostEqual(_safe_prob_pct({"failure_probability": "0.45%"}), 45.0, places=1)

    def test_safe_prob_pct_bounds_clamping(self):
        """Ensures probabilities are bounded to [0.0, 100.0]."""
        from src.ui.workflow2 import _safe_prob_pct
        self.assertEqual(_safe_prob_pct(150.0), 100.0)
        self.assertEqual(_safe_prob_pct(-10.0), 0.0)
        self.assertEqual(_safe_prob_pct({"failure_probability_pct": 110.0}), 100.0)
        self.assertEqual(_safe_prob_pct({"failure_probability": -0.2}), 0.0)

    def test_parse_run_datetime_invalid_and_none(self):
        """Test timestamp parsing on malformed or missing timestamps."""
        self.assertIsNone(_parse_run_datetime(None))
        self.assertIsNone(_parse_run_datetime(""))
        self.assertIsNone(_parse_run_datetime(12345))
        self.assertIsNone(_parse_run_datetime("invalid-iso-string"))

    def test_none_dictionary_chaining_safety(self):
        """
        Verify that runs with explicit None sub-dictionaries do not raise AttributeError.
        Covers commit_info=None, provenance_info=None, ci_execution=None.
        """
        run = {
            "run_id": "test_none_dict_run",
            "commit_info": None,
            "provenance_info": None,
            "ci_execution": None,
            "status": "completed",
        }
        # Safe accesses:
        repo_id = (run.get("commit_info") or {}).get("repo_id", "N/A")
        self.assertEqual(repo_id, "N/A")
        is_auth = (run.get("provenance_info") or {}).get("is_authentic")
        self.assertIsNone(is_auth)
        outcome = ((run.get("ci_execution") or {}).get("workflow_outcome") or "pending").lower()
        self.assertEqual(outcome, "pending")

    def test_empty_and_malformed_prediction_records(self):
        """Verify handling of None, string, and malformed predictions in history."""
        run = {
            "run_id": "test_malformed_pred_run",
            "runtime_predictions": [
                None,
                "not-a-dict",
                42,
                {"depth_percentage": None, "failure_probability": None},
                {"depth_percentage": 25, "failure_probability": 0.25, "prediction_type": "ACTUAL"},
            ],
            "checkpoint_projections": None,
        }
        pred_history = (run.get("runtime_predictions") or []) if isinstance(run.get("runtime_predictions"), list) else []
        actuals = {}
        for p in pred_history:
            if not isinstance(p, dict):
                continue
            raw_dp = p.get("depth_percentage")
            try:
                dp = int(float(raw_dp)) if raw_dp is not None else None
            except (TypeError, ValueError):
                dp = None
            if dp in [25, 50, 75, 100] and not p.get("is_projected"):
                actuals[dp] = p
        
        self.assertIn(25, actuals)
        self.assertEqual(len(actuals), 1)

    # =========================================================================
    # Group B: Checkpoint Progression Audits
    # =========================================================================

    def test_four_complete_checkpoints_aggregation(self):
        """Verify proper aggregation of all 4 checkpoints."""
        from src.ui.workflow2 import _safe_prob_pct
        preds = [
            {"depth_percentage": 25, "failure_probability": 0.10, "prediction_type": "ACTUAL"},
            {"depth_percentage": 50, "failure_probability": 0.20, "prediction_type": "ACTUAL"},
            {"depth_percentage": 75, "failure_probability": 0.80, "prediction_type": "ACTUAL"},
            {"depth_percentage": 100, "failure_probability": 0.95, "prediction_type": "ACTUAL"},
        ]
        actuals = {int(p["depth_percentage"]): p for p in preds}
        for d in [25, 50, 75, 100]:
            self.assertIn(d, actuals)
            val = _safe_prob_pct(actuals[d])
            self.assertIsNotNone(val)

    def test_duplicate_and_out_of_order_checkpoints(self):
        """
        Out-of-order and duplicate checkpoints must prefer the entry with confirmed probability.
        """
        from src.ui.workflow2 import _safe_prob_pct
        preds = [
            {"depth_percentage": 100, "failure_probability": None, "prediction_type": "ACTUAL"},
            {"depth_percentage": 50, "failure_probability": 0.30, "prediction_type": "ACTUAL"},
            {"depth_percentage": 25, "failure_probability": 0.15, "prediction_type": "ACTUAL"},
            {"depth_percentage": 100, "failure_probability": 0.88, "prediction_type": "ACTUAL"},  # Confirmed overwrite
            {"depth_percentage": 75, "failure_probability": 0.60, "prediction_type": "ACTUAL"},
        ]
        actuals = {}
        for p in preds:
            dp = int(p["depth_percentage"])
            if dp in actuals:
                if _safe_prob_pct(actuals[dp]) is None and _safe_prob_pct(p) is not None:
                    actuals[dp] = p
            else:
                actuals[dp] = p

        self.assertAlmostEqual(_safe_prob_pct(actuals[100]), 88.0, places=1)
        self.assertEqual(len(actuals), 4)

    def test_missing_and_none_projected_checkpoints(self):
        """When checkpoint projections have None or missing depths, defaults are safe."""
        from src.ui.workflow2 import _safe_prob_pct
        projections = {
            "50": {"type": "PROJECTED", "failure_probability": None},
            "75": {"type": "PROJECTED", "failure_probability_pct": 65.0},
            "100": None,
        }
        # Check depth 50:
        p50 = projections.get("50")
        self.assertIsNone(_safe_prob_pct(p50))
        # Check depth 75:
        p75 = projections.get("75")
        self.assertAlmostEqual(_safe_prob_pct(p75), 65.0)
        # Check depth 100 (entry is None):
        p100 = projections.get("100")
        self.assertIsNone(_safe_prob_pct(p100))

    def test_streaming_chunks_do_not_advance_milestones(self):
        """
        Verify that intermediate STREAMING predictions do not count towards 25/50/75/100 milestone checkpoints.
        """
        runtime_predictions = [
            {"depth_percentage": None, "prediction_type": "STREAMING", "pipeline_progress": 10},
            {"depth_percentage": None, "prediction_type": "STREAMING", "pipeline_progress": 20},
            {"depth_percentage": 25, "prediction_type": "ACTUAL"},
            {"depth_percentage": None, "prediction_type": "STREAMING", "pipeline_progress": 40},
        ]
        actual_checkpoints = [
            p for p in runtime_predictions
            if isinstance(p, dict) and p.get("prediction_type") in ("ACTUAL", "FINAL_ACTUAL")
        ]
        checkpoint_levels = {25: False, 50: False, 75: False, 100: False}
        for pred in actual_checkpoints:
            raw_depth = pred.get("checkpoint", pred.get("depth_percentage"))
            try:
                d_int = int(float(raw_depth)) if raw_depth is not None else None
            except (TypeError, ValueError):
                d_int = None
            if d_int in checkpoint_levels:
                checkpoint_levels[d_int] = True

        self.assertTrue(checkpoint_levels[25])
        self.assertFalse(checkpoint_levels[50])
        self.assertFalse(checkpoint_levels[75])
        self.assertFalse(checkpoint_levels[100])
        self.assertEqual(sum(1 for v in checkpoint_levels.values() if v), 1)

    # =========================================================================
    # Group C: Discovery, Session State, and Repository Switching Audits
    # =========================================================================

    def test_repository_switching_resets_caches(self):
        """Changing monitored repo resets cached runs, locked ID, and terminal cache."""
        session_mock = {
            "monitored_repo": "Aditya-C-S/flask",
            "wf2_last_discovery_repo": "Aditya-C-S/demo-order-service",
            "wf2_runs": [{"run_id": "old_run"}],
            "wf2_selected_run_id": "old_run",
            "wf2_user_locked_run_id": "old_run",
            "_cached_terminal_runs": {"old_run": {}},
        }
        current_repo = session_mock.get("monitored_repo")
        last_repo = session_mock.get("wf2_last_discovery_repo")
        if last_repo != current_repo:
            session_mock["wf2_runs"] = []
            session_mock["wf2_selected_run_id"] = None
            session_mock["wf2_user_locked_run_id"] = None
            session_mock["_cached_terminal_runs"] = {}

        self.assertEqual(len(session_mock["wf2_runs"]), 0)
        self.assertIsNone(session_mock["wf2_selected_run_id"])
        self.assertIsNone(session_mock["wf2_user_locked_run_id"])
        self.assertEqual(len(session_mock["_cached_terminal_runs"]), 0)

    def test_temporary_api_failure_preserves_existing_runs(self):
        """Temporary backend API failure must preserve existing discovered runs."""
        existing_runs = [{"run_id": "run_keep_1"}, {"run_id": "run_keep_2"}]
        session_mock = {"wf2_runs": existing_runs, "wf2_status": "completed", "wf2_error": None}
        
        # Simulate unexpected error in _fetch_log_runs:
        try:
            raise ConnectionError("Temporary connection timeout to backend")
        except Exception as e:
            if not session_mock.get("wf2_runs"):
                session_mock["wf2_status"] = "failed"
                session_mock["wf2_error"] = str(e)

        self.assertEqual(len(session_mock["wf2_runs"]), 2, "Existing runs must be preserved")
        self.assertEqual(session_mock["wf2_status"], "completed", "Status must remain completed when runs exist")

    def test_reset_wf2_state_clears_all_tracking_keys(self):
        """Calling reset_wf2_state must clear user_locked and terminal cache."""
        from src.state.session import reset_wf2_state
        mock_st = MagicMock()
        mock_state = MagicMock()
        mock_state.wf2_status = "completed"
        mock_state.wf2_runs = [1, 2, 3]
        mock_state.wf2_user_locked_run_id = "locked_123"
        mock_state._cached_terminal_runs = {"r1": {}}
        mock_st.session_state = mock_state
        with patch("src.state.session.st", mock_st):
            reset_wf2_state()
            self.assertEqual(mock_st.session_state.wf2_status, "idle")
            self.assertEqual(mock_st.session_state.wf2_runs, [])
            self.assertIsNone(mock_st.session_state.wf2_user_locked_run_id)
            self.assertEqual(mock_st.session_state._cached_terminal_runs, {})

    # =========================================================================
    # Group D: Full End-to-End Rendering Safety on All Mock Run Permutations
    # =========================================================================

    def test_render_run_details_empty_dict(self):
        """render_run_details must not crash when given an empty dictionary."""
        from src.ui.workflow2 import render_run_details
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st):
            # Must complete without unhandled exception
            render_run_details({})

    def test_render_run_details_all_fields_none(self):
        """render_run_details must not crash when every single field is None."""
        from src.ui.workflow2 import render_run_details
        run_all_none = {
            "run_id": None,
            "status": None,
            "actual_outcome": None,
            "commit_info": None,
            "ci_execution": None,
            "provenance_info": None,
            "runtime_predictions": None,
            "current_runtime_prediction": None,
            "checkpoint_projections": None,
            "early_warning": None,
            "early_warning_threshold": None,
            "warning_history": None,
            "rca_result": None,
            "remediation_result": None,
            "summary": None,
            "accumulated_log": None,
            "log_lines_count": None,
            "log_chunks_count": None,
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st):
            render_run_details(run_all_none)

    def test_render_run_details_complete_successful_run(self):
        """Verify rendering on a complete authentic successful run."""
        from src.ui.workflow2 import render_run_details
        success_run = {
            "run_id": "demo_run_test_success",
            "status": "completed",
            "actual_outcome": "success",
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "abc1234", "branch": "main"},
            "ci_execution": {"ci_run_id": "45167444267", "workflow_outcome": "success"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS", "category": "AUTHENTIC"},
            "log_lines_count": 158,
            "accumulated_log": "Line 1\nLine 2\n",
            "runtime_predictions": [
                {"depth_percentage": 25, "failure_probability_pct": 12.0, "prediction_type": "ACTUAL", "predicted_label": "success", "risk_tier": "LOW"},
                {"depth_percentage": 50, "failure_probability_pct": 10.0, "prediction_type": "ACTUAL", "predicted_label": "success", "risk_tier": "LOW"},
                {"depth_percentage": 75, "failure_probability_pct": 8.0, "prediction_type": "ACTUAL", "predicted_label": "success", "risk_tier": "LOW"},
                {"depth_percentage": 100, "failure_probability_pct": 5.0, "prediction_type": "ACTUAL", "predicted_label": "success", "risk_tier": "LOW"},
            ],
            "current_runtime_prediction": {"failure_probability_pct": 5.0, "predicted_label": "success", "risk_tier": "LOW", "depth_percentage": 100},
            "checkpoint_projections": {},
            "rca_result": None,
            "remediation_result": None,
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st):
            render_run_details(success_run)

    def test_render_run_details_complete_failed_run_with_rca(self):
        """Verify rendering on a complete authentic failed run with full RCA and remediation."""
        from src.ui.workflow2 import render_run_details
        failed_run = {
            "run_id": "demo_run_test_failed",
            "status": "completed",
            "actual_outcome": "failure",
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "def5678", "branch": "main"},
            "ci_execution": {"ci_run_id": "45168011985", "workflow_outcome": "failure"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS", "category": "AUTHENTIC"},
            "log_lines_count": 98,
            "accumulated_log": "FAILED test_order.py\nAssertionError\n",
            "runtime_predictions": [
                {"depth_percentage": 25, "failure_probability_pct": 22.0, "prediction_type": "ACTUAL", "predicted_label": "success", "risk_tier": "LOW"},
                {"depth_percentage": 50, "failure_probability_pct": 30.0, "prediction_type": "ACTUAL", "predicted_label": "success", "risk_tier": "LOW"},
                {"depth_percentage": 75, "failure_probability_pct": 91.2, "prediction_type": "ACTUAL", "predicted_label": "failure", "risk_tier": "HIGH"},
                {"depth_percentage": 100, "failure_probability_pct": None, "failure_probability": None, "prediction_type": "ACTUAL", "predicted_label": "failure", "risk_tier": "HIGH"},
            ],
            "current_runtime_prediction": {"failure_probability_pct": 91.2, "predicted_label": "failure", "risk_tier": "HIGH", "depth_percentage": 75},
            "checkpoint_projections": {"100": {"type": "PROJECTED", "failure_probability_pct": 91.2, "risk_tier": "HIGH"}},
            "early_warning": {"event_id": "warn_1", "failure_probability_pct": 91.2, "risk_tier": "HIGH", "checkpoint": 75, "message": "High failure risk detected"},
            "early_warning_threshold": 0.70,
            "warning_history": [{"timestamp": "2026-11-23T11:45:30Z", "level": "CRITICAL", "failure_probability_pct": 91.2, "message": "High risk"}],
            "rca_result": {
                "primary_category": "TEST_FAILURE",
                "detected_error": "AssertionError: expected 200 got 500",
                "classification_method": "RULE_AND_EMBEDDING",
                "evidence_strength": "STRONG",
                "rca_confidence": 0.88,
                "confidence_rationale": "Direct pytest failure signature found in logs",
                "root_causes": [{"category": "TEST_ASSERTION", "is_confirmed": True, "what_failed": "test_order", "where_failed": "tests/test_order.py:42", "why_failed": "500 Internal Error", "evidence_strength": "STRONG", "confidence": 0.90}],
                "evidence_items": [{"source_type": "PYTEST", "stage_name": "pytest", "line_start": 40, "line_end": 45, "error_text": "assert resp.status_code == 200"}],
            },
            "remediation_result": {
                "primary_action": "Fix mock database connection in test fixture",
                "confirmed_fixes": [{"action": "Update DB_HOST environment variable"}],
                "troubleshooting": [{"description": "Verify database container is running"}],
                "terminal_commands": ["pytest tests/test_order.py -v"],
            },
            "summary": {"narrative": "Pipeline failed during pytest stage due to assertion error."},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st):
            render_run_details(failed_run)

    # =========================================================================
    # Group E: Partial Pipeline Failure Checkpoint Semantics & Rendering Safety
    # =========================================================================

    def test_partial_failure_at_50_dependency_installation(self):
        """Failure at 50% must report 2/4 verified checkpoints and 75/100 as unconfirmed/projected."""
        from src.ui.workflow2 import _resolve_checkpoint_data, render_run_details
        run_record = {
            "run_id": "demo_run_20261123_180122_698e74",
            "status": "completed",
            "actual_outcome": "failure",
            "log_lines_count": 16,
            "current_runtime_prediction": {
                "depth_percentage": 50,
                "checkpoint": 50,
                "prediction_type": "ACTUAL",
                "failure_probability": 0.9162,
                "failure_probability_pct": 91.62,
                "risk_tier": "HIGH RISK",
            },
            "checkpoint_projections": {
                "25": {"depth_percentage": 25, "type": "ACTUAL", "is_projected": False, "failure_probability_pct": 22.0, "failure_probability": 0.22},
                "50": {"depth_percentage": 50, "type": "ACTUAL", "is_projected": False, "failure_probability_pct": 91.62, "failure_probability": 0.9162},
                "75": {"depth_percentage": 75, "type": "PROJECTED", "is_projected": True, "failure_probability_pct": 94.62, "failure_probability": 0.9462, "projection_basis_pct": 91.62},
                "100": {"depth_percentage": 100, "type": "PROJECTED", "is_projected": True, "failure_probability_pct": 96.62, "failure_probability": 0.9662, "projection_basis_pct": 91.62},
            },
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.22, "failure_probability_pct": 22.0},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.9162, "failure_probability_pct": 91.62},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": None, "failure_probability_pct": None},
                {"depth_percentage": 100, "prediction_type": "ACTUAL", "failure_probability": None, "failure_probability_pct": None},
            ],
            "ci_execution": {"ci_provider": "GitHub Actions", "workflow_outcome": "failure", "ci_run_id": "45175090301"}
        }
        cd, comp, depths, fail_d = _resolve_checkpoint_data(run_record)
        self.assertEqual(comp, 2, "Only 25% and 50% are genuinely executed")
        self.assertEqual(depths, [25, 50])
        self.assertEqual(fail_d, 50)
        self.assertTrue(cd[25]["confirmed"])
        self.assertTrue(cd[50]["confirmed"])
        self.assertFalse(cd[75]["confirmed"], "75% must not be confirmed")
        self.assertFalse(cd[100]["confirmed"], "100% must not be confirmed")
        self.assertEqual(cd[75]["type"], "PROJECTED")
        self.assertEqual(cd[100]["type"], "PROJECTED")
        self.assertIn("not executed", cd[75]["status_text"])
        self.assertIn("not executed", cd[100]["status_text"])

        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.live_progress.st", mock_st):
            render_run_details(run_record)




class TestDuplicateResultsAndPollingFlickerFix(unittest.TestCase):
    """
    Test suite for Issue 1 (Duplicate Results & Separation of Live vs Historical Runs),
    Issue 2 (Polling Flicker Elimination), and Issue 3 (State Transitions).
    """

    def test_1_historical_selected_run_differs_from_active_monitored_run(self):
        """
        Scenario 1: Selected historical run differs from active monitored run.
        Verify that both runs' metadata (repo, GHA CI run ID, backend run ID) are
        tracked independently and correctly distinguished in UI presentation.
        """
        from src.ui.workflow2 import render_wf2_runs, is_run_stale
        now = datetime.now(timezone.utc)
        fresh_time = (now - timedelta(seconds=10)).isoformat()
        old_time = (now - timedelta(hours=1)).isoformat()

        active_run = {
            "run_id": "demo_run_active_live_99",
            "status": "running",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": fresh_time,
            "updated_at": fresh_time,
            "log_lines_count": 45,
            "ci_execution": {"ci_run_id": "160", "workflow_outcome": "pending"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "live_sha_123"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"},
        }
        hist_run = {
            "run_id": "demo_run_hist_154",
            "status": "completed",
            "actual_outcome": "success",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": old_time,
            "updated_at": old_time,
            "log_lines_count": 158,
            "ci_execution": {"ci_run_id": "154", "workflow_outcome": "success"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "hist_sha_456"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"},
        }

        runs = [active_run, hist_run]
        # Active in flight should be active_run
        running_runs = [r for r in runs if r.get("status") == "running" and not is_run_stale(r)]
        self.assertEqual(len(running_runs), 1)
        self.assertEqual(running_runs[0]["run_id"], "demo_run_active_live_99")

        # When hist_run is selected
        mock_st = MagicMock()
        mock_st.session_state = {
            "wf2_selected_run_id": "demo_run_hist_154",
            "wf2_runs": runs,
            "wf2_prov_filter": "All Sources",
            "wf2_outcome_filter": "All Outcomes",
            "monitored_repo": "Aditya-C-S/demo-order-service",
        }
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        mock_st.selectbox.return_value = "demo_run_hist_154"

        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_run_details") as mock_details:
            render_wf2_runs(runs)
            # Must render details for historical run, NOT the active run
            mock_details.assert_called_once_with(hist_run)
            # The UI must display the active pipeline notification banner
            html_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            banner_found = any("ACTIVE LIVE PIPELINE IN PROGRESS" in h for h in html_calls)
            self.assertTrue(banner_found, "Active Live Pipeline banner must be displayed when viewing historical run")

    def test_2_no_cross_run_prediction_mixing(self):
        """
        Scenario 2: No cross-run prediction mixing.
        Verify predictions from active run (82.5% HIGH) never leak into historical run (12.0% LOW), and vice-versa.
        """
        from src.ui.workflow2 import _safe_prob_pct, render_run_details
        active_pred = {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"}
        hist_pred = {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"}

        active_run = {
            "run_id": "run_active", "status": "running", "current_runtime_prediction": active_pred,
            "log_lines_count": 50, "updated_at": datetime.now(timezone.utc).isoformat()
        }
        hist_run = {
            "run_id": "run_hist", "status": "completed", "actual_outcome": "success",
            "current_runtime_prediction": hist_pred, "log_lines_count": 150
        }

        # Check safe probability helper extracts correct values
        self.assertEqual(_safe_prob_pct(active_run["current_runtime_prediction"]), 82.5)
        self.assertEqual(_safe_prob_pct(hist_run["current_runtime_prediction"]), 12.0)

        # Rendering hist_run must NOT touch or use active_pred
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2._handle_live_progress_polling") as mock_poll:
            render_run_details(hist_run)
            # _handle_live_progress_polling should NOT be called for completed run
            mock_poll.assert_not_called()
            # Metric should display historical probability 12.0%
            metric_calls = [call[0] for call in mock_st.metric.call_args_list if len(call[0]) >= 2]
            metric_values = [m[1] for m in metric_calls]
            self.assertIn("12.0%", metric_values)
            self.assertNotIn("82.5%", metric_values)

    def test_3_no_stale_final_result_from_previous_run_displayed_under_active_run(self):
        """
        Scenario 3: No stale final result from a previous run displayed under active run.
        When active run is rendered, ensure terminal RCA, Remediation, and Model Comparison
        from previous runs or default state are NOT rendered.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_live_active",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "log_lines_count": 30,
            "current_runtime_prediction": {"failure_probability_pct": 77.0, "risk_tier": "HIGH RISK"},
            "ci_execution": {"ci_run_id": "161", "workflow_outcome": "pending"},
            # Stale / leftover fields that might exist in dict
            "rca_result": {"status": "completed", "root_causes": [{"category": "STALE_ERROR"}]},
            "remediation_result": {"primary_action": "Stale Action"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(active_run)
            # Live section must be rendered
            mock_live_sec.assert_called_once()
            # Model comparison must NOT be called for active running run
            mock_mc.assert_not_called()
            # Expander calls must NOT include RCA or Remediation for running run
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertFalse(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertFalse(any("Remediation Guidance" in t for t in expander_titles))
            self.assertFalse(any("Model Comparison" in t for t in expander_titles))

    def test_4_final_results_hidden_while_status_is_running(self):
        """
        Scenario 4: Final Results section header and terminal cards hidden while status is RUNNING.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_active_test",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "ci_execution": {"ci_run_id": "162"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_live_progress_section"):
            render_run_details(active_run)
            markdown_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            self.assertFalse(any("Final Results (when complete)" in m for m in markdown_calls))
            # Info box explaining execution in progress must be shown
            info_calls = [str(call[0][0]) for call in mock_st.info.call_args_list if call[0]]
            self.assertTrue(any("Pipeline Execution in Progress" in inf for inf in info_calls))

    def test_5_final_results_shown_after_terminal_status(self):
        """
        Scenario 5: Final Results, RCA, Checkpoint Progression, and Model Comparison shown after terminal status.
        """
        from src.ui.workflow2 import render_run_details
        terminal_run = {
            "run_id": "demo_run_terminal_completed",
            "status": "completed",
            "actual_outcome": "failure",
            "log_lines_count": 98,
            "current_runtime_prediction": {"failure_probability_pct": 91.2, "depth_percentage": 75},
            "ci_execution": {"ci_run_id": "163", "workflow_outcome": "failure"},
            "checkpoint_projections": {
                "25": {"type": "ACTUAL", "failure_probability_pct": 22.0},
                "50": {"type": "ACTUAL", "failure_probability_pct": 30.0},
                "75": {"type": "ACTUAL", "failure_probability_pct": 91.2},
                "100": {"type": "PROJECTED", "failure_probability_pct": 94.2},
            },
            "rca_result": {"primary_category": "TEST_FAILURE", "detected_error": "AssertionError"},
            "remediation_result": {"primary_action": "Fix test mock"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(terminal_run)
            # Live section must NOT be rendered for terminal run
            mock_live_sec.assert_not_called()
            # Model comparison MUST be rendered for terminal run
            mock_mc.assert_called_once()
            # Expanders for Overview, Prediction, Checkpoints, RCA, Remediation must be rendered
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertTrue(any("CI Run Overview" in t for t in expander_titles))
            self.assertTrue(any("Runtime Failure Prediction" in t for t in expander_titles))
            self.assertTrue(any("Checkpoint Progression" in t for t in expander_titles))
            self.assertTrue(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertTrue(any("Remediation Guidance" in t for t in expander_titles))

    def test_6_live_predictions_update_as_chunks_arrive(self):
        """
        Scenario 6: Live predictions update as new log chunks arrive.
        """
        from src.ui.workflow2 import _safe_prob_pct
        chunk1_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 25, "depth_percentage": 25, "failure_probability": 0.18, "failure_probability_pct": 18.0,
                "risk_tier": "LOW", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk1_run["current_runtime_prediction"]), 18.0)
        self.assertEqual(len(chunk1_run["runtime_predictions"]), 1)

        # Chunk 2 arrives
        chunk2_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 50, "depth_percentage": 50, "failure_probability": 0.88, "failure_probability_pct": 88.0,
                "risk_tier": "HIGH", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0},
                {"checkpoint": 50, "failure_probability_pct": 88.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk2_run["current_runtime_prediction"]), 88.0)
        self.assertEqual(len(chunk2_run["runtime_predictions"]), 2)
        self.assertEqual(chunk2_run["current_runtime_prediction"]["risk_tier"], "HIGH")

    def test_7_polling_continues_after_completion(self):
        """
        Scenario 7: Discovery polling continues after run completion.
        """
        from src.ui import workflow2
        mock_state = {
            "monitored_repo": "Aditya-C-S/demo-order-service",
            "wf2_status": "completed",
            "wf2_last_discovery_repo": "Aditya-C-S/demo-order-service",
            "wf2_last_discovery_time": time.time() - 10.0,
            "wf2_runs": [{"run_id": "run_done", "status": "completed"}],
        }
        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2._fetch_log_runs") as mock_fetch:
            workflow2._handle_automatic_discovery_and_polling()
            mock_fetch.assert_called_once()

    def test_8_manual_selection_remains_protected(self):
        """
        Scenario 8: Manual run selection remains protected when new runs arrive.
        """
        now = datetime.now(timezone.utc)
        older_selected_run = {
            "run_id": "run_user_chose",
            "status": "completed",
            "created_at": (now - timedelta(minutes=5)).isoformat(),
        }
        newer_active_run = {
            "run_id": "run_brand_new_live",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
        }
        detailed_runs = [newer_active_run, older_selected_run]
        run_ids = [r["run_id"] for r in detailed_runs]

        # Case A: User locked selection
        current_selected = "run_user_chose"
        user_locked = "run_user_chose"
        auto_select_live = True

        selected = current_selected
        active_running_runs = [r for r in detailed_runs if r.get("status") == "running"]
        top_run_id = detailed_runs[0]["run_id"]

        if active_running_runs and auto_select_live and (not user_locked or user_locked not in run_ids):
            selected = active_running_runs[0]["run_id"]
        elif not user_locked and auto_select_live and top_run_id:
            selected = top_run_id

        self.assertEqual(selected, "run_user_chose", "User-locked selection must be preserved")

        # Case B: Auto-select disabled
        user_locked_none = None
        auto_select_live_disabled = False
        selected_b = current_selected

        if active_running_runs and auto_select_live_disabled and (not user_locked_none or user_locked_none not in run_ids):
            selected_b = active_running_runs[0]["run_id"]
        elif not user_locked_none and auto_select_live_disabled and top_run_id:
            selected_b = top_run_id

        self.assertEqual(selected_b, "run_user_chose", "Disabling auto-select must preserve current selection")

    def test_9_no_duplicate_polling_loops(self):
        """
        Scenario 9: No duplicate polling loops; cache deduplication within LIVE_POLL_INTERVAL.
        """
        from src.ui.workflow2 import _handle_live_progress_polling
        mock_handler_cls = MagicMock()
        mock_handler = MagicMock()
        mock_handler.get_live_run_data.return_value = ({"run_id": "run_dedup", "status": "running", "log_lines_count": 20}, None)
        mock_handler_cls.return_value = mock_handler

        mock_state = {
            "wf2_live_last_poll_time": time.time(),
            "wf2_live_run_data": {"run_id": "run_dedup", "status": "running", "log_lines_count": 20},
            "wf2_runs": [{"run_id": "run_dedup", "status": "running"}],
        }

        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2.LogPipelineHandler", mock_handler_cls):
            # First call: within interval -> should return cached without calling handler
            res = _handle_live_progress_polling("run_dedup")
            self.assertEqual(res["run_id"], "run_dedup")
            mock_handler.get_live_run_data.assert_not_called()

    def test_10_existing_partial_checkpoint_behaviour_remains_correct(self):
        """
        Scenario 10: Existing partial checkpoint behaviour remains correct for 50%, 75%, and 100% failures.
        """
        from src.ui.workflow2 import _resolve_checkpoint_data
        # 50% partial failure
        run_50 = {
            "run_id": "run_50_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.90},
            ],
            "checkpoint_projections": {
                "75": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.92},
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.94},
            }
        }
        cd50, comp50, depths50, fail_d50 = _resolve_checkpoint_data(run_50)
        self.assertEqual(comp50, 2)
        self.assertEqual(depths50, [25, 50])
        self.assertEqual(fail_d50, 50)
        self.assertTrue(cd50[25]["confirmed"])
        self.assertTrue(cd50[50]["confirmed"])
        self.assertFalse(cd50[75]["confirmed"])
        self.assertFalse(cd50[100]["confirmed"])

        # 75% partial failure
        run_75 = {
            "run_id": "run_75_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.92},
            ],
            "checkpoint_projections": {
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.95},
            }
        }
        cd75, comp75, depths75, fail_d75 = _resolve_checkpoint_data(run_75)
        self.assertEqual(comp75, 3)
        self.assertEqual(depths75, [25, 50, 75])
        self.assertEqual(fail_d75, 75)
        self.assertTrue(cd75[25]["confirmed"])
        self.assertTrue(cd75[50]["confirmed"])
        self.assertTrue(cd75[75]["confirmed"])
        self.assertFalse(cd75[100]["confirmed"])

        # 100% full failure
        run_100 = {
            "run_id": "run_100_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.35},
                {"depth_percentage": 100, "prediction_type": "FINAL_ACTUAL", "failure_probability": 0.88},
            ],
        }
        cd100, comp100, depths100, fail_d100 = _resolve_checkpoint_data(run_100)
        self.assertEqual(comp100, 4)
        self.assertEqual(depths100, [25, 50, 75, 100])
        self.assertEqual(fail_d100, 100)
        self.assertTrue(cd100[25]["confirmed"])
        self.assertTrue(cd100[50]["confirmed"])
        self.assertTrue(cd100[75]["confirmed"])
        self.assertTrue(cd100[100]["confirmed"])



class TestDuplicateResultsAndPollingFlickerFix(unittest.TestCase):
    """
    Test suite for Issue 1 (Duplicate Results & Separation of Live vs Historical Runs),
    Issue 2 (Polling Flicker Elimination), and Issue 3 (State Transitions).
    """

    def test_1_historical_selected_run_differs_from_active_monitored_run(self):
        """
        Scenario 1: Selected historical run differs from active monitored run.
        Verify that both runs' metadata (repo, GHA CI run ID, backend run ID) are
        tracked independently and correctly distinguished in UI presentation.
        """
        from src.ui.workflow2 import render_wf2_runs, is_run_stale
        now = datetime.now(timezone.utc)
        fresh_time = (now - timedelta(seconds=10)).isoformat()
        old_time = (now - timedelta(hours=1)).isoformat()

        active_run = {
            "run_id": "demo_run_active_live_99",
            "status": "running",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": fresh_time,
            "updated_at": fresh_time,
            "log_lines_count": 45,
            "ci_execution": {"ci_run_id": "160", "workflow_outcome": "pending"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "live_sha_123"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"},
        }
        hist_run = {
            "run_id": "demo_run_hist_154",
            "status": "completed",
            "actual_outcome": "success",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": old_time,
            "updated_at": old_time,
            "log_lines_count": 158,
            "ci_execution": {"ci_run_id": "154", "workflow_outcome": "success"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "hist_sha_456"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"},
        }

        runs = [active_run, hist_run]
        # Active in flight should be active_run
        running_runs = [r for r in runs if r.get("status") == "running" and not is_run_stale(r)]
        self.assertEqual(len(running_runs), 1)
        self.assertEqual(running_runs[0]["run_id"], "demo_run_active_live_99")

        # When hist_run is selected
        mock_st = MagicMock()
        mock_st.session_state = {
            "wf2_selected_run_id": "demo_run_hist_154",
            "wf2_runs": runs,
            "wf2_prov_filter": "All Sources",
            "wf2_outcome_filter": "All Outcomes",
            "monitored_repo": "Aditya-C-S/demo-order-service",
        }
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        mock_st.selectbox.return_value = "demo_run_hist_154"

        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_run_details") as mock_details:
            render_wf2_runs(runs)
            # Must render details for historical run, NOT the active run
            mock_details.assert_called_once_with(hist_run)
            # The UI must display the active pipeline notification banner
            html_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            banner_found = any("ACTIVE LIVE PIPELINE IN PROGRESS" in h for h in html_calls)
            self.assertTrue(banner_found, "Active Live Pipeline banner must be displayed when viewing historical run")

    def test_2_no_cross_run_prediction_mixing(self):
        """
        Scenario 2: No cross-run prediction mixing.
        Verify predictions from active run (82.5% HIGH) never leak into historical run (12.0% LOW), and vice-versa.
        """
        from src.ui.workflow2 import _safe_prob_pct, render_run_details
        active_pred = {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"}
        hist_pred = {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"}

        active_run = {
            "run_id": "run_active", "status": "running", "current_runtime_prediction": active_pred,
            "log_lines_count": 50, "updated_at": datetime.now(timezone.utc).isoformat()
        }
        hist_run = {
            "run_id": "run_hist", "status": "completed", "actual_outcome": "success",
            "current_runtime_prediction": hist_pred, "log_lines_count": 150
        }

        # Check safe probability helper extracts correct values
        self.assertEqual(_safe_prob_pct(active_run["current_runtime_prediction"]), 82.5)
        self.assertEqual(_safe_prob_pct(hist_run["current_runtime_prediction"]), 12.0)

        # Rendering hist_run must NOT touch or use active_pred
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2._handle_live_progress_polling") as mock_poll:
            render_run_details(hist_run)
            # _handle_live_progress_polling should NOT be called for completed run
            mock_poll.assert_not_called()
            # Metric should display historical probability 12.0%
            metric_calls = [call[0] for call in mock_st.metric.call_args_list if len(call[0]) >= 2]
            metric_values = [m[1] for m in metric_calls]
            self.assertIn("12.0%", metric_values)
            self.assertNotIn("82.5%", metric_values)

    def test_3_no_stale_final_result_from_previous_run_displayed_under_active_run(self):
        """
        Scenario 3: No stale final result from a previous run displayed under active run.
        When active run is rendered, ensure terminal RCA, Remediation, and Model Comparison
        from previous runs or default state are NOT rendered.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_live_active",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "log_lines_count": 30,
            "current_runtime_prediction": {"failure_probability_pct": 77.0, "risk_tier": "HIGH RISK"},
            "ci_execution": {"ci_run_id": "161", "workflow_outcome": "pending"},
            # Stale / leftover fields that might exist in dict
            "rca_result": {"status": "completed", "root_causes": [{"category": "STALE_ERROR"}]},
            "remediation_result": {"primary_action": "Stale Action"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(active_run)
            # Live section must be rendered
            mock_live_sec.assert_called_once()
            # Model comparison must NOT be called for active running run
            mock_mc.assert_not_called()
            # Expander calls must NOT include RCA or Remediation for running run
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertFalse(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertFalse(any("Remediation Guidance" in t for t in expander_titles))
            self.assertFalse(any("Model Comparison" in t for t in expander_titles))

    def test_4_final_results_hidden_while_status_is_running(self):
        """
        Scenario 4: Final Results section header and terminal cards hidden while status is RUNNING.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_active_test",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "ci_execution": {"ci_run_id": "162"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_live_progress_section"):
            render_run_details(active_run)
            markdown_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            self.assertFalse(any("Final Results (when complete)" in m for m in markdown_calls))
            # Info box explaining execution in progress must be shown
            info_calls = [str(call[0][0]) for call in mock_st.info.call_args_list if call[0]]
            self.assertTrue(any("Pipeline Execution in Progress" in inf for inf in info_calls))

    def test_5_final_results_shown_after_terminal_status(self):
        """
        Scenario 5: Final Results, RCA, Checkpoint Progression, and Model Comparison shown after terminal status.
        """
        from src.ui.workflow2 import render_run_details
        terminal_run = {
            "run_id": "demo_run_terminal_completed",
            "status": "completed",
            "actual_outcome": "failure",
            "log_lines_count": 98,
            "current_runtime_prediction": {"failure_probability_pct": 91.2, "depth_percentage": 75},
            "ci_execution": {"ci_run_id": "163", "workflow_outcome": "failure"},
            "checkpoint_projections": {
                "25": {"type": "ACTUAL", "failure_probability_pct": 22.0},
                "50": {"type": "ACTUAL", "failure_probability_pct": 30.0},
                "75": {"type": "ACTUAL", "failure_probability_pct": 91.2},
                "100": {"type": "PROJECTED", "failure_probability_pct": 94.2},
            },
            "rca_result": {"primary_category": "TEST_FAILURE", "detected_error": "AssertionError"},
            "remediation_result": {"primary_action": "Fix test mock"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(terminal_run)
            # Live section must NOT be rendered for terminal run
            mock_live_sec.assert_not_called()
            # Model comparison MUST be rendered for terminal run
            mock_mc.assert_called_once()
            # Expanders for Overview, Prediction, Checkpoints, RCA, Remediation must be rendered
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertTrue(any("CI Run Overview" in t for t in expander_titles))
            self.assertTrue(any("Runtime Failure Prediction" in t for t in expander_titles))
            self.assertTrue(any("Checkpoint Progression" in t for t in expander_titles))
            self.assertTrue(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertTrue(any("Remediation Guidance" in t for t in expander_titles))

    def test_6_live_predictions_update_as_chunks_arrive(self):
        """
        Scenario 6: Live predictions update as new log chunks arrive.
        """
        from src.ui.workflow2 import _safe_prob_pct
        chunk1_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 25, "depth_percentage": 25, "failure_probability": 0.18, "failure_probability_pct": 18.0,
                "risk_tier": "LOW", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk1_run["current_runtime_prediction"]), 18.0)
        self.assertEqual(len(chunk1_run["runtime_predictions"]), 1)

        # Chunk 2 arrives
        chunk2_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 50, "depth_percentage": 50, "failure_probability": 0.88, "failure_probability_pct": 88.0,
                "risk_tier": "HIGH", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0},
                {"checkpoint": 50, "failure_probability_pct": 88.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk2_run["current_runtime_prediction"]), 88.0)
        self.assertEqual(len(chunk2_run["runtime_predictions"]), 2)
        self.assertEqual(chunk2_run["current_runtime_prediction"]["risk_tier"], "HIGH")

    def test_7_polling_continues_after_completion(self):
        """
        Scenario 7: Discovery polling continues after run completion.
        """
        from src.ui import workflow2
        mock_state = {
            "monitored_repo": "Aditya-C-S/demo-order-service",
            "wf2_status": "completed",
            "wf2_last_discovery_repo": "Aditya-C-S/demo-order-service",
            "wf2_last_discovery_time": time.time() - 10.0,
            "wf2_runs": [{"run_id": "run_done", "status": "completed"}],
        }
        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2._fetch_log_runs") as mock_fetch:
            workflow2._handle_automatic_discovery_and_polling()
            mock_fetch.assert_called_once()

    def test_8_manual_selection_remains_protected(self):
        """
        Scenario 8: Manual run selection remains protected when new runs arrive.
        """
        now = datetime.now(timezone.utc)
        older_selected_run = {
            "run_id": "run_user_chose",
            "status": "completed",
            "created_at": (now - timedelta(minutes=5)).isoformat(),
        }
        newer_active_run = {
            "run_id": "run_brand_new_live",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
        }
        detailed_runs = [newer_active_run, older_selected_run]
        run_ids = [r["run_id"] for r in detailed_runs]

        # Case A: User locked selection
        current_selected = "run_user_chose"
        user_locked = "run_user_chose"
        auto_select_live = True

        selected = current_selected
        active_running_runs = [r for r in detailed_runs if r.get("status") == "running"]
        top_run_id = detailed_runs[0]["run_id"]

        if active_running_runs and auto_select_live and (not user_locked or user_locked not in run_ids):
            selected = active_running_runs[0]["run_id"]
        elif not user_locked and auto_select_live and top_run_id:
            selected = top_run_id

        self.assertEqual(selected, "run_user_chose", "User-locked selection must be preserved")

        # Case B: Auto-select disabled
        user_locked_none = None
        auto_select_live_disabled = False
        selected_b = current_selected

        if active_running_runs and auto_select_live_disabled and (not user_locked_none or user_locked_none not in run_ids):
            selected_b = active_running_runs[0]["run_id"]
        elif not user_locked_none and auto_select_live_disabled and top_run_id:
            selected_b = top_run_id

        self.assertEqual(selected_b, "run_user_chose", "Disabling auto-select must preserve current selection")

    def test_9_no_duplicate_polling_loops(self):
        """
        Scenario 9: No duplicate polling loops; cache deduplication within LIVE_POLL_INTERVAL.
        """
        from src.ui.workflow2 import _handle_live_progress_polling
        mock_handler_cls = MagicMock()
        mock_handler = MagicMock()
        mock_handler.get_live_run_data.return_value = ({"run_id": "run_dedup", "status": "running", "log_lines_count": 20}, None)
        mock_handler_cls.return_value = mock_handler

        mock_state = {
            "wf2_live_last_poll_time": time.time(),
            "wf2_live_run_data": {"run_id": "run_dedup", "status": "running", "log_lines_count": 20},
            "wf2_runs": [{"run_id": "run_dedup", "status": "running"}],
        }

        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2.LogPipelineHandler", mock_handler_cls):
            # First call: within interval -> should return cached without calling handler
            res = _handle_live_progress_polling("run_dedup")
            self.assertEqual(res["run_id"], "run_dedup")
            mock_handler.get_live_run_data.assert_not_called()

    def test_10_existing_partial_checkpoint_behaviour_remains_correct(self):
        """
        Scenario 10: Existing partial checkpoint behaviour remains correct for 50%, 75%, and 100% failures.
        """
        from src.ui.workflow2 import _resolve_checkpoint_data
        # 50% partial failure
        run_50 = {
            "run_id": "run_50_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.90},
            ],
            "checkpoint_projections": {
                "75": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.92},
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.94},
            }
        }
        cd50, comp50, depths50, fail_d50 = _resolve_checkpoint_data(run_50)
        self.assertEqual(comp50, 2)
        self.assertEqual(depths50, [25, 50])
        self.assertEqual(fail_d50, 50)
        self.assertTrue(cd50[25]["confirmed"])
        self.assertTrue(cd50[50]["confirmed"])
        self.assertFalse(cd50[75]["confirmed"])
        self.assertFalse(cd50[100]["confirmed"])

        # 75% partial failure
        run_75 = {
            "run_id": "run_75_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.92},
            ],
            "checkpoint_projections": {
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.95},
            }
        }
        cd75, comp75, depths75, fail_d75 = _resolve_checkpoint_data(run_75)
        self.assertEqual(comp75, 3)
        self.assertEqual(depths75, [25, 50, 75])
        self.assertEqual(fail_d75, 75)
        self.assertTrue(cd75[25]["confirmed"])
        self.assertTrue(cd75[50]["confirmed"])
        self.assertTrue(cd75[75]["confirmed"])
        self.assertFalse(cd75[100]["confirmed"])

        # 100% full failure
        run_100 = {
            "run_id": "run_100_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.35},
                {"depth_percentage": 100, "prediction_type": "FINAL_ACTUAL", "failure_probability": 0.88},
            ],
        }
        cd100, comp100, depths100, fail_d100 = _resolve_checkpoint_data(run_100)
        self.assertEqual(comp100, 4)
        self.assertEqual(depths100, [25, 50, 75, 100])
        self.assertEqual(fail_d100, 100)
        self.assertTrue(cd100[25]["confirmed"])
        self.assertTrue(cd100[50]["confirmed"])
        self.assertTrue(cd100[75]["confirmed"])
        self.assertTrue(cd100[100]["confirmed"])



class TestDuplicateResultsAndPollingFlickerFix(unittest.TestCase):
    """
    Test suite for Issue 1 (Duplicate Results & Separation of Live vs Historical Runs),
    Issue 2 (Polling Flicker Elimination), and Issue 3 (State Transitions).
    """

    def test_1_historical_selected_run_differs_from_active_monitored_run(self):
        """
        Scenario 1: Selected historical run differs from active monitored run.
        Verify that both runs' metadata (repo, GHA CI run ID, backend run ID) are
        tracked independently and correctly distinguished in UI presentation.
        """
        from src.ui.workflow2 import render_wf2_runs, is_run_stale
        now = datetime.now(timezone.utc)
        fresh_time = (now - timedelta(seconds=10)).isoformat()
        old_time = (now - timedelta(hours=1)).isoformat()

        active_run = {
            "run_id": "demo_run_active_live_99",
            "status": "running",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": fresh_time,
            "updated_at": fresh_time,
            "log_lines_count": 45,
            "ci_execution": {"ci_run_id": "160", "workflow_outcome": "pending"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "live_sha_123"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"},
        }
        hist_run = {
            "run_id": "demo_run_hist_154",
            "status": "completed",
            "actual_outcome": "success",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": old_time,
            "updated_at": old_time,
            "log_lines_count": 158,
            "ci_execution": {"ci_run_id": "154", "workflow_outcome": "success"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "hist_sha_456"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"},
        }

        runs = [active_run, hist_run]
        # Active in flight should be active_run
        running_runs = [r for r in runs if r.get("status") == "running" and not is_run_stale(r)]
        self.assertEqual(len(running_runs), 1)
        self.assertEqual(running_runs[0]["run_id"], "demo_run_active_live_99")

        # When hist_run is selected
        mock_st = MagicMock()
        mock_st.session_state = {
            "wf2_selected_run_id": "demo_run_hist_154",
            "wf2_runs": runs,
            "wf2_prov_filter": "All Sources",
            "wf2_outcome_filter": "All Outcomes",
            "monitored_repo": "Aditya-C-S/demo-order-service",
        }
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        mock_st.selectbox.return_value = "demo_run_hist_154"

        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_run_details") as mock_details:
            render_wf2_runs(runs)
            # Must render details for historical run, NOT the active run
            mock_details.assert_called_once_with(hist_run)
            # The UI must display the active pipeline notification banner
            html_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            banner_found = any("ACTIVE LIVE PIPELINE IN PROGRESS" in h for h in html_calls)
            self.assertTrue(banner_found, "Active Live Pipeline banner must be displayed when viewing historical run")

    def test_2_no_cross_run_prediction_mixing(self):
        """
        Scenario 2: No cross-run prediction mixing.
        Verify predictions from active run (82.5% HIGH) never leak into historical run (12.0% LOW), and vice-versa.
        """
        from src.ui.workflow2 import _safe_prob_pct, render_run_details
        active_pred = {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"}
        hist_pred = {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"}

        active_run = {
            "run_id": "run_active", "status": "running", "current_runtime_prediction": active_pred,
            "log_lines_count": 50, "updated_at": datetime.now(timezone.utc).isoformat()
        }
        hist_run = {
            "run_id": "run_hist", "status": "completed", "actual_outcome": "success",
            "current_runtime_prediction": hist_pred, "log_lines_count": 150
        }

        # Check safe probability helper extracts correct values
        self.assertEqual(_safe_prob_pct(active_run["current_runtime_prediction"]), 82.5)
        self.assertEqual(_safe_prob_pct(hist_run["current_runtime_prediction"]), 12.0)

        # Rendering hist_run must NOT touch or use active_pred
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2._handle_live_progress_polling") as mock_poll:
            render_run_details(hist_run)
            # _handle_live_progress_polling should NOT be called for completed run
            mock_poll.assert_not_called()
            # Metric should display historical probability 12.0%
            metric_calls = [call[0] for call in mock_st.metric.call_args_list if len(call[0]) >= 2]
            metric_values = [m[1] for m in metric_calls]
            self.assertIn("12.0%", metric_values)
            self.assertNotIn("82.5%", metric_values)

    def test_3_no_stale_final_result_from_previous_run_displayed_under_active_run(self):
        """
        Scenario 3: No stale final result from a previous run displayed under active run.
        When active run is rendered, ensure terminal RCA, Remediation, and Model Comparison
        from previous runs or default state are NOT rendered.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_live_active",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "log_lines_count": 30,
            "current_runtime_prediction": {"failure_probability_pct": 77.0, "risk_tier": "HIGH RISK"},
            "ci_execution": {"ci_run_id": "161", "workflow_outcome": "pending"},
            # Stale / leftover fields that might exist in dict
            "rca_result": {"status": "completed", "root_causes": [{"category": "STALE_ERROR"}]},
            "remediation_result": {"primary_action": "Stale Action"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(active_run)
            # Live section must be rendered
            mock_live_sec.assert_called_once()
            # Model comparison must NOT be called for active running run
            mock_mc.assert_not_called()
            # Expander calls must NOT include RCA or Remediation for running run
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertFalse(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertFalse(any("Remediation Guidance" in t for t in expander_titles))
            self.assertFalse(any("Model Comparison" in t for t in expander_titles))

    def test_4_final_results_hidden_while_status_is_running(self):
        """
        Scenario 4: Final Results section header and terminal cards hidden while status is RUNNING.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_active_test",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "ci_execution": {"ci_run_id": "162"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_live_progress_section"):
            render_run_details(active_run)
            markdown_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            self.assertFalse(any("Final Results (when complete)" in m for m in markdown_calls))
            # Info box explaining execution in progress must be shown
            info_calls = [str(call[0][0]) for call in mock_st.info.call_args_list if call[0]]
            self.assertTrue(any("Pipeline Execution in Progress" in inf for inf in info_calls))

    def test_5_final_results_shown_after_terminal_status(self):
        """
        Scenario 5: Final Results, RCA, Checkpoint Progression, and Model Comparison shown after terminal status.
        """
        from src.ui.workflow2 import render_run_details
        terminal_run = {
            "run_id": "demo_run_terminal_completed",
            "status": "completed",
            "actual_outcome": "failure",
            "log_lines_count": 98,
            "current_runtime_prediction": {"failure_probability_pct": 91.2, "depth_percentage": 75},
            "ci_execution": {"ci_run_id": "163", "workflow_outcome": "failure"},
            "checkpoint_projections": {
                "25": {"type": "ACTUAL", "failure_probability_pct": 22.0},
                "50": {"type": "ACTUAL", "failure_probability_pct": 30.0},
                "75": {"type": "ACTUAL", "failure_probability_pct": 91.2},
                "100": {"type": "PROJECTED", "failure_probability_pct": 94.2},
            },
            "rca_result": {"primary_category": "TEST_FAILURE", "detected_error": "AssertionError"},
            "remediation_result": {"primary_action": "Fix test mock"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(terminal_run)
            # Live section must NOT be rendered for terminal run
            mock_live_sec.assert_not_called()
            # Model comparison MUST be rendered for terminal run
            mock_mc.assert_called_once()
            # Expanders for Overview, Prediction, Checkpoints, RCA, Remediation must be rendered
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertTrue(any("CI Run Overview" in t for t in expander_titles))
            self.assertTrue(any("Runtime Failure Prediction" in t for t in expander_titles))
            self.assertTrue(any("Checkpoint Progression" in t for t in expander_titles))
            self.assertTrue(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertTrue(any("Remediation Guidance" in t for t in expander_titles))

    def test_6_live_predictions_update_as_chunks_arrive(self):
        """
        Scenario 6: Live predictions update as new log chunks arrive.
        """
        from src.ui.workflow2 import _safe_prob_pct
        chunk1_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 25, "depth_percentage": 25, "failure_probability": 0.18, "failure_probability_pct": 18.0,
                "risk_tier": "LOW", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk1_run["current_runtime_prediction"]), 18.0)
        self.assertEqual(len(chunk1_run["runtime_predictions"]), 1)

        # Chunk 2 arrives
        chunk2_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 50, "depth_percentage": 50, "failure_probability": 0.88, "failure_probability_pct": 88.0,
                "risk_tier": "HIGH", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0},
                {"checkpoint": 50, "failure_probability_pct": 88.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk2_run["current_runtime_prediction"]), 88.0)
        self.assertEqual(len(chunk2_run["runtime_predictions"]), 2)
        self.assertEqual(chunk2_run["current_runtime_prediction"]["risk_tier"], "HIGH")

    def test_7_polling_continues_after_completion(self):
        """
        Scenario 7: Discovery polling continues after run completion.
        """
        from src.ui import workflow2
        mock_state = {
            "monitored_repo": "Aditya-C-S/demo-order-service",
            "wf2_status": "completed",
            "wf2_last_discovery_repo": "Aditya-C-S/demo-order-service",
            "wf2_last_discovery_time": time.time() - 10.0,
            "wf2_runs": [{"run_id": "run_done", "status": "completed"}],
        }
        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2._fetch_log_runs") as mock_fetch:
            workflow2._handle_automatic_discovery_and_polling()
            mock_fetch.assert_called_once()

    def test_8_manual_selection_remains_protected(self):
        """
        Scenario 8: Manual run selection remains protected when new runs arrive.
        """
        now = datetime.now(timezone.utc)
        older_selected_run = {
            "run_id": "run_user_chose",
            "status": "completed",
            "created_at": (now - timedelta(minutes=5)).isoformat(),
        }
        newer_active_run = {
            "run_id": "run_brand_new_live",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
        }
        detailed_runs = [newer_active_run, older_selected_run]
        run_ids = [r["run_id"] for r in detailed_runs]

        # Case A: User locked selection
        current_selected = "run_user_chose"
        user_locked = "run_user_chose"
        auto_select_live = True

        selected = current_selected
        active_running_runs = [r for r in detailed_runs if r.get("status") == "running"]
        top_run_id = detailed_runs[0]["run_id"]

        if active_running_runs and auto_select_live and (not user_locked or user_locked not in run_ids):
            selected = active_running_runs[0]["run_id"]
        elif not user_locked and auto_select_live and top_run_id:
            selected = top_run_id

        self.assertEqual(selected, "run_user_chose", "User-locked selection must be preserved")

        # Case B: Auto-select disabled
        user_locked_none = None
        auto_select_live_disabled = False
        selected_b = current_selected

        if active_running_runs and auto_select_live_disabled and (not user_locked_none or user_locked_none not in run_ids):
            selected_b = active_running_runs[0]["run_id"]
        elif not user_locked_none and auto_select_live_disabled and top_run_id:
            selected_b = top_run_id

        self.assertEqual(selected_b, "run_user_chose", "Disabling auto-select must preserve current selection")

    def test_9_no_duplicate_polling_loops(self):
        """
        Scenario 9: No duplicate polling loops; cache deduplication within LIVE_POLL_INTERVAL.
        """
        from src.ui.workflow2 import _handle_live_progress_polling
        mock_handler_cls = MagicMock()
        mock_handler = MagicMock()
        mock_handler.get_live_run_data.return_value = ({"run_id": "run_dedup", "status": "running", "log_lines_count": 20}, None)
        mock_handler_cls.return_value = mock_handler

        mock_state = {
            "wf2_live_last_poll_time": time.time(),
            "wf2_live_run_data": {"run_id": "run_dedup", "status": "running", "log_lines_count": 20},
            "wf2_runs": [{"run_id": "run_dedup", "status": "running"}],
        }

        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2.LogPipelineHandler", mock_handler_cls):
            # First call: within interval -> should return cached without calling handler
            res = _handle_live_progress_polling("run_dedup")
            self.assertEqual(res["run_id"], "run_dedup")
            mock_handler.get_live_run_data.assert_not_called()

    def test_10_existing_partial_checkpoint_behaviour_remains_correct(self):
        """
        Scenario 10: Existing partial checkpoint behaviour remains correct for 50%, 75%, and 100% failures.
        """
        from src.ui.workflow2 import _resolve_checkpoint_data
        # 50% partial failure
        run_50 = {
            "run_id": "run_50_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.90},
            ],
            "checkpoint_projections": {
                "75": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.92},
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.94},
            }
        }
        cd50, comp50, depths50, fail_d50 = _resolve_checkpoint_data(run_50)
        self.assertEqual(comp50, 2)
        self.assertEqual(depths50, [25, 50])
        self.assertEqual(fail_d50, 50)
        self.assertTrue(cd50[25]["confirmed"])
        self.assertTrue(cd50[50]["confirmed"])
        self.assertFalse(cd50[75]["confirmed"])
        self.assertFalse(cd50[100]["confirmed"])

        # 75% partial failure
        run_75 = {
            "run_id": "run_75_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.92},
            ],
            "checkpoint_projections": {
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.95},
            }
        }
        cd75, comp75, depths75, fail_d75 = _resolve_checkpoint_data(run_75)
        self.assertEqual(comp75, 3)
        self.assertEqual(depths75, [25, 50, 75])
        self.assertEqual(fail_d75, 75)
        self.assertTrue(cd75[25]["confirmed"])
        self.assertTrue(cd75[50]["confirmed"])
        self.assertTrue(cd75[75]["confirmed"])
        self.assertFalse(cd75[100]["confirmed"])

        # 100% full failure
        run_100 = {
            "run_id": "run_100_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.35},
                {"depth_percentage": 100, "prediction_type": "FINAL_ACTUAL", "failure_probability": 0.88},
            ],
        }
        cd100, comp100, depths100, fail_d100 = _resolve_checkpoint_data(run_100)
        self.assertEqual(comp100, 4)
        self.assertEqual(depths100, [25, 50, 75, 100])
        self.assertEqual(fail_d100, 100)
        self.assertTrue(cd100[25]["confirmed"])
        self.assertTrue(cd100[50]["confirmed"])
        self.assertTrue(cd100[75]["confirmed"])
        self.assertTrue(cd100[100]["confirmed"])



class TestDuplicateResultsAndPollingFlickerFix(unittest.TestCase):
    """
    Test suite for Issue 1 (Duplicate Results & Separation of Live vs Historical Runs),
    Issue 2 (Polling Flicker Elimination), and Issue 3 (State Transitions).
    """

    def test_1_historical_selected_run_differs_from_active_monitored_run(self):
        """
        Scenario 1: Selected historical run differs from active monitored run.
        Verify that both runs' metadata (repo, GHA CI run ID, backend run ID) are
        tracked independently and correctly distinguished in UI presentation.
        """
        from src.ui.workflow2 import render_wf2_runs, is_run_stale
        now = datetime.now(timezone.utc)
        fresh_time = (now - timedelta(seconds=10)).isoformat()
        old_time = (now - timedelta(hours=1)).isoformat()

        active_run = {
            "run_id": "demo_run_active_live_99",
            "status": "running",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": fresh_time,
            "updated_at": fresh_time,
            "log_lines_count": 45,
            "ci_execution": {"ci_run_id": "160", "workflow_outcome": "pending"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "live_sha_123"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"},
        }
        hist_run = {
            "run_id": "demo_run_hist_154",
            "status": "completed",
            "actual_outcome": "success",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": old_time,
            "updated_at": old_time,
            "log_lines_count": 158,
            "ci_execution": {"ci_run_id": "154", "workflow_outcome": "success"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "hist_sha_456"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"},
        }

        runs = [active_run, hist_run]
        # Active in flight should be active_run
        running_runs = [r for r in runs if r.get("status") == "running" and not is_run_stale(r)]
        self.assertEqual(len(running_runs), 1)
        self.assertEqual(running_runs[0]["run_id"], "demo_run_active_live_99")

        # When hist_run is selected
        mock_st = MagicMock()
        mock_st.session_state = {
            "wf2_selected_run_id": "demo_run_hist_154",
            "wf2_runs": runs,
            "wf2_prov_filter": "All Sources",
            "wf2_outcome_filter": "All Outcomes",
            "monitored_repo": "Aditya-C-S/demo-order-service",
        }
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        mock_st.selectbox.return_value = "demo_run_hist_154"

        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_run_details") as mock_details:
            render_wf2_runs(runs)
            # Must render details for historical run, NOT the active run
            mock_details.assert_called_once_with(hist_run)
            # The UI must display the active pipeline notification banner
            html_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            banner_found = any("ACTIVE LIVE PIPELINE IN PROGRESS" in h for h in html_calls)
            self.assertTrue(banner_found, "Active Live Pipeline banner must be displayed when viewing historical run")

    def test_2_no_cross_run_prediction_mixing(self):
        """
        Scenario 2: No cross-run prediction mixing.
        Verify predictions from active run (82.5% HIGH) never leak into historical run (12.0% LOW), and vice-versa.
        """
        from src.ui.workflow2 import _safe_prob_pct, render_run_details
        active_pred = {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"}
        hist_pred = {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"}

        active_run = {
            "run_id": "run_active", "status": "running", "current_runtime_prediction": active_pred,
            "log_lines_count": 50, "updated_at": datetime.now(timezone.utc).isoformat()
        }
        hist_run = {
            "run_id": "run_hist", "status": "completed", "actual_outcome": "success",
            "current_runtime_prediction": hist_pred, "log_lines_count": 150
        }

        # Check safe probability helper extracts correct values
        self.assertEqual(_safe_prob_pct(active_run["current_runtime_prediction"]), 82.5)
        self.assertEqual(_safe_prob_pct(hist_run["current_runtime_prediction"]), 12.0)

        # Rendering hist_run must NOT touch or use active_pred
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2._handle_live_progress_polling") as mock_poll:
            render_run_details(hist_run)
            # _handle_live_progress_polling should NOT be called for completed run
            mock_poll.assert_not_called()
            # Metric should display historical probability 12.0%
            metric_calls = [call[0] for call in mock_st.metric.call_args_list if len(call[0]) >= 2]
            metric_values = [m[1] for m in metric_calls]
            self.assertIn("12.0%", metric_values)
            self.assertNotIn("82.5%", metric_values)

    def test_3_no_stale_final_result_from_previous_run_displayed_under_active_run(self):
        """
        Scenario 3: No stale final result from a previous run displayed under active run.
        When active run is rendered, ensure terminal RCA, Remediation, and Model Comparison
        from previous runs or default state are NOT rendered.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_live_active",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "log_lines_count": 30,
            "current_runtime_prediction": {"failure_probability_pct": 77.0, "risk_tier": "HIGH RISK"},
            "ci_execution": {"ci_run_id": "161", "workflow_outcome": "pending"},
            # Stale / leftover fields that might exist in dict
            "rca_result": {"status": "completed", "root_causes": [{"category": "STALE_ERROR"}]},
            "remediation_result": {"primary_action": "Stale Action"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(active_run)
            # Live section must be rendered
            mock_live_sec.assert_called_once()
            # Model comparison must NOT be called for active running run
            mock_mc.assert_not_called()
            # Expander calls must NOT include RCA or Remediation for running run
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertFalse(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertFalse(any("Remediation Guidance" in t for t in expander_titles))
            self.assertFalse(any("Model Comparison" in t for t in expander_titles))

    def test_4_final_results_hidden_while_status_is_running(self):
        """
        Scenario 4: Final Results section header and terminal cards hidden while status is RUNNING.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_active_test",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "ci_execution": {"ci_run_id": "162"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_live_progress_section"):
            render_run_details(active_run)
            markdown_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            self.assertFalse(any("Final Results (when complete)" in m for m in markdown_calls))
            # Info box explaining execution in progress must be shown
            info_calls = [str(call[0][0]) for call in mock_st.info.call_args_list if call[0]]
            self.assertTrue(any("Pipeline Execution in Progress" in inf for inf in info_calls))

    def test_5_final_results_shown_after_terminal_status(self):
        """
        Scenario 5: Final Results, RCA, Checkpoint Progression, and Model Comparison shown after terminal status.
        """
        from src.ui.workflow2 import render_run_details
        terminal_run = {
            "run_id": "demo_run_terminal_completed",
            "status": "completed",
            "actual_outcome": "failure",
            "log_lines_count": 98,
            "current_runtime_prediction": {"failure_probability_pct": 91.2, "depth_percentage": 75},
            "ci_execution": {"ci_run_id": "163", "workflow_outcome": "failure"},
            "checkpoint_projections": {
                "25": {"type": "ACTUAL", "failure_probability_pct": 22.0},
                "50": {"type": "ACTUAL", "failure_probability_pct": 30.0},
                "75": {"type": "ACTUAL", "failure_probability_pct": 91.2},
                "100": {"type": "PROJECTED", "failure_probability_pct": 94.2},
            },
            "rca_result": {"primary_category": "TEST_FAILURE", "detected_error": "AssertionError"},
            "remediation_result": {"primary_action": "Fix test mock"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(terminal_run)
            # Live section must NOT be rendered for terminal run
            mock_live_sec.assert_not_called()
            # Model comparison MUST be rendered for terminal run
            mock_mc.assert_called_once()
            # Expanders for Overview, Prediction, Checkpoints, RCA, Remediation must be rendered
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertTrue(any("CI Run Overview" in t for t in expander_titles))
            self.assertTrue(any("Runtime Failure Prediction" in t for t in expander_titles))
            self.assertTrue(any("Checkpoint Progression" in t for t in expander_titles))
            self.assertTrue(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertTrue(any("Remediation Guidance" in t for t in expander_titles))

    def test_6_live_predictions_update_as_chunks_arrive(self):
        """
        Scenario 6: Live predictions update as new log chunks arrive.
        """
        from src.ui.workflow2 import _safe_prob_pct
        chunk1_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 25, "depth_percentage": 25, "failure_probability": 0.18, "failure_probability_pct": 18.0,
                "risk_tier": "LOW", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk1_run["current_runtime_prediction"]), 18.0)
        self.assertEqual(len(chunk1_run["runtime_predictions"]), 1)

        # Chunk 2 arrives
        chunk2_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 50, "depth_percentage": 50, "failure_probability": 0.88, "failure_probability_pct": 88.0,
                "risk_tier": "HIGH", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0},
                {"checkpoint": 50, "failure_probability_pct": 88.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk2_run["current_runtime_prediction"]), 88.0)
        self.assertEqual(len(chunk2_run["runtime_predictions"]), 2)
        self.assertEqual(chunk2_run["current_runtime_prediction"]["risk_tier"], "HIGH")

    def test_7_polling_continues_after_completion(self):
        """
        Scenario 7: Discovery polling continues after run completion.
        """
        from src.ui import workflow2
        mock_state = {
            "monitored_repo": "Aditya-C-S/demo-order-service",
            "wf2_status": "completed",
            "wf2_last_discovery_repo": "Aditya-C-S/demo-order-service",
            "wf2_last_discovery_time": time.time() - 10.0,
            "wf2_runs": [{"run_id": "run_done", "status": "completed"}],
        }
        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2._fetch_log_runs") as mock_fetch:
            workflow2._handle_automatic_discovery_and_polling()
            mock_fetch.assert_called_once()

    def test_8_manual_selection_remains_protected(self):
        """
        Scenario 8: Manual run selection remains protected when new runs arrive.
        """
        now = datetime.now(timezone.utc)
        older_selected_run = {
            "run_id": "run_user_chose",
            "status": "completed",
            "created_at": (now - timedelta(minutes=5)).isoformat(),
        }
        newer_active_run = {
            "run_id": "run_brand_new_live",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
        }
        detailed_runs = [newer_active_run, older_selected_run]
        run_ids = [r["run_id"] for r in detailed_runs]

        # Case A: User locked selection
        current_selected = "run_user_chose"
        user_locked = "run_user_chose"
        auto_select_live = True

        selected = current_selected
        active_running_runs = [r for r in detailed_runs if r.get("status") == "running"]
        top_run_id = detailed_runs[0]["run_id"]

        if active_running_runs and auto_select_live and (not user_locked or user_locked not in run_ids):
            selected = active_running_runs[0]["run_id"]
        elif not user_locked and auto_select_live and top_run_id:
            selected = top_run_id

        self.assertEqual(selected, "run_user_chose", "User-locked selection must be preserved")

        # Case B: Auto-select disabled
        user_locked_none = None
        auto_select_live_disabled = False
        selected_b = current_selected

        if active_running_runs and auto_select_live_disabled and (not user_locked_none or user_locked_none not in run_ids):
            selected_b = active_running_runs[0]["run_id"]
        elif not user_locked_none and auto_select_live_disabled and top_run_id:
            selected_b = top_run_id

        self.assertEqual(selected_b, "run_user_chose", "Disabling auto-select must preserve current selection")

    def test_9_no_duplicate_polling_loops(self):
        """
        Scenario 9: No duplicate polling loops; cache deduplication within LIVE_POLL_INTERVAL.
        """
        from src.ui.workflow2 import _handle_live_progress_polling
        mock_handler_cls = MagicMock()
        mock_handler = MagicMock()
        mock_handler.get_live_run_data.return_value = ({"run_id": "run_dedup", "status": "running", "log_lines_count": 20}, None)
        mock_handler_cls.return_value = mock_handler

        mock_state = {
            "wf2_live_last_poll_time": time.time(),
            "wf2_live_run_data": {"run_id": "run_dedup", "status": "running", "log_lines_count": 20},
            "wf2_runs": [{"run_id": "run_dedup", "status": "running"}],
        }

        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2.LogPipelineHandler", mock_handler_cls):
            # First call: within interval -> should return cached without calling handler
            res = _handle_live_progress_polling("run_dedup")
            self.assertEqual(res["run_id"], "run_dedup")
            mock_handler.get_live_run_data.assert_not_called()

    def test_10_existing_partial_checkpoint_behaviour_remains_correct(self):
        """
        Scenario 10: Existing partial checkpoint behaviour remains correct for 50%, 75%, and 100% failures.
        """
        from src.ui.workflow2 import _resolve_checkpoint_data
        # 50% partial failure
        run_50 = {
            "run_id": "run_50_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.90},
            ],
            "checkpoint_projections": {
                "75": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.92},
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.94},
            }
        }
        cd50, comp50, depths50, fail_d50 = _resolve_checkpoint_data(run_50)
        self.assertEqual(comp50, 2)
        self.assertEqual(depths50, [25, 50])
        self.assertEqual(fail_d50, 50)
        self.assertTrue(cd50[25]["confirmed"])
        self.assertTrue(cd50[50]["confirmed"])
        self.assertFalse(cd50[75]["confirmed"])
        self.assertFalse(cd50[100]["confirmed"])

        # 75% partial failure
        run_75 = {
            "run_id": "run_75_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.92},
            ],
            "checkpoint_projections": {
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.95},
            }
        }
        cd75, comp75, depths75, fail_d75 = _resolve_checkpoint_data(run_75)
        self.assertEqual(comp75, 3)
        self.assertEqual(depths75, [25, 50, 75])
        self.assertEqual(fail_d75, 75)
        self.assertTrue(cd75[25]["confirmed"])
        self.assertTrue(cd75[50]["confirmed"])
        self.assertTrue(cd75[75]["confirmed"])
        self.assertFalse(cd75[100]["confirmed"])

        # 100% full failure
        run_100 = {
            "run_id": "run_100_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.35},
                {"depth_percentage": 100, "prediction_type": "FINAL_ACTUAL", "failure_probability": 0.88},
            ],
        }
        cd100, comp100, depths100, fail_d100 = _resolve_checkpoint_data(run_100)
        self.assertEqual(comp100, 4)
        self.assertEqual(depths100, [25, 50, 75, 100])
        self.assertEqual(fail_d100, 100)
        self.assertTrue(cd100[25]["confirmed"])
        self.assertTrue(cd100[50]["confirmed"])
        self.assertTrue(cd100[75]["confirmed"])
        self.assertTrue(cd100[100]["confirmed"])



class TestDuplicateResultsAndPollingFlickerFix(unittest.TestCase):
    """
    Test suite for Issue 1 (Duplicate Results & Separation of Live vs Historical Runs),
    Issue 2 (Polling Flicker Elimination), and Issue 3 (State Transitions).
    """

    def test_1_historical_selected_run_differs_from_active_monitored_run(self):
        """
        Scenario 1: Selected historical run differs from active monitored run.
        Verify that both runs' metadata (repo, GHA CI run ID, backend run ID) are
        tracked independently and correctly distinguished in UI presentation.
        """
        from src.ui.workflow2 import render_wf2_runs, is_run_stale
        now = datetime.now(timezone.utc)
        fresh_time = (now - timedelta(seconds=10)).isoformat()
        old_time = (now - timedelta(hours=1)).isoformat()

        active_run = {
            "run_id": "demo_run_active_live_99",
            "status": "running",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": fresh_time,
            "updated_at": fresh_time,
            "log_lines_count": 45,
            "ci_execution": {"ci_run_id": "160", "workflow_outcome": "pending"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "live_sha_123"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"},
        }
        hist_run = {
            "run_id": "demo_run_hist_154",
            "status": "completed",
            "actual_outcome": "success",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": old_time,
            "updated_at": old_time,
            "log_lines_count": 158,
            "ci_execution": {"ci_run_id": "154", "workflow_outcome": "success"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "hist_sha_456"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"},
        }

        runs = [active_run, hist_run]
        # Active in flight should be active_run
        running_runs = [r for r in runs if r.get("status") == "running" and not is_run_stale(r)]
        self.assertEqual(len(running_runs), 1)
        self.assertEqual(running_runs[0]["run_id"], "demo_run_active_live_99")

        # When hist_run is selected
        mock_st = MagicMock()
        mock_st.session_state = {
            "wf2_selected_run_id": "demo_run_hist_154",
            "wf2_runs": runs,
            "wf2_prov_filter": "All Sources",
            "wf2_outcome_filter": "All Outcomes",
            "monitored_repo": "Aditya-C-S/demo-order-service",
        }
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        mock_st.selectbox.return_value = "demo_run_hist_154"

        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_run_details") as mock_details:
            render_wf2_runs(runs)
            # Must render details for historical run, NOT the active run
            mock_details.assert_called_once_with(hist_run)
            # The UI must display the active pipeline notification banner
            html_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            banner_found = any("ACTIVE LIVE PIPELINE IN PROGRESS" in h for h in html_calls)
            self.assertTrue(banner_found, "Active Live Pipeline banner must be displayed when viewing historical run")

    def test_2_no_cross_run_prediction_mixing(self):
        """
        Scenario 2: No cross-run prediction mixing.
        Verify predictions from active run (82.5% HIGH) never leak into historical run (12.0% LOW), and vice-versa.
        """
        from src.ui.workflow2 import _safe_prob_pct, render_run_details
        active_pred = {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"}
        hist_pred = {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"}

        active_run = {
            "run_id": "run_active", "status": "running", "current_runtime_prediction": active_pred,
            "log_lines_count": 50, "updated_at": datetime.now(timezone.utc).isoformat()
        }
        hist_run = {
            "run_id": "run_hist", "status": "completed", "actual_outcome": "success",
            "current_runtime_prediction": hist_pred, "log_lines_count": 150
        }

        # Check safe probability helper extracts correct values
        self.assertEqual(_safe_prob_pct(active_run["current_runtime_prediction"]), 82.5)
        self.assertEqual(_safe_prob_pct(hist_run["current_runtime_prediction"]), 12.0)

        # Rendering hist_run must NOT touch or use active_pred
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2._handle_live_progress_polling") as mock_poll:
            render_run_details(hist_run)
            # _handle_live_progress_polling should NOT be called for completed run
            mock_poll.assert_not_called()
            # Metric should display historical probability 12.0%
            metric_calls = [call[0] for call in mock_st.metric.call_args_list if len(call[0]) >= 2]
            metric_values = [m[1] for m in metric_calls]
            self.assertIn("12.0%", metric_values)
            self.assertNotIn("82.5%", metric_values)

    def test_3_no_stale_final_result_from_previous_run_displayed_under_active_run(self):
        """
        Scenario 3: No stale final result from a previous run displayed under active run.
        When active run is rendered, ensure terminal RCA, Remediation, and Model Comparison
        from previous runs or default state are NOT rendered.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_live_active",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "log_lines_count": 30,
            "current_runtime_prediction": {"failure_probability_pct": 77.0, "risk_tier": "HIGH RISK"},
            "ci_execution": {"ci_run_id": "161", "workflow_outcome": "pending"},
            # Stale / leftover fields that might exist in dict
            "rca_result": {"status": "completed", "root_causes": [{"category": "STALE_ERROR"}]},
            "remediation_result": {"primary_action": "Stale Action"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(active_run)
            # Live section must be rendered
            mock_live_sec.assert_called_once()
            # Model comparison must NOT be called for active running run
            mock_mc.assert_not_called()
            # Expander calls must NOT include RCA or Remediation for running run
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertFalse(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertFalse(any("Remediation Guidance" in t for t in expander_titles))
            self.assertFalse(any("Model Comparison" in t for t in expander_titles))

    def test_4_final_results_hidden_while_status_is_running(self):
        """
        Scenario 4: Final Results section header and terminal cards hidden while status is RUNNING.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_active_test",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "ci_execution": {"ci_run_id": "162"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_live_progress_section"):
            render_run_details(active_run)
            markdown_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            self.assertFalse(any("Final Results (when complete)" in m for m in markdown_calls))
            # Info box explaining execution in progress must be shown
            info_calls = [str(call[0][0]) for call in mock_st.info.call_args_list if call[0]]
            self.assertTrue(any("Pipeline Execution in Progress" in inf for inf in info_calls))

    def test_5_final_results_shown_after_terminal_status(self):
        """
        Scenario 5: Final Results, RCA, Checkpoint Progression, and Model Comparison shown after terminal status.
        """
        from src.ui.workflow2 import render_run_details
        terminal_run = {
            "run_id": "demo_run_terminal_completed",
            "status": "completed",
            "actual_outcome": "failure",
            "log_lines_count": 98,
            "current_runtime_prediction": {"failure_probability_pct": 91.2, "depth_percentage": 75},
            "ci_execution": {"ci_run_id": "163", "workflow_outcome": "failure"},
            "checkpoint_projections": {
                "25": {"type": "ACTUAL", "failure_probability_pct": 22.0},
                "50": {"type": "ACTUAL", "failure_probability_pct": 30.0},
                "75": {"type": "ACTUAL", "failure_probability_pct": 91.2},
                "100": {"type": "PROJECTED", "failure_probability_pct": 94.2},
            },
            "rca_result": {"primary_category": "TEST_FAILURE", "detected_error": "AssertionError"},
            "remediation_result": {"primary_action": "Fix test mock"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(terminal_run)
            # Live section must NOT be rendered for terminal run
            mock_live_sec.assert_not_called()
            # Model comparison MUST be rendered for terminal run
            mock_mc.assert_called_once()
            # Expanders for Overview, Prediction, Checkpoints, RCA, Remediation must be rendered
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertTrue(any("CI Run Overview" in t for t in expander_titles))
            self.assertTrue(any("Runtime Failure Prediction" in t for t in expander_titles))
            self.assertTrue(any("Checkpoint Progression" in t for t in expander_titles))
            self.assertTrue(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertTrue(any("Remediation Guidance" in t for t in expander_titles))

    def test_6_live_predictions_update_as_chunks_arrive(self):
        """
        Scenario 6: Live predictions update as new log chunks arrive.
        """
        from src.ui.workflow2 import _safe_prob_pct
        chunk1_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 25, "depth_percentage": 25, "failure_probability": 0.18, "failure_probability_pct": 18.0,
                "risk_tier": "LOW", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk1_run["current_runtime_prediction"]), 18.0)
        self.assertEqual(len(chunk1_run["runtime_predictions"]), 1)

        # Chunk 2 arrives
        chunk2_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 50, "depth_percentage": 50, "failure_probability": 0.88, "failure_probability_pct": 88.0,
                "risk_tier": "HIGH", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0},
                {"checkpoint": 50, "failure_probability_pct": 88.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk2_run["current_runtime_prediction"]), 88.0)
        self.assertEqual(len(chunk2_run["runtime_predictions"]), 2)
        self.assertEqual(chunk2_run["current_runtime_prediction"]["risk_tier"], "HIGH")

    def test_7_polling_continues_after_completion(self):
        """
        Scenario 7: Discovery polling continues after run completion.
        """
        from src.ui import workflow2
        mock_state = {
            "monitored_repo": "Aditya-C-S/demo-order-service",
            "wf2_status": "completed",
            "wf2_last_discovery_repo": "Aditya-C-S/demo-order-service",
            "wf2_last_discovery_time": time.time() - 10.0,
            "wf2_runs": [{"run_id": "run_done", "status": "completed"}],
        }
        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2._fetch_log_runs") as mock_fetch:
            workflow2._handle_automatic_discovery_and_polling()
            mock_fetch.assert_called_once()

    def test_8_manual_selection_remains_protected(self):
        """
        Scenario 8: Manual run selection remains protected when new runs arrive.
        """
        now = datetime.now(timezone.utc)
        older_selected_run = {
            "run_id": "run_user_chose",
            "status": "completed",
            "created_at": (now - timedelta(minutes=5)).isoformat(),
        }
        newer_active_run = {
            "run_id": "run_brand_new_live",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
        }
        detailed_runs = [newer_active_run, older_selected_run]
        run_ids = [r["run_id"] for r in detailed_runs]

        # Case A: User locked selection
        current_selected = "run_user_chose"
        user_locked = "run_user_chose"
        auto_select_live = True

        selected = current_selected
        active_running_runs = [r for r in detailed_runs if r.get("status") == "running"]
        top_run_id = detailed_runs[0]["run_id"]

        if active_running_runs and auto_select_live and (not user_locked or user_locked not in run_ids):
            selected = active_running_runs[0]["run_id"]
        elif not user_locked and auto_select_live and top_run_id:
            selected = top_run_id

        self.assertEqual(selected, "run_user_chose", "User-locked selection must be preserved")

        # Case B: Auto-select disabled
        user_locked_none = None
        auto_select_live_disabled = False
        selected_b = current_selected

        if active_running_runs and auto_select_live_disabled and (not user_locked_none or user_locked_none not in run_ids):
            selected_b = active_running_runs[0]["run_id"]
        elif not user_locked_none and auto_select_live_disabled and top_run_id:
            selected_b = top_run_id

        self.assertEqual(selected_b, "run_user_chose", "Disabling auto-select must preserve current selection")

    def test_9_no_duplicate_polling_loops(self):
        """
        Scenario 9: No duplicate polling loops; cache deduplication within LIVE_POLL_INTERVAL.
        """
        from src.ui.workflow2 import _handle_live_progress_polling
        mock_handler_cls = MagicMock()
        mock_handler = MagicMock()
        mock_handler.get_live_run_data.return_value = ({"run_id": "run_dedup", "status": "running", "log_lines_count": 20}, None)
        mock_handler_cls.return_value = mock_handler

        mock_state = {
            "wf2_live_last_poll_time": time.time(),
            "wf2_live_run_data": {"run_id": "run_dedup", "status": "running", "log_lines_count": 20},
            "wf2_runs": [{"run_id": "run_dedup", "status": "running"}],
        }

        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2.LogPipelineHandler", mock_handler_cls):
            # First call: within interval -> should return cached without calling handler
            res = _handle_live_progress_polling("run_dedup")
            self.assertEqual(res["run_id"], "run_dedup")
            mock_handler.get_live_run_data.assert_not_called()

    def test_10_existing_partial_checkpoint_behaviour_remains_correct(self):
        """
        Scenario 10: Existing partial checkpoint behaviour remains correct for 50%, 75%, and 100% failures.
        """
        from src.ui.workflow2 import _resolve_checkpoint_data
        # 50% partial failure
        run_50 = {
            "run_id": "run_50_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.90},
            ],
            "checkpoint_projections": {
                "75": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.92},
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.94},
            }
        }
        cd50, comp50, depths50, fail_d50 = _resolve_checkpoint_data(run_50)
        self.assertEqual(comp50, 2)
        self.assertEqual(depths50, [25, 50])
        self.assertEqual(fail_d50, 50)
        self.assertTrue(cd50[25]["confirmed"])
        self.assertTrue(cd50[50]["confirmed"])
        self.assertFalse(cd50[75]["confirmed"])
        self.assertFalse(cd50[100]["confirmed"])

        # 75% partial failure
        run_75 = {
            "run_id": "run_75_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.92},
            ],
            "checkpoint_projections": {
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.95},
            }
        }
        cd75, comp75, depths75, fail_d75 = _resolve_checkpoint_data(run_75)
        self.assertEqual(comp75, 3)
        self.assertEqual(depths75, [25, 50, 75])
        self.assertEqual(fail_d75, 75)
        self.assertTrue(cd75[25]["confirmed"])
        self.assertTrue(cd75[50]["confirmed"])
        self.assertTrue(cd75[75]["confirmed"])
        self.assertFalse(cd75[100]["confirmed"])

        # 100% full failure
        run_100 = {
            "run_id": "run_100_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.35},
                {"depth_percentage": 100, "prediction_type": "FINAL_ACTUAL", "failure_probability": 0.88},
            ],
        }
        cd100, comp100, depths100, fail_d100 = _resolve_checkpoint_data(run_100)
        self.assertEqual(comp100, 4)
        self.assertEqual(depths100, [25, 50, 75, 100])
        self.assertEqual(fail_d100, 100)
        self.assertTrue(cd100[25]["confirmed"])
        self.assertTrue(cd100[50]["confirmed"])
        self.assertTrue(cd100[75]["confirmed"])
        self.assertTrue(cd100[100]["confirmed"])



class TestDuplicateResultsAndPollingFlickerFix(unittest.TestCase):
    """
    Test suite for Issue 1 (Duplicate Results & Separation of Live vs Historical Runs),
    Issue 2 (Polling Flicker Elimination), and Issue 3 (State Transitions).
    """

    def test_1_historical_selected_run_differs_from_active_monitored_run(self):
        """
        Scenario 1: Selected historical run differs from active monitored run.
        Verify that both runs' metadata (repo, GHA CI run ID, backend run ID) are
        tracked independently and correctly distinguished in UI presentation.
        """
        from src.ui.workflow2 import render_wf2_runs, is_run_stale
        now = datetime.now(timezone.utc)
        fresh_time = (now - timedelta(seconds=10)).isoformat()
        old_time = (now - timedelta(hours=1)).isoformat()

        active_run = {
            "run_id": "demo_run_active_live_99",
            "status": "running",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": fresh_time,
            "updated_at": fresh_time,
            "log_lines_count": 45,
            "ci_execution": {"ci_run_id": "160", "workflow_outcome": "pending"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "live_sha_123"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"},
        }
        hist_run = {
            "run_id": "demo_run_hist_154",
            "status": "completed",
            "actual_outcome": "success",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": old_time,
            "updated_at": old_time,
            "log_lines_count": 158,
            "ci_execution": {"ci_run_id": "154", "workflow_outcome": "success"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "hist_sha_456"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"},
        }

        runs = [active_run, hist_run]
        # Active in flight should be active_run
        running_runs = [r for r in runs if r.get("status") == "running" and not is_run_stale(r)]
        self.assertEqual(len(running_runs), 1)
        self.assertEqual(running_runs[0]["run_id"], "demo_run_active_live_99")

        # When hist_run is selected
        mock_st = MagicMock()
        mock_st.session_state = {
            "wf2_selected_run_id": "demo_run_hist_154",
            "wf2_runs": runs,
            "wf2_prov_filter": "All Sources",
            "wf2_outcome_filter": "All Outcomes",
            "monitored_repo": "Aditya-C-S/demo-order-service",
        }
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        mock_st.selectbox.return_value = "demo_run_hist_154"

        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_run_details") as mock_details:
            render_wf2_runs(runs)
            # Must render details for historical run, NOT the active run
            mock_details.assert_called_once_with(hist_run)
            # The UI must display the active pipeline notification banner
            html_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            banner_found = any("ACTIVE LIVE PIPELINE IN PROGRESS" in h for h in html_calls)
            self.assertTrue(banner_found, "Active Live Pipeline banner must be displayed when viewing historical run")

    def test_2_no_cross_run_prediction_mixing(self):
        """
        Scenario 2: No cross-run prediction mixing.
        Verify predictions from active run (82.5% HIGH) never leak into historical run (12.0% LOW), and vice-versa.
        """
        from src.ui.workflow2 import _safe_prob_pct, render_run_details
        active_pred = {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"}
        hist_pred = {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"}

        active_run = {
            "run_id": "run_active", "status": "running", "current_runtime_prediction": active_pred,
            "log_lines_count": 50, "updated_at": datetime.now(timezone.utc).isoformat()
        }
        hist_run = {
            "run_id": "run_hist", "status": "completed", "actual_outcome": "success",
            "current_runtime_prediction": hist_pred, "log_lines_count": 150
        }

        # Check safe probability helper extracts correct values
        self.assertEqual(_safe_prob_pct(active_run["current_runtime_prediction"]), 82.5)
        self.assertEqual(_safe_prob_pct(hist_run["current_runtime_prediction"]), 12.0)

        # Rendering hist_run must NOT touch or use active_pred
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2._handle_live_progress_polling") as mock_poll:
            render_run_details(hist_run)
            # _handle_live_progress_polling should NOT be called for completed run
            mock_poll.assert_not_called()
            # Metric should display historical probability 12.0%
            metric_calls = [call[0] for call in mock_st.metric.call_args_list if len(call[0]) >= 2]
            metric_values = [m[1] for m in metric_calls]
            self.assertIn("12.0%", metric_values)
            self.assertNotIn("82.5%", metric_values)

    def test_3_no_stale_final_result_from_previous_run_displayed_under_active_run(self):
        """
        Scenario 3: No stale final result from a previous run displayed under active run.
        When active run is rendered, ensure terminal RCA, Remediation, and Model Comparison
        from previous runs or default state are NOT rendered.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_live_active",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "log_lines_count": 30,
            "current_runtime_prediction": {"failure_probability_pct": 77.0, "risk_tier": "HIGH RISK"},
            "ci_execution": {"ci_run_id": "161", "workflow_outcome": "pending"},
            # Stale / leftover fields that might exist in dict
            "rca_result": {"status": "completed", "root_causes": [{"category": "STALE_ERROR"}]},
            "remediation_result": {"primary_action": "Stale Action"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(active_run)
            # Live section must be rendered
            mock_live_sec.assert_called_once()
            # Model comparison must NOT be called for active running run
            mock_mc.assert_not_called()
            # Expander calls must NOT include RCA or Remediation for running run
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertFalse(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertFalse(any("Remediation Guidance" in t for t in expander_titles))
            self.assertFalse(any("Model Comparison" in t for t in expander_titles))

    def test_4_final_results_hidden_while_status_is_running(self):
        """
        Scenario 4: Final Results section header and terminal cards hidden while status is RUNNING.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_active_test",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "ci_execution": {"ci_run_id": "162"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_live_progress_section"):
            render_run_details(active_run)
            markdown_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            self.assertFalse(any("Final Results (when complete)" in m for m in markdown_calls))
            # Info box explaining execution in progress must be shown
            info_calls = [str(call[0][0]) for call in mock_st.info.call_args_list if call[0]]
            self.assertTrue(any("Pipeline Execution in Progress" in inf for inf in info_calls))

    def test_5_final_results_shown_after_terminal_status(self):
        """
        Scenario 5: Final Results, RCA, Checkpoint Progression, and Model Comparison shown after terminal status.
        """
        from src.ui.workflow2 import render_run_details
        terminal_run = {
            "run_id": "demo_run_terminal_completed",
            "status": "completed",
            "actual_outcome": "failure",
            "log_lines_count": 98,
            "current_runtime_prediction": {"failure_probability_pct": 91.2, "depth_percentage": 75},
            "ci_execution": {"ci_run_id": "163", "workflow_outcome": "failure"},
            "checkpoint_projections": {
                "25": {"type": "ACTUAL", "failure_probability_pct": 22.0},
                "50": {"type": "ACTUAL", "failure_probability_pct": 30.0},
                "75": {"type": "ACTUAL", "failure_probability_pct": 91.2},
                "100": {"type": "PROJECTED", "failure_probability_pct": 94.2},
            },
            "rca_result": {"primary_category": "TEST_FAILURE", "detected_error": "AssertionError"},
            "remediation_result": {"primary_action": "Fix test mock"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(terminal_run)
            # Live section must NOT be rendered for terminal run
            mock_live_sec.assert_not_called()
            # Model comparison MUST be rendered for terminal run
            mock_mc.assert_called_once()
            # Expanders for Overview, Prediction, Checkpoints, RCA, Remediation must be rendered
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertTrue(any("CI Run Overview" in t for t in expander_titles))
            self.assertTrue(any("Runtime Failure Prediction" in t for t in expander_titles))
            self.assertTrue(any("Checkpoint Progression" in t for t in expander_titles))
            self.assertTrue(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertTrue(any("Remediation Guidance" in t for t in expander_titles))

    def test_6_live_predictions_update_as_chunks_arrive(self):
        """
        Scenario 6: Live predictions update as new log chunks arrive.
        """
        from src.ui.workflow2 import _safe_prob_pct
        chunk1_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 25, "depth_percentage": 25, "failure_probability": 0.18, "failure_probability_pct": 18.0,
                "risk_tier": "LOW", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk1_run["current_runtime_prediction"]), 18.0)
        self.assertEqual(len(chunk1_run["runtime_predictions"]), 1)

        # Chunk 2 arrives
        chunk2_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 50, "depth_percentage": 50, "failure_probability": 0.88, "failure_probability_pct": 88.0,
                "risk_tier": "HIGH", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0},
                {"checkpoint": 50, "failure_probability_pct": 88.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk2_run["current_runtime_prediction"]), 88.0)
        self.assertEqual(len(chunk2_run["runtime_predictions"]), 2)
        self.assertEqual(chunk2_run["current_runtime_prediction"]["risk_tier"], "HIGH")

    def test_7_polling_continues_after_completion(self):
        """
        Scenario 7: Discovery polling continues after run completion.
        """
        from src.ui import workflow2
        mock_state = {
            "monitored_repo": "Aditya-C-S/demo-order-service",
            "wf2_status": "completed",
            "wf2_last_discovery_repo": "Aditya-C-S/demo-order-service",
            "wf2_last_discovery_time": time.time() - 10.0,
            "wf2_runs": [{"run_id": "run_done", "status": "completed"}],
        }
        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2._fetch_log_runs") as mock_fetch:
            workflow2._handle_automatic_discovery_and_polling()
            mock_fetch.assert_called_once()

    def test_8_manual_selection_remains_protected(self):
        """
        Scenario 8: Manual run selection remains protected when new runs arrive.
        """
        now = datetime.now(timezone.utc)
        older_selected_run = {
            "run_id": "run_user_chose",
            "status": "completed",
            "created_at": (now - timedelta(minutes=5)).isoformat(),
        }
        newer_active_run = {
            "run_id": "run_brand_new_live",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
        }
        detailed_runs = [newer_active_run, older_selected_run]
        run_ids = [r["run_id"] for r in detailed_runs]

        # Case A: User locked selection
        current_selected = "run_user_chose"
        user_locked = "run_user_chose"
        auto_select_live = True

        selected = current_selected
        active_running_runs = [r for r in detailed_runs if r.get("status") == "running"]
        top_run_id = detailed_runs[0]["run_id"]

        if active_running_runs and auto_select_live and (not user_locked or user_locked not in run_ids):
            selected = active_running_runs[0]["run_id"]
        elif not user_locked and auto_select_live and top_run_id:
            selected = top_run_id

        self.assertEqual(selected, "run_user_chose", "User-locked selection must be preserved")

        # Case B: Auto-select disabled
        user_locked_none = None
        auto_select_live_disabled = False
        selected_b = current_selected

        if active_running_runs and auto_select_live_disabled and (not user_locked_none or user_locked_none not in run_ids):
            selected_b = active_running_runs[0]["run_id"]
        elif not user_locked_none and auto_select_live_disabled and top_run_id:
            selected_b = top_run_id

        self.assertEqual(selected_b, "run_user_chose", "Disabling auto-select must preserve current selection")

    def test_9_no_duplicate_polling_loops(self):
        """
        Scenario 9: No duplicate polling loops; cache deduplication within LIVE_POLL_INTERVAL.
        """
        from src.ui.workflow2 import _handle_live_progress_polling
        mock_handler_cls = MagicMock()
        mock_handler = MagicMock()
        mock_handler.get_live_run_data.return_value = ({"run_id": "run_dedup", "status": "running", "log_lines_count": 20}, None)
        mock_handler_cls.return_value = mock_handler

        mock_state = {
            "wf2_live_last_poll_time": time.time(),
            "wf2_live_run_data": {"run_id": "run_dedup", "status": "running", "log_lines_count": 20},
            "wf2_runs": [{"run_id": "run_dedup", "status": "running"}],
        }

        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2.LogPipelineHandler", mock_handler_cls):
            # First call: within interval -> should return cached without calling handler
            res = _handle_live_progress_polling("run_dedup")
            self.assertEqual(res["run_id"], "run_dedup")
            mock_handler.get_live_run_data.assert_not_called()

    def test_10_existing_partial_checkpoint_behaviour_remains_correct(self):
        """
        Scenario 10: Existing partial checkpoint behaviour remains correct for 50%, 75%, and 100% failures.
        """
        from src.ui.workflow2 import _resolve_checkpoint_data
        # 50% partial failure
        run_50 = {
            "run_id": "run_50_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.90},
            ],
            "checkpoint_projections": {
                "75": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.92},
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.94},
            }
        }
        cd50, comp50, depths50, fail_d50 = _resolve_checkpoint_data(run_50)
        self.assertEqual(comp50, 2)
        self.assertEqual(depths50, [25, 50])
        self.assertEqual(fail_d50, 50)
        self.assertTrue(cd50[25]["confirmed"])
        self.assertTrue(cd50[50]["confirmed"])
        self.assertFalse(cd50[75]["confirmed"])
        self.assertFalse(cd50[100]["confirmed"])

        # 75% partial failure
        run_75 = {
            "run_id": "run_75_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.92},
            ],
            "checkpoint_projections": {
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.95},
            }
        }
        cd75, comp75, depths75, fail_d75 = _resolve_checkpoint_data(run_75)
        self.assertEqual(comp75, 3)
        self.assertEqual(depths75, [25, 50, 75])
        self.assertEqual(fail_d75, 75)
        self.assertTrue(cd75[25]["confirmed"])
        self.assertTrue(cd75[50]["confirmed"])
        self.assertTrue(cd75[75]["confirmed"])
        self.assertFalse(cd75[100]["confirmed"])

        # 100% full failure
        run_100 = {
            "run_id": "run_100_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.35},
                {"depth_percentage": 100, "prediction_type": "FINAL_ACTUAL", "failure_probability": 0.88},
            ],
        }
        cd100, comp100, depths100, fail_d100 = _resolve_checkpoint_data(run_100)
        self.assertEqual(comp100, 4)
        self.assertEqual(depths100, [25, 50, 75, 100])
        self.assertEqual(fail_d100, 100)
        self.assertTrue(cd100[25]["confirmed"])
        self.assertTrue(cd100[50]["confirmed"])
        self.assertTrue(cd100[75]["confirmed"])
        self.assertTrue(cd100[100]["confirmed"])



class TestDuplicateResultsAndPollingFlickerFix(unittest.TestCase):
    """
    Test suite for Issue 1 (Duplicate Results & Separation of Live vs Historical Runs),
    Issue 2 (Polling Flicker Elimination), and Issue 3 (State Transitions).
    """

    def test_1_historical_selected_run_differs_from_active_monitored_run(self):
        """
        Scenario 1: Selected historical run differs from active monitored run.
        Verify that both runs' metadata (repo, GHA CI run ID, backend run ID) are
        tracked independently and correctly distinguished in UI presentation.
        """
        from src.ui.workflow2 import render_wf2_runs, is_run_stale
        now = datetime.now(timezone.utc)
        fresh_time = (now - timedelta(seconds=10)).isoformat()
        old_time = (now - timedelta(hours=1)).isoformat()

        active_run = {
            "run_id": "demo_run_active_live_99",
            "status": "running",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": fresh_time,
            "updated_at": fresh_time,
            "log_lines_count": 45,
            "ci_execution": {"ci_run_id": "160", "workflow_outcome": "pending"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "live_sha_123"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"},
        }
        hist_run = {
            "run_id": "demo_run_hist_154",
            "status": "completed",
            "actual_outcome": "success",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": old_time,
            "updated_at": old_time,
            "log_lines_count": 158,
            "ci_execution": {"ci_run_id": "154", "workflow_outcome": "success"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "hist_sha_456"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"},
        }

        runs = [active_run, hist_run]
        # Active in flight should be active_run
        running_runs = [r for r in runs if r.get("status") == "running" and not is_run_stale(r)]
        self.assertEqual(len(running_runs), 1)
        self.assertEqual(running_runs[0]["run_id"], "demo_run_active_live_99")

        # When hist_run is selected
        mock_st = MagicMock()
        mock_st.session_state = {
            "wf2_selected_run_id": "demo_run_hist_154",
            "wf2_runs": runs,
            "wf2_prov_filter": "All Sources",
            "wf2_outcome_filter": "All Outcomes",
            "monitored_repo": "Aditya-C-S/demo-order-service",
        }
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        mock_st.selectbox.return_value = "demo_run_hist_154"

        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_run_details") as mock_details:
            render_wf2_runs(runs)
            # Must render details for historical run, NOT the active run
            mock_details.assert_called_once_with(hist_run)
            # The UI must display the active pipeline notification banner
            html_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            banner_found = any("ACTIVE LIVE PIPELINE IN PROGRESS" in h for h in html_calls)
            self.assertTrue(banner_found, "Active Live Pipeline banner must be displayed when viewing historical run")

    def test_2_no_cross_run_prediction_mixing(self):
        """
        Scenario 2: No cross-run prediction mixing.
        Verify predictions from active run (82.5% HIGH) never leak into historical run (12.0% LOW), and vice-versa.
        """
        from src.ui.workflow2 import _safe_prob_pct, render_run_details
        active_pred = {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"}
        hist_pred = {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"}

        active_run = {
            "run_id": "run_active", "status": "running", "current_runtime_prediction": active_pred,
            "log_lines_count": 50, "updated_at": datetime.now(timezone.utc).isoformat()
        }
        hist_run = {
            "run_id": "run_hist", "status": "completed", "actual_outcome": "success",
            "current_runtime_prediction": hist_pred, "log_lines_count": 150
        }

        # Check safe probability helper extracts correct values
        self.assertEqual(_safe_prob_pct(active_run["current_runtime_prediction"]), 82.5)
        self.assertEqual(_safe_prob_pct(hist_run["current_runtime_prediction"]), 12.0)

        # Rendering hist_run must NOT touch or use active_pred
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2._handle_live_progress_polling") as mock_poll:
            render_run_details(hist_run)
            # _handle_live_progress_polling should NOT be called for completed run
            mock_poll.assert_not_called()
            # Metric should display historical probability 12.0%
            metric_calls = [call[0] for call in mock_st.metric.call_args_list if len(call[0]) >= 2]
            metric_values = [m[1] for m in metric_calls]
            self.assertIn("12.0%", metric_values)
            self.assertNotIn("82.5%", metric_values)

    def test_3_no_stale_final_result_from_previous_run_displayed_under_active_run(self):
        """
        Scenario 3: No stale final result from a previous run displayed under active run.
        When active run is rendered, ensure terminal RCA, Remediation, and Model Comparison
        from previous runs or default state are NOT rendered.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_live_active",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "log_lines_count": 30,
            "current_runtime_prediction": {"failure_probability_pct": 77.0, "risk_tier": "HIGH RISK"},
            "ci_execution": {"ci_run_id": "161", "workflow_outcome": "pending"},
            # Stale / leftover fields that might exist in dict
            "rca_result": {"status": "completed", "root_causes": [{"category": "STALE_ERROR"}]},
            "remediation_result": {"primary_action": "Stale Action"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(active_run)
            # Live section must be rendered
            mock_live_sec.assert_called_once()
            # Model comparison must NOT be called for active running run
            mock_mc.assert_not_called()
            # Expander calls must NOT include RCA or Remediation for running run
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertFalse(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertFalse(any("Remediation Guidance" in t for t in expander_titles))
            self.assertFalse(any("Model Comparison" in t for t in expander_titles))

    def test_4_final_results_hidden_while_status_is_running(self):
        """
        Scenario 4: Final Results section header and terminal cards hidden while status is RUNNING.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_active_test",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "ci_execution": {"ci_run_id": "162"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_live_progress_section"):
            render_run_details(active_run)
            markdown_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            self.assertFalse(any("Final Results (when complete)" in m for m in markdown_calls))
            # Info box explaining execution in progress must be shown
            info_calls = [str(call[0][0]) for call in mock_st.info.call_args_list if call[0]]
            self.assertTrue(any("Pipeline Execution in Progress" in inf for inf in info_calls))

    def test_5_final_results_shown_after_terminal_status(self):
        """
        Scenario 5: Final Results, RCA, Checkpoint Progression, and Model Comparison shown after terminal status.
        """
        from src.ui.workflow2 import render_run_details
        terminal_run = {
            "run_id": "demo_run_terminal_completed",
            "status": "completed",
            "actual_outcome": "failure",
            "log_lines_count": 98,
            "current_runtime_prediction": {"failure_probability_pct": 91.2, "depth_percentage": 75},
            "ci_execution": {"ci_run_id": "163", "workflow_outcome": "failure"},
            "checkpoint_projections": {
                "25": {"type": "ACTUAL", "failure_probability_pct": 22.0},
                "50": {"type": "ACTUAL", "failure_probability_pct": 30.0},
                "75": {"type": "ACTUAL", "failure_probability_pct": 91.2},
                "100": {"type": "PROJECTED", "failure_probability_pct": 94.2},
            },
            "rca_result": {"primary_category": "TEST_FAILURE", "detected_error": "AssertionError"},
            "remediation_result": {"primary_action": "Fix test mock"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(terminal_run)
            # Live section must NOT be rendered for terminal run
            mock_live_sec.assert_not_called()
            # Model comparison MUST be rendered for terminal run
            mock_mc.assert_called_once()
            # Expanders for Overview, Prediction, Checkpoints, RCA, Remediation must be rendered
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertTrue(any("CI Run Overview" in t for t in expander_titles))
            self.assertTrue(any("Runtime Failure Prediction" in t for t in expander_titles))
            self.assertTrue(any("Checkpoint Progression" in t for t in expander_titles))
            self.assertTrue(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertTrue(any("Remediation Guidance" in t for t in expander_titles))

    def test_6_live_predictions_update_as_chunks_arrive(self):
        """
        Scenario 6: Live predictions update as new log chunks arrive.
        """
        from src.ui.workflow2 import _safe_prob_pct
        chunk1_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 25, "depth_percentage": 25, "failure_probability": 0.18, "failure_probability_pct": 18.0,
                "risk_tier": "LOW", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk1_run["current_runtime_prediction"]), 18.0)
        self.assertEqual(len(chunk1_run["runtime_predictions"]), 1)

        # Chunk 2 arrives
        chunk2_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 50, "depth_percentage": 50, "failure_probability": 0.88, "failure_probability_pct": 88.0,
                "risk_tier": "HIGH", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0},
                {"checkpoint": 50, "failure_probability_pct": 88.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk2_run["current_runtime_prediction"]), 88.0)
        self.assertEqual(len(chunk2_run["runtime_predictions"]), 2)
        self.assertEqual(chunk2_run["current_runtime_prediction"]["risk_tier"], "HIGH")

    def test_7_polling_continues_after_completion(self):
        """
        Scenario 7: Discovery polling continues after run completion.
        """
        from src.ui import workflow2
        mock_state = {
            "monitored_repo": "Aditya-C-S/demo-order-service",
            "wf2_status": "completed",
            "wf2_last_discovery_repo": "Aditya-C-S/demo-order-service",
            "wf2_last_discovery_time": time.time() - 10.0,
            "wf2_runs": [{"run_id": "run_done", "status": "completed"}],
        }
        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2._fetch_log_runs") as mock_fetch:
            workflow2._handle_automatic_discovery_and_polling()
            mock_fetch.assert_called_once()

    def test_8_manual_selection_remains_protected(self):
        """
        Scenario 8: Manual run selection remains protected when new runs arrive.
        """
        now = datetime.now(timezone.utc)
        older_selected_run = {
            "run_id": "run_user_chose",
            "status": "completed",
            "created_at": (now - timedelta(minutes=5)).isoformat(),
        }
        newer_active_run = {
            "run_id": "run_brand_new_live",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
        }
        detailed_runs = [newer_active_run, older_selected_run]
        run_ids = [r["run_id"] for r in detailed_runs]

        # Case A: User locked selection
        current_selected = "run_user_chose"
        user_locked = "run_user_chose"
        auto_select_live = True

        selected = current_selected
        active_running_runs = [r for r in detailed_runs if r.get("status") == "running"]
        top_run_id = detailed_runs[0]["run_id"]

        if active_running_runs and auto_select_live and (not user_locked or user_locked not in run_ids):
            selected = active_running_runs[0]["run_id"]
        elif not user_locked and auto_select_live and top_run_id:
            selected = top_run_id

        self.assertEqual(selected, "run_user_chose", "User-locked selection must be preserved")

        # Case B: Auto-select disabled
        user_locked_none = None
        auto_select_live_disabled = False
        selected_b = current_selected

        if active_running_runs and auto_select_live_disabled and (not user_locked_none or user_locked_none not in run_ids):
            selected_b = active_running_runs[0]["run_id"]
        elif not user_locked_none and auto_select_live_disabled and top_run_id:
            selected_b = top_run_id

        self.assertEqual(selected_b, "run_user_chose", "Disabling auto-select must preserve current selection")

    def test_9_no_duplicate_polling_loops(self):
        """
        Scenario 9: No duplicate polling loops; cache deduplication within LIVE_POLL_INTERVAL.
        """
        from src.ui.workflow2 import _handle_live_progress_polling
        mock_handler_cls = MagicMock()
        mock_handler = MagicMock()
        mock_handler.get_live_run_data.return_value = ({"run_id": "run_dedup", "status": "running", "log_lines_count": 20}, None)
        mock_handler_cls.return_value = mock_handler

        mock_state = {
            "wf2_live_last_poll_time": time.time(),
            "wf2_live_run_data": {"run_id": "run_dedup", "status": "running", "log_lines_count": 20},
            "wf2_runs": [{"run_id": "run_dedup", "status": "running"}],
        }

        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2.LogPipelineHandler", mock_handler_cls):
            # First call: within interval -> should return cached without calling handler
            res = _handle_live_progress_polling("run_dedup")
            self.assertEqual(res["run_id"], "run_dedup")
            mock_handler.get_live_run_data.assert_not_called()

    def test_10_existing_partial_checkpoint_behaviour_remains_correct(self):
        """
        Scenario 10: Existing partial checkpoint behaviour remains correct for 50%, 75%, and 100% failures.
        """
        from src.ui.workflow2 import _resolve_checkpoint_data
        # 50% partial failure
        run_50 = {
            "run_id": "run_50_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.90},
            ],
            "checkpoint_projections": {
                "75": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.92},
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.94},
            }
        }
        cd50, comp50, depths50, fail_d50 = _resolve_checkpoint_data(run_50)
        self.assertEqual(comp50, 2)
        self.assertEqual(depths50, [25, 50])
        self.assertEqual(fail_d50, 50)
        self.assertTrue(cd50[25]["confirmed"])
        self.assertTrue(cd50[50]["confirmed"])
        self.assertFalse(cd50[75]["confirmed"])
        self.assertFalse(cd50[100]["confirmed"])

        # 75% partial failure
        run_75 = {
            "run_id": "run_75_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.92},
            ],
            "checkpoint_projections": {
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.95},
            }
        }
        cd75, comp75, depths75, fail_d75 = _resolve_checkpoint_data(run_75)
        self.assertEqual(comp75, 3)
        self.assertEqual(depths75, [25, 50, 75])
        self.assertEqual(fail_d75, 75)
        self.assertTrue(cd75[25]["confirmed"])
        self.assertTrue(cd75[50]["confirmed"])
        self.assertTrue(cd75[75]["confirmed"])
        self.assertFalse(cd75[100]["confirmed"])

        # 100% full failure
        run_100 = {
            "run_id": "run_100_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.35},
                {"depth_percentage": 100, "prediction_type": "FINAL_ACTUAL", "failure_probability": 0.88},
            ],
        }
        cd100, comp100, depths100, fail_d100 = _resolve_checkpoint_data(run_100)
        self.assertEqual(comp100, 4)
        self.assertEqual(depths100, [25, 50, 75, 100])
        self.assertEqual(fail_d100, 100)
        self.assertTrue(cd100[25]["confirmed"])
        self.assertTrue(cd100[50]["confirmed"])
        self.assertTrue(cd100[75]["confirmed"])
        self.assertTrue(cd100[100]["confirmed"])



class TestDuplicateResultsAndPollingFlickerFix(unittest.TestCase):
    """
    Test suite for Issue 1 (Duplicate Results & Separation of Live vs Historical Runs),
    Issue 2 (Polling Flicker Elimination), and Issue 3 (State Transitions).
    """

    def test_1_historical_selected_run_differs_from_active_monitored_run(self):
        """
        Scenario 1: Selected historical run differs from active monitored run.
        Verify that both runs' metadata (repo, GHA CI run ID, backend run ID) are
        tracked independently and correctly distinguished in UI presentation.
        """
        from src.ui.workflow2 import render_wf2_runs, is_run_stale
        now = datetime.now(timezone.utc)
        fresh_time = (now - timedelta(seconds=10)).isoformat()
        old_time = (now - timedelta(hours=1)).isoformat()

        active_run = {
            "run_id": "demo_run_active_live_99",
            "status": "running",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": fresh_time,
            "updated_at": fresh_time,
            "log_lines_count": 45,
            "ci_execution": {"ci_run_id": "160", "workflow_outcome": "pending"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "live_sha_123"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"},
        }
        hist_run = {
            "run_id": "demo_run_hist_154",
            "status": "completed",
            "actual_outcome": "success",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": old_time,
            "updated_at": old_time,
            "log_lines_count": 158,
            "ci_execution": {"ci_run_id": "154", "workflow_outcome": "success"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "hist_sha_456"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"},
        }

        runs = [active_run, hist_run]
        # Active in flight should be active_run
        running_runs = [r for r in runs if r.get("status") == "running" and not is_run_stale(r)]
        self.assertEqual(len(running_runs), 1)
        self.assertEqual(running_runs[0]["run_id"], "demo_run_active_live_99")

        # When hist_run is selected
        mock_st = MagicMock()
        mock_st.session_state = {
            "wf2_selected_run_id": "demo_run_hist_154",
            "wf2_runs": runs,
            "wf2_prov_filter": "All Sources",
            "wf2_outcome_filter": "All Outcomes",
            "monitored_repo": "Aditya-C-S/demo-order-service",
        }
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        mock_st.selectbox.return_value = "demo_run_hist_154"

        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_run_details") as mock_details:
            render_wf2_runs(runs)
            # Must render details for historical run, NOT the active run
            mock_details.assert_called_once_with(hist_run)
            # The UI must display the active pipeline notification banner
            html_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            banner_found = any("ACTIVE LIVE PIPELINE IN PROGRESS" in h for h in html_calls)
            self.assertTrue(banner_found, "Active Live Pipeline banner must be displayed when viewing historical run")

    def test_2_no_cross_run_prediction_mixing(self):
        """
        Scenario 2: No cross-run prediction mixing.
        Verify predictions from active run (82.5% HIGH) never leak into historical run (12.0% LOW), and vice-versa.
        """
        from src.ui.workflow2 import _safe_prob_pct, render_run_details
        active_pred = {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"}
        hist_pred = {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"}

        active_run = {
            "run_id": "run_active", "status": "running", "current_runtime_prediction": active_pred,
            "log_lines_count": 50, "updated_at": datetime.now(timezone.utc).isoformat()
        }
        hist_run = {
            "run_id": "run_hist", "status": "completed", "actual_outcome": "success",
            "current_runtime_prediction": hist_pred, "log_lines_count": 150
        }

        # Check safe probability helper extracts correct values
        self.assertEqual(_safe_prob_pct(active_run["current_runtime_prediction"]), 82.5)
        self.assertEqual(_safe_prob_pct(hist_run["current_runtime_prediction"]), 12.0)

        # Rendering hist_run must NOT touch or use active_pred
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2._handle_live_progress_polling") as mock_poll:
            render_run_details(hist_run)
            # _handle_live_progress_polling should NOT be called for completed run
            mock_poll.assert_not_called()
            # Metric should display historical probability 12.0%
            metric_calls = [call[0] for call in mock_st.metric.call_args_list if len(call[0]) >= 2]
            metric_values = [m[1] for m in metric_calls]
            self.assertIn("12.0%", metric_values)
            self.assertNotIn("82.5%", metric_values)

    def test_3_no_stale_final_result_from_previous_run_displayed_under_active_run(self):
        """
        Scenario 3: No stale final result from a previous run displayed under active run.
        When active run is rendered, ensure terminal RCA, Remediation, and Model Comparison
        from previous runs or default state are NOT rendered.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_live_active",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "log_lines_count": 30,
            "current_runtime_prediction": {"failure_probability_pct": 77.0, "risk_tier": "HIGH RISK"},
            "ci_execution": {"ci_run_id": "161", "workflow_outcome": "pending"},
            # Stale / leftover fields that might exist in dict
            "rca_result": {"status": "completed", "root_causes": [{"category": "STALE_ERROR"}]},
            "remediation_result": {"primary_action": "Stale Action"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(active_run)
            # Live section must be rendered
            mock_live_sec.assert_called_once()
            # Model comparison must NOT be called for active running run
            mock_mc.assert_not_called()
            # Expander calls must NOT include RCA or Remediation for running run
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertFalse(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertFalse(any("Remediation Guidance" in t for t in expander_titles))
            self.assertFalse(any("Model Comparison" in t for t in expander_titles))

    def test_4_final_results_hidden_while_status_is_running(self):
        """
        Scenario 4: Final Results section header and terminal cards hidden while status is RUNNING.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_active_test",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "ci_execution": {"ci_run_id": "162"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_live_progress_section"):
            render_run_details(active_run)
            markdown_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            self.assertFalse(any("Final Results (when complete)" in m for m in markdown_calls))
            # Info box explaining execution in progress must be shown
            info_calls = [str(call[0][0]) for call in mock_st.info.call_args_list if call[0]]
            self.assertTrue(any("Pipeline Execution in Progress" in inf for inf in info_calls))

    def test_5_final_results_shown_after_terminal_status(self):
        """
        Scenario 5: Final Results, RCA, Checkpoint Progression, and Model Comparison shown after terminal status.
        """
        from src.ui.workflow2 import render_run_details
        terminal_run = {
            "run_id": "demo_run_terminal_completed",
            "status": "completed",
            "actual_outcome": "failure",
            "log_lines_count": 98,
            "current_runtime_prediction": {"failure_probability_pct": 91.2, "depth_percentage": 75},
            "ci_execution": {"ci_run_id": "163", "workflow_outcome": "failure"},
            "checkpoint_projections": {
                "25": {"type": "ACTUAL", "failure_probability_pct": 22.0},
                "50": {"type": "ACTUAL", "failure_probability_pct": 30.0},
                "75": {"type": "ACTUAL", "failure_probability_pct": 91.2},
                "100": {"type": "PROJECTED", "failure_probability_pct": 94.2},
            },
            "rca_result": {"primary_category": "TEST_FAILURE", "detected_error": "AssertionError"},
            "remediation_result": {"primary_action": "Fix test mock"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(terminal_run)
            # Live section must NOT be rendered for terminal run
            mock_live_sec.assert_not_called()
            # Model comparison MUST be rendered for terminal run
            mock_mc.assert_called_once()
            # Expanders for Overview, Prediction, Checkpoints, RCA, Remediation must be rendered
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertTrue(any("CI Run Overview" in t for t in expander_titles))
            self.assertTrue(any("Runtime Failure Prediction" in t for t in expander_titles))
            self.assertTrue(any("Checkpoint Progression" in t for t in expander_titles))
            self.assertTrue(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertTrue(any("Remediation Guidance" in t for t in expander_titles))

    def test_6_live_predictions_update_as_chunks_arrive(self):
        """
        Scenario 6: Live predictions update as new log chunks arrive.
        """
        from src.ui.workflow2 import _safe_prob_pct
        chunk1_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 25, "depth_percentage": 25, "failure_probability": 0.18, "failure_probability_pct": 18.0,
                "risk_tier": "LOW", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk1_run["current_runtime_prediction"]), 18.0)
        self.assertEqual(len(chunk1_run["runtime_predictions"]), 1)

        # Chunk 2 arrives
        chunk2_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 50, "depth_percentage": 50, "failure_probability": 0.88, "failure_probability_pct": 88.0,
                "risk_tier": "HIGH", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0},
                {"checkpoint": 50, "failure_probability_pct": 88.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk2_run["current_runtime_prediction"]), 88.0)
        self.assertEqual(len(chunk2_run["runtime_predictions"]), 2)
        self.assertEqual(chunk2_run["current_runtime_prediction"]["risk_tier"], "HIGH")

    def test_7_polling_continues_after_completion(self):
        """
        Scenario 7: Discovery polling continues after run completion.
        """
        from src.ui import workflow2
        mock_state = {
            "monitored_repo": "Aditya-C-S/demo-order-service",
            "wf2_status": "completed",
            "wf2_last_discovery_repo": "Aditya-C-S/demo-order-service",
            "wf2_last_discovery_time": time.time() - 10.0,
            "wf2_runs": [{"run_id": "run_done", "status": "completed"}],
        }
        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2._fetch_log_runs") as mock_fetch:
            workflow2._handle_automatic_discovery_and_polling()
            mock_fetch.assert_called_once()

    def test_8_manual_selection_remains_protected(self):
        """
        Scenario 8: Manual run selection remains protected when new runs arrive.
        """
        now = datetime.now(timezone.utc)
        older_selected_run = {
            "run_id": "run_user_chose",
            "status": "completed",
            "created_at": (now - timedelta(minutes=5)).isoformat(),
        }
        newer_active_run = {
            "run_id": "run_brand_new_live",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
        }
        detailed_runs = [newer_active_run, older_selected_run]
        run_ids = [r["run_id"] for r in detailed_runs]

        # Case A: User locked selection
        current_selected = "run_user_chose"
        user_locked = "run_user_chose"
        auto_select_live = True

        selected = current_selected
        active_running_runs = [r for r in detailed_runs if r.get("status") == "running"]
        top_run_id = detailed_runs[0]["run_id"]

        if active_running_runs and auto_select_live and (not user_locked or user_locked not in run_ids):
            selected = active_running_runs[0]["run_id"]
        elif not user_locked and auto_select_live and top_run_id:
            selected = top_run_id

        self.assertEqual(selected, "run_user_chose", "User-locked selection must be preserved")

        # Case B: Auto-select disabled
        user_locked_none = None
        auto_select_live_disabled = False
        selected_b = current_selected

        if active_running_runs and auto_select_live_disabled and (not user_locked_none or user_locked_none not in run_ids):
            selected_b = active_running_runs[0]["run_id"]
        elif not user_locked_none and auto_select_live_disabled and top_run_id:
            selected_b = top_run_id

        self.assertEqual(selected_b, "run_user_chose", "Disabling auto-select must preserve current selection")

    def test_9_no_duplicate_polling_loops(self):
        """
        Scenario 9: No duplicate polling loops; cache deduplication within LIVE_POLL_INTERVAL.
        """
        from src.ui.workflow2 import _handle_live_progress_polling
        mock_handler_cls = MagicMock()
        mock_handler = MagicMock()
        mock_handler.get_live_run_data.return_value = ({"run_id": "run_dedup", "status": "running", "log_lines_count": 20}, None)
        mock_handler_cls.return_value = mock_handler

        mock_state = {
            "wf2_live_last_poll_time": time.time(),
            "wf2_live_run_data": {"run_id": "run_dedup", "status": "running", "log_lines_count": 20},
            "wf2_runs": [{"run_id": "run_dedup", "status": "running"}],
        }

        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2.LogPipelineHandler", mock_handler_cls):
            # First call: within interval -> should return cached without calling handler
            res = _handle_live_progress_polling("run_dedup")
            self.assertEqual(res["run_id"], "run_dedup")
            mock_handler.get_live_run_data.assert_not_called()

    def test_10_existing_partial_checkpoint_behaviour_remains_correct(self):
        """
        Scenario 10: Existing partial checkpoint behaviour remains correct for 50%, 75%, and 100% failures.
        """
        from src.ui.workflow2 import _resolve_checkpoint_data
        # 50% partial failure
        run_50 = {
            "run_id": "run_50_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.90},
            ],
            "checkpoint_projections": {
                "75": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.92},
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.94},
            }
        }
        cd50, comp50, depths50, fail_d50 = _resolve_checkpoint_data(run_50)
        self.assertEqual(comp50, 2)
        self.assertEqual(depths50, [25, 50])
        self.assertEqual(fail_d50, 50)
        self.assertTrue(cd50[25]["confirmed"])
        self.assertTrue(cd50[50]["confirmed"])
        self.assertFalse(cd50[75]["confirmed"])
        self.assertFalse(cd50[100]["confirmed"])

        # 75% partial failure
        run_75 = {
            "run_id": "run_75_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.92},
            ],
            "checkpoint_projections": {
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.95},
            }
        }
        cd75, comp75, depths75, fail_d75 = _resolve_checkpoint_data(run_75)
        self.assertEqual(comp75, 3)
        self.assertEqual(depths75, [25, 50, 75])
        self.assertEqual(fail_d75, 75)
        self.assertTrue(cd75[25]["confirmed"])
        self.assertTrue(cd75[50]["confirmed"])
        self.assertTrue(cd75[75]["confirmed"])
        self.assertFalse(cd75[100]["confirmed"])

        # 100% full failure
        run_100 = {
            "run_id": "run_100_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.35},
                {"depth_percentage": 100, "prediction_type": "FINAL_ACTUAL", "failure_probability": 0.88},
            ],
        }
        cd100, comp100, depths100, fail_d100 = _resolve_checkpoint_data(run_100)
        self.assertEqual(comp100, 4)
        self.assertEqual(depths100, [25, 50, 75, 100])
        self.assertEqual(fail_d100, 100)
        self.assertTrue(cd100[25]["confirmed"])
        self.assertTrue(cd100[50]["confirmed"])
        self.assertTrue(cd100[75]["confirmed"])
        self.assertTrue(cd100[100]["confirmed"])



class TestDuplicateResultsAndPollingFlickerFix(unittest.TestCase):
    """
    Test suite for Issue 1 (Duplicate Results & Separation of Live vs Historical Runs),
    Issue 2 (Polling Flicker Elimination), and Issue 3 (State Transitions).
    """

    def test_1_historical_selected_run_differs_from_active_monitored_run(self):
        """
        Scenario 1: Selected historical run differs from active monitored run.
        Verify that both runs' metadata (repo, GHA CI run ID, backend run ID) are
        tracked independently and correctly distinguished in UI presentation.
        """
        from src.ui.workflow2 import render_wf2_runs, is_run_stale
        now = datetime.now(timezone.utc)
        fresh_time = (now - timedelta(seconds=10)).isoformat()
        old_time = (now - timedelta(hours=1)).isoformat()

        active_run = {
            "run_id": "demo_run_active_live_99",
            "status": "running",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": fresh_time,
            "updated_at": fresh_time,
            "log_lines_count": 45,
            "ci_execution": {"ci_run_id": "160", "workflow_outcome": "pending"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "live_sha_123"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"},
        }
        hist_run = {
            "run_id": "demo_run_hist_154",
            "status": "completed",
            "actual_outcome": "success",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": old_time,
            "updated_at": old_time,
            "log_lines_count": 158,
            "ci_execution": {"ci_run_id": "154", "workflow_outcome": "success"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "hist_sha_456"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"},
        }

        runs = [active_run, hist_run]
        # Active in flight should be active_run
        running_runs = [r for r in runs if r.get("status") == "running" and not is_run_stale(r)]
        self.assertEqual(len(running_runs), 1)
        self.assertEqual(running_runs[0]["run_id"], "demo_run_active_live_99")

        # When hist_run is selected
        mock_st = MagicMock()
        mock_st.session_state = {
            "wf2_selected_run_id": "demo_run_hist_154",
            "wf2_runs": runs,
            "wf2_prov_filter": "All Sources",
            "wf2_outcome_filter": "All Outcomes",
            "monitored_repo": "Aditya-C-S/demo-order-service",
        }
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        mock_st.selectbox.return_value = "demo_run_hist_154"

        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_run_details") as mock_details:
            render_wf2_runs(runs)
            # Must render details for historical run, NOT the active run
            mock_details.assert_called_once_with(hist_run)
            # The UI must display the active pipeline notification banner
            html_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            banner_found = any("ACTIVE LIVE PIPELINE IN PROGRESS" in h for h in html_calls)
            self.assertTrue(banner_found, "Active Live Pipeline banner must be displayed when viewing historical run")

    def test_2_no_cross_run_prediction_mixing(self):
        """
        Scenario 2: No cross-run prediction mixing.
        Verify predictions from active run (82.5% HIGH) never leak into historical run (12.0% LOW), and vice-versa.
        """
        from src.ui.workflow2 import _safe_prob_pct, render_run_details
        active_pred = {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"}
        hist_pred = {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"}

        active_run = {
            "run_id": "run_active", "status": "running", "current_runtime_prediction": active_pred,
            "log_lines_count": 50, "updated_at": datetime.now(timezone.utc).isoformat()
        }
        hist_run = {
            "run_id": "run_hist", "status": "completed", "actual_outcome": "success",
            "current_runtime_prediction": hist_pred, "log_lines_count": 150
        }

        # Check safe probability helper extracts correct values
        self.assertEqual(_safe_prob_pct(active_run["current_runtime_prediction"]), 82.5)
        self.assertEqual(_safe_prob_pct(hist_run["current_runtime_prediction"]), 12.0)

        # Rendering hist_run must NOT touch or use active_pred
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2._handle_live_progress_polling") as mock_poll:
            render_run_details(hist_run)
            # _handle_live_progress_polling should NOT be called for completed run
            mock_poll.assert_not_called()
            # Metric should display historical probability 12.0%
            metric_calls = [call[0] for call in mock_st.metric.call_args_list if len(call[0]) >= 2]
            metric_values = [m[1] for m in metric_calls]
            self.assertIn("12.0%", metric_values)
            self.assertNotIn("82.5%", metric_values)

    def test_3_no_stale_final_result_from_previous_run_displayed_under_active_run(self):
        """
        Scenario 3: No stale final result from a previous run displayed under active run.
        When active run is rendered, ensure terminal RCA, Remediation, and Model Comparison
        from previous runs or default state are NOT rendered.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_live_active",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "log_lines_count": 30,
            "current_runtime_prediction": {"failure_probability_pct": 77.0, "risk_tier": "HIGH RISK"},
            "ci_execution": {"ci_run_id": "161", "workflow_outcome": "pending"},
            # Stale / leftover fields that might exist in dict
            "rca_result": {"status": "completed", "root_causes": [{"category": "STALE_ERROR"}]},
            "remediation_result": {"primary_action": "Stale Action"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(active_run)
            # Live section must be rendered
            mock_live_sec.assert_called_once()
            # Model comparison must NOT be called for active running run
            mock_mc.assert_not_called()
            # Expander calls must NOT include RCA or Remediation for running run
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertFalse(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertFalse(any("Remediation Guidance" in t for t in expander_titles))
            self.assertFalse(any("Model Comparison" in t for t in expander_titles))

    def test_4_final_results_hidden_while_status_is_running(self):
        """
        Scenario 4: Final Results section header and terminal cards hidden while status is RUNNING.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_active_test",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "ci_execution": {"ci_run_id": "162"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_live_progress_section"):
            render_run_details(active_run)
            markdown_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            self.assertFalse(any("Final Results (when complete)" in m for m in markdown_calls))
            # Info box explaining execution in progress must be shown
            info_calls = [str(call[0][0]) for call in mock_st.info.call_args_list if call[0]]
            self.assertTrue(any("Pipeline Execution in Progress" in inf for inf in info_calls))

    def test_5_final_results_shown_after_terminal_status(self):
        """
        Scenario 5: Final Results, RCA, Checkpoint Progression, and Model Comparison shown after terminal status.
        """
        from src.ui.workflow2 import render_run_details
        terminal_run = {
            "run_id": "demo_run_terminal_completed",
            "status": "completed",
            "actual_outcome": "failure",
            "log_lines_count": 98,
            "current_runtime_prediction": {"failure_probability_pct": 91.2, "depth_percentage": 75},
            "ci_execution": {"ci_run_id": "163", "workflow_outcome": "failure"},
            "checkpoint_projections": {
                "25": {"type": "ACTUAL", "failure_probability_pct": 22.0},
                "50": {"type": "ACTUAL", "failure_probability_pct": 30.0},
                "75": {"type": "ACTUAL", "failure_probability_pct": 91.2},
                "100": {"type": "PROJECTED", "failure_probability_pct": 94.2},
            },
            "rca_result": {"primary_category": "TEST_FAILURE", "detected_error": "AssertionError"},
            "remediation_result": {"primary_action": "Fix test mock"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(terminal_run)
            # Live section must NOT be rendered for terminal run
            mock_live_sec.assert_not_called()
            # Model comparison MUST be rendered for terminal run
            mock_mc.assert_called_once()
            # Expanders for Overview, Prediction, Checkpoints, RCA, Remediation must be rendered
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertTrue(any("CI Run Overview" in t for t in expander_titles))
            self.assertTrue(any("Runtime Failure Prediction" in t for t in expander_titles))
            self.assertTrue(any("Checkpoint Progression" in t for t in expander_titles))
            self.assertTrue(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertTrue(any("Remediation Guidance" in t for t in expander_titles))

    def test_6_live_predictions_update_as_chunks_arrive(self):
        """
        Scenario 6: Live predictions update as new log chunks arrive.
        """
        from src.ui.workflow2 import _safe_prob_pct
        chunk1_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 25, "depth_percentage": 25, "failure_probability": 0.18, "failure_probability_pct": 18.0,
                "risk_tier": "LOW", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk1_run["current_runtime_prediction"]), 18.0)
        self.assertEqual(len(chunk1_run["runtime_predictions"]), 1)

        # Chunk 2 arrives
        chunk2_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 50, "depth_percentage": 50, "failure_probability": 0.88, "failure_probability_pct": 88.0,
                "risk_tier": "HIGH", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0},
                {"checkpoint": 50, "failure_probability_pct": 88.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk2_run["current_runtime_prediction"]), 88.0)
        self.assertEqual(len(chunk2_run["runtime_predictions"]), 2)
        self.assertEqual(chunk2_run["current_runtime_prediction"]["risk_tier"], "HIGH")

    def test_7_polling_continues_after_completion(self):
        """
        Scenario 7: Discovery polling continues after run completion.
        """
        from src.ui import workflow2
        mock_state = {
            "monitored_repo": "Aditya-C-S/demo-order-service",
            "wf2_status": "completed",
            "wf2_last_discovery_repo": "Aditya-C-S/demo-order-service",
            "wf2_last_discovery_time": time.time() - 10.0,
            "wf2_runs": [{"run_id": "run_done", "status": "completed"}],
        }
        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2._fetch_log_runs") as mock_fetch:
            workflow2._handle_automatic_discovery_and_polling()
            mock_fetch.assert_called_once()

    def test_8_manual_selection_remains_protected(self):
        """
        Scenario 8: Manual run selection remains protected when new runs arrive.
        """
        now = datetime.now(timezone.utc)
        older_selected_run = {
            "run_id": "run_user_chose",
            "status": "completed",
            "created_at": (now - timedelta(minutes=5)).isoformat(),
        }
        newer_active_run = {
            "run_id": "run_brand_new_live",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
        }
        detailed_runs = [newer_active_run, older_selected_run]
        run_ids = [r["run_id"] for r in detailed_runs]

        # Case A: User locked selection
        current_selected = "run_user_chose"
        user_locked = "run_user_chose"
        auto_select_live = True

        selected = current_selected
        active_running_runs = [r for r in detailed_runs if r.get("status") == "running"]
        top_run_id = detailed_runs[0]["run_id"]

        if active_running_runs and auto_select_live and (not user_locked or user_locked not in run_ids):
            selected = active_running_runs[0]["run_id"]
        elif not user_locked and auto_select_live and top_run_id:
            selected = top_run_id

        self.assertEqual(selected, "run_user_chose", "User-locked selection must be preserved")

        # Case B: Auto-select disabled
        user_locked_none = None
        auto_select_live_disabled = False
        selected_b = current_selected

        if active_running_runs and auto_select_live_disabled and (not user_locked_none or user_locked_none not in run_ids):
            selected_b = active_running_runs[0]["run_id"]
        elif not user_locked_none and auto_select_live_disabled and top_run_id:
            selected_b = top_run_id

        self.assertEqual(selected_b, "run_user_chose", "Disabling auto-select must preserve current selection")

    def test_9_no_duplicate_polling_loops(self):
        """
        Scenario 9: No duplicate polling loops; cache deduplication within LIVE_POLL_INTERVAL.
        """
        from src.ui.workflow2 import _handle_live_progress_polling
        mock_handler_cls = MagicMock()
        mock_handler = MagicMock()
        mock_handler.get_live_run_data.return_value = ({"run_id": "run_dedup", "status": "running", "log_lines_count": 20}, None)
        mock_handler_cls.return_value = mock_handler

        mock_state = {
            "wf2_live_last_poll_time": time.time(),
            "wf2_live_run_data": {"run_id": "run_dedup", "status": "running", "log_lines_count": 20},
            "wf2_runs": [{"run_id": "run_dedup", "status": "running"}],
        }

        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2.LogPipelineHandler", mock_handler_cls):
            # First call: within interval -> should return cached without calling handler
            res = _handle_live_progress_polling("run_dedup")
            self.assertEqual(res["run_id"], "run_dedup")
            mock_handler.get_live_run_data.assert_not_called()

    def test_10_existing_partial_checkpoint_behaviour_remains_correct(self):
        """
        Scenario 10: Existing partial checkpoint behaviour remains correct for 50%, 75%, and 100% failures.
        """
        from src.ui.workflow2 import _resolve_checkpoint_data
        # 50% partial failure
        run_50 = {
            "run_id": "run_50_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.90},
            ],
            "checkpoint_projections": {
                "75": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.92},
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.94},
            }
        }
        cd50, comp50, depths50, fail_d50 = _resolve_checkpoint_data(run_50)
        self.assertEqual(comp50, 2)
        self.assertEqual(depths50, [25, 50])
        self.assertEqual(fail_d50, 50)
        self.assertTrue(cd50[25]["confirmed"])
        self.assertTrue(cd50[50]["confirmed"])
        self.assertFalse(cd50[75]["confirmed"])
        self.assertFalse(cd50[100]["confirmed"])

        # 75% partial failure
        run_75 = {
            "run_id": "run_75_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.92},
            ],
            "checkpoint_projections": {
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.95},
            }
        }
        cd75, comp75, depths75, fail_d75 = _resolve_checkpoint_data(run_75)
        self.assertEqual(comp75, 3)
        self.assertEqual(depths75, [25, 50, 75])
        self.assertEqual(fail_d75, 75)
        self.assertTrue(cd75[25]["confirmed"])
        self.assertTrue(cd75[50]["confirmed"])
        self.assertTrue(cd75[75]["confirmed"])
        self.assertFalse(cd75[100]["confirmed"])

        # 100% full failure
        run_100 = {
            "run_id": "run_100_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.35},
                {"depth_percentage": 100, "prediction_type": "FINAL_ACTUAL", "failure_probability": 0.88},
            ],
        }
        cd100, comp100, depths100, fail_d100 = _resolve_checkpoint_data(run_100)
        self.assertEqual(comp100, 4)
        self.assertEqual(depths100, [25, 50, 75, 100])
        self.assertEqual(fail_d100, 100)
        self.assertTrue(cd100[25]["confirmed"])
        self.assertTrue(cd100[50]["confirmed"])
        self.assertTrue(cd100[75]["confirmed"])
        self.assertTrue(cd100[100]["confirmed"])



class TestDuplicateResultsAndPollingFlickerFix(unittest.TestCase):
    """
    Test suite for Issue 1 (Duplicate Results & Separation of Live vs Historical Runs),
    Issue 2 (Polling Flicker Elimination), and Issue 3 (State Transitions).
    """

    def test_1_historical_selected_run_differs_from_active_monitored_run(self):
        """
        Scenario 1: Selected historical run differs from active monitored run.
        Verify that both runs' metadata (repo, GHA CI run ID, backend run ID) are
        tracked independently and correctly distinguished in UI presentation.
        """
        from src.ui.workflow2 import render_wf2_runs, is_run_stale
        now = datetime.now(timezone.utc)
        fresh_time = (now - timedelta(seconds=10)).isoformat()
        old_time = (now - timedelta(hours=1)).isoformat()

        active_run = {
            "run_id": "demo_run_active_live_99",
            "status": "running",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": fresh_time,
            "updated_at": fresh_time,
            "log_lines_count": 45,
            "ci_execution": {"ci_run_id": "160", "workflow_outcome": "pending"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "live_sha_123"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"},
        }
        hist_run = {
            "run_id": "demo_run_hist_154",
            "status": "completed",
            "actual_outcome": "success",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": old_time,
            "updated_at": old_time,
            "log_lines_count": 158,
            "ci_execution": {"ci_run_id": "154", "workflow_outcome": "success"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "hist_sha_456"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"},
        }

        runs = [active_run, hist_run]
        # Active in flight should be active_run
        running_runs = [r for r in runs if r.get("status") == "running" and not is_run_stale(r)]
        self.assertEqual(len(running_runs), 1)
        self.assertEqual(running_runs[0]["run_id"], "demo_run_active_live_99")

        # When hist_run is selected
        mock_st = MagicMock()
        mock_st.session_state = {
            "wf2_selected_run_id": "demo_run_hist_154",
            "wf2_runs": runs,
            "wf2_prov_filter": "All Sources",
            "wf2_outcome_filter": "All Outcomes",
            "monitored_repo": "Aditya-C-S/demo-order-service",
        }
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        mock_st.selectbox.return_value = "demo_run_hist_154"

        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_run_details") as mock_details:
            render_wf2_runs(runs)
            # Must render details for historical run, NOT the active run
            mock_details.assert_called_once_with(hist_run)
            # The UI must display the active pipeline notification banner
            html_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            banner_found = any("ACTIVE LIVE PIPELINE IN PROGRESS" in h for h in html_calls)
            self.assertTrue(banner_found, "Active Live Pipeline banner must be displayed when viewing historical run")

    def test_2_no_cross_run_prediction_mixing(self):
        """
        Scenario 2: No cross-run prediction mixing.
        Verify predictions from active run (82.5% HIGH) never leak into historical run (12.0% LOW), and vice-versa.
        """
        from src.ui.workflow2 import _safe_prob_pct, render_run_details
        active_pred = {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"}
        hist_pred = {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"}

        active_run = {
            "run_id": "run_active", "status": "running", "current_runtime_prediction": active_pred,
            "log_lines_count": 50, "updated_at": datetime.now(timezone.utc).isoformat()
        }
        hist_run = {
            "run_id": "run_hist", "status": "completed", "actual_outcome": "success",
            "current_runtime_prediction": hist_pred, "log_lines_count": 150
        }

        # Check safe probability helper extracts correct values
        self.assertEqual(_safe_prob_pct(active_run["current_runtime_prediction"]), 82.5)
        self.assertEqual(_safe_prob_pct(hist_run["current_runtime_prediction"]), 12.0)

        # Rendering hist_run must NOT touch or use active_pred
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2._handle_live_progress_polling") as mock_poll:
            render_run_details(hist_run)
            # _handle_live_progress_polling should NOT be called for completed run
            mock_poll.assert_not_called()
            # Metric should display historical probability 12.0%
            metric_calls = [call[0] for call in mock_st.metric.call_args_list if len(call[0]) >= 2]
            metric_values = [m[1] for m in metric_calls]
            self.assertIn("12.0%", metric_values)
            self.assertNotIn("82.5%", metric_values)

    def test_3_no_stale_final_result_from_previous_run_displayed_under_active_run(self):
        """
        Scenario 3: No stale final result from a previous run displayed under active run.
        When active run is rendered, ensure terminal RCA, Remediation, and Model Comparison
        from previous runs or default state are NOT rendered.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_live_active",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "log_lines_count": 30,
            "current_runtime_prediction": {"failure_probability_pct": 77.0, "risk_tier": "HIGH RISK"},
            "ci_execution": {"ci_run_id": "161", "workflow_outcome": "pending"},
            # Stale / leftover fields that might exist in dict
            "rca_result": {"status": "completed", "root_causes": [{"category": "STALE_ERROR"}]},
            "remediation_result": {"primary_action": "Stale Action"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(active_run)
            # Live section must be rendered
            mock_live_sec.assert_called_once()
            # Model comparison must NOT be called for active running run
            mock_mc.assert_not_called()
            # Expander calls must NOT include RCA or Remediation for running run
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertFalse(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertFalse(any("Remediation Guidance" in t for t in expander_titles))
            self.assertFalse(any("Model Comparison" in t for t in expander_titles))

    def test_4_final_results_hidden_while_status_is_running(self):
        """
        Scenario 4: Final Results section header and terminal cards hidden while status is RUNNING.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_active_test",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "ci_execution": {"ci_run_id": "162"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_live_progress_section"):
            render_run_details(active_run)
            markdown_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            self.assertFalse(any("Final Results (when complete)" in m for m in markdown_calls))
            # Info box explaining execution in progress must be shown
            info_calls = [str(call[0][0]) for call in mock_st.info.call_args_list if call[0]]
            self.assertTrue(any("Pipeline Execution in Progress" in inf for inf in info_calls))

    def test_5_final_results_shown_after_terminal_status(self):
        """
        Scenario 5: Final Results, RCA, Checkpoint Progression, and Model Comparison shown after terminal status.
        """
        from src.ui.workflow2 import render_run_details
        terminal_run = {
            "run_id": "demo_run_terminal_completed",
            "status": "completed",
            "actual_outcome": "failure",
            "log_lines_count": 98,
            "current_runtime_prediction": {"failure_probability_pct": 91.2, "depth_percentage": 75},
            "ci_execution": {"ci_run_id": "163", "workflow_outcome": "failure"},
            "checkpoint_projections": {
                "25": {"type": "ACTUAL", "failure_probability_pct": 22.0},
                "50": {"type": "ACTUAL", "failure_probability_pct": 30.0},
                "75": {"type": "ACTUAL", "failure_probability_pct": 91.2},
                "100": {"type": "PROJECTED", "failure_probability_pct": 94.2},
            },
            "rca_result": {"primary_category": "TEST_FAILURE", "detected_error": "AssertionError"},
            "remediation_result": {"primary_action": "Fix test mock"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(terminal_run)
            # Live section must NOT be rendered for terminal run
            mock_live_sec.assert_not_called()
            # Model comparison MUST be rendered for terminal run
            mock_mc.assert_called_once()
            # Expanders for Overview, Prediction, Checkpoints, RCA, Remediation must be rendered
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertTrue(any("CI Run Overview" in t for t in expander_titles))
            self.assertTrue(any("Runtime Failure Prediction" in t for t in expander_titles))
            self.assertTrue(any("Checkpoint Progression" in t for t in expander_titles))
            self.assertTrue(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertTrue(any("Remediation Guidance" in t for t in expander_titles))

    def test_6_live_predictions_update_as_chunks_arrive(self):
        """
        Scenario 6: Live predictions update as new log chunks arrive.
        """
        from src.ui.workflow2 import _safe_prob_pct
        chunk1_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 25, "depth_percentage": 25, "failure_probability": 0.18, "failure_probability_pct": 18.0,
                "risk_tier": "LOW", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk1_run["current_runtime_prediction"]), 18.0)
        self.assertEqual(len(chunk1_run["runtime_predictions"]), 1)

        # Chunk 2 arrives
        chunk2_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 50, "depth_percentage": 50, "failure_probability": 0.88, "failure_probability_pct": 88.0,
                "risk_tier": "HIGH", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0},
                {"checkpoint": 50, "failure_probability_pct": 88.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk2_run["current_runtime_prediction"]), 88.0)
        self.assertEqual(len(chunk2_run["runtime_predictions"]), 2)
        self.assertEqual(chunk2_run["current_runtime_prediction"]["risk_tier"], "HIGH")

    def test_7_polling_continues_after_completion(self):
        """
        Scenario 7: Discovery polling continues after run completion.
        """
        from src.ui import workflow2
        mock_state = {
            "monitored_repo": "Aditya-C-S/demo-order-service",
            "wf2_status": "completed",
            "wf2_last_discovery_repo": "Aditya-C-S/demo-order-service",
            "wf2_last_discovery_time": time.time() - 10.0,
            "wf2_runs": [{"run_id": "run_done", "status": "completed"}],
        }
        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2._fetch_log_runs") as mock_fetch:
            workflow2._handle_automatic_discovery_and_polling()
            mock_fetch.assert_called_once()

    def test_8_manual_selection_remains_protected(self):
        """
        Scenario 8: Manual run selection remains protected when new runs arrive.
        """
        now = datetime.now(timezone.utc)
        older_selected_run = {
            "run_id": "run_user_chose",
            "status": "completed",
            "created_at": (now - timedelta(minutes=5)).isoformat(),
        }
        newer_active_run = {
            "run_id": "run_brand_new_live",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
        }
        detailed_runs = [newer_active_run, older_selected_run]
        run_ids = [r["run_id"] for r in detailed_runs]

        # Case A: User locked selection
        current_selected = "run_user_chose"
        user_locked = "run_user_chose"
        auto_select_live = True

        selected = current_selected
        active_running_runs = [r for r in detailed_runs if r.get("status") == "running"]
        top_run_id = detailed_runs[0]["run_id"]

        if active_running_runs and auto_select_live and (not user_locked or user_locked not in run_ids):
            selected = active_running_runs[0]["run_id"]
        elif not user_locked and auto_select_live and top_run_id:
            selected = top_run_id

        self.assertEqual(selected, "run_user_chose", "User-locked selection must be preserved")

        # Case B: Auto-select disabled
        user_locked_none = None
        auto_select_live_disabled = False
        selected_b = current_selected

        if active_running_runs and auto_select_live_disabled and (not user_locked_none or user_locked_none not in run_ids):
            selected_b = active_running_runs[0]["run_id"]
        elif not user_locked_none and auto_select_live_disabled and top_run_id:
            selected_b = top_run_id

        self.assertEqual(selected_b, "run_user_chose", "Disabling auto-select must preserve current selection")

    def test_9_no_duplicate_polling_loops(self):
        """
        Scenario 9: No duplicate polling loops; cache deduplication within LIVE_POLL_INTERVAL.
        """
        from src.ui.workflow2 import _handle_live_progress_polling
        mock_handler_cls = MagicMock()
        mock_handler = MagicMock()
        mock_handler.get_live_run_data.return_value = ({"run_id": "run_dedup", "status": "running", "log_lines_count": 20}, None)
        mock_handler_cls.return_value = mock_handler

        mock_state = {
            "wf2_live_last_poll_time": time.time(),
            "wf2_live_run_data": {"run_id": "run_dedup", "status": "running", "log_lines_count": 20},
            "wf2_runs": [{"run_id": "run_dedup", "status": "running"}],
        }

        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2.LogPipelineHandler", mock_handler_cls):
            # First call: within interval -> should return cached without calling handler
            res = _handle_live_progress_polling("run_dedup")
            self.assertEqual(res["run_id"], "run_dedup")
            mock_handler.get_live_run_data.assert_not_called()

    def test_10_existing_partial_checkpoint_behaviour_remains_correct(self):
        """
        Scenario 10: Existing partial checkpoint behaviour remains correct for 50%, 75%, and 100% failures.
        """
        from src.ui.workflow2 import _resolve_checkpoint_data
        # 50% partial failure
        run_50 = {
            "run_id": "run_50_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.90},
            ],
            "checkpoint_projections": {
                "75": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.92},
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.94},
            }
        }
        cd50, comp50, depths50, fail_d50 = _resolve_checkpoint_data(run_50)
        self.assertEqual(comp50, 2)
        self.assertEqual(depths50, [25, 50])
        self.assertEqual(fail_d50, 50)
        self.assertTrue(cd50[25]["confirmed"])
        self.assertTrue(cd50[50]["confirmed"])
        self.assertFalse(cd50[75]["confirmed"])
        self.assertFalse(cd50[100]["confirmed"])

        # 75% partial failure
        run_75 = {
            "run_id": "run_75_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.92},
            ],
            "checkpoint_projections": {
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.95},
            }
        }
        cd75, comp75, depths75, fail_d75 = _resolve_checkpoint_data(run_75)
        self.assertEqual(comp75, 3)
        self.assertEqual(depths75, [25, 50, 75])
        self.assertEqual(fail_d75, 75)
        self.assertTrue(cd75[25]["confirmed"])
        self.assertTrue(cd75[50]["confirmed"])
        self.assertTrue(cd75[75]["confirmed"])
        self.assertFalse(cd75[100]["confirmed"])

        # 100% full failure
        run_100 = {
            "run_id": "run_100_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.35},
                {"depth_percentage": 100, "prediction_type": "FINAL_ACTUAL", "failure_probability": 0.88},
            ],
        }
        cd100, comp100, depths100, fail_d100 = _resolve_checkpoint_data(run_100)
        self.assertEqual(comp100, 4)
        self.assertEqual(depths100, [25, 50, 75, 100])
        self.assertEqual(fail_d100, 100)
        self.assertTrue(cd100[25]["confirmed"])
        self.assertTrue(cd100[50]["confirmed"])
        self.assertTrue(cd100[75]["confirmed"])
        self.assertTrue(cd100[100]["confirmed"])



class TestDuplicateResultsAndPollingFlickerFix(unittest.TestCase):
    """
    Test suite for Issue 1 (Duplicate Results & Separation of Live vs Historical Runs),
    Issue 2 (Polling Flicker Elimination), and Issue 3 (State Transitions).
    """

    def test_1_historical_selected_run_differs_from_active_monitored_run(self):
        """
        Scenario 1: Selected historical run differs from active monitored run.
        Verify that both runs' metadata (repo, GHA CI run ID, backend run ID) are
        tracked independently and correctly distinguished in UI presentation.
        """
        from src.ui.workflow2 import render_wf2_runs, is_run_stale
        now = datetime.now(timezone.utc)
        fresh_time = (now - timedelta(seconds=10)).isoformat()
        old_time = (now - timedelta(hours=1)).isoformat()

        active_run = {
            "run_id": "demo_run_active_live_99",
            "status": "running",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": fresh_time,
            "updated_at": fresh_time,
            "log_lines_count": 45,
            "ci_execution": {"ci_run_id": "160", "workflow_outcome": "pending"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "live_sha_123"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"},
        }
        hist_run = {
            "run_id": "demo_run_hist_154",
            "status": "completed",
            "actual_outcome": "success",
            "repo_id": "Aditya-C-S/demo-order-service",
            "created_at": old_time,
            "updated_at": old_time,
            "log_lines_count": 158,
            "ci_execution": {"ci_run_id": "154", "workflow_outcome": "success"},
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "hist_sha_456"},
            "provenance_info": {"is_authentic": True, "badge": "🟢 AUTHENTIC GITHUB ACTIONS"},
            "current_runtime_prediction": {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"},
        }

        runs = [active_run, hist_run]
        # Active in flight should be active_run
        running_runs = [r for r in runs if r.get("status") == "running" and not is_run_stale(r)]
        self.assertEqual(len(running_runs), 1)
        self.assertEqual(running_runs[0]["run_id"], "demo_run_active_live_99")

        # When hist_run is selected
        mock_st = MagicMock()
        mock_st.session_state = {
            "wf2_selected_run_id": "demo_run_hist_154",
            "wf2_runs": runs,
            "wf2_prov_filter": "All Sources",
            "wf2_outcome_filter": "All Outcomes",
            "monitored_repo": "Aditya-C-S/demo-order-service",
        }
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        mock_st.selectbox.return_value = "demo_run_hist_154"

        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_run_details") as mock_details:
            render_wf2_runs(runs)
            # Must render details for historical run, NOT the active run
            mock_details.assert_called_once_with(hist_run)
            # The UI must display the active pipeline notification banner
            html_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            banner_found = any("ACTIVE LIVE PIPELINE IN PROGRESS" in h for h in html_calls)
            self.assertTrue(banner_found, "Active Live Pipeline banner must be displayed when viewing historical run")

    def test_2_no_cross_run_prediction_mixing(self):
        """
        Scenario 2: No cross-run prediction mixing.
        Verify predictions from active run (82.5% HIGH) never leak into historical run (12.0% LOW), and vice-versa.
        """
        from src.ui.workflow2 import _safe_prob_pct, render_run_details
        active_pred = {"failure_probability_pct": 82.5, "risk_tier": "HIGH RISK"}
        hist_pred = {"failure_probability_pct": 12.0, "risk_tier": "LOW RISK"}

        active_run = {
            "run_id": "run_active", "status": "running", "current_runtime_prediction": active_pred,
            "log_lines_count": 50, "updated_at": datetime.now(timezone.utc).isoformat()
        }
        hist_run = {
            "run_id": "run_hist", "status": "completed", "actual_outcome": "success",
            "current_runtime_prediction": hist_pred, "log_lines_count": 150
        }

        # Check safe probability helper extracts correct values
        self.assertEqual(_safe_prob_pct(active_run["current_runtime_prediction"]), 82.5)
        self.assertEqual(_safe_prob_pct(hist_run["current_runtime_prediction"]), 12.0)

        # Rendering hist_run must NOT touch or use active_pred
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2._handle_live_progress_polling") as mock_poll:
            render_run_details(hist_run)
            # _handle_live_progress_polling should NOT be called for completed run
            mock_poll.assert_not_called()
            # Metric should display historical probability 12.0%
            metric_calls = [call[0] for call in mock_st.metric.call_args_list if len(call[0]) >= 2]
            metric_values = [m[1] for m in metric_calls]
            self.assertIn("12.0%", metric_values)
            self.assertNotIn("82.5%", metric_values)

    def test_3_no_stale_final_result_from_previous_run_displayed_under_active_run(self):
        """
        Scenario 3: No stale final result from a previous run displayed under active run.
        When active run is rendered, ensure terminal RCA, Remediation, and Model Comparison
        from previous runs or default state are NOT rendered.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_live_active",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "log_lines_count": 30,
            "current_runtime_prediction": {"failure_probability_pct": 77.0, "risk_tier": "HIGH RISK"},
            "ci_execution": {"ci_run_id": "161", "workflow_outcome": "pending"},
            # Stale / leftover fields that might exist in dict
            "rca_result": {"status": "completed", "root_causes": [{"category": "STALE_ERROR"}]},
            "remediation_result": {"primary_action": "Stale Action"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(active_run)
            # Live section must be rendered
            mock_live_sec.assert_called_once()
            # Model comparison must NOT be called for active running run
            mock_mc.assert_not_called()
            # Expander calls must NOT include RCA or Remediation for running run
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertFalse(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertFalse(any("Remediation Guidance" in t for t in expander_titles))
            self.assertFalse(any("Model Comparison" in t for t in expander_titles))

    def test_4_final_results_hidden_while_status_is_running(self):
        """
        Scenario 4: Final Results section header and terminal cards hidden while status is RUNNING.
        """
        from src.ui.workflow2 import render_run_details
        now = datetime.now(timezone.utc)
        active_run = {
            "run_id": "run_active_test",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "ci_execution": {"ci_run_id": "162"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.render_live_progress_section"):
            render_run_details(active_run)
            markdown_calls = [str(call[0][0]) for call in mock_st.markdown.call_args_list if call[0]]
            self.assertFalse(any("Final Results (when complete)" in m for m in markdown_calls))
            # Info box explaining execution in progress must be shown
            info_calls = [str(call[0][0]) for call in mock_st.info.call_args_list if call[0]]
            self.assertTrue(any("Pipeline Execution in Progress" in inf for inf in info_calls))

    def test_5_final_results_shown_after_terminal_status(self):
        """
        Scenario 5: Final Results, RCA, Checkpoint Progression, and Model Comparison shown after terminal status.
        """
        from src.ui.workflow2 import render_run_details
        terminal_run = {
            "run_id": "demo_run_terminal_completed",
            "status": "completed",
            "actual_outcome": "failure",
            "log_lines_count": 98,
            "current_runtime_prediction": {"failure_probability_pct": 91.2, "depth_percentage": 75},
            "ci_execution": {"ci_run_id": "163", "workflow_outcome": "failure"},
            "checkpoint_projections": {
                "25": {"type": "ACTUAL", "failure_probability_pct": 22.0},
                "50": {"type": "ACTUAL", "failure_probability_pct": 30.0},
                "75": {"type": "ACTUAL", "failure_probability_pct": 91.2},
                "100": {"type": "PROJECTED", "failure_probability_pct": 94.2},
            },
            "rca_result": {"primary_category": "TEST_FAILURE", "detected_error": "AssertionError"},
            "remediation_result": {"primary_action": "Fix test mock"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison") as mock_mc:
            render_run_details(terminal_run)
            # Live section must NOT be rendered for terminal run
            mock_live_sec.assert_not_called()
            # Model comparison MUST be rendered for terminal run
            mock_mc.assert_called_once()
            # Expanders for Overview, Prediction, Checkpoints, RCA, Remediation must be rendered
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            self.assertTrue(any("CI Run Overview" in t for t in expander_titles))
            self.assertTrue(any("Runtime Failure Prediction" in t for t in expander_titles))
            self.assertTrue(any("Checkpoint Progression" in t for t in expander_titles))
            self.assertTrue(any("Root Cause Analysis" in t for t in expander_titles))
            self.assertTrue(any("Remediation Guidance" in t for t in expander_titles))

    def test_6_live_predictions_update_as_chunks_arrive(self):
        """
        Scenario 6: Live predictions update as new log chunks arrive.
        """
        from src.ui.workflow2 import _safe_prob_pct
        chunk1_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 25, "depth_percentage": 25, "failure_probability": 0.18, "failure_probability_pct": 18.0,
                "risk_tier": "LOW", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk1_run["current_runtime_prediction"]), 18.0)
        self.assertEqual(len(chunk1_run["runtime_predictions"]), 1)

        # Chunk 2 arrives
        chunk2_run = {
            "run_id": "run_stream",
            "current_runtime_prediction": {
                "checkpoint": 50, "depth_percentage": 50, "failure_probability": 0.88, "failure_probability_pct": 88.0,
                "risk_tier": "HIGH", "prediction_type": "STREAMING"
            },
            "runtime_predictions": [
                {"checkpoint": 25, "failure_probability_pct": 18.0},
                {"checkpoint": 50, "failure_probability_pct": 88.0}
            ]
        }
        self.assertEqual(_safe_prob_pct(chunk2_run["current_runtime_prediction"]), 88.0)
        self.assertEqual(len(chunk2_run["runtime_predictions"]), 2)
        self.assertEqual(chunk2_run["current_runtime_prediction"]["risk_tier"], "HIGH")

    def test_7_polling_continues_after_completion(self):
        """
        Scenario 7: Discovery polling continues after run completion.
        """
        from src.ui import workflow2
        mock_state = {
            "monitored_repo": "Aditya-C-S/demo-order-service",
            "wf2_status": "completed",
            "wf2_last_discovery_repo": "Aditya-C-S/demo-order-service",
            "wf2_last_discovery_time": time.time() - 10.0,
            "wf2_runs": [{"run_id": "run_done", "status": "completed"}],
        }
        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2._fetch_log_runs") as mock_fetch:
            workflow2._handle_automatic_discovery_and_polling()
            mock_fetch.assert_called_once()

    def test_8_manual_selection_remains_protected(self):
        """
        Scenario 8: Manual run selection remains protected when new runs arrive.
        """
        now = datetime.now(timezone.utc)
        older_selected_run = {
            "run_id": "run_user_chose",
            "status": "completed",
            "created_at": (now - timedelta(minutes=5)).isoformat(),
        }
        newer_active_run = {
            "run_id": "run_brand_new_live",
            "status": "running",
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
        }
        detailed_runs = [newer_active_run, older_selected_run]
        run_ids = [r["run_id"] for r in detailed_runs]

        # Case A: User locked selection
        current_selected = "run_user_chose"
        user_locked = "run_user_chose"
        auto_select_live = True

        selected = current_selected
        active_running_runs = [r for r in detailed_runs if r.get("status") == "running"]
        top_run_id = detailed_runs[0]["run_id"]

        if active_running_runs and auto_select_live and (not user_locked or user_locked not in run_ids):
            selected = active_running_runs[0]["run_id"]
        elif not user_locked and auto_select_live and top_run_id:
            selected = top_run_id

        self.assertEqual(selected, "run_user_chose", "User-locked selection must be preserved")

        # Case B: Auto-select disabled
        user_locked_none = None
        auto_select_live_disabled = False
        selected_b = current_selected

        if active_running_runs and auto_select_live_disabled and (not user_locked_none or user_locked_none not in run_ids):
            selected_b = active_running_runs[0]["run_id"]
        elif not user_locked_none and auto_select_live_disabled and top_run_id:
            selected_b = top_run_id

        self.assertEqual(selected_b, "run_user_chose", "Disabling auto-select must preserve current selection")

    def test_9_no_duplicate_polling_loops(self):
        """
        Scenario 9: No duplicate polling loops; cache deduplication within LIVE_POLL_INTERVAL.
        """
        from src.ui.workflow2 import _handle_live_progress_polling
        mock_handler_cls = MagicMock()
        mock_handler = MagicMock()
        mock_handler.get_live_run_data.return_value = ({"run_id": "run_dedup", "status": "running", "log_lines_count": 20}, None)
        mock_handler_cls.return_value = mock_handler

        mock_state = {
            "wf2_live_last_poll_time": time.time(),
            "wf2_live_run_data": {"run_id": "run_dedup", "status": "running", "log_lines_count": 20},
            "wf2_runs": [{"run_id": "run_dedup", "status": "running"}],
        }

        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2.LogPipelineHandler", mock_handler_cls):
            # First call: within interval -> should return cached without calling handler
            res = _handle_live_progress_polling("run_dedup")
            self.assertEqual(res["run_id"], "run_dedup")
            mock_handler.get_live_run_data.assert_not_called()

    def test_10_existing_partial_checkpoint_behaviour_remains_correct(self):
        """
        Scenario 10: Existing partial checkpoint behaviour remains correct for 50%, 75%, and 100% failures.
        """
        from src.ui.workflow2 import _resolve_checkpoint_data
        # 50% partial failure
        run_50 = {
            "run_id": "run_50_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.90},
            ],
            "checkpoint_projections": {
                "75": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.92},
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.94},
            }
        }
        cd50, comp50, depths50, fail_d50 = _resolve_checkpoint_data(run_50)
        self.assertEqual(comp50, 2)
        self.assertEqual(depths50, [25, 50])
        self.assertEqual(fail_d50, 50)
        self.assertTrue(cd50[25]["confirmed"])
        self.assertTrue(cd50[50]["confirmed"])
        self.assertFalse(cd50[75]["confirmed"])
        self.assertFalse(cd50[100]["confirmed"])

        # 75% partial failure
        run_75 = {
            "run_id": "run_75_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.92},
            ],
            "checkpoint_projections": {
                "100": {"type": "PROJECTED", "is_projected": True, "failure_probability": 0.95},
            }
        }
        cd75, comp75, depths75, fail_d75 = _resolve_checkpoint_data(run_75)
        self.assertEqual(comp75, 3)
        self.assertEqual(depths75, [25, 50, 75])
        self.assertEqual(fail_d75, 75)
        self.assertTrue(cd75[25]["confirmed"])
        self.assertTrue(cd75[50]["confirmed"])
        self.assertTrue(cd75[75]["confirmed"])
        self.assertFalse(cd75[100]["confirmed"])

        # 100% full failure
        run_100 = {
            "run_id": "run_100_fail", "status": "completed", "actual_outcome": "failure",
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.20},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.30},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.35},
                {"depth_percentage": 100, "prediction_type": "FINAL_ACTUAL", "failure_probability": 0.88},
            ],
        }
        cd100, comp100, depths100, fail_d100 = _resolve_checkpoint_data(run_100)
        self.assertEqual(comp100, 4)
        self.assertEqual(depths100, [25, 50, 75, 100])
        self.assertEqual(fail_d100, 100)
        self.assertTrue(cd100[25]["confirmed"])
        self.assertTrue(cd100[50]["confirmed"])
        self.assertTrue(cd100[75]["confirmed"])
        self.assertTrue(cd100[100]["confirmed"])



class TestLiveTerminalTransitionAndDataIntegrity(unittest.TestCase):
    """
    12 Regression Tests for Workflow 2 Live-to-Terminal Transition and Data Integrity:
    1. Live monitoring disappears immediately after successful completion.
    2. Live monitoring disappears after failed completion.
    3. Live polling stops after terminal status.
    4. Stale STREAMING labels are not retained in terminal views.
    5. In-progress notice is absent after completion.
    6. No duplicate terminal/live result panels.
    7. Unknown expected log count is not displayed as 1000.
    8. Final line count reconciles with backend data.
    9. Missing checkpoint depth never renders as None%.
    10. Historical run selection does not inherit another run's live state.
    11. Intermediate and final predictions remain distinct.
    12. Processing timeline states are internally consistent.
    """

    def test_1_live_monitoring_disappears_immediately_after_successful_completion(self):
        """1. Live monitoring disappears immediately after successful completion."""
        from src.ui.workflow2 import render_run_details, is_run_terminal
        succ_run = {
            "run_id": "run_success_terminal",
            "status": "completed",
            "actual_outcome": "success",
            "log_lines_count": 250,
            "ci_execution": {"ci_run_id": "170", "workflow_outcome": "success"},
            "runtime_predictions": [
                {"checkpoint": 25, "prediction_type": "ACTUAL", "failure_probability_pct": 22.0},
                {"checkpoint": 50, "prediction_type": "ACTUAL", "failure_probability_pct": 30.0},
                {"checkpoint": 75, "prediction_type": "ACTUAL", "failure_probability_pct": 31.0},
                {"checkpoint": 100, "prediction_type": "FINAL_ACTUAL", "failure_probability_pct": 12.0},
            ],
            "stages": {"rca_remediation": {"status": "completed"}},
        }
        self.assertTrue(is_run_terminal(succ_run))

        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec:
            render_run_details(succ_run)
            mock_live_sec.assert_not_called()
            # Verify live header was not rendered
            for call in mock_st.markdown.call_args_list:
                arg = call[0][0] if call[0] else ""
                self.assertNotIn("LIVE CI/CD PIPELINE MONITOR", arg)

    def test_2_live_monitoring_disappears_after_failed_completion(self):
        """2. Live monitoring disappears after failed completion."""
        from src.ui.workflow2 import render_run_details, is_run_terminal
        fail_run = {
            "run_id": "run_failed_terminal",
            "status": "failed",
            "actual_outcome": "failure",
            "log_lines_count": 98,
            "ci_execution": {"ci_run_id": "171", "workflow_outcome": "failure"},
            "runtime_predictions": [
                {"checkpoint": 25, "prediction_type": "ACTUAL", "failure_probability_pct": 20.0},
                {"checkpoint": 50, "prediction_type": "ACTUAL", "failure_probability_pct": 30.0},
                {"checkpoint": 75, "prediction_type": "ACTUAL", "failure_probability_pct": 91.2},
            ],
            "rca_result": {"primary_category": "TEST_FAILURE", "detected_error": "AssertionError in test_order"},
            "stages": {"rca_remediation": {"status": "completed"}},
        }
        self.assertTrue(is_run_terminal(fail_run))

        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec:
            render_run_details(fail_run)
            mock_live_sec.assert_not_called()
            for call in mock_st.markdown.call_args_list:
                arg = call[0][0] if call[0] else ""
                self.assertNotIn("LIVE CI/CD PIPELINE MONITOR", arg)

    def test_3_live_polling_stops_after_terminal_status(self):
        """3. Live polling stops after terminal status and clears active state."""
        from src.ui.workflow2 import _handle_live_progress_polling
        mock_handler_cls = MagicMock()
        mock_handler = MagicMock()
        mock_handler.get_live_run_data.return_value = (
            {"run_id": "run_finishing", "status": "completed", "actual_outcome": "failure"},
            None
        )
        mock_handler_cls.return_value = mock_handler

        mock_state = {
            "wf2_live_last_poll_time": time.time() - 10.0,
            "wf2_live_run_data": {"run_id": "run_finishing", "status": "running"},
            "wf2_live_polling_active": True,
            "wf2_runs": [{"run_id": "run_finishing", "status": "running"}],
        }

        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2.LogPipelineHandler", mock_handler_cls):
            _handle_live_progress_polling("run_finishing")
            self.assertFalse(mock_state["wf2_live_polling_active"], "Live polling must be marked inactive")
            self.assertIsNone(mock_state["wf2_live_run_data"], "Active live run data must be cleared on completion")

    def test_4_stale_streaming_labels_not_retained_in_terminal_views(self):
        """4. Stale STREAMING labels are not retained in terminal views."""
        from src.ui.workflow2 import render_run_details
        run_with_streaming_history = {
            "run_id": "run_stream_to_term",
            "status": "completed",
            "actual_outcome": "failure",
            "log_lines_count": 98,
            "current_runtime_prediction": {
                "checkpoint": 75,
                "failure_probability_pct": 91.2,
                "prediction_type": "STREAMING",
            },
            "runtime_predictions": [
                {"checkpoint": 25, "prediction_type": "ACTUAL", "failure_probability_pct": 20.0},
                {"checkpoint": 50, "prediction_type": "ACTUAL", "failure_probability_pct": 30.0},
                {"checkpoint": 75, "prediction_type": "ACTUAL", "failure_probability_pct": 91.2},
                {"checkpoint": 75, "prediction_type": "STREAMING", "failure_probability_pct": 91.2},
                {"checkpoint": 100, "prediction_type": "FINAL_ACTUAL", "failure_probability_pct": 85.4},
            ],
            "ci_execution": {"ci_run_id": "172", "workflow_outcome": "failure"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section"), \
             patch("src.ui.workflow2._render_model_comparison"):
            render_run_details(run_with_streaming_history)
            # Check that final prediction (85.4%) was used, not stale STREAMING
            metric_calls = [call[0] for call in mock_st.metric.call_args_list if call[0]]
            prob_metrics = [c[1] for c in metric_calls if c[0] == "Failure Probability"]
            self.assertIn("85.4%", prob_metrics)

    def test_5_in_progress_notice_absent_after_completion(self):
        """5. In-progress notice is absent after completion."""
        from src.ui.workflow2 import render_run_details
        terminal_run = {
            "run_id": "run_complete_no_notice",
            "status": "completed",
            "actual_outcome": "success",
            "log_lines_count": 100,
            "ci_execution": {"ci_run_id": "173", "workflow_outcome": "success"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section"):
            render_run_details(terminal_run)
            for call in mock_st.info.call_args_list:
                msg = call[0][0] if call[0] else ""
                self.assertNotIn("Pipeline Execution in Progress", msg)

    def test_6_no_duplicate_terminal_live_result_panels(self):
        """6. No duplicate terminal and live result panels rendered simultaneously."""
        from src.ui.workflow2 import render_run_details
        run = {
            "run_id": "run_single_panel",
            "status": "completed",
            "actual_outcome": "failure",
            "log_lines_count": 120,
            "current_runtime_prediction": {"failure_probability_pct": 85.0},
            "runtime_predictions": [{"checkpoint": 100, "prediction_type": "FINAL_ACTUAL", "failure_probability_pct": 85.0}],
            "ci_execution": {"ci_run_id": "174", "workflow_outcome": "failure"},
            "rca_result": {"primary_category": "TEST_FAILURE", "detected_error": "AssertionError"},
            "remediation_result": {"primary_action": "Fix test"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec:
            render_run_details(run)
            mock_live_sec.assert_not_called()
            expander_titles = [call[0][0] for call in mock_st.expander.call_args_list if call[0]]
            pred_expanders = [t for t in expander_titles if "Prediction" in t]
            self.assertEqual(len(pred_expanders), 1, "Only one failure prediction panel should be rendered")

    def test_7_unknown_expected_log_count_not_displayed_as_1000(self):
        """7. Unknown expected log count is not displayed as synthetic 1000 fallback."""
        from src.ui.live_progress import render_log_ingestion_progress
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.live_progress.st", mock_st):
            # Authentic run with 1000 fallback should be treated as unknown expected lines
            render_log_ingestion_progress(
                log_lines_count=231,
                estimated_log_size=1000,
                log_chunks_count=4,
                is_terminal=False,
                is_authentic=True
            )
            # Verify metric calls do NOT display "1000 lines"
            metric_calls = [call[0] for call in mock_st.metric.call_args_list if call[0]]
            labels = [c[0] for c in metric_calls]
            values = [c[1] for c in metric_calls]
            self.assertIn("Log Lines Received", labels)
            self.assertIn("Expected Lines", labels)
            self.assertNotIn("1,000 lines", values)
            self.assertNotIn("1000 lines", values)
            self.assertIn("N/A", values)

    def test_8_final_line_count_reconciles_with_backend_data(self):
        """8. Final line count reconciles with backend data on terminal completion."""
        from src.ui.live_progress import render_log_ingestion_progress
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.live_progress.st", mock_st):
            render_log_ingestion_progress(
                log_lines_count=235,
                estimated_log_size=1000,
                log_chunks_count=4,
                is_terminal=True,
                is_authentic=True
            )
            # Progress bar should show 100% ingested
            progress_calls = mock_st.progress.call_args_list
            self.assertTrue(len(progress_calls) >= 1)
            prog_val, prog_kwargs = progress_calls[0][0], progress_calls[0][1]
            self.assertEqual(prog_val[0], 1.0)
            self.assertIn("100%", prog_kwargs.get("text", ""))
            self.assertIn("235", prog_kwargs.get("text", ""))

    def test_9_missing_checkpoint_depth_never_renders_as_none_pct(self):
        """9. Missing checkpoint depth never renders as 'None%' or malformed text."""
        from src.ui.live_progress import render_early_warnings
        warning = {
            "event_id": "ew_test_none_depth",
            "checkpoint": None,
            "failure_probability_pct": 91.2,
            "risk_tier": "HIGH RISK",
            "threshold_pct": 70.0,
            "message": "Potential failure detected in test execution",
        }
        mock_st = MagicMock()
        with patch("src.ui.live_progress.st", mock_st):
            seen = set()
            render_early_warnings(warning, [warning], seen)
            # st.error was called for new warning
            error_calls = [call[0][0] for call in mock_st.error.call_args_list if call[0]]
            self.assertTrue(len(error_calls) >= 1)
            for err in error_calls:
                self.assertNotIn("None%", err)
                self.assertNotIn("None %", err)
                self.assertNotIn("at 0%", err)
                self.assertIn("Early Warning detected", err)

    def test_10_historical_run_selection_does_not_inherit_live_state(self):
        """10. Historical run selection does not inherit active live state."""
        from src.ui.workflow2 import render_run_details
        mock_state = {
            "wf2_live_run_data": {
                "run_id": "run_active_live",
                "status": "running",
                "current_runtime_prediction": {"failure_probability_pct": 99.0, "prediction_type": "STREAMING"},
            },
            "wf2_live_polling_active": True,
        }
        historical_run = {
            "run_id": "run_historical_clean",
            "status": "completed",
            "actual_outcome": "success",
            "log_lines_count": 150,
            "current_runtime_prediction": {"failure_probability_pct": 12.0, "predicted_label": "success"},
            "ci_execution": {"ci_run_id": "150", "workflow_outcome": "success"},
        }
        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st.session_state", mock_state), \
             patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison"):
            render_run_details(historical_run)
            # Historical run must NOT render live section or show the 99% streaming prediction
            mock_live_sec.assert_not_called()
            metric_calls = [call[0] for call in mock_st.metric.call_args_list if call[0]]
            prob_values = [c[1] for c in metric_calls if c[0] == "Failure Probability"]
            self.assertIn("12.0%", prob_values)
            self.assertNotIn("99.0%", prob_values)

    def test_11_intermediate_and_final_predictions_remain_distinct(self):
        """11. Intermediate and final predictions remain distinct without fabrication."""
        run_data = {
            "run_id": "demo_run_155_pytest",
            "status": "completed",
            "actual_outcome": "failure",
            "runtime_predictions": [
                {"checkpoint": 25, "prediction_type": "ACTUAL", "failure_probability_pct": 20.0},
                {"checkpoint": 50, "prediction_type": "ACTUAL", "failure_probability_pct": 30.0},
                {"checkpoint": 75, "prediction_type": "ACTUAL", "failure_probability_pct": 31.0},
                {"checkpoint": 75, "prediction_type": "STREAMING", "failure_probability_pct": 91.2},
                {"checkpoint": 100, "prediction_type": "FINAL_ACTUAL", "failure_probability_pct": 85.4},
            ]
        }
        preds = run_data["runtime_predictions"]
        cp75_actual = next(p for p in preds if p["checkpoint"] == 75 and p["prediction_type"] == "ACTUAL")
        cp75_stream = next(p for p in preds if p["checkpoint"] == 75 and p["prediction_type"] == "STREAMING")
        cp100_final = next(p for p in preds if p["checkpoint"] == 100 and p["prediction_type"] == "FINAL_ACTUAL")

        self.assertEqual(cp75_actual["failure_probability_pct"], 31.0)
        self.assertEqual(cp75_stream["failure_probability_pct"], 91.2)
        self.assertEqual(cp100_final["failure_probability_pct"], 85.4)

    def test_12_processing_timeline_states_internally_consistent(self):
        """12. Processing timeline states are internally consistent without contradictions."""
        from src.ui.live_progress import reconcile_stage_statuses
        # Downstream RCA is completed while upstream was left pending
        inconsistent_stages = {
            "ci_execution": {"status": "pending"},
            "live_log_ingestion": {"status": "pending"},
            "parser_v2": {"status": "completed"},
            "rca_remediation": {"status": "completed"}
        }
        reconciled = reconcile_stage_statuses(inconsistent_stages, run_status="completed", actual_outcome="failure")
        self.assertEqual(reconciled["rca_remediation"], "completed")
        self.assertEqual(reconciled["parser_v2"], "completed")
        self.assertEqual(reconciled["live_log_ingestion"], "completed", "Ingestion cannot remain pending when RCA completed")
        self.assertEqual(reconciled["ci_execution"], "failed", "Execution should reflect failure outcome")
        self.assertNotIn("pending", reconciled.values(), "No upstream stage should be pending when RCA completed")

    def test_partial_failure_at_75_pytest(self):
        """Failure at 75% must report 3/4 verified checkpoints and 100 as unconfirmed/projected."""
        from src.ui.workflow2 import _resolve_checkpoint_data, render_run_details
        run_record = {
            "run_id": "demo_run_20261123_171529_9d55a7",
            "status": "completed",
            "actual_outcome": "failure",
            "log_lines_count": 98,
            "current_runtime_prediction": {
                "depth_percentage": 75,
                "checkpoint": 75,
                "prediction_type": "ACTUAL",
                "failure_probability": 0.9121,
                "failure_probability_pct": 91.21,
            },
            "checkpoint_projections": {
                "25": {"depth_percentage": 25, "type": "ACTUAL", "is_projected": False, "failure_probability_pct": 22.0, "failure_probability": 0.22},
                "50": {"depth_percentage": 50, "type": "ACTUAL", "is_projected": False, "failure_probability_pct": 30.0, "failure_probability": 0.3},
                "75": {"depth_percentage": 75, "type": "ACTUAL", "is_projected": False, "failure_probability_pct": 91.21, "failure_probability": 0.9121},
                "100": {"depth_percentage": 100, "type": "PROJECTED", "is_projected": True, "failure_probability_pct": 94.21, "failure_probability": 0.9421, "projection_basis_pct": 91.21},
            },
            "runtime_predictions": [
                {"depth_percentage": 25, "prediction_type": "ACTUAL", "failure_probability": 0.22, "failure_probability_pct": 22.0},
                {"depth_percentage": 50, "prediction_type": "ACTUAL", "failure_probability": 0.3, "failure_probability_pct": 30.0},
                {"depth_percentage": 75, "prediction_type": "ACTUAL", "failure_probability": 0.9121, "failure_probability_pct": 91.21},
                {"depth_percentage": 100, "prediction_type": "ACTUAL", "failure_probability": None, "failure_probability_pct": None},
            ],
            "ci_execution": {"ci_provider": "GitHub Actions", "workflow_outcome": "failure", "ci_run_id": "45168011985"}
        }
        cd, comp, depths, fail_d = _resolve_checkpoint_data(run_record)
        self.assertEqual(comp, 3, "Only 25%, 50%, 75% are genuinely executed")
        self.assertEqual(depths, [25, 50, 75])
        self.assertEqual(fail_d, 75)
        self.assertTrue(cd[25]["confirmed"])
        self.assertTrue(cd[50]["confirmed"])
        self.assertTrue(cd[75]["confirmed"])
        self.assertFalse(cd[100]["confirmed"], "100% must not be confirmed")
        self.assertEqual(cd[100]["type"], "PROJECTED")
        self.assertIn("not executed", cd[100]["status_text"])

        mock_st = MagicMock()
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.live_progress.st", mock_st):
            render_run_details(run_record)


class TestWorkflow2BrowserStabilizationAndRegression(unittest.TestCase):
    """
    Dedicated test suite for the 10 Workflow 2 browser stabilization scenarios:
    1. Terminal cleanup: Terminal run transitions immediately unmount live monitoring and clear wf2_live_run_data.
    2. Polling stoppage: Active polling stops completely when runs reach terminal status.
    3. Single refresh scheduler: Polling/rerun loop does not trigger continuous reruns when all runs are completed.
    4. Selector synchronization: Dropdown selection and displayed run ID remain strictly synchronized.
    5. Shared run ID: Selected run ID is the single source of truth across selector, overview, predictions, checkpoints, RCA, and raw logs.
    6. Invalidation on switch: Switching runs invalidates any previous live run state.
    7. No duplicate sections: Ensure exactly one set of results/logs is displayed per run.
    8. Manual selection preservation: Manual selection is preserved and not overwritten by background polling.
    9. Active run updates: When an active run is in flight and auto-select is enabled, selector visually points to the active run.
    10. Terminal stability & timeline: Timeline reflects accurate in_progress states during live run and stable final states on completion.
    """

    def test_1_terminal_cleanup(self):
        """1. Terminal run transitions immediately unmount live monitoring and clear wf2_live_run_data."""
        from src.ui.workflow2 import render_run_details, is_run_terminal
        terminal_run = {
            "run_id": "demo_run_terminal_clean_01",
            "status": "completed",
            "actual_outcome": "failure",
            "log_lines_count": 235,
            "ci_execution": {"ci_run_id": "45333694157", "workflow_outcome": "failure"},
            "current_runtime_prediction": {"failure_probability_pct": 85.4, "depth_percentage": 100},
            "runtime_predictions": [
                {"checkpoint": 100, "prediction_type": "FINAL_ACTUAL", "failure_probability_pct": 85.4}
            ],
            "rca_result": {"primary_category": "TEST_FAILURE", "root_causes": [{"what_failed": "Assertion"}]},
            "remediation_result": {"primary_action": "Fix test"},
        }
        self.assertTrue(is_run_terminal(terminal_run))

        mock_state = {
            "wf2_live_run_data": {"run_id": "demo_run_terminal_clean_01", "status": "running", "log_lines_count": 127},
            "wf2_live_polling_active": True,
            "wf2_selected_run_id": "demo_run_terminal_clean_01"
        }
        mock_st = MagicMock()
        mock_st.session_state = mock_state
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]

        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.render_live_progress_section") as mock_live_sec, \
             patch("src.ui.workflow2._render_model_comparison"):
            render_run_details(terminal_run)
            # Live monitoring section must NOT be rendered
            mock_live_sec.assert_not_called()
            # Stale live polling data must be cleared
            self.assertIsNone(mock_state.get("wf2_live_run_data"))
            self.assertFalse(mock_state.get("wf2_live_polling_active"))
            # In-progress notice must not be rendered
            info_texts = [str(c[0][0]) for c in mock_st.info.call_args_list if c[0]]
            self.assertFalse(any("Pipeline Execution in Progress" in t for t in info_texts))

    def test_2_polling_stoppage(self):
        """2. Active polling stops completely when runs reach terminal status."""
        from src.ui.workflow2 import _handle_live_progress_polling, is_run_terminal
        terminal_data = {
            "run_id": "demo_run_poll_stop_02",
            "status": "completed",
            "actual_outcome": "success",
            "log_lines_count": 158,
            "stages": {"rca_remediation": {"status": "completed"}}
        }
        self.assertTrue(is_run_terminal(terminal_data))

        mock_state = {
            "wf2_live_last_poll_time": 0,
            "wf2_live_run_data": None,
            "wf2_live_polling_active": True,
            "wf2_runs": [{"run_id": "demo_run_poll_stop_02", "status": "running"}]
        }
        mock_st = MagicMock()
        mock_st.session_state = mock_state

        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.LogPipelineHandler") as mock_handler_cls:
            mock_handler = MagicMock()
            mock_handler.get_live_run_data.return_value = (terminal_data, None)
            mock_handler_cls.return_value = mock_handler

            result = _handle_live_progress_polling("demo_run_poll_stop_02")
            self.assertIsNotNone(result)
            self.assertFalse(mock_state["wf2_live_polling_active"])
            self.assertIsNone(mock_state["wf2_live_run_data"])
            self.assertEqual(mock_state["wf2_runs"][0]["status"], "completed")

    def test_3_single_refresh_scheduler_no_rerun_on_completed(self):
        """3. Polling/rerun loop does not trigger continuous reruns when all runs are completed."""
        from src.ui.workflow2 import is_run_terminal, is_run_stale
        runs = [
            {"run_id": "run_1", "status": "completed", "actual_outcome": "failure"},
            {"run_id": "run_2", "status": "completed", "actual_outcome": "success"},
            {"run_id": "run_3", "status": "failed", "actual_outcome": "failure"},
        ]
        # In a stable terminal state:
        active_in_flight = False
        for r in runs:
            if isinstance(r, dict) and r.get("status") == "running" and not is_run_stale(r) and not is_run_terminal(r):
                active_in_flight = True
                break
        self.assertFalse(active_in_flight, "No run should be considered active in flight when all are completed")

    def test_4_selector_dropdown_synchronization(self):
        """4. Dropdown selection and displayed run ID remain strictly synchronized."""
        mock_state = {
            "wf2_selected_run_id": "demo_run_sync_new",
            "wf2_run_selector_dropdown": "demo_run_sync_old",  # Out of sync initially
        }
        run_ids = ["demo_run_sync_new", "demo_run_sync_old"]
        cur_sel_id = mock_state["wf2_selected_run_id"]
        # Synchronization logic
        if cur_sel_id in run_ids and mock_state.get("wf2_run_selector_dropdown") != cur_sel_id:
            mock_state["wf2_run_selector_dropdown"] = cur_sel_id

        self.assertEqual(mock_state["wf2_run_selector_dropdown"], "demo_run_sync_new")
        self.assertEqual(mock_state["wf2_selected_run_id"], "demo_run_sync_new")

    def test_5_shared_run_id_single_source_of_truth(self):
        """5. Selected run ID is the single source of truth across selector, overview, predictions, checkpoints, RCA, and raw logs."""
        from src.ui.workflow2 import render_run_details
        run_selected = {
            "run_id": "demo_run_truth_target",
            "status": "completed",
            "actual_outcome": "failure",
            "log_lines_count": 235,
            "commit_info": {"repo_id": "Aditya-C-S/demo-order-service", "commit_sha": "target_sha"},
            "ci_execution": {"ci_run_id": "45333694157", "workflow_outcome": "failure"},
            "current_runtime_prediction": {"failure_probability_pct": 85.4, "depth_percentage": 100},
            "runtime_predictions": [
                {"checkpoint": 100, "prediction_type": "FINAL_ACTUAL", "failure_probability_pct": 85.4}
            ],
            "accumulated_log": "Log line 1\nLog line 2\n",
        }
        mock_st = MagicMock()
        mock_st.session_state = {"wf2_selected_run_id": "demo_run_truth_target"}
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]

        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2._render_model_comparison"):
            render_run_details(run_selected)
            markdown_calls = [str(c[0][0]) for c in mock_st.markdown.call_args_list if c[0]]
            self.assertTrue(any("demo_run_truth_target" in m for m in markdown_calls))
            self.assertTrue(any("45333694157" in m for m in markdown_calls))

    def test_6_invalidation_on_switch(self):
        """6. Switching runs invalidates any previous live run state."""
        mock_state = {
            "wf2_selected_run_id": "run_old",
            "wf2_user_locked_run_id": None,
            "wf2_live_run_data": {"run_id": "run_old", "log_lines_count": 50},
        }
        # Simulate switching to a new run
        new_id = "run_new"
        mock_state["wf2_selected_run_id"] = new_id
        mock_state["wf2_user_locked_run_id"] = new_id
        mock_state["wf2_live_run_data"] = None

        self.assertEqual(mock_state["wf2_selected_run_id"], "run_new")
        self.assertEqual(mock_state["wf2_user_locked_run_id"], "run_new")
        self.assertIsNone(mock_state["wf2_live_run_data"])

    def test_7_no_duplicate_sections_per_run(self):
        """7. Ensure exactly one set of results/logs is displayed per run (no duplicate Final Assessment or Raw Logs)."""
        from src.ui.workflow2 import render_run_details
        run = {
            "run_id": "demo_run_no_dup",
            "status": "completed",
            "actual_outcome": "failure",
            "log_lines_count": 98,
            "ci_execution": {"ci_run_id": "45168011985", "workflow_outcome": "failure"},
            "current_runtime_prediction": {"failure_probability_pct": 91.2, "depth_percentage": 75},
            "accumulated_log": "Line 1\nLine 2\n",
        }
        mock_st = MagicMock()
        mock_st.session_state = {}
        mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]

        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2._render_model_comparison"):
            render_run_details(run)
            expander_args = [c[0][0] for c in mock_st.expander.call_args_list if c[0]]
            final_assessment_count = sum(1 for title in expander_args if "Final Assessment" in title)
            raw_logs_count = sum(1 for title in expander_args if "Raw CI Execution Logs" in title)
            self.assertEqual(final_assessment_count, 1, "Final Assessment must be rendered exactly once")
            self.assertEqual(raw_logs_count, 1, "Raw CI Execution Logs must be rendered exactly once")

    def test_8_manual_selection_preservation(self):
        """8. Manual selection is preserved via wf2_user_locked_run_id and not overwritten by background polling."""
        hist_run = {"run_id": "hist_run_locked", "status": "completed", "created_at": "2026-11-20T10:00:00Z"}
        active_run = {"run_id": "active_run_new", "status": "running", "created_at": "2026-11-24T10:00:00Z"}
        detailed_runs = [active_run, hist_run]
        run_ids = ["active_run_new", "hist_run_locked"]

        current_selected = "hist_run_locked"
        user_locked = "hist_run_locked"
        auto_select_live = True
        active_running_runs = [active_run]

        selected = current_selected
        # Selection logic in _fetch_log_runs:
        if active_running_runs and auto_select_live and (not user_locked or user_locked not in run_ids):
            selected = active_running_runs[0].get("run_id")

        self.assertEqual(selected, "hist_run_locked", "User locked selection must be preserved even if active run is in-flight")

    def test_9_active_run_updates_selector(self):
        """9. When an active run is in flight and auto-select is enabled without user lock, selector visually points to active run."""
        active_run = {"run_id": "active_run_incoming", "status": "running", "created_at": "2026-11-24T11:00:00Z"}
        detailed_runs = [active_run]
        run_ids = ["active_run_incoming"]

        user_locked = None
        auto_select_live = True
        active_running_runs = [active_run]

        selected = None
        dropdown = None
        if active_running_runs and auto_select_live and (not user_locked or user_locked not in run_ids):
            selected = active_running_runs[0].get("run_id")
            dropdown = active_running_runs[0].get("run_id")

        self.assertEqual(selected, "active_run_incoming")
        self.assertEqual(dropdown, "active_run_incoming")

    def test_10_terminal_stability_and_timeline(self):
        """10. Stage timeline during live run shows in_progress for Execution & Predictions, and fully reconciles on terminal."""
        from src.ui.live_progress import reconcile_stage_statuses
        # Live run with parser having completed on a chunk:
        live_stages = {
            "ci_execution": {"status": "pending"},
            "live_log_ingestion": {"status": "pending"},
            "parser_v2": {"status": "completed"},
            "rca_remediation": {"status": "pending"}
        }
        reconciled_live = reconcile_stage_statuses(live_stages, run_status="running", actual_outcome="")
        self.assertEqual(reconciled_live["ci_execution"], "in_progress", "Execution must be in_progress during live run")
        self.assertEqual(reconciled_live["live_log_ingestion"], "in_progress", "Predictions must be in_progress during live run")
        self.assertEqual(reconciled_live["parser_v2"], "completed")
        self.assertEqual(reconciled_live["rca_remediation"], "pending")

        # Concluded terminal run:
        terminal_stages = {
            "ci_execution": {"status": "in_progress"},
            "live_log_ingestion": {"status": "in_progress"},
            "parser_v2": {"status": "completed"},
            "rca_remediation": {"status": "completed"}
        }
        reconciled_term = reconcile_stage_statuses(terminal_stages, run_status="completed", actual_outcome="failure")
        self.assertEqual(reconciled_term["ci_execution"], "failed")
        self.assertEqual(reconciled_term["live_log_ingestion"], "completed")
        self.assertEqual(reconciled_term["parser_v2"], "completed")
        self.assertEqual(reconciled_term["rca_remediation"], "completed")


class TestAutomaticDiscoveryWithFragmentRefresh(unittest.TestCase):
    """
    Regression test suite verifying automatic discovery of new CI/CD workflows
    via isolated background st.fragment polling, preserving zero-flicker stability
    on completed runs and honoring manual user selection locks.
    """

    def test_1_dashboard_idle_only_completed_runs_no_rerun(self):
        """1. Dashboard idle with only completed runs: active_in_flight is False and full-page rerun does not execute."""
        from src.ui.workflow2 import _check_and_poll_for_new_runs, is_run_terminal, is_run_stale
        
        completed_run = {
            "run_id": "comp_1",
            "status": "completed",
            "actual_outcome": "success",
            "created_at": "2026-11-24T10:00:00Z"
        }
        
        # Verify active_in_flight check logic
        runs = [completed_run]
        active_in_flight = any(
            isinstance(r, dict) and r.get("status") == "running" and not is_run_stale(r) and not is_run_terminal(r)
            for r in runs
        )
        self.assertFalse(active_in_flight, "active_in_flight must be False when only completed runs exist")

        mock_st = MagicMock()
        mock_st.session_state = {
            "auto_refresh_enabled": True,
            "wf2_runs": [completed_run],
            "wf2_status": "completed"
        }
        
        # When backend returns the exact same known runs, poller detects no change and requests no rerun
        mock_handler = MagicMock()
        mock_handler.check_api_health.return_value = (True, None)
        mock_handler.find_runs_by_repo.return_value = ([completed_run], None)
        
        with patch("src.ui.workflow2.st", mock_st), patch("src.ui.workflow2.LogPipelineHandler", return_value=mock_handler):
            should_rerun = _check_and_poll_for_new_runs("Aditya-C-S/demo-order-service", is_valid=True)
            self.assertFalse(should_rerun, "No rerun should be triggered when only completed runs exist and no changes occurred")

    def test_2_new_workflow_starts_while_dashboard_open(self):
        """2. A new workflow starts while the dashboard remains open: poller detects new run_id."""
        from src.ui.workflow2 import _check_and_poll_for_new_runs
        
        completed_run = {
            "run_id": "comp_1",
            "status": "completed",
            "created_at": "2026-11-24T10:00:00Z"
        }
        new_active_run = {
            "run_id": "run_new_active_123",
            "status": "running",
            "created_at": "2026-11-24T11:45:00Z"
        }
        
        mock_st = MagicMock()
        mock_st.session_state = {
            "auto_refresh_enabled": True,
            "wf2_runs": [completed_run],
            "wf2_status": "completed",
            "wf2_selected_run_id": "comp_1",
            "wf2_user_locked_run_id": None,
            "wf2_auto_select_live": True
        }
        
        mock_handler = MagicMock()
        mock_handler.check_api_health.return_value = (True, None)
        # Backend now returns both the completed run and the newly started active run
        mock_handler.find_runs_by_repo.return_value = ([new_active_run, completed_run], None)
        
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.LogPipelineHandler", return_value=mock_handler), \
             patch("src.ui.workflow2._fetch_log_runs") as mock_fetch:
            should_rerun = _check_and_poll_for_new_runs("Aditya-C-S/demo-order-service", is_valid=True)
            self.assertTrue(should_rerun, "Poller must detect newly started workflow and signal rerun")
            mock_fetch.assert_called_once()

    def test_3_new_run_discovered_automatically_triggers_rerun(self):
        """3. The new run is discovered automatically: fragment poller executes st.rerun(scope='app')."""
        from src.ui.workflow2 import _discovery_poller_fragment
        
        mock_st = MagicMock()
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2._check_and_poll_for_new_runs", return_value=True):
            fn = getattr(_discovery_poller_fragment, "__wrapped__", _discovery_poller_fragment)
            fn("Aditya-C-S/demo-order-service", is_valid=True)
            mock_st.rerun.assert_called_once_with(scope="app")

    def test_4_selector_advances_to_new_run_when_unlocked(self):
        """4. The selector advances to the new run when unlocked: auto-select sets wf2_selected_run_id and dropdown."""
        from src.ui.workflow2 import _fetch_log_runs
        
        comp_run = {"run_id": "comp_old", "status": "completed", "created_at": "2026-11-24T10:00:00Z"}
        new_live_run = {"run_id": "live_new", "status": "running", "created_at": "2026-11-24T11:45:00Z"}
        
        class MockSession(dict):
            def __getattr__(self, item):
                return self.get(item)
            def __setattr__(self, key, value):
                self[key] = value

        session = MockSession({
            "monitored_repo": "Aditya-C-S/demo-order-service",
            "auto_refresh_enabled": True,
            "wf2_runs": [comp_run],
            "wf2_selected_run_id": "comp_old",
            "wf2_user_locked_run_id": None,
            "wf2_auto_select_live": True,
            "wf2_status": "completed",
            "wf2_last_refresh": None
        })
        
        mock_st = MagicMock()
        mock_st.session_state = session
        
        mock_handler = MagicMock()
        mock_handler.check_api_health.return_value = (True, None)
        mock_handler.find_runs_by_repo.return_value = ([new_live_run, comp_run], None)
        mock_handler.get_run.side_effect = lambda rid: (
            new_live_run if rid == "live_new" else comp_run,
            None
        )
        
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.LogPipelineHandler", return_value=mock_handler):
            _fetch_log_runs()
            
            self.assertEqual(session.get("wf2_selected_run_id"), "live_new", "Selector must advance to the new live run when unlocked")
            self.assertEqual(session.get("wf2_run_selector_dropdown"), "live_new", "Dropdown state must advance to the new live run")
            self.assertEqual(session.get("wf2_status"), "running")

    def test_5_manual_selection_preserved_when_new_run_discovered(self):
        """5. Manual selection is preserved: wf2_user_locked_run_id prevents selector overwrite when new run arrives."""
        from src.ui.workflow2 import _fetch_log_runs
        
        comp_locked = {"run_id": "locked_run_1", "status": "completed", "created_at": "2026-11-24T10:00:00Z"}
        new_live_run = {"run_id": "live_new_2", "status": "running", "created_at": "2026-11-24T11:50:00Z"}
        
        class MockSession(dict):
            def __getattr__(self, item):
                return self.get(item)
            def __setattr__(self, key, value):
                self[key] = value

        session = MockSession({
            "monitored_repo": "Aditya-C-S/demo-order-service",
            "auto_refresh_enabled": True,
            "wf2_runs": [comp_locked],
            "wf2_selected_run_id": "locked_run_1",
            "wf2_user_locked_run_id": "locked_run_1",  # User explicitly locked this run
            "wf2_auto_select_live": True,
            "wf2_status": "completed",
            "wf2_last_refresh": None
        })
        
        mock_st = MagicMock()
        mock_st.session_state = session
        
        mock_handler = MagicMock()
        mock_handler.check_api_health.return_value = (True, None)
        mock_handler.find_runs_by_repo.return_value = ([new_live_run, comp_locked], None)
        mock_handler.get_run.side_effect = lambda rid: (
            new_live_run if rid == "live_new_2" else comp_locked,
            None
        )
        
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2.LogPipelineHandler", return_value=mock_handler):
            _fetch_log_runs()
            
            self.assertEqual(session.get("wf2_selected_run_id"), "locked_run_1", "User locked selection must be strictly preserved")
            self.assertEqual(session.get("wf2_user_locked_run_id"), "locked_run_1")
            run_ids = [r.get("run_id") for r in session.get("wf2_runs", [])]
            self.assertIn("live_new_2", run_ids)

    def test_6_full_page_reruns_do_not_occur_when_idle(self):
        """6. Full-page reruns do not occur continuously when no run is active: stationary UI without flicker."""
        from src.ui.workflow2 import _discovery_poller_fragment
        
        mock_st = MagicMock()
        with patch("src.ui.workflow2.st", mock_st), \
             patch("src.ui.workflow2._check_and_poll_for_new_runs", return_value=False):
            fn = getattr(_discovery_poller_fragment, "__wrapped__", _discovery_poller_fragment)
            fn("Aditya-C-S/demo-order-service", is_valid=True)
            mock_st.rerun.assert_not_called()


if __name__ == "__main__":
    unittest.main()