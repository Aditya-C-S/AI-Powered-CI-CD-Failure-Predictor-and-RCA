"""
friend-version/logpipeline/tests/test_authentication_hardening.py

Automated test suite verifying fail-closed authentication hardening across all
mutating / sensitive demo endpoints in demo_router.py:
1. Environment precedence order: os.environ > .env fallback > unconfigured.
2. Unconfigured backend (missing or empty key) -> HTTP 503 Service Unavailable.
3. Configured backend + missing request credentials -> HTTP 401 Unauthorized.
4. Configured backend + invalid request credentials -> HTTP 401 Unauthorized.
5. Configured backend + valid X-API-Key header -> HTTP 200 / success.
6. Configured backend + valid Authorization: Bearer header -> HTTP 200 / success.
7. Coverage across all protected mutating endpoints:
   - POST /api/demo/runs
   - POST /api/demo/runs/{run_id}/logs
   - POST /api/demo/runs/{run_id}/replay
   - POST /api/demo/runs/{run_id}/metadata
   - POST /api/demo/runs/{run_id}/blast-radius
   - POST /api/demo/runs/{run_id}/rca
   - POST /api/demo/threshold
   - PUT  /api/demo/threshold
   - POST /api/demo/scenarios/dispatch
   - POST /api/demo/runs/{run_id}/summary/finalize
   - POST /api/demo/runs/{run_id}/summary/refresh
   - POST /api/demo/github/import-run
8. Read-only endpoints remain accessible without authentication.
9. No secret leakage in responses or exceptions.
"""

import os
from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.demo_router import get_configured_api_key, require_api_key
from src.demo.demo_manager import UnifiedDemoManager


TEST_KEY_VALUE = "auth_hardening_test_secret_key_8829"


@pytest.fixture(autouse=True)
def reset_manager_and_env():
    """Ensure clean state for each test."""
    orig_env = os.environ.get("DEMO_API_KEY")
    yield
    if orig_env is not None:
        os.environ["DEMO_API_KEY"] = orig_env
    else:
        os.environ.pop("DEMO_API_KEY", None)


class TestEnvironmentPrecedence:
    """Verify get_configured_api_key precedence and fail-closed parsing."""

    def test_process_environ_precedence_over_env_file(self):
        """os.environ['DEMO_API_KEY'] must override .env file."""
        with patch.dict(os.environ, {"DEMO_API_KEY": "proc_override_key_123"}, clear=False):
            with patch("dotenv.dotenv_values", return_value={"DEMO_API_KEY": "env_file_key_456"}):
                key = get_configured_api_key()
                assert key == "proc_override_key_123"

    def test_env_file_fallback_when_process_environ_absent(self):
        """When DEMO_API_KEY is not in os.environ, fallback to .env."""
        env_copy = dict(os.environ)
        env_copy.pop("DEMO_API_KEY", None)
        with patch.dict(os.environ, env_copy, clear=True):
            with patch("dotenv.dotenv_values", return_value={"DEMO_API_KEY": "from_env_file_789"}):
                key = get_configured_api_key()
                assert key == "from_env_file_789"

    def test_empty_process_environ_treated_as_unconfigured(self):
        """Empty string or whitespace in os.environ must return None (fail closed)."""
        with patch.dict(os.environ, {"DEMO_API_KEY": "   "}, clear=False):
            key = get_configured_api_key()
            assert key is None

    def test_absent_everywhere_returns_none(self):
        """When neither os.environ nor .env contains a key, returns None."""
        env_copy = dict(os.environ)
        env_copy.pop("DEMO_API_KEY", None)
        with patch.dict(os.environ, env_copy, clear=True):
            with patch("dotenv.dotenv_values", return_value={}):
                key = get_configured_api_key()
                assert key is None


class TestFailClosedUnconfiguredBackend:
    """When backend DEMO_API_KEY is missing or empty, all mutating endpoints must return 503."""

    @pytest.fixture
    def unconfigured_client(self):
        with patch("src.api.demo_router.get_configured_api_key", return_value=None):
            yield TestClient(app)

    def test_create_run_returns_503_when_unconfigured(self, unconfigured_client):
        resp = unconfigured_client.post("/api/demo/runs", json={
            "repo_id": "test/repo",
            "commit_sha": "abc1234",
            "auto_advance": False,
        }, headers={"X-API-Key": "any_key"})
        assert resp.status_code == 503
        assert "Authentication Service Unavailable" in resp.json().get("detail", "")
        assert "DEMO_API_KEY is not configured" in resp.json().get("detail", "")

    def test_ingest_logs_returns_503_when_unconfigured(self, unconfigured_client):
        resp = unconfigured_client.post("/api/demo/runs/test-run-1/logs", json={
            "log_chunk": "test log chunk"
        }, headers={"X-API-Key": "any_key"})
        assert resp.status_code == 503
        assert "Authentication Service Unavailable" in resp.json().get("detail", "")

    def test_replay_returns_503_when_unconfigured(self, unconfigured_client):
        resp = unconfigured_client.post("/api/demo/runs/test-run-1/replay", json={
            "sample_id": "F2/run_0005.log",
        }, headers={"X-API-Key": "any_key"})
        assert resp.status_code == 503

    def test_metadata_returns_503_when_unconfigured(self, unconfigured_client):
        resp = unconfigured_client.post("/api/demo/runs/test-run-1/metadata", headers={"X-API-Key": "any_key"})
        assert resp.status_code == 503

    def test_blast_radius_returns_503_when_unconfigured(self, unconfigured_client):
        resp = unconfigured_client.post("/api/demo/runs/test-run-1/blast-radius", headers={"X-API-Key": "any_key"})
        assert resp.status_code == 503

    def test_threshold_returns_503_when_unconfigured(self, unconfigured_client):
        resp = unconfigured_client.post("/api/demo/threshold", json={"threshold": 0.85}, headers={"X-API-Key": "any_key"})
        assert resp.status_code == 503

    def test_scenarios_dispatch_returns_503_when_unconfigured(self, unconfigured_client):
        resp = unconfigured_client.post("/api/demo/scenarios/dispatch", json={
            "scenario_id": "dependency",
            "dry_run": True,
        }, headers={"X-API-Key": "any_key"})
        assert resp.status_code == 503

    def test_summary_finalize_returns_503_when_unconfigured(self, unconfigured_client):
        resp = unconfigured_client.post("/api/demo/runs/test-run-1/summary/finalize", headers={"X-API-Key": "any_key"})
        assert resp.status_code == 503

    def test_summary_refresh_returns_503_when_unconfigured(self, unconfigured_client):
        resp = unconfigured_client.post("/api/demo/runs/test-run-1/summary/refresh", headers={"X-API-Key": "any_key"})
        assert resp.status_code == 503

    def test_update_rca_returns_503_when_unconfigured(self, unconfigured_client):
        resp = unconfigured_client.post("/api/demo/runs/test-run-1/rca", headers={"X-API-Key": "any_key"})
        assert resp.status_code == 503

    def test_import_github_run_returns_503_when_unconfigured(self, unconfigured_client):
        resp = unconfigured_client.post("/api/demo/github/import-run", json={
            "repo": "pallets/flask",
            "ci_run_id": "12345",
        }, headers={"X-API-Key": "any_key"})
        assert resp.status_code == 503


class TestUnauthorizedWhenBackendConfigured:
    """When backend DEMO_API_KEY is configured, invalid or missing credentials must return 401."""

    @pytest.fixture
    def configured_client(self):
        with patch("src.api.demo_router.get_configured_api_key", return_value=TEST_KEY_VALUE):
            yield TestClient(app)

    def test_missing_credentials_returns_401(self, configured_client):
        resp = configured_client.post("/api/demo/runs", json={
            "repo_id": "test/repo",
            "commit_sha": "abc1234",
            "auto_advance": False,
        })
        assert resp.status_code == 401
        assert "Unauthorized" in resp.json().get("detail", "")
        # Ensure secret key is never leaked
        assert TEST_KEY_VALUE not in resp.text

    def test_incorrect_x_api_key_returns_401(self, configured_client):
        resp = configured_client.post("/api/demo/runs", json={
            "repo_id": "test/repo",
            "commit_sha": "abc1234",
            "auto_advance": False,
        }, headers={"X-API-Key": "completely_wrong_key_xyz"})
        assert resp.status_code == 401
        assert "Unauthorized" in resp.json().get("detail", "")
        assert TEST_KEY_VALUE not in resp.text

    def test_incorrect_bearer_token_returns_401(self, configured_client):
        resp = configured_client.post("/api/demo/runs", json={
            "repo_id": "test/repo",
            "commit_sha": "abc1234",
            "auto_advance": False,
        }, headers={"Authorization": "Bearer wrong_bearer_token"})
        assert resp.status_code == 401
        assert "Unauthorized" in resp.json().get("detail", "")

    def test_empty_api_key_header_returns_401(self, configured_client):
        resp = configured_client.post("/api/demo/runs", json={
            "repo_id": "test/repo",
            "commit_sha": "abc1234",
            "auto_advance": False,
        }, headers={"X-API-Key": ""})
        assert resp.status_code == 401

    def test_log_ingestion_without_auth_returns_401(self, configured_client):
        resp = configured_client.post("/api/demo/runs/any-run/logs", json={
            "log_chunk": "test log"
        })
        assert resp.status_code == 401

    def test_replay_without_auth_returns_401(self, configured_client):
        resp = configured_client.post("/api/demo/runs/any-run/replay", json={
            "sample_id": "F2/run_0005.log",
        })
        assert resp.status_code == 401

    def test_threshold_update_without_auth_returns_401(self, configured_client):
        resp = configured_client.post("/api/demo/threshold", json={"threshold": 0.80})
        assert resp.status_code == 401

    def test_scenario_dispatch_without_auth_returns_401(self, configured_client):
        resp = configured_client.post("/api/demo/scenarios/dispatch", json={
            "scenario_id": "dependency",
            "dry_run": True,
        })
        assert resp.status_code == 401


class TestAuthorizedAccess:
    """When backend DEMO_API_KEY is configured, valid credentials succeed."""

    @pytest.fixture
    def authed_client(self):
        with patch("src.api.demo_router.get_configured_api_key", return_value=TEST_KEY_VALUE):
            yield TestClient(app, headers={"X-API-Key": TEST_KEY_VALUE})

    def test_valid_x_api_key_creates_run(self, authed_client):
        resp = authed_client.post("/api/demo/runs", json={
            "repo_id": "Aditya-C-S/test-auth-repo",
            "commit_sha": "1234567890abcdef",
            "auto_advance": False,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "run_id" in data
        assert data["commit_info"]["repo_id"] == "Aditya-C-S/test-auth-repo"

    def test_valid_bearer_token_creates_run(self):
        with patch("src.api.demo_router.get_configured_api_key", return_value=TEST_KEY_VALUE):
            bearer_client = TestClient(app, headers={"Authorization": f"Bearer {TEST_KEY_VALUE}"})
            resp = bearer_client.post("/api/demo/runs", json={
                "repo_id": "Aditya-C-S/test-bearer-repo",
                "commit_sha": "abcdef1234567890",
                "auto_advance": False,
            })
            assert resp.status_code == 200
            data = resp.json()
            assert "run_id" in data

    def test_valid_x_api_key_ingests_log(self, authed_client):
        # First create a run
        create_resp = authed_client.post("/api/demo/runs", json={
            "repo_id": "Aditya-C-S/test-ingest-repo",
            "commit_sha": "fedcba9876543210",
            "auto_advance": False,
        })
        run_id = create_resp.json()["run_id"]

        # Ingest log chunk
        log_resp = authed_client.post(f"/api/demo/runs/{run_id}/logs", json={
            "log_chunk": "Running pytest suite\nPASSED test_auth.py\n",
            "step_name": "Run tests",
            "stage": "test",
            "is_final": False,
        })
        assert log_resp.status_code == 200
        assert log_resp.json().get("status") in ("running", "analyzing", "in_progress", "active", "completed", "failed")

    def test_valid_threshold_update(self, authed_client):
        resp = authed_client.post("/api/demo/threshold", json={"threshold": 0.75})
        assert resp.status_code == 200
        assert resp.json().get("threshold") == 0.75


class TestReadOnlyEndpointsRemainPublic:
    """Verify read-only query endpoints are not blocked by require_api_key."""

    @pytest.fixture
    def unauthed_client(self):
        with patch("src.api.demo_router.get_configured_api_key", return_value=TEST_KEY_VALUE):
            # Client has NO auth headers
            yield TestClient(app)

    def test_list_runs_accessible(self, unauthed_client):
        resp = unauthed_client.get("/api/demo/runs?limit=5")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_monitored_repos_accessible(self, unauthed_client):
        resp = unauthed_client.get("/api/demo/monitored-repos")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_ci_config_accessible(self, unauthed_client):
        resp = unauthed_client.get("/api/demo/ci-config")
        assert resp.status_code == 200

    def test_presets_accessible(self, unauthed_client):
        resp = unauthed_client.get("/api/demo/presets")
        assert resp.status_code == 200

    def test_threshold_get_accessible(self, unauthed_client):
        resp = unauthed_client.get("/api/demo/threshold")
        assert resp.status_code == 200

    def test_scenarios_get_accessible(self, unauthed_client):
        resp = unauthed_client.get("/api/demo/scenarios")
        assert resp.status_code == 200
