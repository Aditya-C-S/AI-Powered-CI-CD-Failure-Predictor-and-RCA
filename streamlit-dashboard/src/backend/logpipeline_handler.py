"""
Log Pipeline API Client Handler

Provides interface to query and retrieve run results from the Log Pipeline backend.
Handles run discovery, filtering, polling, and result transformation for dashboard display.
"""

import logging
import requests
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

logger = logging.getLogger(__name__)


class LogPipelineHandler:
    """Client for Log Pipeline API endpoints."""
    
    def __init__(self, base_url: Optional[str] = None):
        """
        Initialize Log Pipeline handler.
        
        Args:
            base_url: Base URL of Unified Backend API (default: BACKEND_API_URL, LOGPIPELINE_URL or http://127.0.0.1:8000)
        """
        if not base_url:
            import os
            base_url = os.environ.get("BACKEND_API_URL") or os.environ.get("LOGPIPELINE_URL") or "http://127.0.0.1:8000"
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        # Resolve API key: 1. os.environ, 2. local backend .env fallback
        import os
        api_key = (os.environ.get("DEMO_API_KEY") or os.environ.get("API_KEY") or "").strip()
        if not api_key:
            try:
                from pathlib import Path
                from dotenv import dotenv_values
                backend_env = Path(__file__).resolve().parent.parent.parent.parent / "logpipeline" / ".env"
                if backend_env.exists():
                    env_vals = dotenv_values(backend_env)
                    val = env_vals.get("DEMO_API_KEY")
                    if val and str(val).strip():
                        api_key = str(val).strip()
            except Exception:
                pass

        if api_key:
            self.session.headers["X-API-Key"] = api_key
        logger.info(f"LogPipelineHandler initialized with base_url={self.base_url}")
    
    def check_api_health(self) -> Tuple[bool, Optional[str]]:
        """
        Check if Log Pipeline API is available.
        
        Returns:
            Tuple of (is_healthy, error_message):
            - (True, None) if API is reachable
            - (False, error_msg) if API is unreachable
        """
        try:
            response = self.session.get(f"{self.base_url}/health", timeout=5)
            if response.status_code == 200:
                return True, None
            else:
                return False, f"API returned status {response.status_code}"
        except requests.ConnectionError:
            return False, f"Cannot connect to Log Pipeline API at {self.base_url}"
        except requests.Timeout:
            return False, f"Log Pipeline API timeout at {self.base_url}"
        except Exception as e:
            return False, f"Error checking API health: {str(e)}"
    
    def list_runs(
        self,
        limit: int = 50,
        repo_id: Optional[str] = None,
        commit_sha: Optional[str] = None,
    ) -> Tuple[Optional[List[Dict]], Optional[str]]:
        """
        List recent runs from Log Pipeline with optional server-side filtering.
        
        Args:
            limit: Maximum number of runs to retrieve (default: 50)
            repo_id: Optional repository identifier to filter by
            commit_sha: Optional commit SHA to filter by
        
        Returns:
            Tuple of (runs_list, error_message):
            - (runs_list, None) on success
            - (None, error_msg) on failure
        """
        try:
            params: Dict[str, Any] = {"limit": limit}
            if repo_id:
                params["repo"] = repo_id
            if commit_sha:
                params["commit"] = commit_sha

            response = self.session.get(
                f"{self.base_url}/api/demo/runs",
                params=params,
                timeout=10
            )
            
            if response.status_code == 200:
                runs = response.json()
                logger.info(f"Retrieved {len(runs)} runs from Log Pipeline")
                return runs, None
            else:
                error_msg = f"API returned status {response.status_code}"
                logger.error(f"Error listing runs: {error_msg}")
                return None, error_msg
        
        except requests.Timeout:
            error_msg = "List runs request timed out"
            logger.error(error_msg)
            return None, error_msg
        except Exception as e:
            error_msg = f"Error listing runs: {str(e)}"
            logger.error(error_msg)
            return None, error_msg
    
    def find_runs_by_commit(self, repo_id: str, commit_sha: str) -> Tuple[Optional[List[Dict]], Optional[str]]:
        """
        Find all runs matching the repository and commit SHA.
        
        Since the backend doesn't support direct filtering, this fetches all runs
        and filters client-side by repo_id and commit_sha.
        
        Args:
            repo_id: Repository identifier (owner/repo)
            commit_sha: Commit SHA (7+ characters)
        
        Returns:
            Tuple of (matching_runs, error_message):
            - (matching_runs, None) on success (may be empty list if no matches)
            - (None, error_msg) on failure
        """
        # Server-side filtered query first
        runs, error = self.list_runs(limit=100, repo_id=repo_id, commit_sha=commit_sha)
        
        # If server-side returned matches, return them; otherwise fallback to full scan filter
        if error:
            return None, error
        if runs:
            logger.info(f"Server-side filter matched {len(runs)} run(s) for {repo_id} @ {commit_sha}")
            return runs, None

        # Fallback to listing all runs and client-side filtering if needed
        runs, error = self.list_runs(limit=100)
        if error:
            return None, error
        
        # Filter runs by repo_id and commit_sha
        # Normalize commit_sha for comparison (handle both full and short SHA)
        matching_runs = [
            run for run in (runs or [])
            if isinstance(run, dict) and (
                (run.get("repo_id") or "") == repo_id and
                (
                    run.get("commit_sha") == commit_sha or
                    (run.get("commit_sha") or "").startswith(commit_sha)
                )
            )
        ]
        
        logger.info(
            f"Found {len(matching_runs)} run(s) for {repo_id} @ {commit_sha}"
        )
        return matching_runs, None

    def find_runs_by_repo(self, repo_id: str, limit: int = 50) -> Tuple[Optional[List[Dict]], Optional[str]]:
        """
        Find all runs matching repository without requiring a commit SHA.
        
        Args:
            repo_id: Repository identifier (owner/repo or short name)
            limit: Maximum runs to retrieve
            
        Returns:
            Tuple of (runs_list, error_message)
        """
        runs, error = self.list_runs(limit=limit, repo_id=repo_id)
        if error:
            return None, error
        if runs is not None and len(runs) > 0:
            return runs, None

        # Fallback to full scan and match
        all_runs, err = self.list_runs(limit=limit)
        if err:
            return None, err
        target = repo_id.strip().lower()
        matched = [
            r for r in (all_runs or [])
            if isinstance(r, dict) and (
                (r.get("repo_id") or "").strip().lower() == target
                or (r.get("repo_id") or "").strip().lower().endswith("/" + target)
                or target.endswith("/" + (r.get("repo_id") or "").strip().lower())
            )
        ]
        return matched, None

    def get_monitored_repos(self) -> Tuple[Optional[List[Dict]], Optional[str]]:
        """Retrieve monitored repositories list from backend."""
        try:
            resp = self.session.get(f"{self.base_url}/api/demo/monitored-repos", timeout=8)
            if resp.status_code == 200:
                return resp.json(), None
            return None, f"API returned status {resp.status_code}"
        except Exception as e:
            return None, str(e)

    def discover_github_runs(self, repo: str, limit: int = 10) -> Tuple[Optional[List[Dict]], Optional[str]]:
        """Query GitHub Actions API via backend to discover workflow runs for any public repository."""
        try:
            resp = self.session.get(
                f"{self.base_url}/api/demo/github/runs",
                params={"repo": repo, "limit": limit},
                timeout=12,
            )
            if resp.status_code == 200:
                return resp.json(), None
            return None, f"API returned status {resp.status_code}: {resp.text}"
        except Exception as e:
            return None, str(e)

    def import_github_run(self, repo: str, ci_run_id: str, runtime_model: str = "logistic_regression") -> Tuple[Optional[Dict], Optional[str]]:
        """Import an authentic public repository run via GitHub REST API fallback."""
        try:
            resp = self.session.post(
                f"{self.base_url}/api/demo/github/import-run",
                json={"repo": repo, "ci_run_id": str(ci_run_id), "runtime_model": runtime_model},
                timeout=20,
            )
            if resp.status_code in (200, 201):
                return resp.json(), None
            return None, f"API returned status {resp.status_code}: {resp.text}"
        except Exception as e:
            return None, str(e)
    
    def get_run(self, run_id: str) -> Tuple[Optional[Dict], Optional[str]]:
        """
        Retrieve complete run details by run_id.
        
        Args:
            run_id: Run identifier
        
        Returns:
            Tuple of (run_dict, error_message)
        """
        try:
            response = self.session.get(
                f"{self.base_url}/api/demo/runs/{run_id}",
                timeout=10
            )
            
            if response.status_code == 200:
                run_data = response.json()
                logger.info(f"Retrieved run {run_id}")
                return run_data, None
            elif response.status_code == 404:
                error_msg = f"Run {run_id} not found"
                logger.warning(error_msg)
                return None, error_msg
            else:
                error_msg = f"API returned status {response.status_code}"
                logger.error(f"Error getting run {run_id}: {error_msg}")
                return None, error_msg
        
        except requests.Timeout:
            error_msg = f"Request timed out retrieving run {run_id}"
            logger.error(error_msg)
            return None, error_msg
        except Exception as e:
            error_msg = f"Error retrieving run {run_id}: {str(e)}"
            logger.error(error_msg)
            return None, error_msg
    
    def get_run_rca(self, run_id: str) -> Tuple[Optional[Dict], Optional[str]]:
        """
        Retrieve Root Cause Analysis report for a run.
        
        Args:
            run_id: Run identifier
        
        Returns:
            Tuple of (rca_report, error_message)
        """
        try:
            response = self.session.get(
                f"{self.base_url}/api/rca/{run_id}",
                timeout=10
            )
            
            if response.status_code == 200:
                rca_data = response.json()
                logger.info(f"Retrieved RCA for run {run_id}")
                return rca_data, None
            elif response.status_code == 404:
                # RCA may not be available yet
                logger.debug(f"RCA not available for run {run_id}")
                return None, None
            else:
                error_msg = f"API returned status {response.status_code}"
                logger.error(f"Error getting RCA for {run_id}: {error_msg}")
                return None, error_msg
        
        except requests.Timeout:
            error_msg = f"Request timed out retrieving RCA for {run_id}"
            logger.error(error_msg)
            return None, error_msg
        except Exception as e:
            error_msg = f"Error retrieving RCA for {run_id}: {str(e)}"
            logger.error(error_msg)
            return None, error_msg
    
    def get_run_prediction_history(self, run_id: str) -> Tuple[Optional[List[Dict]], Optional[str]]:
        """
        Retrieve prediction history (checkpoint predictions) for a run.
        
        Args:
            run_id: Run identifier
        
        Returns:
            Tuple of (prediction_history, error_message)
        """
        try:
            response = self.session.get(
                f"{self.base_url}/api/prediction/history/{run_id}",
                timeout=10
            )
            
            if response.status_code == 200:
                history = response.json()
                logger.info(f"Retrieved {len(history)} prediction checkpoints for run {run_id}")
                return history, None
            elif response.status_code == 404:
                logger.debug(f"Prediction history not available for run {run_id}")
                return [], None
            else:
                error_msg = f"API returned status {response.status_code}"
                logger.error(f"Error getting prediction history for {run_id}: {error_msg}")
                return None, error_msg
        
        except requests.Timeout:
            error_msg = f"Request timed out retrieving prediction history for {run_id}"
            logger.error(error_msg)
            return None, error_msg
        except Exception as e:
            error_msg = f"Error retrieving prediction history for {run_id}: {str(e)}"
            logger.error(error_msg)
            return None, error_msg
    
    def get_run_summary(self, run_id: str) -> Tuple[Optional[Dict], Optional[str]]:
        """
        Retrieve post-execution summary for a run.
        
        Args:
            run_id: Run identifier
        
        Returns:
            Tuple of (summary, error_message)
        """
        try:
            response = self.session.get(
                f"{self.base_url}/api/demo/runs/{run_id}/summary",
                timeout=10
            )
            
            if response.status_code == 200:
                summary = response.json()
                logger.info(f"Retrieved summary for run {run_id}")
                return summary, None
            elif response.status_code == 404:
                logger.debug(f"Summary not available for run {run_id}")
                return None, None
            else:
                error_msg = f"API returned status {response.status_code}"
                logger.error(f"Error getting summary for {run_id}: {error_msg}")
                return None, error_msg
        
        except requests.Timeout:
            error_msg = f"Request timed out retrieving summary for {run_id}"
            logger.error(error_msg)
            return None, error_msg
        except Exception as e:
            error_msg = f"Error retrieving summary for {run_id}: {str(e)}"
            logger.error(error_msg)
            return None, error_msg
    
    def get_run_model_comparison(self, run_id: str, depth: Optional[int] = None) -> Tuple[Optional[Dict], Optional[str]]:
        """
        Retrieve model comparison results for a run.
        
        Compares BiLSTM, TF-IDF + SVM, and TF-IDF + Logistic Regression models
        on the same log evidence.
        
        Args:
            run_id: Run identifier
            depth: Optional pipeline depth percentage (25, 50, 75, 100)
        
        Returns:
            Tuple of (model_comparison, error_message)
        """
        try:
            params = {}
            if depth is not None:
                params["depth"] = depth
            
            response = self.session.get(
                f"{self.base_url}/api/demo/runs/{run_id}/model-comparison",
                params=params,
                timeout=10
            )
            
            if response.status_code == 200:
                comparison = response.json()
                logger.info(f"Retrieved model comparison for run {run_id}")
                return comparison, None
            elif response.status_code == 404:
                logger.debug(f"Model comparison not available for run {run_id}")
                return None, None
            else:
                error_msg = f"API returned status {response.status_code}"
                logger.error(f"Error getting model comparison for {run_id}: {error_msg}")
                return None, error_msg
        
        except requests.Timeout:
            error_msg = f"Request timed out retrieving model comparison for {run_id}"
            logger.error(error_msg)
            return None, error_msg
        except Exception as e:
            error_msg = f"Error retrieving model comparison for {run_id}: {str(e)}"
            logger.error(error_msg)
            return None, error_msg

    def get_live_run_data(self, run_id: str) -> Tuple[Optional[Dict], Optional[str]]:
        """
        Retrieve live run data for progress monitoring.
        
        Returns full run state including:
        - status, current_stage, stages
        - log_lines_count, accumulated_log, log_chunks_count
        - runtime_predictions[], current_runtime_prediction
        - early_warning, warning_history
        - parser_v2_result, rca_result, remediation_result
        - All other run fields
        
        Args:
            run_id: Run identifier
        
        Returns:
            Tuple of (run_data, error_message)
        """
        try:
            response = self.session.get(
                f"{self.base_url}/api/demo/runs/{run_id}",
                timeout=10
            )
            
            if response.status_code == 200:
                run_data = response.json()
                logger.debug(f"Retrieved live run data for {run_id}")
                return run_data, None
            elif response.status_code == 404:
                logger.debug(f"Run {run_id} not found")
                return None, "Run not found"
            else:
                error_msg = f"API returned status {response.status_code}"
                logger.error(f"Error getting live run data for {run_id}: {error_msg}")
                return None, error_msg
        
        except requests.Timeout:
            error_msg = f"Request timed out retrieving run {run_id}"
            logger.warning(error_msg)
            return None, error_msg
        except Exception as e:
            error_msg = f"Error retrieving live run data for {run_id}: {str(e)}"
            logger.error(error_msg)
            return None, error_msg
