"""
GitHub Client: Queries authentic GitHub Actions check runs and workflow outcomes.
Provides ground-truth verification comparing pre-merge failure prediction vs actual CI outcome.
"""

import json
import logging
import os
import subprocess
import urllib.request
import urllib.error
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

# In-memory cache to avoid redundant API queries during Streamlit reruns
_CI_STATUS_CACHE: Dict[str, Dict[str, Any]] = {}


def get_commit_ci_status(
    repo_id: str,
    commit_sha: str,
    github_token: Optional[str] = None
) -> Dict[str, Any]:
    """
    Retrieve authentic CI execution outcome for a commit from GitHub Actions.
    
    Args:
        repo_id: GitHub repository "owner/repo"
        commit_sha: Full or abbreviated commit SHA
        github_token: Optional personal access token for higher rate limits
        
    Returns:
        Dict with keys:
            - available (bool): Whether ground truth was found
            - outcome (str): SUCCESS, FAILURE, CANCELLED, IN_PROGRESS, or UNAVAILABLE
            - total_checks (int): Number of check runs
            - successful_checks (int): Count of passed runs
            - failed_checks (int): Count of failed runs
            - check_runs (list): Detailed list of check runs with URLs
            - workflow_runs (list): Top-level workflow runs
            - source (str): Method used to query status
            - note (str): Contextual explanation
    """
    cache_key = f"{repo_id}@{commit_sha}"
    if cache_key in _CI_STATUS_CACHE:
        return _CI_STATUS_CACHE[cache_key]

    token = github_token or os.environ.get("GITHUB_TOKEN")

    # 1. First try `gh` CLI if installed (robust against rate limits if authenticated)
    try:
        cmd = [
            "gh", "api",
            f"repos/{repo_id}/commits/{commit_sha}/check-runs",
            "--jq",
            "{total_count: .total_count, check_runs: [.check_runs[] | {name: .name, status: .status, conclusion: .conclusion, html_url: .html_url}]}"
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if res.returncode == 0 and res.stdout.strip():
            data = json.loads(res.stdout.strip())
            check_runs = data.get("check_runs", [])
            total = data.get("total_count", len(check_runs))
            
            if total > 0:
                conclusions = [c.get("conclusion") for c in check_runs if c.get("conclusion")]
                has_failure = any(c in ["failure", "timed_out", "action_required"] for c in conclusions)
                has_cancelled = any(c == "cancelled" for c in conclusions)
                all_success = all(c in ["success", "neutral", "skipped"] for c in conclusions) and len(conclusions) > 0
                
                if has_failure:
                    outcome = "FAILURE"
                elif has_cancelled:
                    outcome = "CANCELLED"
                elif all_success:
                    outcome = "SUCCESS"
                else:
                    outcome = "IN_PROGRESS"
                
                # Fetch top-level workflow runs for direct links
                wf_runs = []
                try:
                    wf_cmd = [
                        "gh", "run", "list",
                        "--repo", repo_id,
                        "--commit", commit_sha,
                        "--json", "name,conclusion,status,url"
                    ]
                    wf_res = subprocess.run(wf_cmd, capture_output=True, text=True, timeout=10)
                    if wf_res.returncode == 0 and wf_res.stdout.strip():
                        wf_runs = json.loads(wf_res.stdout)
                except Exception:
                    pass
                
                result = {
                    "available": True,
                    "outcome": outcome,
                    "total_checks": total,
                    "successful_checks": sum(1 for c in conclusions if c in ["success", "neutral"]),
                    "failed_checks": sum(1 for c in conclusions if c in ["failure", "timed_out", "action_required"]),
                    "check_runs": check_runs,
                    "workflow_runs": wf_runs,
                    "source": "GitHub Actions API via gh CLI",
                    "note": f"Retrieved {total} authentic GitHub check runs for {commit_sha[:7]}."
                }
                _CI_STATUS_CACHE[cache_key] = result
                return result
    except Exception as e:
        logger.debug(f"gh CLI check failed: {e}")

    # 2. Fallback to HTTPS REST API via urllib
    try:
        url = f"https://api.github.com/repos/{repo_id}/commits/{commit_sha}/check-runs"
        req = urllib.request.Request(url)
        req.add_header("User-Agent", "CI-Failure-Predictor-Dashboard")
        req.add_header("Accept", "application/vnd.github.v3+json")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        
        with urllib.request.urlopen(req, timeout=10) as response:
            if response.status == 200:
                data = json.loads(response.read().decode('utf-8'))
                check_runs = [
                    {
                        "name": r.get("name"),
                        "status": r.get("status"),
                        "conclusion": r.get("conclusion"),
                        "html_url": r.get("html_url"),
                    }
                    for r in data.get("check_runs", [])
                ]
                total = data.get("total_count", len(check_runs))
                if total > 0:
                    conclusions = [c.get("conclusion") for c in check_runs if c.get("conclusion")]
                    has_failure = any(c in ["failure", "timed_out", "action_required"] for c in conclusions)
                    has_cancelled = any(c == "cancelled" for c in conclusions)
                    all_success = all(c in ["success", "neutral", "skipped"] for c in conclusions) and len(conclusions) > 0
                    
                    if has_failure:
                        outcome = "FAILURE"
                    elif has_cancelled:
                        outcome = "CANCELLED"
                    elif all_success:
                        outcome = "SUCCESS"
                    else:
                        outcome = "IN_PROGRESS"

                    result = {
                        "available": True,
                        "outcome": outcome,
                        "total_checks": total,
                        "successful_checks": sum(1 for c in conclusions if c in ["success", "neutral"]),
                        "failed_checks": sum(1 for c in conclusions if c in ["failure", "timed_out"]),
                        "check_runs": check_runs,
                        "workflow_runs": [],
                        "source": "GitHub REST API",
                        "note": f"Retrieved {total} authentic GitHub check runs for {commit_sha[:7]}."
                    }
                    _CI_STATUS_CACHE[cache_key] = result
                    return result
    except Exception as e:
        logger.debug(f"REST API check failed: {e}")

    # 3. Fallback when unavailable
    fallback = {
        "available": False,
        "outcome": "UNAVAILABLE",
        "total_checks": 0,
        "successful_checks": 0,
        "failed_checks": 0,
        "check_runs": [],
        "workflow_runs": [],
        "source": "None",
        "note": "Ground truth unavailable (repository check runs not accessible or offline)"
    }
    return fallback
