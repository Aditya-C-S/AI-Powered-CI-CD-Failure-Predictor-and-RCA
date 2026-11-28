"""
tests/test_graph_impact_score.py

Unit and integration tests for Graph Impact Analysis & Blast Radius Scoring Engine.
Tests:
1. Logarithmic mathematical scoring formula, ceiling clamping, and component boundaries.
2. Impact level classifications (LOW, MODERATE, HIGH).
3. Zero code impact for documentation-only changes.
4. Non-saturation of isolated changes with few callers.
5. Discrimination: Core changes (189 callers) score higher than target changes (57 callers).
6. Multi-hop AST containment (File)-[:CONTAINS*1..2]->(child) including class methods.
7. Separation of internal callers vs external callers, and production vs test callers.
8. Deterministic idempotency and caching in Neo4jGraphRetriever.
9. Live Neo4j AST graph extraction across all 4 authentic commits.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

# Ensure dashboard src is on sys.path
_dashboard_root = Path(__file__).resolve().parent.parent
if str(_dashboard_root) not in sys.path:
    sys.path.insert(0, str(_dashboard_root))

from src.backend.graph_impact_calculator import (
    compute_graph_impact_score,
    calculate_graph_impact_from_neo4j,
    ImpactLevel,
    ImpactMetricsBreakdown,
    ScoreComponentPoints,
    GraphImpactResult,
)
from src.backend.neo4j_graph_retriever import Neo4jGraphRetriever


class TestImpactFormulaAndComponents:
    """Tests mathematical scoring formula, logarithmic scaling, and boundaries."""

    def test_zero_code_files_returns_zero_score(self):
        score, components, level = compute_graph_impact_score(
            n_code_files=0,
            total_repo_files=100,
            n_external_prod_callers=0,
            n_external_test_callers=0,
            max_depth=0,
            n_transitive_callers=0,
            n_high_fanin=0,
            max_fanin=0,
        )
        assert score == 0.0
        assert level == ImpactLevel.LOW.value
        assert components.scope_points == 0.0
        assert components.prod_caller_points == 0.0
        assert components.test_exposure_points == 0.0
        assert components.depth_points == 0.0
        assert components.centrality_points == 0.0

    def test_single_leaf_file_change(self):
        # 1 code file changed in 100-file repo, 0 callers, depth 0
        score, components, level = compute_graph_impact_score(
            n_code_files=1,
            total_repo_files=100,
            n_external_prod_callers=0,
            n_external_test_callers=0,
            max_depth=0,
            n_transitive_callers=0,
            n_high_fanin=0,
            max_fanin=0,
        )
        # Scope: 4.0*ln(2)=2.77 + (1/100)*40=0.4 -> 3.2
        assert score == pytest.approx(3.2, abs=0.1)
        assert level == ImpactLevel.LOW.value
        assert score < 25.0

    def test_isolated_change_with_few_callers_not_saturated(self):
        # 1 code file, 3 prod callers, 0 test callers, depth 2 (2 transitive), 0 hubs
        score, components, level = compute_graph_impact_score(
            n_code_files=1,
            total_repo_files=91,
            n_external_prod_callers=3,
            n_external_test_callers=0,
            max_depth=2,
            n_transitive_callers=2,
            n_high_fanin=0,
            max_fanin=0,
        )
        # Scope: 3.2
        # Prod callers: 6.0 * ln(4) = 8.3
        # Test exposure: 0.0
        # Depth: 10.0 + 1.5 * ln(3) = 11.6
        # Centrality: 0.0
        # Total: 3.2 + 8.3 + 0 + 11.6 + 0 = 23.1 -> LOW IMPACT (< 25.0)
        assert score == pytest.approx(23.1, abs=0.2)
        assert level == ImpactLevel.LOW.value
        assert score < 25.0

    def test_logarithmic_scaling_discriminates_high_callers(self):
        # Commit A: 57 external callers (16 prod, 41 test), 8 hubs (max fanin 61)
        score_a, comp_a, _ = compute_graph_impact_score(
            n_code_files=3,
            total_repo_files=91,
            n_external_prod_callers=16,
            n_external_test_callers=41,
            max_depth=2,
            n_transitive_callers=15,
            n_high_fanin=8,
            max_fanin=61,
        )

        # Commit B: 189 external callers (20 prod, 169 test), 14 hubs (max fanin 83)
        score_b, comp_b, _ = compute_graph_impact_score(
            n_code_files=2,
            total_repo_files=91,
            n_external_prod_callers=20,
            n_external_test_callers=169,
            max_depth=2,
            n_transitive_callers=17,
            n_high_fanin=14,
            max_fanin=83,
        )

        # Commit B (Core Command class with 189 callers) must score higher than Commit A (57 callers)
        assert score_b > score_a
        assert score_a == pytest.approx(66.3, abs=0.5)
        assert score_b == pytest.approx(72.6, abs=0.5)

    def test_massive_metrics_capped_at_hundred(self):
        # Extreme numbers that exceed all component caps
        score, components, level = compute_graph_impact_score(
            n_code_files=50,
            total_repo_files=100,
            n_external_prod_callers=500,
            n_external_test_callers=500,
            max_depth=10,
            n_transitive_callers=200,
            n_high_fanin=50,
            max_fanin=200,
        )
        assert score == 100.0
        assert level == ImpactLevel.HIGH.value
        assert components.scope_points == 20.0
        assert components.prod_caller_points == 25.0
        assert components.test_exposure_points == 15.0
        assert components.depth_points == 15.0
        assert components.centrality_points == 25.0

    def test_deterministic_idempotency_of_formula(self):
        r1 = compute_graph_impact_score(3, 91, 16, 41, 2, 15, 8, 61)
        r2 = compute_graph_impact_score(3, 91, 16, 41, 2, 15, 8, 61)
        assert r1 == r2
        assert r1[0] == pytest.approx(66.3, abs=0.2)
        assert r1[2] == ImpactLevel.HIGH.value


class TestEdgeCasesAndDefensiveHandling:
    """Tests defensive fallbacks when inputs or connections are missing/invalid."""

    def test_empty_changed_files_returns_insufficient_evidence(self):
        res = calculate_graph_impact_from_neo4j(
            client=MagicMock(),
            repo_id="owner/repo",
            changed_files=[],
            suspicious_files=[],
        )
        assert res.score == 0.0
        assert res.status == "INSUFFICIENT_EVIDENCE"
        assert res.impact_level == ImpactLevel.LOW.value
        assert "No changed files provided" in res.evidence[0]

    def test_none_client_returns_insufficient_evidence(self):
        res = calculate_graph_impact_from_neo4j(
            client=None,
            repo_id="owner/repo",
            changed_files=["src/module.py"],
        )
        assert res.score is None
        assert res.status == "INSUFFICIENT_EVIDENCE"
        assert res.impact_level == ImpactLevel.UNKNOWN.value
        assert "Neo4j client is offline" in res.evidence[0]

    def test_query_exception_returns_error_result(self):
        mock_client = MagicMock()
        mock_client.session.side_effect = RuntimeError("Database connection timed out")

        res = calculate_graph_impact_from_neo4j(
            client=mock_client,
            repo_id="owner/repo",
            changed_files=["src/module.py"],
        )
        assert res.score is None
        assert res.status == "ERROR"
        assert res.impact_level == ImpactLevel.UNKNOWN.value
        assert "Failed to calculate graph impact" in res.evidence[0]

    def test_documentation_only_commit_returns_documentation_status(self):
        mock_session = MagicMock()
        # Mock session: total files = 91, but 0 matching code files
        mock_session.run.return_value.single.return_value = {"count": 91}
        mock_session.run.return_value.__iter__.return_value = []

        mock_client = MagicMock()
        mock_client.session.return_value.__enter__.return_value = mock_session

        res = calculate_graph_impact_from_neo4j(
            client=mock_client,
            repo_id="owner/repo",
            changed_files=["docs/guide.md", "README.md"],
        )
        assert res.status == "DOCUMENTATION_ONLY"
        assert res.score == 0.0
        assert res.impact_level == ImpactLevel.LOW.value
        assert res.metrics.changed_code_files_count == 0


class TestRetrieverCachingAndIntegration:
    """Tests Neo4jGraphRetriever caching, truncation awareness, and live graph querying."""

    def test_retriever_impact_caching(self):
        retriever = Neo4jGraphRetriever()
        
        dummy_res = GraphImpactResult(
            score=45.0,
            impact_level="MODERATE",
            status="CALCULATED",
            formula="test",
            metrics=ImpactMetricsBreakdown(),
            components=ScoreComponentPoints(),
        )

        with patch("src.backend.neo4j_graph_retriever.calculate_graph_impact_from_neo4j", return_value=dummy_res) as mock_calc:
            r1 = retriever.get_graph_impact_analysis("test/repo", ["file_b.py", "file_a.py"])
            r2 = retriever.get_graph_impact_analysis("test/repo", ["file_a.py", "file_b.py"])
            
            # Must return identical cached object
            assert r1 is r2
            assert r1.score == 45.0
            assert mock_calc.call_count == 1

    def test_live_neo4j_target_commit_fdb65f4(self):
        retriever = Neo4jGraphRetriever()
        if not retriever.client:
            pytest.skip("Neo4j database is not available locally")

        try:
            with retriever.client.session() as s:
                r = s.run("MATCH (f:File {repo_id: 'pallets/click'}) RETURN count(f) as count").single()
                if not r or r["count"] == 0:
                    pytest.skip("pallets/click graph data is not populated in Neo4j")
        except Exception as e:
            pytest.skip(f"Neo4j connection error: {e}")

        # Evaluate commit fdb65f4 changed files
        changed = [
            "src/click/testing.py",
            "tests/test_termui.py",
            "tests/test_testing.py",
            "CHANGES.md",
            "docs/testing.md"
        ]
        
        result = retriever.get_graph_impact_analysis("pallets/click", changed)
        
        assert result is not None
        assert result.status == "CALCULATED"
        assert result.score == pytest.approx(66.3, abs=0.5)
        assert result.impact_level == ImpactLevel.HIGH.value
        
        # Verify concrete entity counts with multi-hop containment
        assert result.metrics.changed_files_count == 5
        assert result.metrics.changed_code_files_count == 3
        assert result.metrics.total_changed_entities == 204  # Includes 47 nested class methods!
        assert result.metrics.changed_classes_count == 23
        assert result.metrics.changed_functions_count == 181
        
        # Verify caller separation
        assert result.metrics.unique_callers_count == 60
        assert result.metrics.external_callers_count == 57
        assert result.metrics.internal_callers_count == 3
        assert result.metrics.external_prod_callers_count == 16
        assert result.metrics.external_test_callers_count == 41
        assert result.metrics.external_dependent_files_count == 15
        assert result.metrics.max_dependency_depth == 2
        assert result.metrics.high_fanin_hubs_count == 8
        assert result.metrics.max_fanin == 61
        
        # Hub check (CliRunner should be present)
        hub_names = [h["name"] for h in result.high_fanin_hubs]
        assert "CliRunner" in hub_names

    def test_live_neo4j_core_class_commit_c4dd0cd(self):
        retriever = Neo4jGraphRetriever()
        if not retriever.client:
            pytest.skip("Neo4j database is not available locally")

        changed = ["src/click/core.py", "tests/test_commands.py", "CHANGES.md"]
        result = retriever.get_graph_impact_analysis("pallets/click", changed)
        
        assert result is not None
        assert result.status == "CALCULATED"
        assert result.score == pytest.approx(72.6, abs=0.5)
        assert result.impact_level == ImpactLevel.HIGH.value
        assert result.metrics.external_callers_count == 189
        assert result.metrics.external_dependent_files_count == 32
        assert result.metrics.high_fanin_hubs_count == 14
        # Verify core commit scores higher than CliRunner commit (72.6 > 66.3)
        assert result.score > 66.3

    def test_live_neo4j_doc_only_commit_2e2fcd5(self):
        retriever = Neo4jGraphRetriever()
        if not retriever.client:
            pytest.skip("Neo4j database is not available locally")

        changed = ["docs/contrib.md", "docs/faqs.md"]
        result = retriever.get_graph_impact_analysis("pallets/click", changed)
        
        assert result is not None
        assert result.status == "DOCUMENTATION_ONLY"
        assert result.score == 0.0
        assert result.impact_level == ImpactLevel.LOW.value
        assert result.metrics.changed_code_files_count == 0
        assert result.metrics.total_changed_entities == 0

    def test_live_neo4j_isolated_commit_94f17e2(self):
        retriever = Neo4jGraphRetriever()
        if not retriever.client:
            pytest.skip("Neo4j database is not available locally")

        changed = ["src/click/_winconsole.py"]
        result = retriever.get_graph_impact_analysis("pallets/click", changed)
        
        assert result is not None
        assert result.status == "CALCULATED"
        assert result.score == pytest.approx(23.1, abs=0.5)
        assert result.impact_level == ImpactLevel.LOW.value
        assert result.metrics.external_callers_count == 3
        assert result.metrics.external_test_callers_count == 0
