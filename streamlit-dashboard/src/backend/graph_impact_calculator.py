"""
src/backend/graph_impact_calculator.py

Graph Impact Analysis & Blast Radius Scoring Engine for Workflow 1.
Calculates deterministic structural impact scores (0 - 100) and blast radius entity counts
from the Neo4j code knowledge graph.

Distinguishes:
- ML Failure Probability: Statistical likelihood of CI build failure (from LightGBM).
- Graph Blast Score: Graph-derived potential structural impact (0 - 100).
- Blast Radius: Actual affected subgraph entity counts (files, classes, functions, relationships).
- Centrality: Graph importance of individual entities (e.g. 1.0 for changed, 0.7 for connected).
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


class ImpactLevel(str, Enum):
    """Categorical classification of structural change blast radius."""
    LOW = "LOW"            # 0.0 - 24.9: Localized leaf changes, non-code changes, minimal caller exposure
    MODERATE = "MODERATE"  # 25.0 - 59.9: Multi-file or multi-caller refactor
    HIGH = "HIGH"          # 60.0 - 100.0: Core abstractions, high fan-in hubs, deep calling hierarchies
    UNKNOWN = "UNKNOWN"    # Insufficient graph evidence


@dataclass
class ImpactMetricsBreakdown:
    """Component metrics used in calculating the Graph Impact Score."""
    changed_files_count: int = 0
    changed_code_files_count: int = 0
    total_repo_files: int = 0
    changed_files_ratio: float = 0.0
    changed_classes_count: int = 0
    changed_functions_count: int = 0
    total_changed_entities: int = 0
    unique_callers_count: int = 0
    external_callers_count: int = 0
    internal_callers_count: int = 0
    external_prod_callers_count: int = 0
    external_test_callers_count: int = 0
    external_dependent_files_count: int = 0
    two_hop_callers_count: int = 0
    two_hop_dependent_files_count: int = 0
    max_dependency_depth: int = 0
    high_fanin_hubs_count: int = 0
    max_fanin: int = 0
    # Backwards-compatible aliases
    one_hop_callers_count: int = 0
    one_hop_dependent_files_count: int = 0
    affected_test_callers_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ScoreComponentPoints:
    """Points assigned to each category in the transparent composite formula."""
    scope_points: float = 0.0          # Max 20.0 pts (code files & repo ratio; 0 for non-code)
    prod_caller_points: float = 0.0    # Max 25.0 pts (external runtime production callers)
    test_exposure_points: float = 0.0  # Max 15.0 pts (external test coverage breadth)
    depth_points: float = 0.0          # Max 15.0 pts (call propagation depth & transitive volume)
    centrality_points: float = 0.0     # Max 25.0 pts (high fan-in hubs & max hub fan-in)
    caller_points: float = 0.0         # Alias for prod_caller_points / backwards compatibility
    testing_points: float = 0.0        # Alias for test_exposure_points / backwards compatibility

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EntitySummary:
    """Summary of an affected code entity in the blast radius."""
    name: str
    type: str                          # File, Class, Function
    file_path: str
    category: str                      # directly_changed, contained_entity, one_hop_caller, high_fanin_hub
    details: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GraphImpactResult:
    """Complete, self-describing Graph Impact Score and Blast Radius result."""
    score: Optional[float]
    impact_level: str
    status: str                        # "CALCULATED" | "INSUFFICIENT_EVIDENCE" | "DOCUMENTATION_ONLY"
    formula: str
    metrics: ImpactMetricsBreakdown
    components: ScoreComponentPoints
    evidence: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)
    direct_entities: List[Dict[str, Any]] = field(default_factory=list)
    one_hop_callers: List[Dict[str, Any]] = field(default_factory=list)
    dependent_files: List[str] = field(default_factory=list)
    high_fanin_hubs: List[Dict[str, Any]] = field(default_factory=list)
    engine_mode: str = "Neo4j Knowledge Graph"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["impact_level"] = self.impact_level
        return d


FORMULA_DOCUMENTATION = (
    "Graph Blast Score = min(100.0, Scope_Points (max 20) + Prod_Caller_Points (max 25) + "
    "Test_Exposure_Points (max 15) + Depth_Points (max 15) + Centrality_Points (max 25)).\n"
    "• Scope (max 20): min(12.0, 4.0 * ln(1 + N_code_files)) + min(8.0, Ratio * 40.0) [0 if non-code]\n"
    "• Prod Callers (max 25): min(25.0, 6.0 * ln(1 + N_ext_prod_callers))\n"
    "• Test Exposure (max 15): min(15.0, 3.0 * ln(1 + N_ext_test_callers))\n"
    "• Depth (max 15): Base(0, 5, or 10) + min(5.0, 1.5 * ln(1 + N_transitive_callers))\n"
    "• Centrality (max 25): min(15.0, 4.0 * ln(1 + N_hubs)) + min(10.0, 2.0 * ln(1 + Max_FanIn))"
)


def compute_graph_impact_score(
    n_code_files: int = 0,
    total_repo_files: int = 91,
    n_external_prod_callers: int = 0,
    n_external_test_callers: int = 0,
    max_depth: int = 0,
    n_transitive_callers: int = 0,
    n_high_fanin: int = 0,
    max_fanin: int = 0,
    # Legacy parameter support:
    n_files_changed: Optional[int] = None,
    n_callers: Optional[int] = None,
    n_tests: Optional[int] = None,
    **kwargs: Any,
) -> Tuple[float, ScoreComponentPoints, str]:
    """
    Compute normalized 0-100 Graph Blast Score from quantitative metrics using logarithmic scaling.

    Design rationale:
    - Documentation-only or non-code commits receive 0.0 code impact points.
    - Logarithmic scaling avoids premature saturation at 5 callers, ensuring 189 callers scores
      significantly higher than 57 callers.
    - Production and test callers are separated to measure functional risk vs test breadth without double-counting.
    """
    # Adapt legacy keyword arguments if passed
    if n_files_changed is not None and n_code_files == 0:
        n_code_files = n_files_changed
    if n_callers is not None and n_external_prod_callers == 0 and n_external_test_callers == 0:
        test_cnt = n_tests if n_tests is not None else 0
        n_external_test_callers = test_cnt
        n_external_prod_callers = max(0, n_callers - test_cnt)

    # If no code files were modified (documentation-only change)
    if n_code_files <= 0:
        components = ScoreComponentPoints()
        return 0.0, components, ImpactLevel.LOW.value

    repo_files = max(total_repo_files, n_code_files, 1)

    # 1. Scope (Max 20.0 pts): Code files and ratio in repo
    scope_files = min(12.0, 4.0 * math.log(1 + n_code_files))
    scope_ratio = min(8.0, (n_code_files / repo_files) * 40.0)
    scope_pts = round(scope_files + scope_ratio, 1)

    # 2. Production Callers (Max 25.0 pts): External runtime callers
    prod_pts = round(min(25.0, 6.0 * math.log(1 + max(0, n_external_prod_callers))), 1)

    # 3. Test Suite Exposure (Max 15.0 pts): External test coverage breadth
    test_pts = round(min(15.0, 3.0 * math.log(1 + max(0, n_external_test_callers))), 1)

    # 4. Propagation Depth (Max 15.0 pts): Call depth and transitive volume
    if max_depth <= 0:
        depth_base = 0.0
    elif max_depth == 1:
        depth_base = 5.0
    else:
        depth_base = 10.0
    depth_trans = min(5.0, 1.5 * math.log(1 + max(0, n_transitive_callers)))
    depth_pts = round(min(15.0, depth_base + depth_trans), 1)

    # 5. Architectural Centrality (Max 25.0 pts): Hub count and max fan-in volume
    hub_count_pts = min(15.0, 4.0 * math.log(1 + max(0, n_high_fanin)))
    fanin_pts = min(10.0, 2.0 * math.log(1 + max(0, max_fanin)))
    centrality_pts = round(min(25.0, hub_count_pts + fanin_pts), 1)

    raw_sum = scope_pts + prod_pts + test_pts + depth_pts + centrality_pts
    final_score = min(100.0, max(0.0, round(raw_sum, 1)))

    if final_score < 25.0:
        level = ImpactLevel.LOW.value
    elif final_score < 60.0:
        level = ImpactLevel.MODERATE.value
    else:
        level = ImpactLevel.HIGH.value

    components = ScoreComponentPoints(
        scope_points=scope_pts,
        prod_caller_points=prod_pts,
        test_exposure_points=test_pts,
        depth_points=depth_pts,
        centrality_points=centrality_pts,
        caller_points=prod_pts,
        testing_points=test_pts,
    )

    return final_score, components, level


def calculate_graph_impact_from_neo4j(
    client: Any,
    repo_id: str,
    changed_files: List[str],
    suspicious_files: Optional[List[Dict[str, Any]]] = None,
) -> GraphImpactResult:
    """
    Calculate deterministic blast radius metrics and score directly from live Neo4j instance.

    Features:
    - Multi-hop containment (File)-[:CONTAINS*1..2]->(child) to include nested class methods.
    - Unique caller entity deduplication (avoids counting caller-target pairs as unique entities).
    - Separation of internal callers in modified files vs external callers in unchanged files.
    - Separation of external production callers vs external test callers.
    - Excludes modified files from external dependent file counts.
    - Zeroes code impact for documentation-only changes.
    """
    clean_changed = [cf.replace("\\", "/").lstrip("/") for cf in changed_files if cf and cf.strip()]
    changed_names = [Path(cf).name for cf in clean_changed]

    # Handle empty/insufficient input
    if not clean_changed:
        return GraphImpactResult(
            score=0.0,
            impact_level=ImpactLevel.LOW.value,
            status="INSUFFICIENT_EVIDENCE",
            formula=FORMULA_DOCUMENTATION,
            metrics=ImpactMetricsBreakdown(),
            components=ScoreComponentPoints(),
            evidence=["No changed files provided for graph impact analysis."],
            limitations=["Requires at least one commit file to evaluate blast radius."],
            engine_mode="Neo4j Knowledge Graph (Empty Input)",
        )

    if not client:
        return GraphImpactResult(
            score=None,
            impact_level=ImpactLevel.UNKNOWN.value,
            status="INSUFFICIENT_EVIDENCE",
            formula=FORMULA_DOCUMENTATION,
            metrics=ImpactMetricsBreakdown(changed_files_count=len(clean_changed)),
            components=ScoreComponentPoints(),
            evidence=["Neo4j client is offline or uninitialized."],
            limitations=["Requires active Bolt connection to query graph."],
            engine_mode="Neo4j Offline",
        )

    def is_modified_file(file_path: str) -> bool:
        if not file_path or file_path == "unknown":
            return False
        norm = file_path.replace("\\", "/").lstrip("/")
        return (
            norm in clean_changed or
            any(norm.endswith(cf) or cf.endswith(norm) for cf in clean_changed) or
            Path(norm).name in changed_names
        )

    try:
        with client.session() as session:
            # 1. Total repository files in Neo4j
            r_total = session.run("MATCH (f:File {repo_id: $repo}) RETURN count(f) as count", repo=repo_id).single()
            total_repo_files = int(r_total["count"]) if r_total else len(clean_changed)

            # 2. Match Directly Changed Code Files in Neo4j
            r_files = session.run("""
                MATCH (f:File {repo_id: $repo})
                WHERE f.rel_path IN $files OR f.name IN $names
                RETURN elementId(f) as id, f.name as name, f.rel_path as rel_path
            """, repo=repo_id, files=clean_changed, names=changed_names)
            direct_files = list(r_files)
            direct_file_ids = [f["id"] for f in direct_files]
            n_code_files = len(direct_file_ids)

            # If no code files matched in Neo4j (e.g. documentation-only commit)
            if n_code_files == 0:
                metrics = ImpactMetricsBreakdown(
                    changed_files_count=len(clean_changed),
                    changed_code_files_count=0,
                    total_repo_files=total_repo_files,
                    changed_files_ratio=round(len(clean_changed) / max(total_repo_files, 1), 3),
                )
                score, components, level = compute_graph_impact_score(
                    n_code_files=0,
                    total_repo_files=total_repo_files,
                )
                return GraphImpactResult(
                    score=0.0,
                    impact_level=ImpactLevel.LOW.value,
                    status="DOCUMENTATION_ONLY",
                    formula=FORMULA_DOCUMENTATION,
                    metrics=metrics,
                    components=components,
                    evidence=[
                        f"Commit modifies {len(clean_changed)} non-code / documentation file(s).",
                        "0 code declarations or functions were modified in the AST knowledge graph.",
                        "Code blast radius score is 0.0 (no structural regression risk).",
                    ],
                    limitations=["Non-code files (.md, .rst, .txt) do not produce AST declarations."],
                    engine_mode="Neo4j Knowledge Graph (Non-Code Commit)",
                )

            # 3. Match all Contained Declarations (Classes, Functions, Methods via [:CONTAINS*1..2])
            r_decls = session.run("""
                MATCH (f:File {repo_id: $repo})-[:CONTAINS*1..2]->(child)
                WHERE elementId(f) IN $file_ids AND (child:Function OR child:Class)
                RETURN DISTINCT elementId(child) as id, labels(child) as labels, child.name as name,
                       f.name as file_name, f.rel_path as file_path
            """, repo=repo_id, file_ids=direct_file_ids)
            all_decls = list(r_decls)

            contained_classes = [d for d in all_decls if "Class" in d["labels"]]
            contained_funcs = [d for d in all_decls if "Function" in d["labels"]]
            contained_entity_ids = [d["id"] for d in all_decls]

            # 4. 1-Hop Incoming Callers (Unique Entities)
            callers_1hop_records = []
            if contained_entity_ids:
                r_callers = session.run("""
                    MATCH (caller)-[r:CALLS]->(target)
                    WHERE elementId(target) IN $target_ids
                      AND NOT elementId(caller) IN $target_ids
                    RETURN elementId(caller) as caller_id, caller.name as caller_name,
                           labels(caller)[0] as caller_type,
                           coalesce(caller.rel_path, caller.file_path, 'unknown') as caller_file,
                           elementId(target) as target_id, target.name as target_name
                """, target_ids=contained_entity_ids)
                callers_1hop_records = list(r_callers)

            # Deduplicate caller records into unique caller entities
            callers_by_id: Dict[str, Dict[str, Any]] = {}
            for rec in callers_1hop_records:
                cid = rec["caller_id"]
                if cid not in callers_by_id:
                    cfile = rec["caller_file"].replace("\\", "/")
                    is_internal = is_modified_file(cfile)
                    is_test = "test" in cfile.lower() or "conftest" in cfile.lower() or "test" in rec["caller_name"].lower()
                    callers_by_id[cid] = {
                        "caller_id": cid,
                        "caller_name": rec["caller_name"],
                        "caller_type": rec["caller_type"],
                        "caller_file": cfile,
                        "is_internal": is_internal,
                        "is_test": is_test,
                        "targets": set(),
                    }
                callers_by_id[cid]["targets"].add(rec["target_name"])

            unique_callers = list(callers_by_id.values())
            internal_callers = [c for c in unique_callers if c["is_internal"]]
            external_callers = [c for c in unique_callers if not c["is_internal"]]
            external_prod_callers = [c for c in external_callers if not c["is_test"]]
            external_test_callers = [c for c in external_callers if c["is_test"]]

            # Truly external dependent files (strictly excluding modified files)
            external_dependent_files = sorted(list({
                c["caller_file"] for c in external_callers
                if c["caller_file"] and c["caller_file"] != "unknown"
            }))

            # 5. 2-Hop Transitive Callers (from External Callers)
            ext_caller_ids = [c["caller_id"] for c in external_callers]
            callers_2hop = []
            if ext_caller_ids:
                r_callers_2 = session.run("""
                    MATCH (caller2)-[r:CALLS]->(caller1)
                    WHERE elementId(caller1) IN $hop1_ids
                      AND NOT elementId(caller2) IN $target_ids
                      AND NOT elementId(caller2) IN $hop1_ids
                    RETURN DISTINCT elementId(caller2) as caller_id, caller2.name as caller_name,
                           coalesce(caller2.rel_path, caller2.file_path, 'unknown') as caller_file
                """, hop1_ids=ext_caller_ids, target_ids=contained_entity_ids)
                for rec in r_callers_2:
                    cfile = rec["caller_file"].replace("\\", "/")
                    if not is_modified_file(cfile):
                        callers_2hop.append({
                            "caller_id": rec["caller_id"],
                            "caller_name": rec["caller_name"],
                            "caller_file": cfile,
                        })

            unique_2hop_ids = list({c["caller_id"] for c in callers_2hop})
            caller_files_2hop = sorted(list({
                c["caller_file"] for c in callers_2hop
                if c["caller_file"] and c["caller_file"] != "unknown"
            }))

            # Max dependency depth
            max_depth = 0
            if external_callers:
                max_depth = 2 if unique_2hop_ids else 1

            # 6. High Fan-In Hubs (Declarations in modified files with >= 5 incoming callers across repo)
            high_fanin_entities = []
            if contained_entity_ids:
                r_fanin = session.run("""
                    MATCH (caller)-[:CALLS]->(target)
                    WHERE elementId(target) IN $target_ids
                    RETURN target.name as name, labels(target)[0] as type, count(caller) as fanin,
                           coalesce(target.rel_path, target.file_path, 'unknown') as file_path
                    ORDER BY fanin DESC
                """, target_ids=contained_entity_ids)
                for rec in r_fanin:
                    fanin_cnt = int(rec["fanin"])
                    if fanin_cnt >= 5:
                        high_fanin_entities.append({
                            "name": rec["name"],
                            "type": rec["type"],
                            "fanin": fanin_cnt,
                            "file_path": rec["file_path"],
                        })

            max_fanin = high_fanin_entities[0]["fanin"] if high_fanin_entities else 0

            # 7. Compute Score
            score, components, level = compute_graph_impact_score(
                n_code_files=n_code_files,
                total_repo_files=total_repo_files,
                n_external_prod_callers=len(external_prod_callers),
                n_external_test_callers=len(external_test_callers),
                max_depth=max_depth,
                n_transitive_callers=len(unique_2hop_ids),
                n_high_fanin=len(high_fanin_entities),
                max_fanin=max_fanin,
            )

            # Build qualitative evidence
            evidence = []
            evidence.append(
                f"Commit modifies {len(clean_changed)} file(s) ({n_code_files} Python code file(s), "
                f"{n_code_files / max(total_repo_files, 1):.1%} of repository scope)."
            )
            evidence.append(
                f"Contains {len(contained_classes)} class(es) and {len(contained_funcs)} function/method declaration(s) "
                f"across AST hierarchy."
            )
            if external_callers:
                evidence.append(
                    f"{len(external_callers)} unique external caller(s) across {len(external_dependent_files)} unchanged file(s) "
                    f"directly invoke modified declarations ({len(external_prod_callers)} production, {len(external_test_callers)} test)."
                )
            else:
                evidence.append("No external functions directly invoke modified declarations (leaf change).")
            if internal_callers:
                evidence.append(f"{len(internal_callers)} internal caller function(s) call modified code within the same commit files.")
            if max_depth > 1:
                evidence.append(
                    f"Dependency propagation extends across {max_depth} calling hops ({len(unique_2hop_ids)} transitive caller functions)."
                )
            if high_fanin_entities:
                hub_names = ", ".join([f"{h['name']} ({h['fanin']} callers)" for h in high_fanin_entities[:3]])
                evidence.append(f"Alters {len(high_fanin_entities)} architectural hub(s) with fan-in >= 5: {hub_names}.")

            limitations = [
                "Static AST analysis tracks explicit function calls, class instantiations, and module imports.",
                "Dynamic Python reflection (getattr, globals, eval) is excluded from static AST graphs.",
                "Structural blast score measures potential ripple-effect risk, NOT probability of CI failure.",
            ]

            # Direct entities summary
            direct_summary = [
                {"name": c["name"], "type": "Class", "file": c["file_name"], "file_path": c["file_path"]}
                for c in contained_classes
            ] + [
                {"name": fn["name"], "type": "Function", "file": fn["file_name"], "file_path": fn["file_path"]}
                for fn in contained_funcs
            ]

            one_hop_summary = [
                {
                    "caller_name": c["caller_name"],
                    "caller_type": c["caller_type"],
                    "caller_file": c["caller_file"],
                    "is_internal": c["is_internal"],
                    "is_test": c["is_test"],
                    "targets": sorted(list(c["targets"])),
                }
                for c in unique_callers
            ]

            all_dependent_files = sorted(list(set(external_dependent_files + caller_files_2hop)))

            metrics = ImpactMetricsBreakdown(
                changed_files_count=len(clean_changed),
                changed_code_files_count=n_code_files,
                total_repo_files=total_repo_files,
                changed_files_ratio=round(len(clean_changed) / max(total_repo_files, 1), 3),
                changed_classes_count=len(contained_classes),
                changed_functions_count=len(contained_funcs),
                total_changed_entities=len(all_decls),
                unique_callers_count=len(unique_callers),
                external_callers_count=len(external_callers),
                internal_callers_count=len(internal_callers),
                external_prod_callers_count=len(external_prod_callers),
                external_test_callers_count=len(external_test_callers),
                external_dependent_files_count=len(external_dependent_files),
                two_hop_callers_count=len(unique_2hop_ids),
                two_hop_dependent_files_count=len(caller_files_2hop),
                max_dependency_depth=max_depth,
                high_fanin_hubs_count=len(high_fanin_entities),
                max_fanin=max_fanin,
                one_hop_callers_count=len(external_callers),
                one_hop_dependent_files_count=len(external_dependent_files),
                affected_test_callers_count=len(external_test_callers),
            )

            return GraphImpactResult(
                score=score,
                impact_level=level,
                status="CALCULATED",
                formula=FORMULA_DOCUMENTATION,
                metrics=metrics,
                components=components,
                evidence=evidence,
                limitations=limitations,
                direct_entities=direct_summary,
                one_hop_callers=one_hop_summary,
                dependent_files=all_dependent_files,
                high_fanin_hubs=high_fanin_entities,
                engine_mode="Neo4j Knowledge Graph",
            )

    except Exception as e:
        logger.error(f"Error calculating graph impact from Neo4j: {e}", exc_info=True)
        return GraphImpactResult(
            score=None,
            impact_level=ImpactLevel.UNKNOWN.value,
            status="ERROR",
            formula=FORMULA_DOCUMENTATION,
            metrics=ImpactMetricsBreakdown(changed_files_count=len(clean_changed)),
            components=ScoreComponentPoints(),
            evidence=[f"Failed to calculate graph impact from Neo4j: {str(e)}"],
            limitations=["Database query error."],
            engine_mode="Neo4j Error",
        )
