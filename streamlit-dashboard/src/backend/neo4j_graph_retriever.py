"""
Neo4j Graph Retriever for Phase 2C
Retrieves code graph data from Neo4j and converts it to Cytoscape.js format.
Supports both Commit-Focused Graph View (Blast Radius Subgraph) and Full Graph View.
"""

import logging
from typing import Dict, List, Optional, Set, Any
from pathlib import Path
import sys
import os

logger = logging.getLogger(__name__)

# Add graph-doc-gen to path
_graph_doc_gen_path = Path(__file__).resolve().parent.parent.parent.parent / "graph-doc-gen-main" / "database"
if _graph_doc_gen_path.exists() and str(_graph_doc_gen_path) not in sys.path:
    sys.path.insert(0, str(_graph_doc_gen_path))

try:
    from neo4j_client import Neo4jClient
    _neo4j_available = True
except ImportError as e:
    logger.warning(f"Neo4j client not available: {e}")
    _neo4j_available = False
    Neo4jClient = None

try:
    from src.backend.graph_impact_calculator import (
        calculate_graph_impact_from_neo4j,
        GraphImpactResult,
        ImpactLevel,
    )
except ImportError:
    try:
        from backend.graph_impact_calculator import (
            calculate_graph_impact_from_neo4j,
            GraphImpactResult,
            ImpactLevel,
        )
    except ImportError:
        calculate_graph_impact_from_neo4j = None
        GraphImpactResult = None
        ImpactLevel = None


class Neo4jGraphRetriever:
    """Retrieves code graph from Neo4j and formats for Cytoscape.js visualization."""
    
    def __init__(self):
        """Initialize Neo4j client."""
        self.client = None
        self._impact_cache = {}
        
        if not _neo4j_available:
            logger.warning("Neo4j client library not available")
            return
        
        try:
            self.client = Neo4jClient()
            logger.info("Neo4j client initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Neo4j client: {e}", exc_info=True)
            self.client = None

    def get_graph_impact_analysis(
        self,
        repo_id: str,
        changed_files: Any = None,
        suspicious_files: Optional[List[Dict]] = None
    ) -> Optional[Any]:
        """
        Compute blast radius entity metrics and impact score from Neo4j AST graph.
        
        Results are cached by (repo_id, sorted_changed_files_tuple) to ensure deterministic,
        consistent results across repeated evaluations.
        """
        if calculate_graph_impact_from_neo4j is None:
            logger.error("graph_impact_calculator is not available")
            return None

        # Extract file paths
        paths, _ = self._extract_changed_file_identifiers(changed_files, suspicious_files)
        clean_paths = sorted(list(set(paths)))
        cache_key = (repo_id, tuple(clean_paths))
        
        if cache_key in self._impact_cache:
            return self._impact_cache[cache_key]

        impact_result = calculate_graph_impact_from_neo4j(
            client=self.client,
            repo_id=repo_id,
            changed_files=clean_paths,
            suspicious_files=suspicious_files
        )
        
        self._impact_cache[cache_key] = impact_result
        return impact_result

    def retrieve_graph(
        self,
        repo_id: str,
        target_sha: str = None,
        changed_files: Any = None,
        suspicious_files: List[Dict] = None,
        max_nodes: int = 500,
        view_mode: str = "commit_focused",
        max_contained: int = 40,
        max_deps: int = 60,
    ) -> Optional[Dict]:
        """
        Retrieve code graph from Neo4j and convert to Cytoscape format.
        
        Args:
            repo_id: Repository identity (e.g., "owner/repo")
            target_sha: Target commit SHA for verification
            changed_files: Dict or list of changed files from commit
            suspicious_files: List of suspicious files from ORC with centrality scores
            max_nodes: Maximum nodes for full view fallback
            view_mode: "commit_focused" (default) or "full"
            max_contained: Maximum contained entities to visualize in commit-focused view
            max_deps: Maximum dependency relationships to visualize in commit-focused view
        
        Returns:
            Dict with 'nodes', 'edges', and 'metadata' for Cytoscape, or None if retrieval fails
        """
        if not self.client:
            logger.error("Neo4j client not initialized")
            return None

        if view_mode == "commit_focused":
            res = self.retrieve_commit_focused_graph(
                repo_id=repo_id,
                target_sha=target_sha,
                changed_files=changed_files,
                suspicious_files=suspicious_files,
                max_contained=max_contained,
                max_deps=max_deps
            )
            if res and res.get('nodes'):
                return res
            logger.info("Commit-focused query returned no nodes, falling back to full graph view")

        return self.retrieve_full_graph(
            repo_id=repo_id,
            changed_files=changed_files,
            suspicious_files=suspicious_files,
            max_nodes=max_nodes
        )

    def retrieve_commit_focused_graph(
        self,
        repo_id: str,
        target_sha: Optional[str] = None,
        changed_files: Any = None,
        suspicious_files: Optional[List[Dict]] = None,
        max_contained: int = 40,
        max_deps: int = 60
    ) -> Optional[Dict]:
        """
        Retrieve a Commit-Focused subgraph (blast radius) around the modified and suspicious files.
        Includes:
        1. Directly changed files
        2. Top connected suspicious files
        3. Functions and Classes contained within them
        4. 1-hop CALLS and IMPORTS dependencies
        """
        if not self.client:
            return None

        try:
            # 1. Collect file paths & names for seeds
            changed_paths, changed_names = self._extract_changed_file_identifiers(changed_files, suspicious_files)
            susp_paths, susp_names = self._extract_suspicious_file_identifiers(suspicious_files)
            
            all_paths = list(set(changed_paths + susp_paths))
            all_names = list(set(changed_names + susp_names))

            if not all_paths and not all_names:
                logger.info("No file identifiers available for commit-focused view")
                return None

            nodes_by_id: Dict[str, Dict] = {}
            edges_list: List[Dict] = []
            seed_ids: List[str] = []

            with self.client.session() as session:
                # Query 1: Find Seed File nodes
                q1 = """
                MATCH (f:File {repo_id: $repo_id})
                WHERE f.rel_path IN $all_paths OR f.path IN $all_paths OR f.name IN $all_names
                RETURN elementId(f) AS node_id, labels(f) AS labels, f.name AS name,
                       f.rel_path AS rel_path, f.path AS path, properties(f) AS properties
                """
                r1 = session.run(q1, repo_id=repo_id, all_paths=all_paths, all_names=all_names)
                for rec in r1:
                    nid = rec["node_id"]
                    seed_ids.append(nid)
                    rel_path = rec["rel_path"] or rec["path"] or rec["name"]
                    is_changed = (rec["name"] in changed_names or rel_path in changed_paths)
                    is_suspicious = (rec["name"] in susp_names or rel_path in susp_paths)
                    
                    category = "changed" if is_changed else ("suspicious" if is_suspicious else "seed_file")
                    color = "#f59e0b" if is_changed else "#ef4444"
                    
                    nodes_by_id[nid] = {
                        "id": f"node_{nid}",
                        "raw_id": nid,
                        "label": rec["name"] or Path(rel_path).name,
                        "type": "File",
                        "path": rel_path,
                        "category": category,
                        "is_changed": is_changed,
                        "is_suspicious": is_suspicious,
                        "color": color,
                        "shape": "roundrectangle",
                        "width": 110,
                        "height": 40,
                        "properties": rec["properties"] or {}
                    }

                if not seed_ids:
                    logger.info("No seed file nodes matched in Neo4j")
                    return None

                # Query 2: Find Contained entities (Classes, Functions, Methods via [:CONTAINS*1..2])
                q2_count = """
                MATCH (f:File {repo_id: $repo_id})-[r:CONTAINS*1..2]->(child)
                WHERE elementId(f) IN $seed_ids AND (child:Function OR child:Class)
                RETURN count(DISTINCT child) AS total_count
                """
                r2_cnt = session.run(q2_count, repo_id=repo_id, seed_ids=seed_ids).single()
                total_contained_available = int(r2_cnt["total_count"]) if r2_cnt else 0

                q2 = """
                MATCH (f:File {repo_id: $repo_id})-[r:CONTAINS*1..2]->(child)
                WHERE elementId(f) IN $seed_ids AND (child:Function OR child:Class)
                RETURN DISTINCT elementId(f) AS from_id, elementId(child) AS to_id, 'CONTAINS' AS rel_type,
                       elementId(child) AS child_id, labels(child) AS child_labels, child.name AS child_name,
                       child.rel_path AS child_path, properties(child) AS child_properties
                LIMIT $limit
                """
                r2 = session.run(q2, repo_id=repo_id, seed_ids=seed_ids, limit=max_contained)
                contained_ids = []
                for rec in r2:
                    cid = rec["child_id"]
                    contained_ids.append(cid)
                    labels = rec["child_labels"] or []
                    ntype = "Class" if "Class" in labels else "Function"
                    
                    # Contained function/class color & shape
                    if ntype == "Class":
                        color = "#10b981"  # Emerald
                        shape = "diamond"
                        size = 50
                    else:
                        color = "#06b6d4"  # Cyan
                        shape = "ellipse"
                        size = 44

                    if cid not in nodes_by_id:
                        nodes_by_id[cid] = {
                            "id": f"node_{cid}",
                            "raw_id": cid,
                            "label": rec["child_name"] or "func",
                            "type": ntype,
                            "path": rec["child_path"] or "",
                            "category": "contained",
                            "is_changed": False,
                            "is_suspicious": False,
                            "color": color,
                            "shape": shape,
                            "width": size,
                            "height": size,
                            "properties": rec["child_properties"] or {}
                        }
                    
                    edges_list.append({
                        "from_id": rec["from_id"],
                        "to_id": rec["to_id"],
                        "type": rec["rel_type"] or "CONTAINS",
                        "label": rec["rel_type"] or "CONTAINS",
                        "properties": {}
                    })

                # Query 3: Find 1-hop connected dependencies (CALLS, IMPORTS)
                anchor_ids = seed_ids + contained_ids
                total_deps_available = 0
                if anchor_ids:
                    q3_count = """
                    MATCH (a {repo_id: $repo_id})-[r:CALLS|IMPORTS]->(b {repo_id: $repo_id})
                    WHERE elementId(a) IN $anchor_ids OR elementId(b) IN $anchor_ids
                    RETURN count(r) AS total_count
                    """
                    r3_cnt = session.run(q3_count, repo_id=repo_id, anchor_ids=anchor_ids).single()
                    total_deps_available = int(r3_cnt["total_count"]) if r3_cnt else 0

                    q3 = """
                    MATCH (a {repo_id: $repo_id})-[r:CALLS|IMPORTS]->(b {repo_id: $repo_id})
                    WHERE elementId(a) IN $anchor_ids OR elementId(b) IN $anchor_ids
                    RETURN elementId(a) AS from_id, elementId(b) AS to_id, type(r) AS rel_type,
                           elementId(a) AS a_id, labels(a) AS a_labels, a.name AS a_name, a.rel_path AS a_path, properties(a) AS a_props,
                           elementId(b) AS b_id, labels(b) AS b_labels, b.name AS b_name, b.rel_path AS b_path, properties(b) AS b_props
                    LIMIT $limit
                    """
                    r3 = session.run(q3, repo_id=repo_id, anchor_ids=anchor_ids, limit=max_deps)
                    for rec in r3:
                        for prefix in ["a", "b"]:
                            eid = rec[f"{prefix}_id"]
                            if eid not in nodes_by_id:
                                labels = rec[f"{prefix}_labels"] or []
                                ntype = "File" if "File" in labels else ("Class" if "Class" in labels else "Function")
                                color = "#818cf8"  # Soft indigo for dependencies
                                shape = "roundrectangle" if ntype == "File" else ("diamond" if ntype == "Class" else "ellipse")
                                nodes_by_id[eid] = {
                                    "id": f"node_{eid}",
                                    "raw_id": eid,
                                    "label": rec[f"{prefix}_name"] or "dep",
                                    "type": ntype,
                                    "path": rec[f"{prefix}_path"] or "",
                                    "category": "dependency",
                                    "is_changed": False,
                                    "is_suspicious": False,
                                    "color": color,
                                    "shape": shape,
                                    "width": 80 if ntype == "File" else 42,
                                    "height": 34 if ntype == "File" else 42,
                                    "properties": rec[f"{prefix}_props"] or {}
                                }
                        
                        edges_list.append({
                            "from_id": rec["from_id"],
                            "to_id": rec["to_id"],
                            "type": rec["rel_type"] or "CALLS",
                            "label": rec["rel_type"] or "CALLS",
                            "properties": {}
                        })

            # Format for Cytoscape
            cytoscape_nodes = []
            for n in nodes_by_id.values():
                cytoscape_nodes.append({
                    "data": {
                        "id": n["id"],
                        "label": n["label"],
                        "type": n["type"],
                        "path": n["path"],
                        "category": n["category"],
                        "is_changed": n["is_changed"],
                        "is_suspicious": n["is_suspicious"],
                        "properties": n["properties"]
                    },
                    "classes": f"{n['type'].lower()} {n['category']}",
                    "style": {
                        "background-color": n["color"],
                        "shape": n["shape"],
                        "width": f"{n['width']}px",
                        "height": f"{n['height']}px"
                    }
                })

            cytoscape_edges = []
            # Deduplicate edges
            seen_edges = set()
            for e in edges_list:
                key = (e["from_id"], e["to_id"], e["type"])
                if key in seen_edges:
                    continue
                seen_edges.add(key)
                
                # Verify source and target exist in nodes
                if e["from_id"] in nodes_by_id and e["to_id"] in nodes_by_id:
                    cytoscape_edges.append({
                        "data": {
                            "source": f"node_{e['from_id']}",
                            "target": f"node_{e['to_id']}",
                            "label": e["label"],
                            "type": e["type"],
                            "properties": e.get("properties", {})
                        },
                        "classes": e["type"].lower()
                    })

            is_truncated = (len(contained_ids) < total_contained_available) or (len(cytoscape_edges) < total_deps_available)
            metadata = {
                "repo_id": repo_id,
                "view_mode": "commit_focused",
                "total_nodes": len(cytoscape_nodes),
                "total_edges": len(cytoscape_edges),
                "seed_files_count": len(seed_ids),
                "changed_files_count": len(changed_paths),
                "suspicious_files_count": len(susp_paths),
                "is_truncated": is_truncated,
                "contained_shown": len(contained_ids),
                "contained_total": total_contained_available,
                "deps_shown": len(cytoscape_edges),
                "deps_total": total_deps_available,
                "max_contained_limit": max_contained,
                "max_deps_limit": max_deps,
                "scope_description": f"Commit Blast Radius: {len(seed_ids)} seed files, {len(contained_ids)} of {total_contained_available} contained declarations, and {len(cytoscape_edges)} of {total_deps_available} relationships shown."
            }

            return {
                "nodes": cytoscape_nodes,
                "edges": cytoscape_edges,
                "metadata": metadata
            }

        except Exception as e:
            logger.error(f"Failed to retrieve commit-focused graph from Neo4j: {e}", exc_info=True)
            return None

    def retrieve_full_graph(
        self,
        repo_id: str,
        changed_files: Any = None,
        suspicious_files: Optional[List[Dict]] = None,
        max_nodes: int = 500
    ) -> Optional[Dict]:
        """Retrieve full repository graph up to max_nodes."""
        if not self.client:
            return None
        
        try:
            logger.info(f"Retrieving full graph for repository: {repo_id} (limit: {max_nodes})")
            nodes = self._retrieve_nodes(repo_id, max_nodes)
            if not nodes:
                return None
            
            edges = self._retrieve_edges(repo_id, nodes)
            changed_paths, changed_names = self._extract_changed_file_identifiers(changed_files, suspicious_files)
            susp_paths, susp_names = self._extract_suspicious_file_identifiers(suspicious_files)
            
            cytoscape_nodes = []
            for node in nodes:
                label = (
                    node.get('name') or
                    node.get('rel_path') or
                    node.get('path') or
                    'Unknown'
                )
                node_type = node.get('labels', ['Unknown'])[0] if node.get('labels') else 'Unknown'
                is_changed = label in changed_names or node.get('rel_path', '') in changed_paths
                is_suspicious = label in susp_names or node.get('rel_path', '') in susp_paths
                
                if is_changed:
                    category = 'changed'
                    color = '#f59e0b'
                elif is_suspicious:
                    category = 'suspicious'
                    color = '#ef4444'
                else:
                    category = 'default'
                    color = '#4c6ef5'
                
                cytoscape_nodes.append({
                    'data': {
                        'id': f"node_{node['node_id']}",
                        'label': label,
                        'type': node_type,
                        'path': node.get('rel_path') or node.get('path'),
                        'category': category,
                        'is_changed': is_changed,
                        'is_suspicious': is_suspicious,
                        'properties': node.get('properties', {})
                    },
                    'classes': f"{node_type.lower()} {category}",
                    'style': {
                        'background-color': color
                    }
                })
            
            cytoscape_edges = self._convert_edges_to_cytoscape(edges)
            
            metadata = {
                'repo_id': repo_id,
                'view_mode': 'full',
                'total_nodes': len(cytoscape_nodes),
                'total_edges': len(cytoscape_edges),
                'changed_files_count': len(changed_paths),
                'suspicious_files_count': len(susp_paths),
                'scope_description': f"Full Repository Graph: showing {len(cytoscape_nodes)} nodes (limit: {max_nodes})."
            }
            
            return {
                'nodes': cytoscape_nodes,
                'edges': cytoscape_edges,
                'metadata': metadata
            }
        except Exception as e:
            logger.error(f"Failed to retrieve full graph from Neo4j: {e}", exc_info=True)
            return None

    def _retrieve_nodes(self, repo_id: str, max_nodes: int = 500) -> List[Dict]:
        """Retrieve nodes from Neo4j for the given repository."""
        if not self.client:
            return []
        
        try:
            with self.client.session() as session:
                query = """
                MATCH (n {repo_id: $repo_id})
                WHERE n:File OR n:Class OR n:Function OR n:Module
                RETURN 
                    elementId(n) AS node_id,
                    labels(n) AS labels,
                    n.id AS id,
                    n.name AS name,
                    n.path AS path,
                    n.file_path AS file_path,
                    n.rel_path AS rel_path,
                    properties(n) AS properties
                LIMIT $limit
                """
                result = session.run(query, repo_id=repo_id, limit=max_nodes)
                nodes = []
                for record in result:
                    nodes.append({
                        'node_id': record['node_id'],
                        'labels': record['labels'] or [],
                        'id': record['id'],
                        'name': record['name'],
                        'path': record['path'],
                        'file_path': record['file_path'],
                        'rel_path': record['rel_path'],
                        'properties': record['properties'] or {}
                    })
                return nodes
        except Exception as e:
            logger.error(f"Error retrieving nodes from Neo4j: {e}", exc_info=True)
            return []

    def _retrieve_edges(self, repo_id: str, nodes: List[Dict]) -> List[Dict]:
        """Retrieve relationships between nodes."""
        if not self.client or not nodes:
            return []
        
        try:
            node_ids = [n['node_id'] for n in nodes]
            with self.client.session() as session:
                query = """
                MATCH (a {repo_id: $repo_id})-[r]->(b {repo_id: $repo_id})
                WHERE elementId(a) IN $node_ids AND elementId(b) IN $node_ids
                RETURN 
                    elementId(a) AS from_id,
                    elementId(b) AS to_id,
                    type(r) AS rel_type,
                    properties(r) AS rel_properties
                LIMIT 1000
                """
                result = session.run(query, repo_id=repo_id, node_ids=node_ids)
                edges = []
                for record in result:
                    edges.append({
                        'from_id': record['from_id'],
                        'to_id': record['to_id'],
                        'type': record['rel_type'],
                        'properties': record['rel_properties'] or {}
                    })
                return edges
        except Exception as e:
            logger.error(f"Error retrieving edges from Neo4j: {e}")
            return []

    def _extract_changed_file_identifiers(self, changed_files: Any, suspicious_files: Optional[List[Dict]]):
        """Extract changed file paths and names."""
        paths = []
        names = []
        if isinstance(changed_files, list):
            for f in changed_files:
                if isinstance(f, str) and f.strip():
                    clean = f.strip().replace('\\', '/')
                    paths.append(clean)
                    names.append(Path(clean).name)
        elif isinstance(changed_files, dict):
            # If changed_files dict has a list under 'files'
            file_list = changed_files.get('files') or changed_files.get('changed_files')
            if isinstance(file_list, list):
                for f in file_list:
                    if isinstance(f, str) and f.strip():
                        clean = f.strip().replace('\\', '/')
                        paths.append(clean)
                        names.append(Path(clean).name)
        
        # Also include suspicious files with score 1.0 or 'directly modified' in reasons
        if suspicious_files:
            for sf in suspicious_files:
                path = sf.get('path', sf.get('file_path', ''))
                score = sf.get('score', sf.get('centrality_score', 0))
                reasons = sf.get('all_reasons', sf.get('reasons', []))
                is_direct = (score == 1.0 or any("modified" in str(r).lower() or "direct" in str(r).lower() for r in reasons))
                if is_direct and path:
                    clean = path.replace('\\', '/')
                    paths.append(clean)
                    names.append(Path(clean).name)

        return list(set(paths)), list(set(names))

    def _extract_suspicious_file_identifiers(self, suspicious_files: Optional[List[Dict]]):
        """Extract suspicious connected file paths and names."""
        paths = []
        names = []
        if suspicious_files:
            for sf in suspicious_files:
                path = sf.get('path', sf.get('file_path', ''))
                if path:
                    clean = path.replace('\\', '/')
                    paths.append(clean)
                    names.append(Path(clean).name)
        return list(set(paths)), list(set(names))

    def _convert_edges_to_cytoscape(self, edges: List[Dict]) -> List[Dict]:
        """Convert Neo4j relationships to Cytoscape.js format."""
        cytoscape_edges = []
        for edge in edges:
            cytoscape_edges.append({
                'data': {
                    'source': f"node_{edge['from_id']}",
                    'target': f"node_{edge['to_id']}",
                    'label': edge.get('type', 'UNKNOWN'),
                    'type': edge.get('type', 'UNKNOWN'),
                    'properties': edge.get('properties', {})
                },
                'classes': edge.get('type', 'default').lower()
            })
        return cytoscape_edges

    def _build_changed_files_set(self, changed_files: Dict) -> Set[str]:
        """Build set of changed file names/paths for highlighting."""
        changed_set = set()
        if not changed_files:
            return changed_set
        for category in ['added', 'modified', 'deleted', 'renamed']:
            count = changed_files.get(category, 0)
        return changed_set

    def _build_suspicious_files_set(self, suspicious_files: List[Dict]) -> Set[str]:
        """Build set of suspicious file paths for highlighting."""
        suspicious_set = set()
        if not suspicious_files:
            return suspicious_set
        for file_info in suspicious_files:
            file_path = file_info.get('path', '')
            if file_path:
                suspicious_set.add(file_path)
                suspicious_set.add(Path(file_path).name)
        return suspicious_set

    def _convert_nodes_to_cytoscape(
        self,
        nodes: List[Dict],
        changed_files: Set[str] = None,
        suspicious_files: Set[str] = None
    ) -> List[Dict]:
        """Convert Neo4j nodes to Cytoscape.js format."""
        if changed_files is None:
            changed_files = set()
        if suspicious_files is None:
            suspicious_files = set()
        
        cytoscape_nodes = []
        for node in nodes:
            label = (
                node.get('name') or
                node.get('rel_path') or
                node.get('file_path') or
                node.get('path') or
                node.get('id') or
                'Unknown'
            )
            node_type = node.get('labels', [None])[0] if node.get('labels') else 'Unknown'
            is_suspicious = label in suspicious_files or node.get('rel_path', '') in suspicious_files
            is_changed = label in changed_files
            
            if is_suspicious:
                node_class = 'suspicious'
                color = '#ff6b6b'
            elif is_changed:
                node_class = 'changed'
                color = '#ffa94d'
            else:
                node_class = 'default'
                color = '#4c6ef5'
            
            cytoscape_node = {
                'data': {
                    'id': f"node_{node.get('node_id', node.get('id', ''))}",
                    'label': label,
                    'type': node_type,
                    'path': node.get('rel_path') or node.get('path'),
                    'properties': node.get('properties', {})
                },
                'classes': node_class,
                'style': {
                    'background-color': color
                }
            }
            cytoscape_nodes.append(cytoscape_node)
        return cytoscape_nodes

    def close(self):
        """Close Neo4j connection."""
        if self.client:
            try:
                self.client.close()
            except Exception as e:
                logger.error(f"Error closing Neo4j client: {e}")
