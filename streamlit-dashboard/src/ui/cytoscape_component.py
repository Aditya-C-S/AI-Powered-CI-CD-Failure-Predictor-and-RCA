"""
Cytoscape.js Visualization Component for Phase 2C
Renders interactive code graphs inside Streamlit using Cytoscape.js with Neo4j Explorer styling.
Features:
- Force-Directed (COSE), Concentric, Circle, and Hierarchical layouts
- Interactive node inspector on click
- Hover-based neighborhood highlighting
- Responsive zoom, fit, and pan controls
- Distinct visual styling for changed files, suspicious files, and dependencies
"""

import streamlit as st
import json
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)


def render_cytoscape_graph(graph_data: Dict, height: int = 650):
    """
    Render an interactive Cytoscape.js graph inside Streamlit.
    
    Args:
        graph_data: Dict with 'nodes', 'edges', and 'metadata' in Cytoscape format
        height: Height of graph container in pixels
    """
    if not graph_data or not graph_data.get('nodes'):
        st.warning("⚠️ No graph data to display. The commit may not have affected any tracked code entities in Neo4j.")
        return
    
    try:
        nodes = graph_data.get('nodes', [])
        edges = graph_data.get('edges', [])
        metadata = graph_data.get('metadata', {})
        
        if len(nodes) == 0:
            st.warning("⚠️ Graph contains 0 nodes.")
            return
        
        # Display metadata & view mode
        view_mode = metadata.get('view_mode', 'commit_focused')
        view_badge = "🎯 Commit-Focused View (Blast Radius Subgraph)" if view_mode == 'commit_focused' else "🌐 Full Repository Architecture Graph"
        st.markdown(f"**Current View:** `{view_badge}`")
        if metadata.get('scope_description'):
            st.caption(metadata['scope_description'])
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Nodes", metadata.get('total_nodes', len(nodes)))
        with col2:
            st.metric("Total Relationships", metadata.get('total_edges', len(edges)))
        with col3:
            st.metric("Changed Files", metadata.get('changed_files_count', 0))
        with col4:
            st.metric("Suspicious Files", metadata.get('suspicious_files_count', 0))
        
        st.divider()
        
        # Render graph using Cytoscape HTML
        html_content = _generate_cytoscape_html(nodes, edges, metadata, height)
        
        if html_content:
            st.components.v1.html(html_content, height=height + 90, scrolling=False)
        else:
            st.error("Failed to generate Cytoscape HTML")
            return
        
        st.divider()
        
        # Display legend
        _render_graph_legend()
        
        # Display node/edge details on selection
        _render_graph_info_panel(nodes, edges)
    
    except Exception as e:
        logger.error(f"Error rendering Cytoscape graph: {e}", exc_info=True)
        st.error(f"Failed to render graph: {str(e)}")


def _generate_cytoscape_html(nodes: list, edges: list, metadata: dict, height: int = 650) -> str:
    """
    Generate complete HTML/JS/CSS for Cytoscape.js with COSE layout and interactive controls.
    """
    if not nodes:
        return ""
    
    nodes_json = json.dumps(nodes)
    edges_json = json.dumps(edges)
    metadata_json = json.dumps(metadata)
    
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <style>
            * {{
                box-sizing: border-box;
                margin: 0;
                padding: 0;
            }}
            body {{
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
                background: #0b0f19;
                color: #e2e8f0;
                overflow: hidden;
                width: 100%;
                height: {height + 80}px;
            }}
            .graph-wrapper {{
                display: flex;
                flex-direction: column;
                width: 100%;
                height: 100%;
                border: 1px solid #1e293b;
                border-radius: 8px;
                background: #0b0f19;
                position: relative;
            }}
            .graph-toolbar {{
                display: flex;
                align-items: center;
                justify-content: space-between;
                padding: 8px 14px;
                background: #111827;
                border-bottom: 1px solid #1f2937;
                flex-wrap: wrap;
                gap: 8px;
                z-index: 10;
            }}
            .toolbar-group {{
                display: flex;
                align-items: center;
                gap: 6px;
            }}
            .toolbar-label {{
                font-size: 11px;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.5px;
                color: #94a3b8;
                margin-right: 4px;
            }}
            .btn {{
                background: #1e293b;
                color: #cbd5e1;
                border: 1px solid #334155;
                padding: 5px 10px;
                border-radius: 5px;
                font-size: 12px;
                cursor: pointer;
                transition: all 0.15s ease;
            }}
            .btn:hover {{
                background: #334155;
                color: #ffffff;
                border-color: #475569;
            }}
            .btn.active {{
                background: #2563eb;
                color: #ffffff;
                border-color: #3b82f6;
            }}
            .search-input {{
                background: #0f172a;
                border: 1px solid #334155;
                color: #f1f5f9;
                padding: 5px 10px;
                border-radius: 5px;
                font-size: 12px;
                width: 180px;
            }}
            .search-input:focus {{
                outline: none;
                border-color: #38bdf8;
            }}
            .canvas-area {{
                flex: 1;
                position: relative;
                width: 100%;
                height: {height}px;
            }}
            #cy {{
                width: 100%;
                height: 100%;
                background: radial-gradient(circle at 50% 50%, #111827 0%, #0b0f19 100%);
            }}
            #inspector {{
                position: absolute;
                top: 12px;
                right: 12px;
                width: 280px;
                max-height: 85%;
                overflow-y: auto;
                background: rgba(17, 24, 39, 0.94);
                border: 1px solid #374151;
                border-radius: 8px;
                padding: 12px 14px;
                box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
                display: none;
                z-index: 20;
                font-size: 12px;
                backdrop-filter: blur(8px);
            }}
            .inspector-header {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                border-bottom: 1px solid #374151;
                padding-bottom: 6px;
                margin-bottom: 8px;
            }}
            .inspector-title {{
                font-weight: 600;
                font-size: 13px;
                color: #38bdf8;
            }}
            .inspector-close {{
                cursor: pointer;
                color: #94a3b8;
                font-size: 14px;
                border: none;
                background: none;
            }}
            .inspector-row {{
                margin-bottom: 6px;
                word-break: break-all;
            }}
            .inspector-key {{
                color: #94a3b8;
                font-weight: 500;
            }}
            .inspector-val {{
                color: #f1f5f9;
                font-weight: 400;
            }}
            #loading {{
                position: absolute;
                top: 50%;
                left: 50%;
                transform: translate(-50%, -50%);
                font-size: 13px;
                color: #94a3b8;
                background: rgba(15, 23, 42, 0.92);
                border: 1px solid #334155;
                padding: 16px 32px;
                border-radius: 8px;
                z-index: 50;
                display: flex;
                flex-direction: column;
                align-items: center;
                gap: 8px;
            }}
            .spinner {{
                width: 22px;
                height: 22px;
                border: 2px solid #334155;
                border-top-color: #38bdf8;
                border-radius: 50%;
                animation: spin 0.7s linear infinite;
            }}
            @keyframes spin {{
                to {{ transform: rotate(360deg); }}
            }}
        </style>
    </head>
    <body>
        <div class="graph-wrapper">
            <div class="graph-toolbar">
                <div class="toolbar-group">
                    <span class="toolbar-label">Layout:</span>
                    <button class="btn active" id="btn-cose" onclick="switchLayout('cose')">Force-Directed</button>
                    <button class="btn" id="btn-concentric" onclick="switchLayout('concentric')">Concentric</button>
                    <button class="btn" id="btn-breadthfirst" onclick="switchLayout('breadthfirst')">Hierarchical</button>
                    <button class="btn" id="btn-circle" onclick="switchLayout('circle')">Circle</button>
                </div>
                <div class="toolbar-group">
                    <input type="text" id="node-search" class="search-input" placeholder="Search node..." onkeyup="filterNodes(this.value)" />
                    <button class="btn" onclick="zoomIn()" title="Zoom In">+</button>
                    <button class="btn" onclick="zoomOut()" title="Zoom Out">−</button>
                    <button class="btn" onclick="fitGraph()" title="Fit to View">Fit</button>
                    <button class="btn" onclick="resetGraph()" title="Reset">Reset</button>
                </div>
            </div>
            
            <div class="canvas-area">
                <div id="cy"></div>
                <div id="loading">
                    <div class="spinner"></div>
                    <div>Simulating graph physics...</div>
                </div>
                <div id="inspector">
                    <div class="inspector-header">
                        <span class="inspector-title" id="insp-title">Node Inspector</span>
                        <button class="inspector-close" onclick="closeInspector()">✕</button>
                    </div>
                    <div id="insp-content"></div>
                </div>
            </div>
        </div>

        <script src="https://cdnjs.cloudflare.com/ajax/libs/cytoscape/3.28.1/cytoscape.min.js"></script>
        <script>
        var cy = null;
        var nodesData = {nodes_json};
        var edgesData = {edges_json};
        var currentLayoutName = 'cose';

        function initCytoscape() {{
            if (typeof cytoscape === 'undefined') {{
                document.getElementById('loading').innerHTML = '<p style="color:#ef4444;">Cytoscape CDN failed to load</p>';
                return;
            }}

            var styles = [
                {{
                    selector: 'node',
                    style: {{
                        'label': 'data(label)',
                        'color': '#f8fafc',
                        'font-family': 'Inter, system-ui, sans-serif',
                        'font-size': '11px',
                        'font-weight': '600',
                        'text-valign': 'center',
                        'text-halign': 'center',
                        'text-outline-color': '#090d16',
                        'text-outline-width': '2px',
                        'background-color': '#1e293b',
                        'border-color': '#475569',
                        'border-width': '2px',
                        'width': '50px',
                        'height': '50px',
                        'transition-property': 'background-color, border-color, width, height, opacity',
                        'transition-duration': '0.2s'
                    }}
                }},
                {{
                    selector: 'node[type="File"]',
                    style: {{
                        'shape': 'roundrectangle',
                        'background-color': '#1e293b',
                        'border-color': '#38bdf8',
                        'border-width': '2px',
                        'width': '105px',
                        'height': '38px',
                        'font-size': '10px'
                    }}
                }},
                {{
                    selector: 'node[type="Function"]',
                    style: {{
                        'shape': 'ellipse',
                        'background-color': '#0e7490',
                        'border-color': '#38bdf8',
                        'border-width': '2px',
                        'width': '44px',
                        'height': '44px'
                    }}
                }},
                {{
                    selector: 'node[type="Class"]',
                    style: {{
                        'shape': 'diamond',
                        'background-color': '#065f46',
                        'border-color': '#34d399',
                        'border-width': '2px',
                        'width': '52px',
                        'height': '52px'
                    }}
                }},
                {{
                    selector: 'node.changed',
                    style: {{
                        'background-color': '#78350f',
                        'border-color': '#f59e0b',
                        'border-width': '3px',
                        'color': '#fef3c7',
                        'text-outline-color': '#451a03',
                        'text-outline-width': '2px'
                    }}
                }},
                {{
                    selector: 'node.suspicious',
                    style: {{
                        'background-color': '#7f1d1d',
                        'border-color': '#ef4444',
                        'border-width': '3px',
                        'color': '#fee2e2',
                        'text-outline-color': '#450a0a',
                        'text-outline-width': '2px'
                    }}
                }},
                {{
                    selector: 'node.dependency',
                    style: {{
                        'background-color': '#1e1b4b',
                        'border-color': '#818cf8',
                        'border-width': '1.5px'
                    }}
                }},
                {{
                    selector: 'node:selected',
                    style: {{
                        'border-color': '#60a5fa',
                        'border-width': '4px',
                        'shadow-blur': '12px',
                        'shadow-color': '#3b82f6',
                        'shadow-opacity': '0.8'
                    }}
                }},
                {{
                    selector: 'edge',
                    style: {{
                        'line-color': '#334155',
                        'target-arrow-color': '#334155',
                        'target-arrow-shape': 'triangle',
                        'width': '1.5px',
                        'label': 'data(label)',
                        'font-size': '8px',
                        'color': '#94a3b8',
                        'text-background-color': '#0f172a',
                        'text-background-padding': '2px',
                        'text-background-opacity': '0.85',
                        'curve-style': 'bezier',
                        'arrow-scale': 0.8
                    }}
                }},
                {{
                    selector: 'edge.contains',
                    style: {{
                        'line-color': '#475569',
                        'target-arrow-color': '#475569',
                        'line-style': 'dashed',
                        'width': '1.2px'
                    }}
                }},
                {{
                    selector: 'edge.calls',
                    style: {{
                        'line-color': '#a855f7',
                        'target-arrow-color': '#a855f7',
                        'line-style': 'solid',
                        'width': '2px'
                    }}
                }},
                {{
                    selector: 'edge.imports',
                    style: {{
                        'line-color': '#10b981',
                        'target-arrow-color': '#10b981',
                        'line-style': 'dotted',
                        'width': '1.8px'
                    }}
                }},
                {{
                    selector: '.faded',
                    style: {{
                        'opacity': 0.15
                    }}
                }},
                {{
                    selector: '.highlighted',
                    style: {{
                        'opacity': 1.0,
                        'border-width': '3px'
                    }}
                }}
            ];

            cy = cytoscape({{
                container: document.getElementById('cy'),
                elements: nodesData.concat(edgesData),
                style: styles,
                wheelSensitivity: 0.15,
                boxSelectionEnabled: false
            }});

            runLayout('cose');

            // Interactive handlers
            cy.on('tap', 'node', function(evt) {{
                var node = evt.target;
                showNodeInspector(node.data());
                highlightNeighborhood(node);
            }});

            cy.on('tap', 'edge', function(evt) {{
                var edge = evt.target;
                showEdgeInspector(edge.data());
            }});

            cy.on('tap', function(evt) {{
                if (evt.target === cy) {{
                    clearHighlight();
                    closeInspector();
                }}
            }});
        }}

        function getLayoutConfig(name) {{
            if (name === 'cose') {{
                return {{
                    name: 'cose',
                    animate: true,
                    animationDuration: 700,
                    refresh: 20,
                    fit: true,
                    padding: 35,
                    componentSpacing: 70,
                    nodeRepulsion: function(node) {{ return 3500; }},
                    idealEdgeLength: function(edge) {{ return 85; }},
                    edgeElasticity: function(edge) {{ return 100; }},
                    nestingFactor: 4,
                    gravity: 60,
                    numIter: 1000,
                    initialTemp: 200,
                    coolingFactor: 0.95,
                    minTemp: 1.0
                }};
            }} else if (name === 'concentric') {{
                return {{
                    name: 'concentric',
                    animate: true,
                    animationDuration: 500,
                    fit: true,
                    padding: 35,
                    concentric: function(node) {{
                        return node.data('is_changed') ? 3 : (node.data('is_suspicious') ? 2 : 1);
                    }},
                    levelWidth: function() {{ return 1; }}
                }};
            }} else if (name === 'breadthfirst') {{
                return {{
                    name: 'breadthfirst',
                    directed: true,
                    animate: true,
                    animationDuration: 500,
                    fit: true,
                    padding: 35,
                    spacingFactor: 1.3
                }};
            }} else if (name === 'circle') {{
                return {{
                    name: 'circle',
                    animate: true,
                    animationDuration: 500,
                    fit: true,
                    padding: 35
                }};
            }}
            return {{ name: 'grid', fit: true, padding: 30 }};
        }}

        function runLayout(name) {{
            if (!cy) return;
            document.getElementById('loading').style.display = 'flex';
            var config = getLayoutConfig(name);
            var layout = cy.layout(config);
            layout.one('layoutstop', function() {{
                document.getElementById('loading').style.display = 'none';
                cy.fit(cy.elements(), 35);
            }});
            layout.run();
        }}

        function switchLayout(name) {{
            currentLayoutName = name;
            ['cose', 'concentric', 'breadthfirst', 'circle'].forEach(function(l) {{
                var btn = document.getElementById('btn-' + l);
                if (btn) btn.classList.remove('active');
            }});
            var activeBtn = document.getElementById('btn-' + name);
            if (activeBtn) activeBtn.classList.add('active');
            runLayout(name);
        }}

        function zoomIn() {{
            if (!cy) return;
            cy.zoom(cy.zoom() * 1.25);
        }}

        function zoomOut() {{
            if (!cy) return;
            cy.zoom(cy.zoom() * 0.8);
        }}

        function fitGraph() {{
            if (!cy) return;
            cy.fit(cy.elements(), 35);
        }}

        function resetGraph() {{
            if (!cy) return;
            clearHighlight();
            closeInspector();
            document.getElementById('node-search').value = '';
            runLayout(currentLayoutName);
        }}

        function filterNodes(query) {{
            if (!cy) return;
            var q = (query || '').toLowerCase().trim();
            if (!q) {{
                clearHighlight();
                return;
            }}
            cy.batch(function() {{
                cy.elements().removeClass('faded highlighted');
                var matched = cy.nodes().filter(function(n) {{
                    var label = (n.data('label') || '').toLowerCase();
                    var path = (n.data('path') || '').toLowerCase();
                    return label.indexOf(q) !== -1 || path.indexOf(q) !== -1;
                }});
                if (matched.length > 0) {{
                    cy.elements().addClass('faded');
                    matched.removeClass('faded').addClass('highlighted');
                    matched.neighborhood().removeClass('faded').addClass('highlighted');
                }}
            }});
        }}

        function highlightNeighborhood(node) {{
            if (!cy) return;
            cy.batch(function() {{
                cy.elements().addClass('faded').removeClass('highlighted');
                node.removeClass('faded').addClass('highlighted');
                node.neighborhood().removeClass('faded').addClass('highlighted');
            }});
        }}

        function clearHighlight() {{
            if (!cy) return;
            cy.batch(function() {{
                cy.elements().removeClass('faded highlighted');
            }});
        }}

        function showNodeInspector(d) {{
            var insp = document.getElementById('inspector');
            var title = document.getElementById('insp-title');
            var content = document.getElementById('insp-content');
            insp.style.display = 'block';

            title.innerText = (d.label || 'Node Details');
            
            var badgeColor = d.is_changed ? '#f59e0b' : (d.is_suspicious ? '#ef4444' : '#38bdf8');
            var badgeText = d.is_changed ? 'Changed in Commit' : (d.is_suspicious ? 'Suspicious Entity' : d.type);

            var html = '';
            html += '<div class="inspector-row"><span class="inspector-key">Role: </span><span style="color:' + badgeColor + ';font-weight:600;">' + badgeText + '</span></div>';
            html += '<div class="inspector-row"><span class="inspector-key">Type: </span><span class="inspector-val">' + (d.type || 'N/A') + '</span></div>';
            if (d.path) {{
                html += '<div class="inspector-row"><span class="inspector-key">Path: </span><span class="inspector-val" style="font-family:monospace;font-size:11px;">' + d.path + '</span></div>';
            }}
            if (d.category) {{
                html += '<div class="inspector-row"><span class="inspector-key">Category: </span><span class="inspector-val">' + d.category + '</span></div>';
            }}
            content.innerHTML = html;
        }}

        function showEdgeInspector(d) {{
            var insp = document.getElementById('inspector');
            var title = document.getElementById('insp-title');
            var content = document.getElementById('insp-content');
            insp.style.display = 'block';

            title.innerText = 'Relationship: ' + (d.type || 'Edge');
            var html = '';
            html += '<div class="inspector-row"><span class="inspector-key">Type: </span><span class="inspector-val" style="color:#a855f7;font-weight:600;">' + (d.type || 'N/A') + '</span></div>';
            html += '<div class="inspector-row"><span class="inspector-key">Source: </span><span class="inspector-val">' + d.source + '</span></div>';
            html += '<div class="inspector-row"><span class="inspector-key">Target: </span><span class="inspector-val">' + d.target + '</span></div>';
            content.innerHTML = html;
        }}

        function closeInspector() {{
            document.getElementById('inspector').style.display = 'none';
        }}

        // Initialize on load
        window.addEventListener('DOMContentLoaded', function() {{
            initCytoscape();
        }});
        // Fallback in case DOMContentLoaded already fired
        if (document.readyState === 'complete' || document.readyState === 'interactive') {{
            setTimeout(initCytoscape, 50);
        }}
        </script>
    </body>
    </html>
    """
    return html


def _render_graph_legend():
    """Render legend explaining node and edge colors."""
    with st.expander("📖 Graph Legend & Visual Conventions", expanded=False):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**Node Categories:**")
            st.markdown("- 🟠 **Amber Border** — Changed in commit (`fdb65f4`)")
            st.markdown("- 🔴 **Red Border** — Suspicious connected file")
            st.markdown("- 🔷 **Cyan Circle** — Contained Function")
            st.markdown("- 🟢 **Emerald Diamond** — Contained Class")
            st.markdown("- 🟣 **Indigo** — External Dependency")
        
        with col2:
            st.markdown("**Relationship Types:**")
            st.markdown("- ─→ **CALLS** — Function / method invocation (solid violet)")
            st.markdown("- ┈→ **CONTAINS** — File structural enclosure (dashed gray)")
            st.markdown("- ⋯→ **IMPORTS** — Module import dependency (dotted green)")
        
        with col3:
            st.markdown("**Interactive Controls:**")
            st.markdown("- **Click Node** — Opens Inspector panel with metadata")
            st.markdown("- **Hover / Click** — Focuses 1-hop connected neighborhood")
            st.markdown("- **Toolbar Buttons** — Switch Force-Directed, Concentric, or Circle layouts")
            st.markdown("- **Search Input** — Highlights matching entities in real time")


def _render_graph_info_panel(nodes: list, edges: list):
    """Render panel showing details of selected nodes and edges."""
    with st.expander("ℹ️ Inspect Graph Nodes & Relationships (Table View)", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**Sample Nodes ({min(len(nodes), 20)} of {len(nodes)}):**")
            node_items = []
            for n in nodes[:20]:
                d = n.get('data', {})
                cat = d.get('category', 'default')
                badge = "🟠 Changed" if d.get('is_changed') else ("🔴 Suspicious" if d.get('is_suspicious') else d.get('type', 'Node'))
                node_items.append(f"- **{d.get('label', 'Unknown')}** ({badge}) — `{d.get('path', '')}`")
            st.markdown("\n".join(node_items))
        
        with col2:
            st.markdown(f"**Sample Relationships ({min(len(edges), 20)} of {len(edges)}):**")
            edge_items = []
            for e in edges[:20]:
                d = e.get('data', {})
                edge_items.append(f"- `{d.get('source', '')}` ─**{d.get('type', 'REL')}**→ `{d.get('target', '')}`")
            st.markdown("\n".join(edge_items))
