"""
PyVis-based physics network visualization module.

Provides bouncy, interactive force-directed graph visualizations with physics simulation.
"""

import streamlit as st
import networkx as nx
from pyvis.network import Network
import streamlit.components.v1 as components
import os
import tempfile


def render_physics_graph(G, threshold, theme='dark', cities=None, deg=None):
    """
    Renders a 'Bouncy' Physics-based graph using PyVis.
    
    Creates an interactive force-directed graph where nodes float, bounce, and settle
    into stable positions. Users can drag nodes to rearrange the network in real-time.
    
    Args:
        G: NetworkX graph object
        threshold: Similarity threshold value (for display)
        theme: Theme ('dark' or 'light')
        cities: Optional list of city names (for labels)
        deg: Optional dictionary of {node: degree} (for node sizing)
        
    Returns:
        None (renders directly to Streamlit)
    """
    if G.number_of_nodes() == 0:
        st.warning("No nodes to display.")
        return
    
    # Theme colors
    if theme == 'dark':
        bg_color = "#0e1117"
        node_bg = "#161b22"
        node_border = "#2ea043"
        node_highlight_bg = "#1f6feb"
        node_highlight_border = "#58a6ff"
        edge_color = "#30363d"
        edge_highlight = "#58a6ff"
        font_color = "#c9d1d9"
    else:
        bg_color = "#fafbfc"
        node_bg = "#ffffff"
        node_border = "#059669"
        node_highlight_bg = "#0969da"
        node_highlight_border = "#0969da"
        edge_color = "#d1d5da"
        edge_highlight = "#0969da"
        font_color = "#1a202c"
    
    # 1. Initialize PyVis Network
    net = Network(
        height="700px",
        width="100%",
        bgcolor=bg_color,
        font_color=font_color,
        directed=False
    )
    
    # 2. Add nodes with sizing based on degree
    for node in G.nodes():
        node_label = str(node)
        
        # Calculate node size based on degree
        if deg and node in deg:
            # Scale degree to reasonable size (10-40 pixels)
            node_degree = deg[node]
            node_size = max(10, min(40, 15 + 25 * node_degree))
        else:
            node_size = 20
        
        # Add node to network
        net.add_node(
            node_label,
            label=node_label,
            size=node_size,
            color={
                "background": node_bg,
                "border": node_border,
                "highlight": {
                    "background": node_highlight_bg,
                    "border": node_highlight_border
                }
            },
            font={"face": "JetBrains Mono", "size": 12}
        )
    
    # 3. Add edges with weights
    for edge in G.edges(data=True):
        source, target = edge[0], edge[1]
        weight = edge[2].get('weight', 1.0) if len(edge) > 2 else 1.0
        
        # Edge width based on weight (normalized)
        edge_width = max(1, min(5, 1 + 4 * weight))
        
        net.add_edge(
            str(source),
            str(target),
            value=edge_width,
            color=edge_color,
            highlight=edge_highlight
        )
    
    # 4. Configure Physics Options for "Bouncy" Behavior
    # This configuration gives that floating/breathing feel
    physics_config = f"""
    var options = {{
      "nodes": {{
        "borderWidth": 2,
        "color": {{
          "border": "{node_border}",
          "background": "{node_bg}",
          "highlight": {{
            "border": "{node_highlight_border}",
            "background": "{node_highlight_bg}"
          }}
        }},
        "font": {{ "color": "{font_color}", "face": "JetBrains Mono", "size": 12 }},
        "shadow": {{ "enabled": true, "color": "rgba(0,0,0,0.3)", "size": 5 }},
        "scaling": {{
          "min": 10,
          "max": 40
        }}
      }},
      "edges": {{
        "color": {{ "color": "{edge_color}", "highlight": "{edge_highlight}" }},
        "smooth": {{ "type": "continuous", "roundness": 0.5 }},
        "width": 1,
        "shadow": {{ "enabled": true }}
      }},
      "physics": {{
        "forceAtlas2Based": {{
          "gravitationalConstant": -50,
          "centralGravity": 0.01,
          "springLength": 100,
          "springConstant": 0.08,
          "damping": 0.4,
          "avoidOverlap": 0.5
        }},
        "maxVelocity": 50,
        "minVelocity": 0.1,
        "solver": "forceAtlas2Based",
        "timestep": 0.35,
        "stabilization": {{
          "enabled": true,
          "iterations": 150,
          "updateInterval": 25
        }}
      }},
      "interaction": {{
        "hover": true,
        "tooltipDelay": 100,
        "hideEdgesOnDrag": false,
        "hideNodesOnDrag": false
      }}
    }}
    """
    
    net.set_options(physics_config)
    
    # 5. Save to temporary file and render
    try:
        # Use temporary file for better cleanup
        with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False, encoding='utf-8') as tmp_file:
            tmp_path = tmp_file.name
        
        net.save_graph(tmp_path)
        
        # Read the HTML file
        with open(tmp_path, 'r', encoding='utf-8') as f:
            source_code = f.read()
        
        # Inject custom styling for better integration
        custom_style = f"""
        <style>
            body {{
                margin: 0;
                padding: 0;
                background-color: {bg_color};
            }}
            #mynetworkid {{
                background-color: {bg_color} !important;
            }}
        </style>
        """
        
        # Insert custom style before </head>
        if '</head>' in source_code:
            source_code = source_code.replace('</head>', custom_style + '</head>')
        else:
            # If no head tag, insert at beginning
            source_code = custom_style + source_code
        
        # Render using Streamlit Components
        components.html(source_code, height=710, scrolling=False)
        
        # Clean up temporary file
        try:
            os.remove(tmp_path)
        except:
            pass  # Ignore cleanup errors
        
    except Exception as e:
        st.error(f"Graph visualization error: {e}")
        import traceback
        st.code(traceback.format_exc())


def render_physics_graph_with_communities(G, threshold, theme='dark', cities=None, deg=None, communities=None):
    """
    Enhanced version that colors nodes by community membership.
    
    Args:
        G: NetworkX graph
        threshold: Similarity threshold
        theme: Theme ('dark' or 'light')
        cities: Optional list of city names
        deg: Optional degree dictionary
        communities: Optional dict mapping node -> community_id
        
    Returns:
        None (renders directly to Streamlit)
    """
    if G.number_of_nodes() == 0:
        st.warning("No nodes to display.")
        return
    
    # Theme colors
    if theme == 'dark':
        bg_color = "#0e1117"
        edge_color = "#30363d"
        edge_highlight = "#58a6ff"
        font_color = "#c9d1d9"
        # Community colors (distinct palette)
        community_colors = [
            "#58a6ff", "#2ea043", "#f85149", "#d29922", 
            "#a371f7", "#1f6feb", "#0969da", "#8b949e"
        ]
    else:
        bg_color = "#fafbfc"
        edge_color = "#d1d5da"
        edge_highlight = "#0969da"
        font_color = "#1a202c"
        community_colors = [
            "#0969da", "#1a7f37", "#cf222e", "#9a6700",
            "#8250df", "#0969da", "#0550ae", "#57606a"
        ]
    
    # Initialize PyVis Network
    net = Network(
        height="700px",
        width="100%",
        bgcolor=bg_color,
        font_color=font_color,
        directed=False
    )
    
    # Add nodes with community-based coloring
    for node in G.nodes():
        node_label = str(node)
        
        # Get community color
        if communities and node in communities:
            comm_id = communities[node]
            node_color = community_colors[comm_id % len(community_colors)]
        else:
            node_color = community_colors[0]
        
        # Calculate node size
        if deg and node in deg:
            node_degree = deg[node]
            node_size = max(10, min(40, 15 + 25 * node_degree))
        else:
            node_size = 20
        
        net.add_node(
            node_label,
            label=node_label,
            size=node_size,
            color={
                "background": node_color,
                "border": node_color,
                "highlight": {
                    "background": edge_highlight,
                    "border": edge_highlight
                }
            },
            font={"face": "JetBrains Mono", "size": 12}
        )
    
    # Add edges
    for edge in G.edges(data=True):
        source, target = edge[0], edge[1]
        weight = edge[2].get('weight', 1.0) if len(edge) > 2 else 1.0
        edge_width = max(1, min(5, 1 + 4 * weight))
        
        net.add_edge(
            str(source),
            str(target),
            value=edge_width,
            color=edge_color,
            highlight=edge_highlight
        )
    
    # Physics configuration (same as above)
    physics_config = f"""
    var options = {{
      "nodes": {{
        "borderWidth": 2,
        "font": {{ "color": "{font_color}", "face": "JetBrains Mono", "size": 12 }},
        "shadow": {{ "enabled": true }},
        "scaling": {{ "min": 10, "max": 40 }}
      }},
      "edges": {{
        "color": {{ "color": "{edge_color}", "highlight": "{edge_highlight}" }},
        "smooth": {{ "type": "continuous", "roundness": 0.5 }},
        "width": 1,
        "shadow": {{ "enabled": true }}
      }},
      "physics": {{
        "forceAtlas2Based": {{
          "gravitationalConstant": -50,
          "centralGravity": 0.01,
          "springLength": 100,
          "springConstant": 0.08,
          "damping": 0.4,
          "avoidOverlap": 0.5
        }},
        "maxVelocity": 50,
        "minVelocity": 0.1,
        "solver": "forceAtlas2Based",
        "timestep": 0.35,
        "stabilization": {{
          "enabled": true,
          "iterations": 150,
          "updateInterval": 25
        }}
      }},
      "interaction": {{
        "hover": true,
        "tooltipDelay": 100
      }}
    }}
    """
    
    net.set_options(physics_config)
    
    # Save and render
    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False, encoding='utf-8') as tmp_file:
            tmp_path = tmp_file.name
        
        net.save_graph(tmp_path)
        
        with open(tmp_path, 'r', encoding='utf-8') as f:
            source_code = f.read()
        
        custom_style = f"""
        <style>
            body {{ margin: 0; padding: 0; background-color: {bg_color}; }}
            #mynetworkid {{ background-color: {bg_color} !important; }}
        </style>
        """
        
        if '</head>' in source_code:
            source_code = source_code.replace('</head>', custom_style + '</head>')
        else:
            source_code = custom_style + source_code
        
        components.html(source_code, height=710, scrolling=False)
        
        try:
            os.remove(tmp_path)
        except:
            pass
        
    except Exception as e:
        st.error(f"Graph visualization error: {e}")






