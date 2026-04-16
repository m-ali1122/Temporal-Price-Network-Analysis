import streamlit as st
import json
import networkx as nx
import streamlit.components.v1 as components


def render_dynamic_graph(G, sim_matrix=None, cities=None, theme=None):
    """
    Renders a Client-Side Graph with Vis.js physics engine.
    """
    
    # Get theme colors
    from modules.visualizer import get_theme_colors
    colors = get_theme_colors()
    
    # Prepare data
    nodes = []
    for n in G.nodes():
        nodes.append({
            "id": str(n),
            "label": str(n),
            "title": f"City: {n}"
        })

    edges = []
    edge_id = 0
    for u, v, attr in G.edges(data=True):
        weight = float(attr.get("weight", 0))
        edges.append({
            "id": f"e{edge_id}",
            "from": str(u),
            "to": str(v),
            "weight": weight,
            "value": weight
        })
        edge_id += 1
    
    if len(nodes) == 0:
        st.error("No nodes in graph!")
        return
    
    st.caption(f"📊 **Network Stats:** {len(nodes)} nodes, {len(edges)} edges")
    
    data_json = json.dumps({"nodes": nodes, "edges": edges})
    
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script type="text/javascript" src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
        <style>
            body {{
                margin: 0;
                padding: 0;
                width: 100%;
                height: 100%;
                background: {colors['bg_main']};
            }}
            #network-container {{
                width: 100%;
                height: 750px;
                border: 2px solid {colors['accent_blue']};
                background: {colors['bg_main']};
                position: relative;
            }}
            #status {{
                position: absolute;
                top: 10px;
                left: 10px;
                color: {colors['accent_green']};
                font-family: monospace;
                z-index: 1000;
                background: rgba(0,0,0,0.7);
                padding: 10px;
                border-radius: 5px;
                font-size: 12px;
            }}
            #controls {{
                position: fixed !important;
                top: 10px !important;
                right: 10px !important;
                z-index: 999999 !important;
                background: rgba(22, 27, 34, 1) !important;
                padding: 20px !important;
                border-radius: 8px !important;
                color: {colors['text_primary']} !important;
                border: 3px solid {colors['accent_green']} !important;
                box-shadow: 0 8px 24px rgba(0,255,0,0.6) !important;
                min-width: 280px !important;
                pointer-events: auto !important;
                display: block !important;
                visibility: visible !important;
                opacity: 1 !important;
            }}
            #controls .label {{
                font-size: 11px;
                letter-spacing: 1px;
                font-weight: 600;
                margin-bottom: 10px;
            }}
            #controls .val {{
                float: right;
                color: {colors['accent_blue']};
                font-family: monospace;
                font-size: 14px;
            }}
            #slider {{
                width: 100% !important;
                accent-color: {colors['accent_green']} !important;
                margin: 10px 0 !important;
                display: block !important;
                visibility: visible !important;
                opacity: 1 !important;
            }}
            #controls .hint {{
                font-size: 10px;
                color: {colors['text_primary']};
                opacity: 0.7;
                margin-top: 8px;
            }}
        </style>
    </head>
    <body>
        <div id="network-container">
            <div id="status">Loading...</div>
        </div>
        
        <!-- Controls OUTSIDE the network container -->
        <div id="controls" style="position: fixed !important; top: 10px !important; right: 10px !important; z-index: 999999 !important; background: rgba(22, 27, 34, 1) !important; padding: 20px !important; border: 3px solid {colors['accent_green']} !important; border-radius: 8px !important; color: {colors['text_primary']} !important; min-width: 280px !important; display: block !important; visibility: visible !important; opacity: 1 !important;">
            <div class="label">SIMILARITY THRESHOLD <span id="threshold-val" class="val">0.00</span></div>
            <input type="range" id="slider" min="0" max="1" step="0.01" value="0" style="display: block !important; visibility: visible !important; width: 100% !important; margin: 10px 0 !important;" />
            <div class="hint">Adjust to filter edges instantly</div>
        </div>
        
        <script>
            console.log("=== SCRIPT STARTING ===");
            
            const data = {data_json};
            console.log("Data loaded:", data);
            console.log("Nodes:", data.nodes.length);
            console.log("Edges:", data.edges.length);
            
            const statusEl = document.getElementById('status');
            const container = document.getElementById('network-container');
            const slider = document.getElementById('slider');
            const thresholdVal = document.getElementById('threshold-val');
            
            function updateStatus(msg) {{
                statusEl.textContent = msg;
                console.log("STATUS:", msg);
            }}
            
            updateStatus("Waiting for Vis.js...");
            
            // === CONVEX HULL ALGORITHM ===
            function crossProduct(o, a, b) {{
                return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
            }}
            
            function getConvexHull(points) {{
                if (points.length <= 2) return points;
                try {{
                    points.sort((a, b) => a.x === b.x ? a.y - b.y : a.x - b.x);
                    
                    const lower = [];
                    for (let p of points) {{
                        while (lower.length >= 2 && crossProduct(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {{
                            lower.pop();
                        }}
                        lower.push(p);
                    }}
                    
                    const upper = [];
                    for (let i = points.length - 1; i >= 0; i--) {{
                        const p = points[i];
                        while (upper.length >= 2 && crossProduct(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {{
                            upper.pop();
                        }}
                        upper.push(p);
                    }}
                    
                    upper.pop();
                    lower.pop();
                    return lower.concat(upper);
                }} catch (e) {{
                    console.error("Error computing hull:", e);
                    return points;
                }}
            }}
            
            // === CLUSTER DETECTION ===
            // Improved cluster detection that only considers visible edges
            function findClusters(nodes, edges, threshold) {{
                try {{
                    // Build adjacency list ONLY from visible edges that meet threshold
                    const adj = {{}};
                    const nodeIds = new Set();
                    
                    // Initialize adjacency list for all nodes
                    nodes.forEach(n => {{
                        adj[n.id] = [];
                        nodeIds.add(n.id);
                    }});
                    
                    // Only add edges that are visible AND meet threshold
                    edges.forEach(e => {{
                        // Check both hidden status and threshold
                        if (!e.hidden && e.weight !== undefined && e.weight >= threshold) {{
                            const from = String(e.from);
                            const to = String(e.to);
                            
                            // Ensure both nodes exist
                            if (nodeIds.has(from) && nodeIds.has(to)) {{
                                if (!adj[from]) adj[from] = [];
                                if (!adj[to]) adj[to] = [];
                                
                                // Avoid duplicate edges
                                if (!adj[from].includes(to)) {{
                                    adj[from].push(to);
                                }}
                                if (!adj[to].includes(from)) {{
                                    adj[to].push(from);
                                }}
                            }}
                        }}
                    }});
                    
                    // Find connected components using DFS
                    const visited = new Set();
                    const clusters = [];
                    
                    nodes.forEach(node => {{
                        const nodeId = String(node.id);
                        if (!visited.has(nodeId) && nodeIds.has(nodeId)) {{
                            const component = [];
                            const stack = [nodeId];
                            visited.add(nodeId);
                            
                            while (stack.length > 0) {{
                                const u = stack.pop();
                                component.push(u);
                                
                                // Get neighbors from adjacency list
                                if (adj[u]) {{
                                    adj[u].forEach(v => {{
                                        const vStr = String(v);
                                        if (!visited.has(vStr) && nodeIds.has(vStr)) {{
                                            visited.add(vStr);
                                            stack.push(vStr);
                                        }}
                                    }});
                                }}
                            }}
                            
                            // Only add non-empty components
                            if (component.length > 0) {{
                                clusters.push(component);
                            }}
                        }}
                    }});
                    
                    // Sort clusters by size (largest first) for consistent coloring
                    clusters.sort((a, b) => b.length - a.length);
                    
                    return clusters;
                }} catch (e) {{
                    console.error("Error finding clusters:", e);
                    return [];
                }}
            }}
            
            function getClusterColor(index) {{
                // Ultra-vibrant, maximally distinct colors for perfect clarity
                // Each color is chosen to be easily distinguishable from others
                const colors = [
                    'rgba(255, 59, 48, 0.45)',     // Bright Red (Apple Red)
                    'rgba(52, 199, 89, 0.45)',    // Bright Green (Apple Green)
                    'rgba(0, 122, 255, 0.45)',    // Bright Blue (Apple Blue)
                    'rgba(255, 204, 0, 0.45)',    // Bright Yellow
                    'rgba(175, 82, 222, 0.45)',   // Bright Purple
                    'rgba(255, 149, 0, 0.45)',    // Bright Orange
                    'rgba(88, 86, 214, 0.45)',    // Indigo
                    'rgba(255, 45, 85, 0.45)',    // Pink
                    'rgba(90, 200, 250, 0.45)',   // Sky Blue
                    'rgba(100, 210, 255, 0.45)',  // Light Blue
                    'rgba(52, 211, 153, 0.45)',   // Teal
                    'rgba(255, 159, 10, 0.45)',   // Amber
                    'rgba(255, 69, 58, 0.45)',    // Coral
                    'rgba(50, 173, 230, 0.45)',   // Cyan
                    'rgba(191, 90, 242, 0.45)',   // Violet
                    'rgba(255, 214, 10, 0.45)'    // Gold
                ];
                return colors[index % colors.length];
            }}
            
            function getClusterStrokeColor(index) {{
                // Ultra-bright, fully opaque strokes for maximum visibility
                const colors = [
                    'rgba(255, 59, 48, 1.0)',     // Bright Red
                    'rgba(52, 199, 89, 1.0)',     // Bright Green
                    'rgba(0, 122, 255, 1.0)',     // Bright Blue
                    'rgba(255, 204, 0, 1.0)',     // Bright Yellow
                    'rgba(175, 82, 222, 1.0)',    // Bright Purple
                    'rgba(255, 149, 0, 1.0)',     // Bright Orange
                    'rgba(88, 86, 214, 1.0)',     // Indigo
                    'rgba(255, 45, 85, 1.0)',     // Pink
                    'rgba(90, 200, 250, 1.0)',    // Sky Blue
                    'rgba(100, 210, 255, 1.0)',   // Light Blue
                    'rgba(52, 211, 153, 1.0)',    // Teal
                    'rgba(255, 159, 10, 1.0)',    // Amber
                    'rgba(255, 69, 58, 1.0)',     // Coral
                    'rgba(50, 173, 230, 1.0)',    // Cyan
                    'rgba(191, 90, 242, 1.0)',    // Violet
                    'rgba(255, 214, 10, 1.0)'     // Gold
                ];
                return colors[index % colors.length];
            }}
            
            function getClusterGlowColor(index) {{
                // Enhanced glow matching the fill colors
                const colors = [
                    'rgba(255, 59, 48, 0.2)',
                    'rgba(52, 199, 89, 0.2)',
                    'rgba(0, 122, 255, 0.2)',
                    'rgba(255, 204, 0, 0.2)',
                    'rgba(175, 82, 222, 0.2)',
                    'rgba(255, 149, 0, 0.2)',
                    'rgba(88, 86, 214, 0.2)',
                    'rgba(255, 45, 85, 0.2)',
                    'rgba(90, 200, 250, 0.2)',
                    'rgba(100, 210, 255, 0.2)',
                    'rgba(52, 211, 153, 0.2)',
                    'rgba(255, 159, 10, 0.2)',
                    'rgba(255, 69, 58, 0.2)',
                    'rgba(50, 173, 230, 0.2)',
                    'rgba(191, 90, 242, 0.2)',
                    'rgba(255, 214, 10, 0.2)'
                ];
                return colors[index % colors.length];
            }}
            
            let currentThreshold = 0.0;
            
            // Wait for vis library
            function init() {{
                try {{
                    if (typeof vis === 'undefined' || !vis.Network) {{
                        updateStatus("ERROR: Vis.js not loaded");
                        console.error("Vis.js library not found!");
                        return;
                    }}
                    
                    updateStatus("Vis.js loaded! Creating network...");
                    console.log("Vis.js found, creating network...");
                    
                    // Create datasets
                    const nodes = new vis.DataSet(data.nodes);
                    const edges = new vis.DataSet(data.edges);
                    
                    console.log("Datasets created");
                    
                    // Options
                    const options = {{
                        nodes: {{
                            shape: 'dot',
                            size: 20,
                            font: {{
                                color: '{colors['text_primary']}',
                                size: 14
                            }},
                            color: {{
                                background: '{colors['accent_blue']}',
                                border: '{colors['accent_green']}'
                            }},
                            shadow: true
                        }},
                        edges: {{
                            color: {{
                                color: '{colors['border']}',
                                opacity: 0.6
                            }},
                            width: 2,
                            smooth: {{
                                type: 'continuous'
                            }}
                        }},
                        physics: {{
                            enabled: true,
                            stabilization: {{
                                enabled: true,
                                iterations: 200,
                                fit: true,
                                updateInterval: 50
                            }},
                            barnesHut: {{
                                gravitationalConstant: -2000,
                                centralGravity: 0.1,
                                springLength: 200,
                                springConstant: 0.04,
                                damping: 0.15,
                                avoidOverlap: 0.5
                            }},
                            maxVelocity: 15,
                            minVelocity: 0.01,
                            timestep: 0.2
                        }},
                        interaction: {{
                            hover: true,
                            dragNodes: true,
                            zoomView: true,
                            dragView: true,
                            selectConnectedEdges: false
                        }},
                        configure: {{
                            enabled: false
                        }}
                    }};
                    
                    // Ensure controls are visible - use fixed positioning
                    const controlsEl = document.getElementById('controls');
                    console.log("Controls element:", controlsEl);
                    if (controlsEl) {{
                        controlsEl.style.cssText = 'position: fixed !important; top: 10px !important; right: 10px !important; z-index: 999999 !important; display: block !important; visibility: visible !important; opacity: 1 !important; background: rgba(22, 27, 34, 1) !important; padding: 20px !important; border: 4px solid {colors['accent_green']} !important; border-radius: 8px !important;';
                        console.log("Controls element found and styled with FIXED positioning");
                        console.log("Controls computed style:", window.getComputedStyle(controlsEl).display);
                    }} else {{
                        console.error("Controls element NOT FOUND!");
                    }}
                    
                    // Also check slider directly
                    console.log("Slider element:", slider);
                    if (slider) {{
                        console.log("Slider found, making visible");
                        slider.style.cssText = 'display: block !important; visibility: visible !important; opacity: 1 !important; width: 100% !important;';
                    }}
                    
                    // Create network
                    const network = new vis.Network(container, {{
                        nodes: nodes,
                        edges: edges
                    }}, options);
                    
                    console.log("Network created!");
                    updateStatus("Network created! Stabilizing...");
                    
                    // === DRAW CONVEX HULLS AROUND CLUSTERS ===
                    network.on("beforeDrawing", function(ctx) {{
                        try {{
                            if (!network || !nodes || !edges) return;
                            
                            const positions = network.getPositions();
                            if (!positions) return;
                            
                            const allNodes = nodes.get();
                            const allEdges = edges.get();
                            
                            // Get clusters - only considering visible edges
                            const clusters = findClusters(allNodes, allEdges, currentThreshold);
                            
                            // Debug: log cluster info (only log occasionally to avoid spam)
                            if (Math.random() < 0.01) {{  // Log 1% of the time
                                console.log(`Clusters: ${{clusters.length}} at threshold ${{currentThreshold.toFixed(2)}}`);
                                clusters.forEach((c, i) => {{
                                    console.log(`  Cluster ${{i}}: ${{c.length}} nodes - Color: ${{getClusterColor(i)}}`);
                                }});
                            }}
                            
                            // Draw each cluster with a unique color
                            // Each distinct connected component gets its own color
                            clusters.forEach((cluster, idx) => {{
                                // Skip single nodes (they don't need hulls)
                                if (cluster.length < 2) return;
                                
                                // Get positions for all nodes in this cluster
                                const points = cluster.map(id => {{
                                    const pos = positions[String(id)];
                                    return pos ? {{ x: pos.x, y: pos.y }} : null;
                                }}).filter(p => p !== null);
                                
                                if (points.length < 2) return;
                                
                                // Assign unique color based on cluster index
                                // This ensures each distinct connected component gets a different color
                                const fillColor = getClusterColor(idx);
                                const strokeColor = getClusterStrokeColor(idx);
                                const glowColor = getClusterGlowColor(idx);
                                
                                // Draw glow effect (outer shadow)
                                ctx.shadowBlur = 20;
                                ctx.shadowColor = strokeColor;
                                
                                ctx.fillStyle = fillColor;
                                ctx.strokeStyle = strokeColor;
                                ctx.lineWidth = 5;
                                ctx.lineJoin = 'round';
                                ctx.lineCap = 'round';
                                
                                if (cluster.length === 2) {{
                                    // Draw thick "pill" shape for pairs with glow
                                    const dx = points[1].x - points[0].x;
                                    const dy = points[1].y - points[0].y;
                                    const dist = Math.sqrt(dx * dx + dy * dy);
                                    const angle = Math.atan2(dy, dx);
                                    
                                    ctx.save();
                                    ctx.translate(points[0].x, points[0].y);
                                    ctx.rotate(angle);
                                    
                                    // Outer glow
                                    ctx.shadowBlur = 25;
                                    ctx.shadowColor = glowColor;
                                    ctx.beginPath();
                                    ctx.ellipse(0, 0, Math.max(dist / 2, 25), 30, 0, 0, 2 * Math.PI);
                                    ctx.fillStyle = glowColor;
                                    ctx.fill();
                                    
                                    // Main shape
                                    ctx.shadowBlur = 15;
                                    ctx.shadowColor = strokeColor;
                                    ctx.beginPath();
                                    ctx.ellipse(0, 0, Math.max(dist / 2, 22), 28, 0, 0, 2 * Math.PI);
                                    ctx.fillStyle = fillColor;
                                    ctx.fill();
                                    ctx.strokeStyle = strokeColor;
                                    ctx.stroke();
                                    
                                    ctx.restore();
                                }} else {{
                                    // Draw convex hull for 3+ nodes with smooth curves and glow
                                    const hull = getConvexHull(points);
                                    if (hull && hull.length >= 3) {{
                                        // Outer glow layer
                                        ctx.shadowBlur = 30;
                                        ctx.shadowColor = glowColor;
                                        ctx.beginPath();
                                        ctx.moveTo(hull[0].x, hull[0].y);
                                        for (let i = 1; i < hull.length; i++) {{
                                            const curr = hull[i];
                                            const next = hull[(i + 1) % hull.length];
                                            const midX = (curr.x + next.x) / 2;
                                            const midY = (curr.y + next.y) / 2;
                                            ctx.quadraticCurveTo(curr.x, curr.y, midX, midY);
                                        }}
                                        ctx.closePath();
                                        ctx.fillStyle = glowColor;
                                        ctx.fill();
                                        
                                        // Main shape with smooth bezier curves
                                        ctx.shadowBlur = 20;
                                        ctx.shadowColor = strokeColor;
                                        ctx.beginPath();
                                        ctx.moveTo(hull[0].x, hull[0].y);
                                        
                                        for (let i = 1; i < hull.length; i++) {{
                                            const curr = hull[i];
                                            const next = hull[(i + 1) % hull.length];
                                            const prev = i > 0 ? hull[i - 1] : hull[hull.length - 1];
                                            
                                            // Smooth bezier control points
                                            const cp1x = curr.x + (curr.x - prev.x) * 0.25;
                                            const cp1y = curr.y + (curr.y - prev.y) * 0.25;
                                            const cp2x = curr.x + (next.x - curr.x) * 0.25;
                                            const cp2y = curr.y + (next.y - curr.y) * 0.25;
                                            
                                            if (i === 1) {{
                                                ctx.quadraticCurveTo(cp1x, cp1y, curr.x, curr.y);
                                            }} else {{
                                                ctx.bezierCurveTo(cp1x, cp1y, cp2x, cp2y, (curr.x + next.x) / 2, (curr.y + next.y) / 2);
                                            }}
                                        }}
                                        ctx.closePath();
                                        ctx.fillStyle = fillColor;
                                        ctx.fill();
                                        ctx.strokeStyle = strokeColor;
                                        ctx.stroke();
                                    }}
                                }}
                                
                                // Reset shadow
                                ctx.shadowBlur = 0;
                                ctx.shadowColor = 'transparent';
                            }});
                        }} catch (e) {{
                            console.error("Error drawing hulls:", e);
                        }}
                    }});
                    
                    // Force controls to top after network creation - multiple attempts
                    setTimeout(() => {{
                        if (controlsEl) {{
                            controlsEl.style.zIndex = '99999';
                            controlsEl.style.display = 'block';
                            controlsEl.style.visibility = 'visible';
                            console.log("Controls forced to top (attempt 1)");
                        }}
                    }}, 100);
                    
                    setTimeout(() => {{
                        if (controlsEl) {{
                            controlsEl.style.zIndex = '99999';
                            controlsEl.style.display = 'block';
                            console.log("Controls forced to top (attempt 2)");
                        }}
                    }}, 500);
                    
                    // Also ensure canvas doesn't cover controls
                    network.once("afterDrawing", function() {{
                        if (controlsEl) {{
                            controlsEl.style.zIndex = '99999';
                            console.log("Controls z-index set after drawing");
                        }}
                        // Lower canvas z-index so controls appear on top
                        const canvas = container.querySelector('canvas');
                        if (canvas) {{
                            canvas.style.zIndex = '1';
                            console.log("Canvas z-index lowered to 1");
                        }}
                    }});
                    
                    // Events
                    network.once("stabilizationEnd", function() {{
                        updateStatus("READY!");
                        console.log("Network stabilized!");
                        // Final check - ensure controls are on top
                        if (controlsEl) {{
                            controlsEl.style.zIndex = '99999';
                            controlsEl.style.display = 'block';
                            console.log("Controls final check - z-index 99999");
                        }}
                    }});
                    
                    network.on("stabilizationProgress", function(params) {{
                        updateStatus(`Stabilizing: ${{params.iterations}}/100`);
                    }});
                    
                    // Slider
                    if (slider) {{
                        slider.style.display = 'block';
                        slider.style.visibility = 'visible';
                        slider.style.opacity = '1';
                        console.log("Slider element found:", slider);
                        
                        slider.oninput = function() {{
                            currentThreshold = parseFloat(this.value);
                            if (thresholdVal) thresholdVal.textContent = currentThreshold.toFixed(2);
                            
                            const updates = [];
                            edges.get().forEach(edge => {{
                                const shouldHide = edge.weight < currentThreshold;
                                if (edge.hidden !== shouldHide) {{
                                    updates.push({{ id: edge.id, hidden: shouldHide }});
                                }}
                            }});
                            
                            if (updates.length > 0) {{
                                edges.update(updates);
                                
                                // Don't restart physics - just let it smoothly adjust
                                // This prevents the whole network from jumping
                                network.setOptions({{
                                    physics: {{
                                        enabled: true,
                                        stabilization: false  // Don't restart stabilization
                                    }}
                                }}, false);
                                
                                // Redraw to update blobs
                                network.redraw();
                            }}
                        }};
                        
                        // Initialize
                        slider.value = 0;
                        slider.oninput();
                        console.log("Slider initialized");
                    }} else {{
                        console.error("Slider element not found!");
                    }}
                    
                }} catch (error) {{
                    updateStatus("ERROR: " + error.message);
                    console.error("Error:", error);
                }}
            }}
            
            // Try to init immediately
            if (typeof vis !== 'undefined' && vis.Network) {{
                console.log("Vis.js already loaded");
                init();
            }} else {{
                console.log("Waiting for Vis.js...");
                let attempts = 0;
                const checkInterval = setInterval(function() {{
                    attempts++;
                    if (typeof vis !== 'undefined' && vis.Network) {{
                        clearInterval(checkInterval);
                        console.log("Vis.js loaded after", attempts, "attempts");
                        init();
                    }} else if (attempts > 200) {{
                        clearInterval(checkInterval);
                        updateStatus("ERROR: Vis.js failed to load");
                        console.error("Vis.js library failed to load after 20 seconds");
                    }}
                }}, 100);
            }}
        </script>
    </body>
    </html>
    """
    
    components.html(html_code, height=760, scrolling=False)
