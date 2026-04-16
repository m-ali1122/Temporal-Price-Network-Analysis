import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import networkx as nx
from matplotlib.colors import LinearSegmentedColormap




plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(16, 9))
fig.patch.set_facecolor('#050505')  
ax.set_facecolor('#050505')
ax.set_axis_off()


cmap_normal = LinearSegmentedColormap.from_list("economy", ["#001133", "#00d4ff"])  
cmap_crisis = LinearSegmentedColormap.from_list("crisis", ["#330000", "#ff3300"])  





cities = {
    'Karachi': (0.2, 0.1), 'Gwadar': (0.05, 0.15), 'Quetta': (0.1, 0.45),
    'Sukkur': (0.25, 0.3), 'Multan': (0.35, 0.5), 'Bahawalpur': (0.32, 0.45),
    'Lahore': (0.55, 0.65), 'Faisalabad': (0.45, 0.62), 'Sargodha': (0.42, 0.7),  
    'Islamabad': (0.48, 0.85), 'Peshawar': (0.4, 0.88), 'Gilgit': (0.6, 0.95),
    'Sialkot': (0.58, 0.7), 'Gujranwala': (0.52, 0.68), 'D.G.Khan': (0.3, 0.55),
    'Mianwali': (0.35, 0.75), 'Hyderabad': (0.22, 0.18)
}


G = nx.Graph()
for city, pos in cities.items():
    G.add_node(city, pos=np.array(pos))


base_edges = [
    ('Karachi', 'Hyderabad'), ('Hyderabad', 'Sukkur'), ('Sukkur', 'Multan'),
    ('Multan', 'Faisalabad'), ('Faisalabad', 'Lahore'), ('Lahore', 'Gujranwala'),
    ('Gujranwala', 'Islamabad'), ('Islamabad', 'Peshawar'), ('Quetta', 'Sukkur'),
    ('Gwadar', 'Karachi')
]
G.add_edges_from(base_edges)



pos = nx.get_node_attributes(G, 'pos')



nodes_glow = ax.scatter([p[0] for p in pos.values()], [p[1] for p in pos.values()],
                        s=500, c='#00d4ff', alpha=0.15, zorder=2)

nodes_core = ax.scatter([p[0] for p in pos.values()], [p[1] for p in pos.values()],
                        s=50, c='white', alpha=1.0, zorder=3)


labels = {}
for city, (x, y) in pos.items():
    labels[city] = ax.text(x, y - 0.03, city, color='white', fontsize=8,
                           ha='center', alpha=0.7, fontfamily='monospace')


edge_lines = []
for u, v in G.edges():
    x = [pos[u][0], pos[v][0]]
    y = [pos[u][1], pos[v][1]]
    line, = ax.plot(x, y, color='#004488', lw=1, alpha=0.5, zorder=1)
    edge_lines.append(line)


pulse_rings = []  
flow_arrows = []  











def update(frame):
    global edge_lines, pulse_rings

    
    if frame < 100:
        
        scale = 1 + 0.1 * np.sin(frame * 0.1)
        nodes_glow.set_sizes([500 * scale] * len(cities))
        ax.set_title(f"PHASE 1: ECONOMIC TOPOLOGY // T={frame}",
                     loc='left', color='#00d4ff', fontfamily='monospace', fontsize=14)

    
    elif 100 <= frame < 250:
        ax.set_title(f"PHASE 2: DETECTING HIDDEN CENTRALITY [TARGET: SARGODHA]",
                     loc='left', color='#ffff00', fontfamily='monospace', fontsize=14)

        
        colors = []
        sizes = []
        for city in cities:
            if city == 'Sargodha':
                colors.append('#ffff00')  
                sizes.append(1200 + 200 * np.sin(frame * 0.2))  
            elif city in ['Karachi', 'Lahore']:
                colors.append('#333333')  
                sizes.append(100)
            else:
                colors.append('#004455')
                sizes.append(300)
        nodes_glow.set_color(colors)
        nodes_glow.set_sizes(sizes)

        
        if frame % 10 == 0 and frame < 200:
            
            target = list(cities.keys())[np.random.randint(0, len(cities))]
            if target != 'Sargodha':
                x = [pos['Sargodha'][0], pos[target][0]]
                y = [pos['Sargodha'][1], pos[target][1]]
                line, = ax.plot(x, y, color='#ffff00', lw=2, alpha=0.8, zorder=0)
                edge_lines.append(line)

    
    elif 250 <= frame < 400:
        ax.set_title(f"PHASE 3: SIGNAL SOURCE IDENTIFIED [SOURCE: MULTAN]",
                     loc='left', color='#00ff00', fontfamily='monospace', fontsize=14)

        
        nodes_glow.set_color('#00ff00')

        
        if frame % 15 == 0:
            circle = plt.Circle(cities['Multan'], 0.01, color='#00ff00', fill=False, lw=2, alpha=1.0)
            ax.add_patch(circle)
            pulse_rings.append({'obj': circle, 'scale': 0.01, 'alpha': 1.0})

        
        for ring in pulse_rings:
            ring['scale'] += 0.015  
            ring['alpha'] -= 0.02  
            ring['obj'].set_radius(ring['scale'])
            ring['obj'].set_alpha(max(0, ring['alpha']))

        
        pulse_rings = [r for r in pulse_rings if r['alpha'] > 0]

    
    elif frame >= 400:
        state_text = "CRITICAL" if frame % 10 < 5 else "     "
        ax.set_title(f"PHASE 4: SYSTEM WIDE SYNCHRONIZATION // STATUS: {state_text}",
                     loc='left', color='#ff0000', fontfamily='monospace', fontsize=14)

        
        nodes_glow.set_color('#ff0000')
        nodes_core.set_color('#ffcccc')

        
        
        for _ in range(3):  
            u, v = np.random.choice(list(cities.keys()), 2, replace=False)
            x = [pos[u][0], pos[v][0]]
            y = [pos[u][1], pos[v][1]]
            line, = ax.plot(x, y, color='#ff0000', lw=0.5, alpha=0.3, zorder=0)
            edge_lines.append(line)

        
        offsets = np.random.normal(0, 0.002, (len(cities), 2))
        current_pos = np.array([pos[c] for c in cities]) + offsets
        nodes_core.set_offsets(current_pos)

    return edge_lines + [nodes_glow, nodes_core]





print("Rendering Cinematic Topology...")
ani = animation.FuncAnimation(fig, update, frames=600, interval=30, blit=False)


ani.save('pakistan_economy_decoded.mp4', writer='ffmpeg', fps=30, dpi=120,
         savefig_kwargs={'facecolor': '#050505'})
print("Done. Saved as pakistan_economy_decoded.mp4")
plt.show()