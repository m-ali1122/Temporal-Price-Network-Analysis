import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import networkx as nx
import numpy as np
import contextily as ctx
from sklearn.metrics.pairwise import haversine_distances
from math import radians
import os
import requests

# =========================================
# 1. Data Setup: Map and 100+ Cities
# =========================================

# --- Robust Map Download ---
map_filename = "ne_50m_admin_0_countries.zip"  # Using higher res (50m) for better detail
map_url = "https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_countries.zip"

if not os.path.exists(map_filename):
    print(f"Downloading high-res map data...")
    try:
        response = requests.get(map_url)
        response.raise_for_status()
        with open(map_filename, 'wb') as f:
            f.write(response.content)
    except Exception as e:
        print(f"Failed to download map: {e}. Check internet.")
        exit()

try:
    world = gpd.read_file(map_filename)
    pakistan = world[world['NAME'] == "Pakistan"]
    # Reproject to Web Mercator for contextily base maps
    pakistan = pakistan.to_crs(epsg=3857)
except Exception as e:
    print(f"Error reading map data: {e}")
    exit()

# --- Large Dataset of Pakistani Cities (Approx 100 Nodes) ---
# Format: "CityName": (Longitude, Latitude)
cities_data = {
    'Islamabad': (73.0479, 33.6844), 'Karachi': (67.0011, 24.8607), 'Lahore': (74.3587, 31.5204),
    'Peshawar': (71.5249, 34.0151), 'Quetta': (66.9750, 30.1798), 'Multan': (71.5216, 30.1575),
    'Faisalabad': (73.1350, 31.4504), 'Rawalpindi': (73.0479, 33.5651), 'Gujranwala': (74.1905, 32.1877),
    'Sialkot': (74.5310, 32.4945), 'Bahawalpur': (71.6326, 29.3544), 'Sargodha': (72.6711, 32.0740),
    'Sukkur': (68.8526, 27.7131), 'Larkana': (68.2056, 27.5590), 'Sheikhupura': (73.9783, 31.7167),
    'Jhang': (72.3288, 31.2780), 'Rahim Yar Khan': (70.3157, 28.4212), 'Guérat': (74.0817, 32.5737),
    'Mardan': (72.0232, 34.1989), 'Kasur': (74.4133, 31.1177), 'Dera Ghazi Khan': (70.6342, 30.0489),
    'Sahiwal': (73.1114, 30.6682), 'Nawabshah': (68.4100, 26.2442), 'Mingora': (72.3652, 34.7717),
    'Okara': (73.4507, 30.8014), 'Mirpur Khas': (69.0110, 25.5276), 'Chiniot': (72.9930, 31.7200),
    'Kamoke': (74.2267, 31.9772), 'Hafizabad': (73.6850, 32.0679), 'Sadiqabad': (70.1261, 28.3062),
    'Burewala': (72.6489, 30.1667), 'Jacobabad': (68.4389, 28.2835), 'Muzaffargarh': (71.1922, 30.0754),
    'Muridke': (74.2567, 31.8025), 'Jhelum': (73.7257, 32.9405), 'Shikarpur': (68.6382, 27.9556),
    'Khuzdar': (66.6135, 27.8164), 'Hangu': (71.0617, 33.5333), 'Dera Ismail Khan': (70.9019, 31.8281),
    'Chaman': (66.4518, 30.9210), 'Kharanian': (74.1310, 32.8112), 'Gwadar': (62.3225, 25.1216),
    'Turbat': (63.0716, 26.0012), 'Panjgur': (64.1126, 26.9644), 'Zhob': (69.4493, 31.3417),
    'Loralai': (68.5965, 30.3705), 'Sibi': (67.8765, 29.5448), 'Nushki': (66.0102, 29.5542),
    'Dalbandin': (64.4033, 28.8886), 'Taftan': (61.5852, 28.9650), 'Chitral': (71.7858, 35.8511),
    'Dir': (71.9396, 35.2074), 'Timergara': (71.8477, 34.8276), 'Mansehra': (73.1975, 34.3333),
    'Abbottabad': (73.2215, 34.1688), 'Haripur': (72.9346, 33.9946), 'Swabi': (72.4704, 34.1182),
    'Nowshera': (71.9805, 34.0153), 'Kohat': (71.4493, 33.5820), 'Bannu': (70.6055, 32.9910),
    'Lakki Marwat': (70.9116, 32.6072), 'Tank': (70.3792, 32.2217), 'Wana': (69.5709, 32.2989),
    'Parachinar': (70.1011, 33.8992), 'Miranshah': (70.0733, 32.9746), 'Gilgit': (74.3081, 35.9208),
    'Skardu': (75.6421, 35.2980), 'Chilas': (74.1007, 35.4216), 'Muzaffarabad': (73.4815, 34.3635),
    'Mirpur AJK': (73.7500, 33.1333), 'Kotli': (73.9000, 33.5167), 'Rawalakot': (73.7608, 33.8584),
    'Athmuqam': (73.9029, 34.5717), 'Khaplu': (76.3333, 35.1667), 'Hunza Aliabad': (74.6176, 36.3167),
    'Pasni': (63.4727, 25.2638), 'Ormara': (64.6333, 25.2000), 'Jiwani': (61.7420, 25.0493),
    'Umarkot': (69.7365, 25.3616), 'Mithi': (69.8007, 24.7370), 'Badin': (68.8383, 24.6558),
    'Thatta': (67.9270, 24.7474), 'Jamshoro': (68.2672, 25.4304), 'Dadu': (67.7741, 26.7303),
    'Khairpur': (68.7618, 27.5295), 'Ghotki': (69.3235, 28.0060), 'Kandhkot': (69.1847, 28.2453),
    'Attock': (72.3667, 33.7667), 'Chakwal': (72.8588, 32.9304), 'Mianwali': (71.5571, 32.5839),
    'Bhakkar': (71.0645, 31.6252), 'Layyah': (70.9445, 30.9649), 'Vehari': (72.3489, 30.0419),
    'Lodhran': (71.6333, 29.5333), 'Khanewal': (71.9298, 30.3017), 'Toba Tek Singh': (72.4829, 30.9738),
    'Havelian': (73.1588, 34.0550), 'Taxila': (72.8357, 33.7370), 'Murree': (73.3903, 33.9070)
}

# =========================================
# 2. Graph Construction (High Connectivity)
# =========================================
G = nx.Graph()

# Separate coords and names for vectorized calculation
city_names = list(cities_data.keys())
coords_deg = np.array(list(cities_data.values()))

# Add nodes to graph
for name, (lon, lat) in cities_data.items():
    G.add_node(name, pos=(lon, lat))

# Calculate distance between all pairs of cities
# Convert to radians for Haversine formula
coords_rad = np.radians(coords_deg[:, [1, 0]])  # Lat, Lon order for sklearn
dist_matrix = haversine_distances(coords_rad, coords_rad) * 6371000 / 1000  # result in km

# Define Connection Threshold: Connect cities within X km of each other
# A smaller number makes isolated clusters, larger number makes a giant hairball.
# 250km provides a good dense regional network aesthetic for Pakistan's scale.
DISTANCE_THRESHOLD_KM = 250

connections = []
for i in range(len(city_names)):
    for j in range(i + 1, len(city_names)):
        if dist_matrix[i][j] < DISTANCE_THRESHOLD_KM:
            connections.append((city_names[i], city_names[j]))
            G.add_edge(city_names[i], city_names[j])

print(f"Generated {len(city_names)} nodes and {len(connections)} edges based on proximity.")

# =========================================
# 3. Aesthetic Plot Setup (Dark Theme)
# =========================================
# Use a dark style for matplotlib
plt.style.use('dark_background')

fig, ax = plt.subplots(figsize=(12, 12))
ax.set_axis_off()
# Tight layout to remove bezels
fig.tight_layout(pad=0)

# Plot the Pakistan shapefile faintly as a boundary guide
pakistan.plot(ax=ax, facecolor='none', edgecolor='cyan', linewidth=0.8, alpha=0.3, zorder=2)

# Add Dark Matter Basemap (Satellite-like aesthetic)
try:
    ctx.add_basemap(ax, crs=pakistan.crs.to_string(), source=ctx.providers.CartoDB.DarkMatter, zoom=6)
except Exception as e:
    print(f"Could not fetch basemap tiles (internet needed): {e}. Continuing without them.")

# Plot City Nodes (Glowing dots)
node_lons = [coords_deg[i][0] for i in range(len(city_names))]
node_lats = [coords_deg[i][1] for i in range(len(city_names))]

# Transform node coordinates to Web Mercator for plotting over the basemap
node_points = gpd.points_from_xy(node_lons, node_lats, crs="EPSG:4326").to_crs(epsg=3857)
ax.scatter(node_points.x, node_points.y, color='#00ffff', s=25, alpha=0.8, zorder=5, edgecolors='white', linewidth=0.5)

# Pre-calculate line start/end points in projected CRS
line_data_storage = []
for city_a, city_b in connections:
    start_geo = cities_data[city_a]
    end_geo = cities_data[city_b]

    # Project start/end points
    p_start = gpd.points_from_xy([start_geo[0]], [start_geo[1]], crs="EPSG:4326").to_crs(epsg=3857)
    p_end = gpd.points_from_xy([end_geo[0]], [end_geo[1]], crs="EPSG:4326").to_crs(epsg=3857)

    line_data_storage.append({
        'x_start': p_start[0].x, 'y_start': p_start[0].y,
        'x_end': p_end[0].x, 'y_end': p_end[0].y,
        'line_artist': ax.plot([], [], color='gold', linewidth=1.2, alpha=0.4, zorder=3)[0]
    })

# =========================================
# 4. Simultaneous Animation Logic
# =========================================
TOTAL_FRAMES = 150


def ease_out_cubic(t):
    """Easing function for smoother animation start fast, slow down."""
    return 1 - pow(1 - t, 3)


def init():
    for data in line_data_storage:
        data['line_artist'].set_data([], [])
    return [d['line_artist'] for d in line_data_storage]


def animate(frame):
    # Normalized progress from 0.0 to 1.0
    progress_linear = frame / TOTAL_FRAMES
    # Apply easing
    progress = ease_out_cubic(progress_linear)

    updated_artists = []
    for data in line_data_storage:
        # Interpolate current endpoint based on progress
        curr_x = data['x_start'] + (data['x_end'] - data['x_start']) * progress
        curr_y = data['y_start'] + (data['y_end'] - data['y_start']) * progress

        # Update line data
        data['line_artist'].set_data([data['x_start'], curr_x], [data['y_start'], curr_y])
        updated_artists.append(data['line_artist'])

    return updated_artists


ani = animation.FuncAnimation(
    fig,
    animate,
    init_func=init,
    frames=TOTAL_FRAMES + 30,  # Add extra frames for a pause at the end
    interval=30,
    blit=True
)

# =========================================
# 5. Save Output
# =========================================
output_file = 'pakistan_high_density_networkwha.gif'
print(f"Generating aesthetic animation with {len(connections)} simultaneous connections...")
# Using a lower dpi for GIF to keep file size reasonable, increase dpi for higher quality rendering
ani.save(output_file, writer='pillow', fps=60, dpi=500)
print(f"Done! Saved as {output_file}")
plt.close(fig)  # Close plot to free memory