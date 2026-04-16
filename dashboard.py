import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import entropy
import plotly.graph_objects as go
import plotly.express as px


st.set_page_config(page_title="CPI Network Dashboard", layout="wide", page_icon="📈")


st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white !important;
        border-radius: 8px 8px 0 0;
        padding: 12px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 2px 5px rgba(0,0,0,0.2);
    }
    .stTabs [data-baseweb="tab"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.3);
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        border-bottom: 4px solid #ff6b6b;
        color: white !important;
    }
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
        border: 1px solid #dee2e6;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        transition: transform 0.2s;
    }
    div[data-testid="metric-container"]:hover {
        transform: scale(1.02);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
    }
    .big-font {
        font-size: 24px !important;
        font-weight: bold;
        color: #2c3e50;
    }
    h1, h2, h3 {
        color: #2c3e50;
    }
    /* UPDATED CSS FOR RELATION PROPERTIES BOX - Dark Background, White Text */
    .property-box {
        background: linear-gradient(135deg, #2c3e50 0%, #4ca1af 100%);
        color: white !important;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #f1c40f;
        margin: 10px 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    .property-box strong {
        color: #ffffff !important;
        font-size: 1.1em;
    }
    .property-box small {
        color: #ecf0f1 !important;
        opacity: 0.9;
    }
    </style>
""", unsafe_allow_html=True)


st.markdown("""
    <div style='background: linear-gradient(90deg, #2c3e50 0%, #3498db 100%); padding: 30px; border-radius: 10px; margin-bottom: 20px;'>
        <h1 style='text-align: center; color: white; margin: 0;'>Pakistan Economic Connectivity Dashboard</h1>
        <p style='text-align: center; color: #ecf0f1; margin: 10px 0 0 0; font-size: 18px;'>Discrete Structures Project | Fall 2025</p>
    </div>
""", unsafe_allow_html=True)



@st.cache_data
def load_data():
    file_path = 'data.xlsx'
    try:
        df = pd.read_excel(file_path, sheet_name='Sheet1')
        df['Product'] = df['Product'].astype(str).str.strip()
        df['City'] = df['City'].astype(str).str.strip()
        return df
    except Exception as e:
        st.error(f"❌ Error loading data: {e}")
        return None



if 'custom_data' not in st.session_state:
    st.session_state.custom_data = pd.DataFrame()

df = load_data()
if df is None:
    st.stop()


if not st.session_state.custom_data.empty:
    df = pd.concat([df, st.session_state.custom_data], ignore_index=True)


try:
    
    df['Year'] = pd.to_numeric(df['Year'], errors='coerce').fillna(0).astype(int)

    
    if 'Month' in df.columns:
        
        month_map = {
            'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4, 'May': 5, 'Jun': 6,
            'Jul': 7, 'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12,
            'January': 1, 'February': 2, 'March': 3, 'April': 4, 'May': 5, 'June': 6,
            'July': 7, 'August': 8, 'September': 9, 'October': 10, 'November': 11, 'December': 12
        }


        
        def clean_month(val):
            if pd.isna(val): return 0
            
            if isinstance(val, (int, float)): return int(val)
            
            if str(val).isdigit(): return int(val)
            
            clean_str = str(val).strip().title()[:3]  
            return month_map.get(clean_str, 0)  


        df['Month'] = df['Month'].apply(clean_month)

    
    df = df[df['Year'] > 0]
except Exception as e:
    st.error(f"Error processing data types: {e}")



st.sidebar.markdown("""
    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 15px; border-radius: 10px; margin-bottom: 20px;'>
        <h2 style='color: white; text-align: center; margin: 0;'>🎛️ Controls</h2>
    </div>
""", unsafe_allow_html=True)


time_view = st.sidebar.radio(
    "⏱️ View Data By:",
    ["Yearly", "Monthly"],
    horizontal=True
)

categories = {
    "Food Staples": ['Wheat Flour Bag - 20kg', 'Rice Basmati Broken (Average Quality)', 'Rice IRRI-6/9 (Sindh/Punjab)',
                     'Bread plain (Small Size)', 'Pulse Masoor (Washed)', 'Pulse Moong (Washed)', 'Pulse Mash (Washed)',
                     'Pulse Gram', 'Cooked Daal at Average Hotel (per plate)'],
    "Meat & Dairy": ['Beef with Bone (Average Quality)', 'Mutton (Average Quality)', 'Chicken Farm Broiler (Live)',
                     'Milk fresh (Un-boiled)', 'Curd (Dahi) Loose', 'Powdered Milk NIDO 390 gm Polybag',
                     'Eggs Hen (Farm) - 1 Dozen', 'Cooked Beef at Average Hotel (per plate)'],
    "Oils & Condiments": ['Mustard Oil (Average Quality)', 'Cooking Oil DALDA or Other Similar B',
                          'Vegetable Ghee DALDA/HABIB 2.5 kg', 'Vegetable Ghee DALDA/HABIB or Oth', 'Sugar Refined',
                          'Gur (Average Quality)', 'Salt Powdered (NATIONAL/SHAN) 80',
                          'Chilies Powder NATIONAL 200 gm Pa', 'Tea Lipton Yellow Label 190 gm Pack',
                          'Tea Prepared Ordinary (per cup)'],
    "Fruits & Veg": ['Bananas (Kela) Local - 1 Dozen', 'Potatoes', 'Onions', 'Tomatoes', 'Garlic (Lehsun)'],
    "Non-Food": ['Sufi Washing Soap 250 gm Cake', 'Match Box', 'Toilet Soap LIFEBUOY 115 gm',
                 'Energy Saver Philips 14 Watt'],
    "Utilities": ['Electricity Charges upto 50 Units (per unit)', 'Gas Charges upto 3.3719 MMBTU',
                  'Firewood Whole (40kg)', 'Petrol Super', 'Hi-Speed Diesel', 'LPG 11.67 kg Cylinder',
                  'Telephone Call Charges (per mins)'],
    "Clothing": ['Long Cloth 57" Gul Ahmed/Al Karam', 'Shirting (Average Quality)', 'Lawn Printed Gul Ahmed/Al Karam',
                 'Georgette (Average Quality)', 'Gents Sandal Bata (Pair)', 'Gents Sponge Chappal Bata (Pair)',
                 'Ladies Sandal Bata (Pair)', "Cigarettes Capstan 20'S Packet"]
}


analysis_mode = st.sidebar.selectbox("📊 Analysis Mode", ["Single Category", "Composite (Weighted)"])

if analysis_mode == "Single Category":
    selected_cat = st.sidebar.selectbox("📂 Category", list(categories.keys()))
    selected_categories = [selected_cat]
else:
    st.sidebar.markdown("##
    weighting_method = st.sidebar.selectbox("Weighting Method",
                                            ["Equal Weights", "Interactive Sliders", "Entropy-Based"])
    selected_cat = "Composite Index"  
    selected_categories = list(categories.keys())


if time_view == "Monthly":
    col_y, col_m = st.sidebar.columns(2)
    with col_y:
        selected_year = st.selectbox("📅 Year", sorted(df['Year'].unique()))
    with col_m:
        if 'Month' in df.columns:
            
            available_months = sorted([m for m in df[df['Year'] == selected_year]['Month'].unique() if m > 0])
            if available_months:
                selected_month = st.selectbox("📆 Month", available_months)
            else:
                st.warning("No data")
                selected_month = None
        else:
            st.warning("No month data")
            selected_month = None
else:
    selected_year = st.sidebar.selectbox("📅 Year", sorted(df['Year'].unique()))
    selected_month = None

tau = st.sidebar.slider("🔗 Similarity Threshold (τ)", 0.5, 1.0, 0.85, 0.01)


category_weights = {}

if analysis_mode == "Composite (Weighted)":
    if weighting_method == "Equal Weights":
        val = 1.0 / len(categories)
        category_weights = {cat: val for cat in categories}
        st.sidebar.info("All categories have equal influence.")

    elif weighting_method == "Interactive Sliders":
        st.sidebar.markdown("Adjust weights for each category:")
        total_user_score = 0
        user_scores = {}
        for cat in categories:
            score = st.sidebar.slider(f"{cat}", 0, 10, 5, key=f"w_{cat}")
            user_scores[cat] = score
            total_user_score += score

        if total_user_score == 0:
            category_weights = {cat: 1.0 / len(categories) for cat in categories}
        else:
            category_weights = {cat: s / total_user_score for cat, s in user_scores.items()}

    elif weighting_method == "Entropy-Based":
        st.sidebar.info("Weights calculated based on price variance (entropy) within each category.")
        
else:
    category_weights = {selected_cat: 1.0}


st.sidebar.markdown("---")
with st.sidebar.expander("📝 Add Custom Data", expanded=False):
    st.markdown("##

    with st.form("custom_data_form"):
        col1, col2 = st.columns(2)
        with col1:
            custom_city = st.text_input("City Name")
            custom_year = st.number_input("Year", min_value=2000, max_value=2030, value=selected_year)
        with col2:
            
            all_products = [p for sublist in categories.values() for p in sublist]
            custom_product = st.selectbox("Product", all_products)
            custom_price = st.number_input("Price", min_value=0.0, value=0.0, step=0.01)

        custom_month = st.number_input("Month (optional)", min_value=1, max_value=12, value=1)

        if st.form_submit_button("➕ Add Data Point"):
            if custom_city and custom_product and custom_price > 0:
                
                found_cat = next((cat for cat, prods in categories.items() if custom_product in prods), "Unknown")

                new_row = pd.DataFrame({
                    'City': [custom_city],
                    'Product': [custom_product],
                    'Price': [custom_price],
                    'Year': [int(custom_year)],
                    'Month': [int(custom_month)],
                    'Category': [found_cat]
                })
                st.session_state.custom_data = pd.concat([st.session_state.custom_data, new_row], ignore_index=True)
                st.success(f"✅ Added: {custom_city} - {custom_product}")
                st.rerun()
            else:
                st.error("Please fill all fields")

    st.markdown("##
    uploaded_file = st.file_uploader("Upload CSV/Excel", type=['csv', 'xlsx'])
    if uploaded_file:
        try:
            if uploaded_file.name.endswith('.csv'):
                new_data = pd.read_csv(uploaded_file)
            else:
                new_data = pd.read_excel(uploaded_file)

            required_cols = ['City', 'Product', 'Price', 'Year']
            if all(col in new_data.columns for col in required_cols):
                st.session_state.custom_data = pd.concat([st.session_state.custom_data, new_data], ignore_index=True)
                st.success(f"✅ Uploaded {len(new_data)} rows")
                st.rerun()
            else:
                st.error(f"File must contain: {required_cols}")
        except Exception as e:
            st.error(f"Error: {e}")

    if not st.session_state.custom_data.empty:
        st.info(f"📊 {len(st.session_state.custom_data)} custom data points added")
        if st.button("🗑️ Clear Custom Data"):
            st.session_state.custom_data = pd.DataFrame()
            st.rerun()






product_to_cat = {}
for cat, prods in categories.items():
    for p in prods:
        product_to_cat[p] = cat
df['Category'] = df['Product'].map(product_to_cat)


if time_view == "Monthly" and selected_month is not None:
    time_subset = df[(df['Year'] == selected_year) & (df['Month'] == selected_month)]
else:
    time_subset = df[df['Year'] == selected_year]

if time_subset.empty:
    st.warning("⚠️ No data found for selected time period.")
    st.stop()



sim_matrices = []
final_weights = {}



all_cities_in_period = time_subset['City'].unique()

all_cities_in_period = sorted(all_cities_in_period)

aggregated_sim_matrix = np.zeros((len(all_cities_in_period), len(all_cities_in_period)))

valid_cats_count = 0



def calculate_entropy_weight(sub_df):
    
    piv = sub_df.pivot_table(index='City', columns='Product', values='Price', aggfunc='mean').fillna(0)
    if piv.empty: return 0
    
    s = MinMaxScaler()
    piv_norm = s.fit_transform(piv)
    
    
    piv_norm = np.clip(piv_norm, 1e-9, 1)
    
    H = entropy(piv_norm, axis=0)
    
    return np.mean(H)


entropy_scores = {}
if analysis_mode == "Composite (Weighted)" and weighting_method == "Entropy-Based":
    total_H_inv = 0
    for cat in categories:
        cat_sub = time_subset[time_subset['Category'] == cat]
        if not cat_sub.empty:
            h = calculate_entropy_weight(cat_sub)
            
            
            
            
            
            
            score = 1 - h if h < 1 else 0.1
            entropy_scores[cat] = score
            total_H_inv += score

    
    category_weights = {cat: s / total_H_inv for cat, s in entropy_scores.items()} if total_H_inv > 0 else {c: 0 for c
                                                                                                            in
                                                                                                            categories}

for cat in selected_categories:
    cat_subset = time_subset[time_subset['Category'] == cat]

    if cat_subset.empty:
        continue

    
    pivot = cat_subset.pivot_table(index='City', columns='Product', values='Price', aggfunc='mean')

    
    pivot = pivot.reindex(all_cities_in_period, fill_value=0)
    pivot = pivot.fillna(0)

    
    scaler = MinMaxScaler()
    pivot_norm = pd.DataFrame(scaler.fit_transform(pivot), index=pivot.index, columns=pivot.columns)

    
    sim = cosine_similarity(pivot_norm)
    sim = np.clip(sim, -1, 1)

    
    w = category_weights.get(cat, 0)
    if w > 0:
        aggregated_sim_matrix += sim * w
        valid_cats_count += 1
        final_weights[cat] = w


sim_matrix = aggregated_sim_matrix
cities = all_cities_in_period


G = nx.Graph()
G.add_nodes_from(cities)
adj_matrix_data = np.zeros_like(sim_matrix)
edge_weights = {}

for i in range(len(cities)):
    for j in range(i + 1, len(cities)):
        if sim_matrix[i, j] >= tau:
            weight = sim_matrix[i, j]
            G.add_edge(cities[i], cities[j], weight=weight)
            edge_weights[(cities[i], cities[j])] = weight
            adj_matrix_data[i, j] = 1
            adj_matrix_data[j, i] = 1


deg = nx.degree_centrality(G)
close = nx.closeness_centrality(G) if G.number_of_edges() > 0 else {n: 0 for n in G.nodes()}
betw = nx.betweenness_centrality(G)
try:
    eig = nx.eigenvector_centrality(G, max_iter=1000, tol=1e-06)
except:
    eig = {n: 0 for n in G.nodes()}

cent_df = pd.DataFrame({
    'Degree': [deg[c] for c in cities],
    'Closeness': [close[c] for c in cities],
    'Betweenness': [betw[c] for c in cities],
    'Eigenvector': [eig[c] for c in cities]
}, index=cities)

scaler_c = MinMaxScaler()
cent_norm = pd.DataFrame(scaler_c.fit_transform(cent_df), columns=cent_df.columns, index=cent_df.index)



def check_reflexive(sim_matrix, cities, threshold):
    """Check if relation is reflexive"""
    for i in range(len(cities)):
        if sim_matrix[i, i] < threshold:
            return False, f"{cities[i]} is not similar to itself"
    return True, "All cities are similar to themselves"


def check_symmetric(sim_matrix, cities, threshold):
    """Check if relation is symmetric"""
    violations = []
    for i in range(len(cities)):
        for j in range(i + 1, len(cities)):
            if (sim_matrix[i, j] >= threshold) != (sim_matrix[j, i] >= threshold):
                violations.append(f"{cities[i]} ↔ {cities[j]}")
    if violations:
        return False, f"Asymmetric pairs: {', '.join(violations[:3])}"
    return True, "Relation is symmetric"


def check_transitive(sim_matrix, cities, threshold):
    """Check if relation is transitive"""
    violations = []
    for i in range(len(cities)):
        for j in range(len(cities)):
            if i != j and sim_matrix[i, j] >= threshold:
                for k in range(len(cities)):
                    if k != i and k != j and sim_matrix[j, k] >= threshold:
                        if sim_matrix[i, k] < threshold:
                            violations.append(
                                f"{cities[i]}~{cities[j]} and {cities[j]}~{cities[k]} but not {cities[i]}~{cities[k]}")
    if violations:
        return False, f"Violations found. Example: {violations[0]}"
    return True, "Relation is transitive"


st.sidebar.markdown("---")
with st.sidebar.expander("📊 Data Quality Check"):
    st.write(f"**Cities in analysis:** {len(pivot)}")
    st.write(f"**Products tracked:** {len(pivot.columns)}")
    missing_pct = (pivot == 0).sum().sum() / (pivot.shape[0] * pivot.shape[1]) * 100
    st.write(f"**Missing data:** {missing_pct:.1f}%")
    if time_view == "Monthly":
        st.write(f"**Period:** {selected_year}-{selected_month:02d}")


reflexive_result, reflexive_msg = check_reflexive(sim_matrix, cities, tau)
symmetric_result, symmetric_msg = check_symmetric(sim_matrix, cities, tau)
transitive_result, transitive_msg = check_transitive(sim_matrix, cities, tau)


st.sidebar.markdown("---")
with st.sidebar.expander("🔍 Relation Properties", expanded=False):
    st.markdown("##

    st.markdown(f"""
    <div class='property-box'>
        <strong>{'✅' if reflexive_result else '❌'} Reflexive</strong><br>
        <small>{reflexive_msg}</small>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class='property-box'>
        <strong>{'✅' if symmetric_result else '❌'} Symmetric</strong><br>
        <small>{symmetric_msg}</small>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class='property-box'>
        <strong>{'✅' if transitive_result else '❌'} Transitive</strong><br>
        <small>{transitive_msg}</small>
    </div>
    """, unsafe_allow_html=True)

    if reflexive_result and symmetric_result and transitive_result:
        st.success("🎉 This is an **Equivalence Relation**!")
    elif reflexive_result and transitive_result:
        st.info("📊 This is a **Partial Order**!")
    else:
        st.warning("⚠️ Not an equivalence relation or partial order")

st.sidebar.markdown("---")
st.sidebar.markdown("##
st.sidebar.info("""
**Pakistan Economic Connectivity Dashboard**

This tool applies **Discrete Mathematics** to model Pakistan's economy as a graph, treating cities as nodes and price similarities as edges.

**Core Concepts:**
* **Graph Theory:** Uses Centrality measures (Degree, Eigenvector) to identify economic hubs and market leaders.
* **Binary Relations:** Automatically tests for Reflexivity, Symmetry, & Transitivity to check if the market forms an **Equivalence Relation**.
* **Logic & Sets:** Uses **Hasse Diagrams** to visualize temporal subset relations, showing how connectivity evolves over time.

**Methodology:**
Cities are treated as vectors in $n$-dimensional space. We calculate **Cosine Similarity** to determine the angle (relationship strength) between them.
""")




period_label = f"{selected_year}-{int(selected_month):02d}" if (
            time_view == "Monthly" and selected_month is not None) else f"{selected_year}"


tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "🕸️ Network Viz",
    "⚖️ Weighting Schemes",
    "🔢 Matrices",
    "⏳ Temporal Analysis",
    "🔍 Threshold Comparison"
])

with tab0:
    st.markdown("#

    if analysis_mode == "Single Category":
        st.info(f"📅 Period: **{period_label}** | Category: **{selected_cat}**")
    else:
        st.info(f"📅 Period: **{period_label}** | Mode: **Composite Index** | Method: **{weighting_method}**")

    
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="🏙️ Cities Analyzed",
            value=G.number_of_nodes(),
            delta=f"{len(cities)} total"
        )

    with col2:
        st.metric(
            label="🔗 Connections",
            value=G.number_of_edges(),
            delta=f"{nx.density(G):.1%} density"
        )

    with col3:
        if deg:
            top_city = max(deg, key=deg.get)
            st.metric(
                label="🏆 Top Hub City",
                value=top_city,
                delta=f"{deg[top_city]:.2f} centrality"
            )

    with col4:
        avg_sim = sim_matrix[np.triu_indices_from(sim_matrix, k=1)].mean()
        st.metric(
            label="📈 Avg Similarity",
            value=f"{avg_sim:.3f}",
            delta=f"τ = {tau}"
        )

    st.markdown("---")

    
    st.markdown("##

    col_p1, col_p2, col_p3 = st.columns(3)

    with col_p1:
        if reflexive_result:
            st.success("✅ **Reflexive**")
            st.caption(reflexive_msg)
        else:
            st.error("❌ **Not Reflexive**")
            st.caption(reflexive_msg)

    with col_p2:
        if symmetric_result:
            st.success("✅ **Symmetric**")
            st.caption(symmetric_msg)
        else:
            st.error("❌ **Not Symmetric**")
            st.caption(symmetric_msg)

    with col_p3:
        if transitive_result:
            st.success("✅ **Transitive**")
            st.caption(transitive_msg)
        else:
            st.error("❌ **Not Transitive**")
            st.caption(transitive_msg)

    if reflexive_result and symmetric_result and transitive_result:
        st.balloons()
        st.success("🎉 **This relation is an Equivalence Relation!**")
    elif reflexive_result and transitive_result:
        st.info("📊 This relation forms a **Partial Order**")

    st.markdown("---")

    
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("##

        
        if len(cent_norm) > 0:
            top_5_cities = cent_norm.nlargest(5, 'Degree').index

            fig_radar = go.Figure()

            for city in top_5_cities:
                fig_radar.add_trace(go.Scatterpolar(
                    r=[cent_norm.loc[city, 'Degree'],
                       cent_norm.loc[city, 'Closeness'],
                       cent_norm.loc[city, 'Betweenness'],
                       cent_norm.loc[city, 'Eigenvector']],
                    theta=['Degree', 'Closeness', 'Betweenness', 'Eigenvector'],
                    fill='toself',
                    name=city
                ))

            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                showlegend=True,
                height=400,
                title="Top 5 Cities - Centrality Comparison"
            )

            st.plotly_chart(fig_radar, width="stretch")

    with col_b:
        st.markdown("##

        
        stats_data = {
            "Metric": [
                "Number of Nodes",
                "Number of Edges",
                "Network Density",
                "Average Degree",
                "Number of Components",
                "Diameter (if connected)",
                "Average Clustering"
            ],
            "Value": [
                G.number_of_nodes(),
                G.number_of_edges(),
                f"{nx.density(G):.4f}",
                f"{sum(dict(G.degree()).values()) / G.number_of_nodes():.2f}" if G.number_of_nodes() > 0 else "0",
                nx.number_connected_components(G),
                nx.diameter(G) if nx.is_connected(G) else "N/A (disconnected)",
                f"{nx.average_clustering(G):.4f}"
            ]
        }

        
        stats_df = pd.DataFrame(stats_data)
        stats_df['Value'] = stats_df['Value'].astype(str)

        st.dataframe(stats_df, hide_index=True, width="stretch")

        
        if G.number_of_nodes() > 0:
            degrees = [d for n, d in G.degree()]
            fig_hist = px.histogram(
                x=degrees,
                nbins=20,
                title="Degree Distribution",
                labels={'x': 'Degree', 'y': 'Count'},
                color_discrete_sequence=['#3498db']
            )
            fig_hist.update_layout(height=250, showlegend=False)
            st.plotly_chart(fig_hist, width="stretch")

with tab1:
    st.markdown("#

    col1, col2 = st.columns([3, 1])

    with col1:
        
        st.markdown(f"##

        
        col_layout, col_edge = st.columns(2)
        with col_layout:
            layout_choice = st.radio(
                "Graph Layout:",
                ["Spring", "Kamada-Kawai", "Circular", "Shell"],
                horizontal=True
            )

        with col_edge:
            show_weights = st.checkbox("Show Edge Weights", value=False)

        
        if layout_choice == "Spring":
            pos = nx.spring_layout(G, seed=42, k=0.5)
        elif layout_choice == "Kamada-Kawai":
            pos = nx.kamada_kawai_layout(G)
        elif layout_choice == "Circular":
            pos = nx.circular_layout(G)
        else:
            pos = nx.shell_layout(G)

        
        fig, ax = plt.subplots(figsize=(12, 8))
        fig.patch.set_facecolor('#f8f9fa')
        ax.set_facecolor('#ffffff')

        
        node_sizes = [300 + 3500 * (deg[n] ** 2) for n in G.nodes()]
        node_colors = [deg[n] for n in G.nodes()]

        
        if show_weights and edge_weights:
            edge_widths = [edge_weights.get((u, v), edge_weights.get((v, u), 0.5)) * 3 for u, v in G.edges()]
            nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.4, edge_color='#95a5a6', ax=ax)
        else:
            nx.draw_networkx_edges(G, pos, alpha=0.3, edge_color='#95a5a6', ax=ax)

        
        nodes = nx.draw_networkx_nodes(
            G, pos,
            node_size=node_sizes,
            node_color=node_colors,
            cmap=plt.cm.plasma,
            edgecolors='#2c3e50',
            linewidths=2.5,
            ax=ax,
            vmin=0,
            vmax=1
        )

        
        nx.draw_networkx_labels(G, pos, font_size=9, font_weight='bold', font_color='#2c3e50', ax=ax)

        
        cbar = plt.colorbar(nodes, ax=ax, label='Degree Centrality', shrink=0.8, pad=0.02)
        cbar.ax.tick_params(labelsize=9)

        
        ax.set_title(f"City Similarity Network - {selected_cat} ({period_label})",
                     fontsize=16, fontweight='bold', pad=20, color='#2c3e50')
        ax.axis('off')

        plt.tight_layout()
        st.pyplot(fig)

        if show_weights:
            st.caption("💡 Edge thickness represents similarity strength")

    with col2:
        st.markdown("##

        
        st.metric("Cities", G.number_of_nodes())
        st.metric("Connections", G.number_of_edges())
        st.metric("Density", f"{nx.density(G):.3f}")
        st.metric("Avg Degree",
                  f"{sum(dict(G.degree()).values()) / G.number_of_nodes():.2f}" if G.number_of_nodes() > 0 else "0")

        st.markdown("---")
        st.markdown("**🏆 Top 3 Hub Cities:**")

        top_3 = sorted(deg.items(), key=lambda x: x[1], reverse=True)[:3]
        for i, (city, score) in enumerate(top_3, 1):
            medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"
            st.markdown(f"{medal} **{city}** ({score:.3f})")

        st.markdown("---")
        st.markdown("**🔗 Connection Info:**")

        if G.number_of_edges() > 0:
            weights_list = list(edge_weights.values())
            st.write(f"Min similarity: {min(weights_list):.3f}")
            st.write(f"Max similarity: {max(weights_list):.3f}")
            st.write(f"Avg similarity: {np.mean(weights_list):.3f}")

        st.markdown("---")
        st.markdown("**📊 Properties:**")
        st.write(f"{'✅' if reflexive_result else '❌'} Reflexive")
        st.write(f"{'✅' if symmetric_result else '❌'} Symmetric")
        st.write(f"{'✅' if transitive_result else '❌'} Transitive")

with tab2:
    st.markdown("#

    scheme = st.radio(
        "Select Weighting Method:",
        ["Equal Weighting", "Entropy-Based", "Correlation-Based", "Interactive"],
        horizontal=True
    )

    weights = {'Degree': 0.25, 'Closeness': 0.25, 'Betweenness': 0.25, 'Eigenvector': 0.25}

    if scheme == "Entropy-Based":
        entropies = []
        for col in cent_norm.columns:
            vals = cent_norm[col].values
            if vals.sum() == 0:
                H = 0
            else:
                p = vals / vals.sum()
                p = p[p > 0]  
                H = entropy(p)
            entropies.append(H)

        total_H = sum(entropies) if sum(entropies) > 0 else 1
        weights = {k: v / total_H for k, v in zip(cent_norm.columns, entropies)}

        col_info1, col_info2 = st.columns(2)
        with col_info1:
            st.info(f"**📊 Entropy Weights:**\n\n" +
                    "\n".join([f"- {k}: {v:.3f}" for k, v in weights.items()]))
        with col_info2:
            st.markdown("**ℹ️ About Entropy Weighting:**")
            st.write("Higher entropy = more information = higher weight")

    elif scheme == "Correlation-Based":
        corr = cent_norm.corr().abs()
        raw_w = {}
        for col in cent_norm.columns:
            s = corr[col].sum() - 1
            raw_w[col] = 1 / (1 + s)

        total_w = sum(raw_w.values())
        weights = {k: v / total_w for k, v in raw_w.items()}

        col_info1, col_info2 = st.columns(2)
        with col_info1:
            st.info(f"**📊 Correlation Weights:**\n\n" +
                    "\n".join([f"- {k}: {v:.3f}" for k, v in weights.items()]))
        with col_info2:
            st.markdown("**ℹ️ About Correlation Weighting:**")
            st.write("Less correlated metrics get higher weights (more unique info)")

            
            fig_corr = px.imshow(
                corr,
                labels=dict(color="Correlation"),
                color_continuous_scale="RdBu_r",
                title="Centrality Correlation Matrix"
            )
            fig_corr.update_layout(height=300)
            st.plotly_chart(fig_corr, width="stretch")

    elif scheme == "Interactive":
        st.markdown("##
        c1, c2, c3, c4 = st.columns(4)
        w1 = c1.slider("Degree", 0.0, 1.0, 0.25, 0.01)
        w2 = c2.slider("Closeness", 0.0, 1.0, 0.25, 0.01)
        w3 = c3.slider("Betweenness", 0.0, 1.0, 0.25, 0.01)
        w4 = c4.slider("Eigenvector", 0.0, 1.0, 0.25, 0.01)

        tot = w1 + w2 + w3 + w4 if (w1 + w2 + w3 + w4) > 0 else 1
        weights = {
            'Degree': w1 / tot,
            'Closeness': w2 / tot,
            'Betweenness': w3 / tot,
            'Eigenvector': w4 / tot
        }

        st.info(f"**Normalized Weights:** Degree={weights['Degree']:.3f}, "
                f"Closeness={weights['Closeness']:.3f}, "
                f"Betweenness={weights['Betweenness']:.3f}, "
                f"Eigenvector={weights['Eigenvector']:.3f}")

    else:  
        st.info("**📊 Equal Weights:** All metrics weighted at 0.25")

    
    cent_norm['Final_Score'] = (
            cent_norm['Degree'] * weights['Degree'] +
            cent_norm['Closeness'] * weights['Closeness'] +
            cent_norm['Betweenness'] * weights['Betweenness'] +
            cent_norm['Eigenvector'] * weights['Eigenvector']
    )

    st.markdown("---")
    st.markdown("##

    sorted_df = cent_norm.sort_values(by='Final_Score', ascending=False)

    
    plot_df = sorted_df.reset_index().rename(columns={'index': 'City'})

    
    fig_bar = px.bar(
        plot_df,
        x='City',
        y='Final_Score',
        color='Final_Score',
        color_continuous_scale='Viridis',
        title=f"City Rankings using {scheme}",
        labels={'Final_Score': 'Influence Score', 'City': 'City'}
    )

    fig_bar.update_layout(
        height=500,
        xaxis_tickangle=-45,
        showlegend=False,
        hovermode='x unified'
    )

    st.plotly_chart(fig_bar, width="stretch")

    
    st.markdown("##

    top_10 = sorted_df.head(10).copy()
    top_10['Rank'] = range(1, len(top_10) + 1)
    top_10 = top_10[['Rank', 'Degree', 'Closeness', 'Betweenness', 'Eigenvector', 'Final_Score']]

    
    styled_df = top_10.style.background_gradient(
        subset=['Final_Score'],
        cmap='YlGn'
    ).format({
        'Degree': '{:.3f}',
        'Closeness': '{:.3f}',
        'Betweenness': '{:.3f}',
        'Eigenvector': '{:.3f}',
        'Final_Score': '{:.3f}'
    })

    st.dataframe(styled_df, width="stretch")

with tab3:
    st.markdown("#

    matrix_view = st.radio("Select View:", ["Similarity Matrix", "Adjacency Matrix", "Both"], horizontal=True)

    if matrix_view in ["Similarity Matrix", "Both"]:
        st.markdown("##

        
        fig_sim = px.imshow(
            sim_matrix,
            x=cities,
            y=cities,
            color_continuous_scale='Blues',
            labels=dict(color="Similarity"),
            title="City-to-City Similarity Matrix"
        )

        fig_sim.update_layout(
            height=600,
            xaxis_tickangle=-45
        )

        fig_sim.update_traces(
            hovertemplate='<b>%{y}</b> ↔ <b>%{x}</b><br>Similarity: %{z:.3f}<extra></extra>'
        )

        st.plotly_chart(fig_sim, width="stretch")

        
        col_s1, col_s2, col_s3 = st.columns(3)
        upper_tri = sim_matrix[np.triu_indices_from(sim_matrix, k=1)]
        col_s1.metric("Min Similarity", f"{upper_tri.min():.3f}")
        col_s2.metric("Avg Similarity", f"{upper_tri.mean():.3f}")
        col_s3.metric("Max Similarity", f"{upper_tri.max():.3f}")

    if matrix_view in ["Adjacency Matrix", "Both"]:
        st.markdown("---")
        st.markdown("##
        st.caption(f"Connections at threshold τ = {tau}")

        adj_df = pd.DataFrame(adj_matrix_data, index=cities, columns=cities, dtype=int)

        
        fig_adj = px.imshow(
            adj_df,
            x=cities,
            y=cities,
            color_continuous_scale=['white', '#2c3e50'],
            labels=dict(color="Connected"),
            title=f"Adjacency Matrix (τ ≥ {tau})"
        )

        fig_adj.update_layout(
            height=600,
            xaxis_tickangle=-45
        )

        fig_adj.update_traces(
            hovertemplate='<b>%{y}</b> ↔ <b>%{x}</b><br>Connected: %{z}<extra></extra>'
        )

        st.plotly_chart(fig_adj, width="stretch")

with tab4:
    st.markdown("#

    analysis_type = st.radio(
        "Select Analysis:",
        ["Hasse Diagram (Subset Relations)", "Year-over-Year Comparison"],
        horizontal=True
    )

    if analysis_type == "Hasse Diagram (Subset Relations)":
        st.markdown("##
        st.info("This shows subset relations between networks across time periods. "
                "An arrow from Period A → Period B means all connections in Period A also exist in Period B.")

        if st.button("🔄 Generate Hasse Diagram", type="primary"):
            with st.spinner("Computing temporal relations..."):
                if time_view == "Monthly":
                    
                    periods = []
                    for year in sorted(df['Year'].unique()):
                        if 'Month' in df.columns:
                            
                            months = sorted([m for m in df[df['Year'] == year]['Month'].unique() if m > 0])
                            for month in months:
                                periods.append((year, month))
                        else:
                            periods.append((year, None))
                else:
                    
                    periods = [(year, None) for year in sorted(df['Year'].unique())]

                history = {}

                for period in periods:
                    year, month = period

                    if month is not None:
                        sub = df[
                            (df['Year'] == year) & (df['Month'] == month) & (df['Category'].isin(selected_categories))]
                        period_label = f"{year}-{int(month):02d}"
                    else:
                        sub = df[(df['Year'] == year) & (df['Category'].isin(selected_categories))]
                        period_label = f"Year_{year}"

                    if sub.empty:
                        continue

                    
                    
                    p = sub.pivot_table(index='City', columns='Product', values='Price', aggfunc='mean').fillna(0)
                    if p.empty: continue
                    s = MinMaxScaler()
                    p_n = pd.DataFrame(s.fit_transform(p), index=p.index, columns=p.columns)
                    sim = cosine_similarity(p_n)
                    sim = np.clip(sim, -1, 1)

                    edges = set()
                    idx = p.index
                    for i in range(len(idx)):
                        for j in range(i + 1, len(idx)):
                            if sim[i, j] >= tau:
                                edges.add(frozenset([idx[i], idx[j]]))

                    history[period_label] = edges

                
                H = nx.DiGraph()
                labels = list(history.keys())
                H.add_nodes_from(labels)

                found = False
                for i in range(len(labels)):
                    for j in range(len(labels)):
                        if i == j:
                            continue
                        d1, d2 = labels[i], labels[j]

                        
                        if history[d1].issubset(history[d2]) and len(history[d1]) < len(history[d2]):
                            H.add_edge(d1, d2)
                            found = True

                if found:
                    fig_h, ax_h = plt.subplots(figsize=(12, 8))
                    fig_h.patch.set_facecolor('#f8f9fa')
                    ax_h.set_facecolor('#ffffff')

                    pos = nx.spring_layout(H, k=2, iterations=50, seed=42)

                    
                    nx.draw_networkx_nodes(H, pos, node_color='#667eea',
                                           node_size=3500, edgecolors='#2c3e50',
                                           linewidths=3, ax=ax_h)
                    nx.draw_networkx_edges(H, pos, edge_color='#95a5a6',
                                           arrowsize=30, arrowstyle='-|>',
                                           width=3, ax=ax_h, connectionstyle='arc3,rad=0.1')
                    nx.draw_networkx_labels(H, pos, font_size=10,
                                            font_weight='bold', font_color='white', ax=ax_h)

                    ax_h.set_title("Temporal Hasse Diagram - Subset Relations",
                                   fontsize=16, fontweight='bold', pad=20, color='#2c3e50')
                    ax_h.axis('off')
                    plt.tight_layout()
                    st.pyplot(fig_h)

                    st.success("✅ Subset relations found and visualized!")

                    
                    st.markdown("##
                    edge_counts = {k: len(v) for k, v in history.items()}

                    fig_counts = px.bar(
                        x=list(edge_counts.keys()),
                        y=list(edge_counts.values()),
                        labels={'x': 'Period', 'y': 'Number of Connections'},
                        title='Network Connections Over Time',
                        color=list(edge_counts.values()),
                        color_continuous_scale='Viridis'
                    )
                    fig_counts.update_layout(xaxis_tickangle=-45)
                    st.plotly_chart(fig_counts, width="stretch")
                else:
                    st.warning(f"⚠️ No strict subset relations found at threshold τ = {tau}")
                    st.info("Try lowering the threshold to find more connections.")

    else:  
        st.markdown("##

        if time_view == "Monthly":
            st.info("Select two months to compare")

            col_p1, col_p2 = st.columns(2)
            with col_p1:
                st.markdown("**Period 1**")
                year1 = st.selectbox("Year", sorted(df['Year'].unique()), key='y1')
                if 'Month' in df.columns:
                    month1 = st.selectbox("Month",
                                          sorted([m for m in df[df['Year'] == year1]['Month'].unique() if m > 0]),
                                          key='m1')
                else:
                    month1 = None

            with col_p2:
                st.markdown("**Period 2**")
                year2 = st.selectbox("Year", sorted(df['Year'].unique()), key='y2',
                                     index=1 if len(df['Year'].unique()) > 1 else 0)
                if 'Month' in df.columns:
                    month2 = st.selectbox("Month",
                                          sorted([m for m in df[df['Year'] == year2]['Month'].unique() if m > 0]),
                                          key='m2')
                else:
                    month2 = None

            periods = [(year1, month1), (year2, month2)]
        else:
            years = sorted(df['Year'].unique())
            if len(years) < 2:
                st.warning("Need at least 2 years for comparison")
                periods = []
            else:
                col_y1, col_y2 = st.columns(2)
                with col_y1:
                    year1 = st.selectbox("First Year", years, index=0)
                with col_y2:
                    year2 = st.selectbox("Second Year", years, index=min(1, len(years) - 1))

                periods = [(year1, None), (year2, None)]

        if periods:
            
            metrics_comparison = []

            for period in periods:
                year, month = period

                if month is not None:
                    sub = df[(df['Year'] == year) & (df['Month'] == month) & (df['Category'].isin(selected_categories))]
                    period_label = f"{year}-{int(month):02d}"
                else:
                    sub = df[(df['Year'] == year) & (df['Category'].isin(selected_categories))]
                    period_label = str(year)

                if sub.empty:
                    continue

                p = sub.pivot_table(index='City', columns='Product', values='Price', aggfunc='mean').fillna(0)
                s = MinMaxScaler()
                p_n = pd.DataFrame(s.fit_transform(p), index=p.index, columns=p.columns)
                sim = cosine_similarity(p_n)
                sim = np.clip(sim, -1, 1)

                G_temp = nx.Graph()
                G_temp.add_nodes_from(p.index)

                for i in range(len(p.index)):
                    for j in range(i + 1, len(p.index)):
                        if sim[i, j] >= tau:
                            G_temp.add_edge(p.index[i], p.index[j])

                metrics_comparison.append({
                    'Period': period_label,
                    'Cities': G_temp.number_of_nodes(),
                    'Connections': G_temp.number_of_edges(),
                    'Density': nx.density(G_temp),
                    'Avg Clustering': nx.average_clustering(G_temp),
                    'Components': nx.number_connected_components(G_temp)
                })

            if metrics_comparison:
                comp_df = pd.DataFrame(metrics_comparison)

                st.markdown("##
                st.dataframe(comp_df.set_index('Period').T.style.background_gradient(axis=1, cmap='RdYlGn'),
                             width="stretch")

                
                st.markdown("##

                fig_comp = go.Figure()

                metrics_to_plot = ['Connections', 'Density', 'Avg Clustering']
                for metric in metrics_to_plot:
                    fig_comp.add_trace(go.Scatter(
                        x=comp_df['Period'],
                        y=comp_df[metric],
                        mode='lines+markers',
                        name=metric,
                        line=dict(width=3),
                        marker=dict(size=12)
                    ))

                fig_comp.update_layout(
                    title="Network Evolution Over Time",
                    xaxis_title="Period",
                    yaxis_title="Value",
                    height=450,
                    hovermode='x unified',
                    template='plotly_white'
                )

                st.plotly_chart(fig_comp, width="stretch")

with tab5:
    st.markdown("#
    st.info("Explore how different similarity thresholds affect network structure")

    
    thresholds = st.multiselect(
        "Select thresholds to compare:",
        options=[0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
        default=[0.70, 0.80, 0.90]
    )

    if thresholds:
        threshold_results = []

        for threshold in sorted(thresholds):
            G_temp = nx.Graph()
            G_temp.add_nodes_from(cities)

            for i in range(len(cities)):
                for j in range(i + 1, len(cities)):
                    if sim_matrix[i, j] >= threshold:
                        G_temp.add_edge(cities[i], cities[j])

            threshold_results.append({
                'Threshold (τ)': threshold,
                'Edges': G_temp.number_of_edges(),
                'Density': nx.density(G_temp),
                'Avg Degree': sum(
                    dict(G_temp.degree()).values()) / G_temp.number_of_nodes() if G_temp.number_of_nodes() > 0 else 0,
                'Components': nx.number_connected_components(G_temp),
                'Largest Component': len(
                    max(nx.connected_components(G_temp), key=len)) if G_temp.number_of_nodes() > 0 else 0
            })

        results_df = pd.DataFrame(threshold_results)

        
        st.markdown("##
        st.dataframe(
            results_df.style.background_gradient(subset=['Edges', 'Density'], cmap='YlOrRd'),
            width="stretch"
        )

        
        col_v1, col_v2 = st.columns(2)

        with col_v1:
            fig_edges = px.line(
                results_df,
                x='Threshold (τ)',
                y='Edges',
                markers=True,
                title='Network Edges vs Threshold',
                labels={'Edges': 'Number of Edges'}
            )
            fig_edges.update_traces(line_color='#e74c3c', line_width=3)
            st.plotly_chart(fig_edges, width="stretch")

        with col_v2:
            fig_density = px.line(
                results_df,
                x='Threshold (τ)',
                y='Density',
                markers=True,
                title='Network Density vs Threshold',
                labels={'Density': 'Network Density'}
            )
            fig_density.update_traces(line_color='#2ecc71', line_width=3)
            st.plotly_chart(fig_density, width="stretch")

        
        st.markdown("##

        fig_multi = go.Figure()

        
        for col in ['Edges', 'Density', 'Avg Degree']:
            if results_df[col].max() > 0:
                normalized = results_df[col] / results_df[col].max()
                fig_multi.add_trace(go.Scatter(
                    x=results_df['Threshold (τ)'],
                    y=normalized,
                    mode='lines+markers',
                    name=col,
                    line=dict(width=3),
                    marker=dict(size=8)
                ))

        fig_multi.update_layout(
            title="Normalized Metrics Comparison",
            xaxis_title="Threshold (τ)",
            yaxis_title="Normalized Value (0-1)",
            height=400,
            hovermode='x unified'
        )

        st.plotly_chart(fig_multi, width="stretch")

        st.markdown("##
        st.write(f"""
        - **Current threshold (τ = {tau})** produces a network with **{G.number_of_edges()} edges**
        - Lower thresholds create **denser networks** with more connections
        - Higher thresholds create **sparse networks** focusing on strong similarities
        - Consider the trade-off between network connectivity and relationship strength
        """)
    else:
        st.warning("Please select at least one threshold to analyze")


st.markdown("---")
st.markdown("""
    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                padding: 30px; 
                border-radius: 10px; 
                text-align: center; 
                color: white; 
                margin-top: 40px;'>
        <h3 style='margin: 0; color: white;'>📊 CPI Network Analysis Dashboard</h3>
        <p style='margin: 5px 0; font-size: 14px;'>Data Source: Pakistan Bureau of Statistics</p>
        <p style='margin: 15px 0 0 0; font-size: 12px; opacity: 0.9;'>
            Design and developed by: Muhammad Abdullah | Syed Ahmed Haroon Tahir | Raja Ali
        </p>
    </div>
""", unsafe_allow_html=True)