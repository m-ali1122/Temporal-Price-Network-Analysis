import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity

from modules.data_loader import (
    load_data, clean_month_data, add_category_mapping,
    filter_data_by_time, CATEGORIES, get_product_to_category_map,
    # Phase 4: Data Quality
    validate_data_completeness, generate_data_quality_report,
    handle_missing_data_advanced, compare_imputation_strategies,
    handle_missing_city_product_data, get_missing_data_strategy_description,
    validate_category_product_count, filter_categories_by_product_count
)
from modules.graph_logic import (
    calculate_category_weights_entropy, calculate_similarity_matrix,
    build_graph, calculate_centralities, check_relation_properties,
    check_all_binary_relation_properties,
    calculate_variance_based_weights, calculate_pca_based_weights,
    calculate_correlation_based_weights, detect_communities,
    calculate_community_metrics, calculate_modularity,
    # Phase 3: Enhanced Analytical Features
    test_network_difference, bootstrap_network_metrics,
    detect_communities_advanced, count_network_motifs,
    find_cliques_and_cores, simulate_targeted_attack,
    calculate_morans_i, embed_network_node2vec,
    generate_random_network, calculate_small_world_coefficient,
    predict_future_links, forecast_network_metrics,
    detect_anomalous_periods, create_multiplex_network,
    calculate_multiplex_centralities, analyze_inter_layer_correlations,
    calculate_geary_c, detect_spatial_clusters,
    visualize_embeddings_2d, compare_to_null_models,
    analyze_threshold_sensitivity, create_adaptive_weighted_graph,
    # Phase 4: Academic Requirements
    calculate_similarity_comprehensive, justify_similarity_range,
    choose_optimal_threshold, verify_partial_order_formally,
    analyze_temporal_ordering, calculate_extended_centralities,
    compare_all_weighting_schemes
)
from modules.visualizer import (
    apply_custom_css, render_title, render_network_visualization,
    render_centrality_weighting, render_matrices, render_radar_chart,
    render_degree_distribution, render_hasse_diagram, render_edge_counts_chart,
    render_comparison_chart, render_threshold_analysis, render_footer,
    render_kpi_card, render_3d_network, render_geographic_map,
    render_community_detection, get_theme_colors,
    # Phase 2: Advanced Visualizations
    render_animated_network, render_animated_bar_chart, render_animated_graph_metrics,
    render_time_series_dashboard,
    render_geospatial_heatmap, render_community_flow_sankey,
    render_chord_diagram, render_seriated_matrix,
    render_network_comparison, render_correlation_explorer,
    render_radial_network, render_category_facets,
    render_ego_network, render_similarity_surface,
    render_weight_alluvial, render_hull_network
)
from modules import visualizer_dynamic
from modules.visualizer_pyvis import render_physics_graph, render_physics_graph_with_communities

# --- HELPER FUNCTIONS ---
def format_json_display(data, title=None):
    """Format JSON data as a nice table or formatted markdown instead of raw JSON."""
    if data is None:
        st.warning("No data available")
        return
    
    if isinstance(data, dict):
        # Convert dict to DataFrame if possible
        if all(isinstance(v, (int, float, str, bool)) for v in data.values()):
            # Simple key-value pairs
            df = pd.DataFrame([data]).T
            df.columns = ['Value']
            if title:
                st.markdown(f"**{title}**")
            st.dataframe(df, width='stretch', use_container_width=True)
        elif all(isinstance(v, dict) for v in data.values()):
            # Nested dict - show as expandable sections
            for key, value in data.items():
                with st.expander(f"**{key}**", expanded=False):
                    format_json_display(value)
        else:
            # Mixed types - show as formatted markdown
            if title:
                st.markdown(f"**{title}**")
            for key, value in data.items():
                if isinstance(value, (list, dict)):
                    st.markdown(f"- **{key}:**")
                    format_json_display(value)
                else:
                    st.markdown(f"- **{key}:** {value}")
    elif isinstance(data, list):
        if data and isinstance(data[0], dict):
            # List of dicts - show as DataFrame
            df = pd.DataFrame(data)
            if title:
                st.markdown(f"**{title}**")
            st.dataframe(df, width='stretch', use_container_width=True)
        else:
            # Simple list
            if title:
                st.markdown(f"**{title}**")
            for i, item in enumerate(data, 1):
                st.markdown(f"{i}. {item}")
    else:
        # Fallback to JSON for complex structures
        st.json(data)

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="CPI Network Analytics | Pro Edition",
    layout="wide",
    page_icon="",
    initial_sidebar_state="expanded"
)

# Initialize session state for custom data
if 'custom_data' not in st.session_state:
    st.session_state.custom_data = pd.DataFrame()

# Initialize missing data strategy
if 'missing_data_strategy' not in st.session_state:
    st.session_state.missing_data_strategy = 'mean'  # Default to mean imputation

# Initialize minimum products per category filter
if 'filter_min_products' not in st.session_state:
    st.session_state.filter_min_products = False  # Default: don't filter
if 'min_products_required' not in st.session_state:
    st.session_state.min_products_required = 5  # Default: 5 products minimum

# Apply custom CSS (vibrant, lively theme)
apply_custom_css()

# --- DATA LOADING ---
df = load_data()
if df is None:
    st.stop()

# Append custom data if available
if not st.session_state.custom_data.empty:
    df = pd.concat([df, st.session_state.custom_data], ignore_index=True)

# Clean data
df = clean_month_data(df)
df = add_category_mapping(df)

# --- SIDEBAR CONFIG ---
with st.sidebar.expander("TIME CONFIGURATION", expanded=True):
    time_view = st.radio("View Data By:", ["Yearly", "Monthly"], horizontal=True)

with st.sidebar.expander("ANALYSIS MODE", expanded=True):
    analysis_mode = st.selectbox("Analysis Mode", ["Single Category", "Composite (Weighted)"])

    if analysis_mode == "Single Category":
        selected_cat = st.selectbox("Category", list(CATEGORIES.keys()))
        selected_categories = [selected_cat]
    else:
        weighting_method = st.selectbox("Weighting Method",
                                        ["Equal Weights", "Interactive Sliders", "Entropy-Based",
                                         "Variance-Based", "PCA-Based", "Correlation-Based"])
        selected_cat = "Composite Index"
        selected_categories = list(CATEGORIES.keys())

with st.sidebar.expander("PERIOD SELECTION", expanded=True):
    if time_view == "Monthly":
        col_y, col_m = st.columns(2)
        with col_y:
            selected_year = st.selectbox("Year", sorted(df['Year'].unique()))
        with col_m:
            if 'Month' in df.columns:
                available_months = sorted([m for m in df[df['Year'] == selected_year]['Month'].unique() if m > 0])
                if available_months:
                    selected_month = st.selectbox("Month", available_months)
                else:
                    st.warning("No data")
                    selected_month = None
            else:
                st.warning("No month data")
                selected_month = None
    else:
        selected_year = st.selectbox("Year", sorted(df['Year'].unique()))
        selected_month = None

with st.sidebar.expander("THRESHOLD CONFIGURATION", expanded=True):
    tau = st.slider("Similarity Threshold (τ)", 0.5, 1.0, 0.85, 0.01)

    # Advanced threshold options
    use_adaptive_threshold = st.checkbox("Use Adaptive Threshold", value=False)
    if use_adaptive_threshold:
        st.info("Threshold will adapt based on network density")

# --- DATA PROCESSING OPTIONS ---
with st.sidebar.expander("DATA PROCESSING OPTIONS", expanded=True):
    st.markdown("### Missing Data Handling")
    
    # Missing data strategy selection
    strategy_options = ['zero', 'mean', 'median', 'city_mean', 'product_mean', 'drop']
    strategy_labels = {
        'zero': 'Zero (Original - may introduce bias)',
        'mean': 'Overall Mean',
        'median': 'Overall Median',
        'city_mean': 'City Mean',
        'product_mean': 'Product Mean',
        'drop': 'Drop Incomplete Cities'
    }
    
    selected_strategy = st.selectbox(
        "Missing Data Strategy",
        strategy_options,
        index=strategy_options.index(st.session_state.missing_data_strategy),
        format_func=lambda x: strategy_labels[x],
        help="How to handle missing city-product combinations"
    )
    
    if selected_strategy != st.session_state.missing_data_strategy:
        st.session_state.missing_data_strategy = selected_strategy
        st.caption(f"✅ Strategy: {strategy_labels[selected_strategy]}")
    
    st.caption(get_missing_data_strategy_description(selected_strategy))
    
    st.markdown("---")
    st.markdown("### Category Filtering")
    
    # Minimum products filter
    filter_enabled = st.checkbox(
        "Filter categories by minimum products",
        value=st.session_state.filter_min_products,
        help="Exclude categories with fewer than minimum products from analysis"
    )
    
    if filter_enabled:
        min_products = st.number_input(
            "Minimum products per category",
            min_value=1,
            max_value=50,
            value=st.session_state.min_products_required,
            help="Categories with fewer products will be excluded"
        )
        st.session_state.filter_min_products = True
        st.session_state.min_products_required = int(min_products)
        st.caption(f"✅ Filter active: {min_products} products minimum")
    else:
        st.session_state.filter_min_products = False
        st.caption("Filter disabled - all categories included")

# --- CATEGORY WEIGHTING LOGIC ---
category_weights = {}

if analysis_mode == "Composite (Weighted)":
    if weighting_method == "Equal Weights":
        val = 1.0 / len(CATEGORIES)
        category_weights = {cat: val for cat in CATEGORIES}
        st.sidebar.success("All categories equally weighted")

    elif weighting_method == "Interactive Sliders":
        with st.sidebar.expander("CATEGORY WEIGHTS", expanded=True):
            st.markdown("Adjust weights for each category:")
            total_user_score = 0
            user_scores = {}
            for cat in CATEGORIES:
                score = st.slider(f"{cat}", 0, 10, 5, key=f"w_{cat}")
                user_scores[cat] = score
                total_user_score += score

            if total_user_score == 0:
                category_weights = {cat: 1.0 / len(CATEGORIES) for cat in CATEGORIES}
            else:
                category_weights = {cat: s / total_user_score for cat, s in user_scores.items()}

    elif weighting_method == "Variance-Based":
        st.sidebar.info("Weights based on price variance across cities")

    elif weighting_method == "PCA-Based":
        st.sidebar.info("Weights based on Principal Component Analysis")

    elif weighting_method == "Correlation-Based":
        st.sidebar.info("Weights based on inverse correlation (redundancy reduction)")

    else:  # Entropy-Based
        st.sidebar.info("Weights based on information entropy")
else:
    category_weights = {selected_cat: 1.0}

# Custom Data Input Section
with st.sidebar.expander("CUSTOM DATA INPUT", expanded=False):
    st.markdown("### Manual Entry")

    with st.form("custom_data_form"):
        col1, col2 = st.columns(2)
        with col1:
            custom_city = st.text_input("City Name")
            custom_year = st.number_input("Year", min_value=2000, max_value=2030, value=selected_year)
        with col2:
            all_products = [p for sublist in CATEGORIES.values() for p in sublist]
            custom_product = st.selectbox("Product", all_products)
            custom_price = st.number_input("Price", min_value=0.0, value=0.0, step=0.01)

        custom_month = st.number_input("Month (optional)", min_value=1, max_value=12, value=1)

        if st.form_submit_button("Add Data Point"):
            if custom_city and custom_product and custom_price > 0:
                product_to_cat = get_product_to_category_map()
                found_cat = product_to_cat.get(custom_product, "Unknown")

                new_row = pd.DataFrame({
                    'City': [custom_city],
                    'Product': [custom_product],
                    'Price': [custom_price],
                    'Year': [int(custom_year)],
                    'Month': [int(custom_month)],
                    'Category': [found_cat]
                })
                st.session_state.custom_data = pd.concat([st.session_state.custom_data, new_row], ignore_index=True)
                st.success(f"Added: {custom_city} - {custom_product}")
                st.rerun()
            else:
                st.error("Please fill all fields")

    st.markdown("### File Upload")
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
                st.success(f"Uploaded {len(new_data)} rows")
                st.rerun()
            else:
                st.error(f"File must contain: {required_cols}")
        except Exception as e:
            st.error(f"Error: {e}")

    if not st.session_state.custom_data.empty:
        st.info(f"{len(st.session_state.custom_data)} custom data points")
        if st.button("Clear Custom Data"):
            st.session_state.custom_data = pd.DataFrame()
            st.rerun()

# --- PROCESSING ---
# For overview: use all available data (aggregate across all years/months)
# For other tabs: use filtered data by selected year/month
overview_time_subset = df.copy()  # All data for overview
time_subset = filter_data_by_time(df, time_view, selected_year, selected_month)  # Filtered data for other tabs

if time_subset.empty:
    st.warning("No data found for selected time period.")
    st.stop()

# Calculate weights based on selected method (using filtered data for consistency)
if analysis_mode == "Composite (Weighted)":
    if weighting_method == "Entropy-Based":
        category_weights = calculate_category_weights_entropy(time_subset, CATEGORIES)
    elif weighting_method == "Variance-Based":
        category_weights = calculate_variance_based_weights(time_subset, CATEGORIES)
    elif weighting_method == "PCA-Based":
        category_weights = calculate_pca_based_weights(time_subset, CATEGORIES)
    elif weighting_method == "Correlation-Based":
        category_weights = calculate_correlation_based_weights(time_subset, CATEGORIES)
else:
    # For Single Category mode, create equal weights
    category_weights = {cat: 1.0 for cat in selected_categories}

all_cities_in_period = sorted(time_subset['City'].unique())
all_cities_overview = sorted(overview_time_subset['City'].unique())  # All cities for overview

# Filter categories by minimum product count if enabled
category_validation_info = None
# Check both the filter flag and the enable flag
if st.session_state.filter_min_products and st.session_state.enable_min_product_filter:
    filtered_categories, category_validation_info = filter_categories_by_product_count(
        time_subset, 
        selected_categories, 
        min_products=st.session_state.min_products_required,
        strict=True
    )
    
    if len(filtered_categories) == 0:
        st.error(f"❌ **No valid categories found!** All selected categories have fewer than {st.session_state.min_products_required} products in the selected time period.")
        st.info("💡 **Suggestions:**\n- Disable the minimum product filter\n- Select a different time period\n- Choose different categories")
        st.stop()
    elif len(filtered_categories) < len(selected_categories):
        excluded = set(selected_categories) - set(filtered_categories)
        excluded_counts = {cat: category_validation_info['invalid_categories'].get(cat, 0) 
                          for cat in excluded}
        st.warning(f"⚠️ **Filtered out {len(excluded)} category(ies) with < {st.session_state.min_products_required} products:**")
        for cat, count in excluded_counts.items():
            st.warning(f"  - {cat}: {count} products")
        st.info(f"✅ **Using {len(filtered_categories)} valid category(ies):** {', '.join(filtered_categories)}")
        selected_categories = filtered_categories
        # Recalculate weights for filtered categories only
        if analysis_mode == "Composite (Weighted)":
            filtered_cat_dict = {cat: CATEGORIES[cat] for cat in selected_categories}
            if weighting_method == "Entropy-Based":
                category_weights = calculate_category_weights_entropy(time_subset, filtered_cat_dict)
            elif weighting_method == "Variance-Based":
                category_weights = calculate_variance_based_weights(time_subset, filtered_cat_dict)
            elif weighting_method == "PCA-Based":
                category_weights = calculate_pca_based_weights(time_subset, filtered_cat_dict)
            elif weighting_method == "Correlation-Based":
                category_weights = calculate_correlation_based_weights(time_subset, filtered_cat_dict)
        else:
            category_weights = {cat: 1.0 for cat in selected_categories}

# Initialize centrality weighting settings
if 'use_centrality_weights' not in st.session_state:
    st.session_state.use_centrality_weights = True  # Default: enabled
if 'centrality_weight_method' not in st.session_state:
    st.session_state.centrality_weight_method = 'entropy'  # Default: entropy-based

# Determine actual missing data strategy based on enable flag
actual_missing_strategy = st.session_state.missing_data_strategy
if not st.session_state.get('enable_missing_data_handling', True):
    # If disabled, force 'zero' strategy (original behavior)
    actual_missing_strategy = 'zero'

# Process data for overview (all data) and other tabs (filtered data)
# Overview processing
overview_sim_matrix, overview_final_weights, overview_centrality_weights_dict = calculate_similarity_matrix(
    overview_time_subset, selected_categories, category_weights, all_cities_overview,
    missing_data_strategy=actual_missing_strategy,
    use_centrality_weights=st.session_state.use_centrality_weights,
    centrality_weight_method=st.session_state.centrality_weight_method
)

# Regular processing (for other tabs)
sim_matrix, final_weights, centrality_weights_dict = calculate_similarity_matrix(
    time_subset, selected_categories, category_weights, all_cities_in_period,
    missing_data_strategy=actual_missing_strategy,
    use_centrality_weights=st.session_state.use_centrality_weights,
    centrality_weight_method=st.session_state.centrality_weight_method
)

# Store centrality weights in session state for access in other sections
st.session_state.centrality_weights_dict = centrality_weights_dict

cities = all_cities_in_period
overview_cities = all_cities_overview

# Adaptive threshold (using filtered data for consistency)
if use_adaptive_threshold:
    # Adjust tau based on network density
    upper_tri = sim_matrix[np.triu_indices_from(sim_matrix, k=1)]
    tau = np.percentile(upper_tri, 70)  # Use 70th percentile

# Build graphs
G, adj_matrix_data, edge_weights = build_graph(sim_matrix, cities, tau)
overview_G, overview_adj_matrix_data, overview_edge_weights = build_graph(overview_sim_matrix, overview_cities, tau)

# Calculate centralities
cent_df, cent_norm, deg, close, betw, eig = calculate_centralities(G, cities)
overview_cent_df, overview_cent_norm, overview_deg, overview_close, overview_betw, overview_eig = calculate_centralities(overview_G, overview_cities)

# Community detection
communities = detect_communities(G)
overview_communities = detect_communities(overview_G)

# Comprehensive binary relation properties check
all_relation_props = check_all_binary_relation_properties(sim_matrix, cities, tau)
overview_all_relation_props = check_all_binary_relation_properties(overview_sim_matrix, overview_cities, tau)
# Keep backward compatibility for sidebar
relation_props = check_relation_properties(sim_matrix, cities, tau)
reflexive_result, reflexive_msg = relation_props['reflexive']
symmetric_result, symmetric_msg = relation_props['symmetric']
transitive_result, transitive_msg = relation_props['transitive']

# Data Quality Check
with st.sidebar.expander("DATA QUALITY STATUS", expanded=False):
    pivot = time_subset.pivot_table(index='City', columns='Product', values='Price', aggfunc='mean').fillna(0)
    st.metric("Cities", len(pivot))
    st.metric("Products", len(pivot.columns))
    missing_pct = (pivot == 0).sum().sum() / (pivot.shape[0] * pivot.shape[1]) * 100
    st.metric("Missing Data", f"{missing_pct:.1f}%")
    
    st.markdown("---")
    st.markdown("**Processing Settings:**")
    strategy_labels = {
        'zero': 'Zero', 'mean': 'Mean', 'median': 'Median',
        'city_mean': 'City Mean', 'product_mean': 'Product Mean', 'drop': 'Drop'
    }
    st.caption(f"📊 Missing Data: {strategy_labels.get(st.session_state.missing_data_strategy, st.session_state.missing_data_strategy)}")
    
    if st.session_state.use_centrality_weights:
        method_label = 'Entropy' if st.session_state.centrality_weight_method == 'entropy' else 'Equal'
        st.caption(f"⚖️ Centrality Weights: {method_label} (Active)")
    else:
        st.caption("❌ Centrality Weights: Disabled")
    
    if st.session_state.filter_min_products:
        # Count valid categories
        valid_cats = [cat for cat in selected_categories 
                     if time_subset[time_subset['Category'] == cat]['Product'].nunique() >= st.session_state.min_products_required]
        st.caption(f"✅ Min Products: {st.session_state.min_products_required} (Active)")
        st.caption(f"📂 Valid Categories: {len(valid_cats)}/{len(selected_categories)}")
    else:
        st.caption("❌ Min Products Filter: Disabled")
    
    if time_view == "Monthly":
        st.info(f"📅 {selected_year}-{selected_month:02d}")
    else:
        st.info(f"📅 {selected_year}")

# Relation Properties
with st.sidebar.expander("RELATION PROPERTIES", expanded=False):
    st.markdown("### Mathematical Properties")

    st.markdown(f"""
    **Reflexive: {reflexive_result}**  
    <small>{reflexive_msg}</small>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    **Symmetric: {symmetric_result}**  
    <small>{symmetric_msg}</small>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    **Transitive: {transitive_result}**  
    <small>{transitive_msg}</small>
    """, unsafe_allow_html=True)

    if reflexive_result and symmetric_result and transitive_result:
        st.success("**Equivalence Relation**")
    elif reflexive_result and transitive_result:
        st.info("**Partial Order**")

# Methodology
with st.sidebar.expander("METHODOLOGY", expanded=False):
    st.markdown("""
    **Pakistan Economic Connectivity Dashboard**

    This advanced analytics platform applies **Discrete Mathematics** and **Graph Theory** 
    to model Pakistan's economy as a network.

    **Core Concepts:**
    * **Graph Theory:** Centrality measures identify economic hubs
    * **Binary Relations:** Tests for mathematical properties
    * **Set Theory:** Hasse diagrams show temporal evolution
    * **Linear Algebra:** PCA for dimensionality reduction
    * **Information Theory:** Entropy-based weighting

    **Advanced Features:**
    * 3D network visualization with rotation
    * Geographic mapping with coordinates
    * Community detection algorithms
    * Time-series forecasting
    * Interactive similarity analysis
    """)

# Export Options
with st.sidebar.expander("EXPORT OPTIONS", expanded=False):
    st.markdown("### Download Results")

    if st.button("Export Centrality Data"):
        csv = cent_df.to_csv()
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name=f"centrality_{selected_year}.csv",
            mime="text/csv"
        )

    if st.button("Export Network Data"):
        # Export edge list
        edge_list = [(u, v, {'weight': w}) for (u, v), w in edge_weights.items()]
        edge_df = pd.DataFrame([(u, v, d['weight']) for u, v, d in edge_list],
                               columns=['Source', 'Target', 'Weight'])
        csv = edge_df.to_csv(index=False)
        st.download_button(
            label="Download Edge List",
            data=csv,
            file_name=f"network_edges_{selected_year}.csv",
            mime="text/csv"
        )

# Render header
render_title(selected_year)

# --- GLOBAL VARS FOR TABS ---
period_label = f"{selected_year}-{int(selected_month):02d}" if (
        time_view == "Monthly" and selected_month is not None) else f"{selected_year}"

# --- TABS ---
tab0, tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9, tab10, tab11 = st.tabs([
    "OVERVIEW",
    "NETWORK 2D",
    "NETWORK 3D",
    "GEOGRAPHIC",
    "WEIGHTING",
    "MATRICES",
    "TEMPORAL",
    "ADVANCED",
    "ANIMATED",
    "TIME SERIES",
    "EXPLORER",
    "ACADEMIC"
])

with tab0:
    st.markdown("## DASHBOARD OVERVIEW")
    
    # Overview information
    overview_period_label = "All Available Data"
    if analysis_mode == "Single Category":
        st.info(f"📊 **Overview Period:** **{overview_period_label}** (Aggregated) | Category: **{selected_cat}** | Filtered Period: **{period_label}**")
    else:
        st.info(f"📊 **Overview Period:** **{overview_period_label}** (Aggregated) | Mode: **Composite Index** | Method: **{weighting_method}** | Filtered Period: **{period_label}**")
    
    st.caption("ℹ️ **Note:** Overview shows aggregated data across all available years/months. Other tabs use the selected time period filter.")
    
    st.markdown("---")

    # KPI Cards Row (using overview data - all available data) - Appears first after heading
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        render_kpi_card(
            label="CITIES ANALYZED",
            value=str(overview_G.number_of_nodes()),
            delta=f"{len(overview_cities)} nodes",
            accent_color="#3b82f6",
            theme=None
        )

    with col2:
        render_kpi_card(
            label="CONNECTIONS",
            value=str(overview_G.number_of_edges()),
            delta=f"{nx.density(overview_G):.1%} density",
            accent_color="#10b981",
            theme=None
        )

    with col3:
        if overview_deg:
            top_city = max(overview_deg, key=overview_deg.get)
            render_kpi_card(
                label="TOP HUB CITY",
                value=top_city,
                delta=f"{overview_deg[top_city]:.3f} score",
                accent_color="#3b82f6",
                theme=None
            )

    with col4:
        avg_sim = overview_sim_matrix[np.triu_indices_from(overview_sim_matrix, k=1)].mean()
        render_kpi_card(
            label="AVG SIMILARITY",
            value=f"{avg_sim:.3f}",
            delta=f"τ = {tau:.2f}",
            accent_color="#10b981",
            theme=None
        )
    
    # Add community KPI
    col5 = st.columns(1)[0] if len(overview_cities) > 0 else None
    if col5:
        with col5:
            n_communities = len(set(overview_communities.values())) if overview_communities else 0
            render_kpi_card(
                label="COMMUNITIES",
                value=str(n_communities),
                delta="detected",
                accent_color="#10b981",
                theme=None
            )

    st.markdown("---")
    
    # DATA PROCESSING CONTROLS SECTION - After KPI cards
    st.markdown("### DATA PROCESSING CONTROLS")
    
    # Initialize enable flags if not present
    if 'enable_missing_data_handling' not in st.session_state:
        st.session_state.enable_missing_data_handling = True  # Default enabled
    if 'enable_min_product_filter' not in st.session_state:
        st.session_state.enable_min_product_filter = st.session_state.filter_min_products  # Sync with existing state
    
    # Create two columns for the controls
    col_control1, col_control2 = st.columns(2)
    
    with col_control1:
        st.markdown("#### Missing Data Handling")
        
        # Checkbox to enable/disable missing data handling
        enable_missing = st.checkbox(
            "Enable Missing Data Handling",
            value=st.session_state.enable_missing_data_handling,
            key="cb_enable_missing_data",
            help="When enabled, missing city-product combinations will be handled using the selected strategy"
        )
        
        if enable_missing:
            # Strategy selection dropdown
            strategy_options = ['zero', 'mean', 'median', 'city_mean', 'product_mean', 'drop']
            strategy_labels = {
                'zero': 'Zero (Original - may introduce bias)',
                'mean': 'Overall Mean',
                'median': 'Overall Median',
                'city_mean': 'City Mean',
                'product_mean': 'Product Mean',
                'drop': 'Drop Incomplete Cities'
            }
            
            selected_strategy = st.selectbox(
                "Missing Data Strategy",
                strategy_options,
                index=strategy_options.index(st.session_state.missing_data_strategy),
                format_func=lambda x: strategy_labels[x],
                key="sb_missing_strategy",
                help="Select how to handle missing city-product combinations"
            )
            
            # Show description
            strategy_desc = get_missing_data_strategy_description(selected_strategy)
            st.caption(f"ℹ️ {strategy_desc}")
            
            # Update session state if changed
            if selected_strategy != st.session_state.missing_data_strategy:
                st.session_state.missing_data_strategy = selected_strategy
        else:
            st.caption("⚠️ Missing data handling is disabled. Missing values will be treated as zero.")
            # When disabled, set to 'zero' but don't apply it
            if st.session_state.missing_data_strategy != 'zero':
                st.info("💡 Note: Current strategy is still set, but will not be applied until enabled.")
        
        # Update session state
        st.session_state.enable_missing_data_handling = enable_missing
    
    with col_control2:
        st.markdown("#### Minimum Products Filter")
        
        # Checkbox to enable/disable min product filter
        enable_filter = st.checkbox(
            "Enable Minimum Products Filter",
            value=st.session_state.enable_min_product_filter,
            key="cb_enable_min_products",
            help="When enabled, categories with fewer than the minimum products will be excluded from analysis"
        )
        
        if enable_filter:
            # Number input for minimum products
            min_products = st.number_input(
                "Minimum Products Required",
                min_value=1,
                max_value=50,
                value=st.session_state.min_products_required,
                key="ni_min_products",
                help="Categories with fewer than this number of products will be excluded"
            )
            
            st.caption(f"✅ Filter active: Categories with < {min_products} products will be excluded")
            
            # Update session state
            st.session_state.filter_min_products = True
            st.session_state.min_products_required = int(min_products)
        else:
            st.caption("❌ Filter disabled - all categories will be included")
            st.session_state.filter_min_products = False
        
        # Update session state
        st.session_state.enable_min_product_filter = enable_filter
    
    # Apply button
    st.markdown("---")
    col_apply1, col_apply2, col_apply3 = st.columns([1, 2, 1])
    with col_apply2:
        if st.button("🔄 Apply Settings & Refresh Analysis", type="primary", use_container_width=True):
            st.success("✅ Settings applied! Refreshing analysis...")
            st.rerun()
    
    # Show current status
    st.markdown("#### Current Processing Status")
    status_col1, status_col2 = st.columns(2)
    
    with status_col1:
        missing_status = "✅ Enabled" if st.session_state.enable_missing_data_handling else "❌ Disabled"
        strategy_labels_display = {
            'zero': 'Zero', 'mean': 'Mean', 'median': 'Median',
            'city_mean': 'City Mean', 'product_mean': 'Product Mean', 'drop': 'Drop'
        }
        strategy_display = strategy_labels_display.get(st.session_state.missing_data_strategy, st.session_state.missing_data_strategy)
        st.info(f"**Missing Data:** {missing_status} | Strategy: **{strategy_display}**")
    
    with status_col2:
        filter_status = "✅ Enabled" if st.session_state.enable_min_product_filter else "❌ Disabled"
        if st.session_state.enable_min_product_filter:
            st.info(f"**Min Products Filter:** {filter_status} | Minimum: **{st.session_state.min_products_required}**")
        else:
            st.info(f"**Min Products Filter:** {filter_status}")
    
    st.markdown("---")
    st.markdown("<br>", unsafe_allow_html=True)

    # Comprehensive Binary Relation Properties Section (using overview data)
    st.markdown("### COMPREHENSIVE BINARY RELATION PROPERTIES")
    
    if overview_all_relation_props:
        theme_colors = get_theme_colors()
        
        # Build HTML for all properties
        props_html = ""
        for prop, value in overview_all_relation_props.items():
            if prop == 'relation_type':
                continue
            
            # Unpack only if it's a tuple
            if isinstance(value, tuple) and len(value) == 2:
                result, msg = value
            else:
                continue
            
            prop_name = prop.replace('_', ' ').title()
            status_icon = "✓" if result else "✗"
            status_color = theme_colors['accent_green'] if result else theme_colors['accent_red']
            bg_color = theme_colors['bg_surface']
            text_color = theme_colors['text_primary']
            text_muted = theme_colors['text_muted']
            
            props_html += f"""
            <div style='background: {bg_color};
                        border-left: 4px solid {status_color};
                        border-radius: 6px;
                        padding: 16px;
                        margin: 8px 0;
                        box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
                <div style='display: flex; align-items: center; gap: 12px;'>
                    <span style='color: {status_color}; font-size: 20px; font-weight: bold;'>{status_icon}</span>
                    <div style='flex: 1;'>
                        <strong style='color: {text_color}; font-size: 14px; letter-spacing: 0.5px;'>{prop_name.upper()}</strong>
                        <p style='color: {text_muted}; font-size: 12px; margin: 4px 0 0 0; line-height: 1.4;'>{msg}</p>
                    </div>
                </div>
            </div>
            """
        
        st.markdown(props_html, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Summary Statistics
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### CENTRALITY OVERVIEW")

        fig_radar = render_radar_chart(overview_cent_norm)
        if fig_radar:
            st.plotly_chart(fig_radar, width='stretch')

    with col_b:
        st.markdown("### NETWORK STATISTICS")

        stats_data = {
            "Metric": [
                "Number of Nodes",
                "Number of Edges",
                "Network Density",
                "Average Degree",
                "Number of Components",
                "Diameter (if connected)",
                "Average Clustering",
                "Transitivity"
            ],
            "Value": [
                str(overview_G.number_of_nodes()),
                str(overview_G.number_of_edges()),
                f"{nx.density(overview_G):.4f}",
                f"{sum(dict(overview_G.degree()).values()) / overview_G.number_of_nodes():.2f}" if overview_G.number_of_nodes() > 0 else "0",
                str(nx.number_connected_components(overview_G)),
                str(nx.diameter(overview_G)) if nx.is_connected(overview_G) else "N/A",
                f"{nx.average_clustering(overview_G):.4f}",
                f"{nx.transitivity(overview_G):.4f}"
            ]
        }

        stats_df = pd.DataFrame(stats_data)
        st.dataframe(stats_df, hide_index=True, width='stretch')

        fig_hist = render_degree_distribution(overview_G)
        if fig_hist:
            st.plotly_chart(fig_hist, width='stretch')

with tab1:
    st.markdown("## NETWORK 2D VISUALIZATION")
    
    # Visualization mode selector
    viz_mode = st.radio(
        "Visualization Mode:",
        ["Static Network (Matplotlib)", "Instant Dynamic Network (Client-Side)", "Physics-Based Interactive (PyVis)", "Physics with Communities"],
        horizontal=True,
        key="network_2d_mode"
    )
    
    if viz_mode == "Static Network (Matplotlib)":
        render_network_visualization(G, deg, edge_weights, selected_cat, period_label, relation_props)
    
    elif viz_mode == "Instant Dynamic Network (Client-Side)":
        st.markdown("### INSTANT DYNAMIC NETWORK")
        st.caption("**No page reloads!** Use the slider INSIDE the graph to filter edges instantly. All filtering happens in your browser.")
        st.info("💡 **Tip:** The slider in the top-right corner of the graph controls the similarity threshold. Edges appear/disappear instantly without any page reload. Nodes bounce and react in real-time!")
        
        # Build a graph with ALL edges (threshold = 0.0) so JavaScript has everything to filter
        # We perform the filtering in the browser now, not in Python
        G_full, _, _ = build_graph(sim_matrix, cities, 0.0)
        
        # Render the dynamic graph
        visualizer_dynamic.render_dynamic_graph(G_full, sim_matrix, cities)
        
        st.markdown("#### HOW IT WORKS")
        col_dyn1, col_dyn2 = st.columns(2)
        with col_dyn1:
            st.markdown("""
            **Client-Side Magic:**
            - All edges sent to browser once
            - JavaScript filters in real-time
            - No Python communication needed
            - Smooth, instant updates
            """)
        with col_dyn2:
            st.markdown("""
            **Physics Engine:**
            - Force-directed layout
            - Nodes bounce dynamically
            - Edges hide/show instantly
            - Real-time statistics
            """)
    
    elif viz_mode == "Physics-Based Interactive (PyVis)":
        st.markdown("### PHYSICS-BASED NETWORK")
        st.caption("Drag nodes to rearrange them. Scroll to zoom. Watch nodes bounce and settle into stable positions!")
        st.info("💡 **Tip:** When you adjust the threshold slider, nodes will fly in from the center and bounce into their new positions. This creates a smooth, premium animation effect even though the page technically reloads.")
        
        # Render physics graph
        render_physics_graph(G, tau, None, cities, deg)
        
        # Show controls
        st.markdown("#### INTERACTION CONTROLS")
        col_phys1, col_phys2 = st.columns(2)
        with col_phys1:
            st.markdown("""
            **Mouse Controls:**
            - **Click & Drag:** Move nodes around
            - **Scroll:** Zoom in/out
            - **Hover:** See node details
            """)
        with col_phys2:
            st.markdown("""
            **Physics Behavior:**
            - Nodes repel each other (gravity)
            - Connected nodes attract (springs)
            - Automatic stabilization
            - Smooth animations
            """)
    
    elif viz_mode == "Physics with Communities":
        st.markdown("### PHYSICS NETWORK WITH COMMUNITY COLORS")
        st.caption("Same physics behavior, but nodes are colored by their community membership.")
        
        # Get communities for coloring
        if communities:
            # Convert communities dict to node->community_id mapping
            comm_mapping = {}
            for node in G.nodes():
                comm_mapping[node] = communities.get(node, 0)
            
            render_physics_graph_with_communities(
                G, tau, None, cities, deg, comm_mapping
            )
        else:
            st.warning("No communities detected. Using standard physics graph.")
            render_physics_graph(G, tau, None, cities, deg)

with tab2:
    render_3d_network(G, cities, deg, selected_cat, period_label)

with tab3:
    render_geographic_map(G, cities, cent_df)

with tab4:
    render_centrality_weighting(cent_norm)

with tab5:
    render_matrices(sim_matrix, adj_matrix_data, cities, tau)

with tab6:
    st.markdown("## TEMPORAL & HISTORICAL ANALYSIS")

    analysis_type = st.radio(
        "Select Analysis:",
        ["Hasse Diagram", "Period Comparison"],
        horizontal=True
    )

    if analysis_type == "Hasse Diagram":
        st.markdown("### TEMPORAL HASSE DIAGRAM")
        st.info("Visualizes subset relations between networks across time periods.")

        if st.button("Generate Hasse Diagram", type="primary"):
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
                        sub = df[(df['Year'] == year) & (df['Month'] == month) &
                                 (df['Category'].isin(selected_categories))]
                        period_label_temp = f"{year}-{int(month):02d}"
                    else:
                        sub = df[(df['Year'] == year) & (df['Category'].isin(selected_categories))]
                        period_label_temp = f"Year_{year}"

                    if sub.empty:
                        continue

                    p = sub.pivot_table(index='City', columns='Product', values='Price',
                                        aggfunc='mean').fillna(0)
                    if p.empty:
                        continue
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

                    history[period_label_temp] = edges

                fig_h, found = render_hasse_diagram(history, tau)
                if found and fig_h:
                    st.pyplot(fig_h)
                    st.success("Subset relations visualized!")

                    st.markdown("### CONNECTION COUNT OVER TIME")
                    fig_counts = render_edge_counts_chart(history)
                    st.plotly_chart(fig_counts, width='stretch')
                else:
                    st.warning(f"No strict subset relations at τ = {tau:.2f}")
    else:
        st.markdown("### PERIOD COMPARISON")
        st.info("Period comparison feature - coming soon")

with tab7:
    st.markdown("## ADVANCED ANALYTICS")
    
    advanced_analysis = st.selectbox(
        "Select Analysis Type:",
        ["Community Detection", "Network Robustness", "Threshold Analysis", "Motif Analysis", 
         "Cliques & Cores", "Spatial Autocorrelation", "Network Embeddings", "Null Models"]
    )
    
    if advanced_analysis == "Community Detection":
        render_community_detection(G, communities, cent_df)
        
        # Advanced community detection
        st.markdown("### ADVANCED COMMUNITY DETECTION")
        comm_method = st.selectbox("Algorithm", ["Louvain", "Leiden", "Greedy Modularity"])
        if st.button("Run Advanced Detection"):
            comm_dict = detect_communities_advanced(G, method=comm_method.lower())
            if comm_dict:
                st.success(f"Detected {len(set(comm_dict.values()))} communities using {comm_method}")
                comm_df = pd.DataFrame([comm_dict]).T
                comm_df.columns = ['Community']
                st.dataframe(comm_df, width='stretch')
    
    elif advanced_analysis == "Network Robustness":
        from modules.graph_logic import analyze_network_robustness
        robustness_metrics = analyze_network_robustness(G)
        st.markdown("### NETWORK ROBUSTNESS METRICS")
        metrics_df = pd.DataFrame([robustness_metrics]).T
        metrics_df.columns = ['Value']
        # Convert all values to strings to avoid Arrow serialization issues
        metrics_df['Value'] = metrics_df['Value'].astype(str)
        st.dataframe(metrics_df, width='stretch')
        
        # Targeted attack simulation
        st.markdown("### TARGETED ATTACK SIMULATION")
        attack_strategy = st.selectbox("Attack Strategy", ["Degree", "Betweenness", "Closeness"])
        attack_fraction = st.slider("Fraction to Remove", 0.0, 0.5, 0.1, 0.01)
        if st.button("Simulate Attack"):
            attack_results = simulate_targeted_attack(G, attack_strategy.lower(), attack_fraction)
            
            # Get theme colors
            colors = get_theme_colors()
            
            # Display results in formatted KPI cards
            col_att1, col_att2, col_att3, col_att4, col_att5 = st.columns(5)
            
            with col_att1:
                render_kpi_card("Nodes Removed", str(attack_results.get('nodes_removed', 0)), 
                              accent_color=colors['accent_red'], theme=None)
            
            with col_att2:
                render_kpi_card("Initial Components", str(attack_results.get('initial_components', 0)), 
                              accent_color=colors['accent_blue'], theme=None)
            
            with col_att3:
                render_kpi_card("Final Components", str(attack_results.get('final_components', 0)), 
                              accent_color=colors['accent_blue'], theme=None)
            
            with col_att4:
                render_kpi_card("Largest Component", str(attack_results.get('largest_component_size', 0)), 
                              accent_color=colors['accent_green'], theme=None)
            
            with col_att5:
                frag = attack_results.get('fragmentation', 0)
                render_kpi_card("Fragmentation", f"{frag:.3f}", 
                              accent_color=colors['accent_yellow'], theme=None)
    
    elif advanced_analysis == "Threshold Analysis":
        render_threshold_analysis(sim_matrix, cities, tau, G)
    
    elif advanced_analysis == "Motif Analysis":
        st.markdown("### NETWORK MOTIFS")
        motif_size = st.selectbox("Motif Size", [3, 4])
        motifs = count_network_motifs(G, motif_size)
        
        # Get theme colors
        colors = get_theme_colors()
        
        # Display motifs in formatted KPI cards
        if motifs:
            if motif_size == 3 and 'triangles' in motifs:
                col_mot1 = st.columns(1)[0]
                with col_mot1:
                    render_kpi_card("Triangles Found", f"{motifs['triangles']:,}", 
                                  accent_color=colors['accent_blue'], theme=None)
            elif motif_size == 4 and 'squares' in motifs:
                col_mot1 = st.columns(1)[0]
                with col_mot1:
                    render_kpi_card("Squares Found", f"{motifs['squares']:,}", 
                                  accent_color=colors['accent_green'], theme=None)
    
    elif advanced_analysis == "Cliques & Cores":
        st.markdown("### CLIQUES AND K-CORES")
        clique_results = find_cliques_and_cores(G)
        st.json(clique_results)
    
    elif advanced_analysis == "Spatial Autocorrelation":
        st.markdown("### SPATIAL AUTOCORRELATION")
        # Use degree as attribute
        deg_dict = dict(G.degree())
        morans_i = calculate_morans_i(G, deg_dict)
        geary_c = calculate_geary_c(G, deg_dict)
        
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            render_kpi_card("Moran's I", f"{morans_i:.4f}" if morans_i else "N/A", 
                          theme=None)
        with col_m2:
            render_kpi_card("Geary's C", f"{geary_c:.4f}" if geary_c else "N/A",
                          theme=None)
        
        # Spatial clusters
        clusters = detect_spatial_clusters(G, deg_dict)
        if clusters:
            st.markdown("### SPATIAL CLUSTERS")
            st.json(clusters['clusters'])
    
    elif advanced_analysis == "Network Embeddings":
        st.markdown("### NETWORK EMBEDDINGS")
        embedding_method = st.selectbox("Embedding Method", ["Node2Vec", "DeepWalk"])
        if st.button("Generate Embeddings"):
            with st.spinner("Generating embeddings..."):
                embeddings = embed_network_node2vec(G)
                if embeddings:
                    st.success(f"Generated embeddings for {len(embeddings)} nodes")
                    # Visualize in 2D
                    viz_method = st.selectbox("Visualization Method", ["t-SNE", "UMAP", "PCA"])
                    emb_2d = visualize_embeddings_2d(embeddings, method=viz_method.lower().replace('-', ''), 
                                                     theme=None)
                    if not emb_2d.empty:
                        import plotly.express as px
                        fig = px.scatter(emb_2d, x='x', y='y', text='node', 
                                        title=f"Network Embeddings ({viz_method})")
                        colors = get_theme_colors()
                        fig.update_layout(
                            template=colors['plotly_template'],
                            paper_bgcolor=colors['paper_bg'],
                            plot_bgcolor=colors['plot_bg']
                        )
                        st.plotly_chart(fig, width='stretch')
    
    elif advanced_analysis == "Null Models":
        st.markdown("### NULL MODEL COMPARISON")
        null_model = st.selectbox("Null Model Type", ["Erdos-Renyi", "Barabasi-Albert", "Watts-Strogatz"])
        if st.button("Compare to Null Model"):
            comparison = compare_to_null_models(G)
            st.json(comparison)
            
            # Small-world coefficient
            sw_coeff = calculate_small_world_coefficient(G)
            if sw_coeff:
                st.markdown("### SMALL-WORLD COEFFICIENT")
                st.json(sw_coeff)


with tab8:
    st.markdown("## ANIMATED NETWORK EVOLUTION")
    
    # Build history graphs for animation
    if time_view == "Monthly":
        periods_list_anim = []
        for year in sorted(df['Year'].unique()):
            if 'Month' in df.columns:
                months = sorted([m for m in df[df['Year'] == year]['Month'].unique() if m > 0])
                for month in months:
                    periods_list_anim.append(f"{year}-{int(month):02d}")
    else:
        periods_list_anim = [f"Year_{year}" for year in sorted(df['Year'].unique())]
    
    if len(periods_list_anim) > 1:
        history_graphs = {}
        deg_history = {}
        
        for period_label_anim in periods_list_anim[:10]:  # Limit to 10 periods for performance
            year, month = period_label_anim.split('-') if '-' in period_label_anim else (period_label_anim.replace('Year_', ''), None)
            year = int(year)
            month = int(month) if month else None
            
            if month:
                sub_anim = df[(df['Year'] == year) & (df['Month'] == month) & 
                             (df['Category'].isin(selected_categories))]
            else:
                sub_anim = df[(df['Year'] == year) & (df['Category'].isin(selected_categories))]
            
            if not sub_anim.empty:
                p_anim = sub_anim.pivot_table(index='City', columns='Product', values='Price',
                                              aggfunc='mean').fillna(0)
                if not p_anim.empty:
                    s_anim = MinMaxScaler()
                    p_n_anim = pd.DataFrame(s_anim.fit_transform(p_anim), index=p_anim.index, columns=p_anim.columns)
                    sim_anim = cosine_similarity(p_n_anim)
                    sim_anim = np.clip(sim_anim, -1, 1)
                    
                    G_anim, _, _ = build_graph(sim_anim, p_anim.index.tolist(), tau)
                    history_graphs[period_label_anim] = G_anim
                    deg_anim = dict(G_anim.degree())
                    deg_history[period_label_anim] = deg_anim
        
        if history_graphs:
            # Animation type selector
            anim_type = st.radio(
                "Animation Type:",
                ["Network Graph", "Bar Chart (Degree Centrality)", "Graph Metrics Over Time"],
                horizontal=True,
                key="anim_type_selector"
            )
            
            if anim_type == "Network Graph":
                fig_anim = render_animated_network(history_graphs, cities, deg_history, selected_cat)
                if fig_anim:
                    st.plotly_chart(fig_anim, width='stretch', use_container_width=True)
            
            elif anim_type == "Bar Chart (Degree Centrality)":
                fig_bar = render_animated_bar_chart(history_graphs, deg_history, selected_cat)
                if fig_bar:
                    st.plotly_chart(fig_bar, width='stretch', use_container_width=True)
                else:
                    st.warning("Unable to generate bar chart animation")
            
            elif anim_type == "Graph Metrics Over Time":
                fig_metrics = render_animated_graph_metrics(history_graphs, deg_history, selected_cat)
                if fig_metrics:
                    st.plotly_chart(fig_metrics, width='stretch', use_container_width=True)
                else:
                    st.warning("Unable to generate metrics animation")
        else:
            st.warning("Insufficient historical data for animation")
    else:
        st.info("Need multiple time periods for animation. Switch to 'Yearly' view or select multiple months.")


with tab9:
    st.markdown("## TIME SERIES DASHBOARD")
    
    # Build metrics history
    if time_view == "Monthly":
        periods_ts = []
        for year in sorted(df['Year'].unique()):
            if 'Month' in df.columns:
                months = sorted([m for m in df[df['Year'] == year]['Month'].unique() if m > 0])
                for month in months:
                    periods_ts.append(f"{year}-{int(month):02d}")
    else:
        periods_ts = [f"Year_{year}" for year in sorted(df['Year'].unique())]
    
    if len(periods_ts) > 1:
        metrics_history = {}
        
        for period_ts in periods_ts[:20]:  # Limit for performance
            year, month = period_ts.split('-') if '-' in period_ts else (period_ts.replace('Year_', ''), None)
            year = int(year)
            month = int(month) if month else None
            
            if month:
                sub_ts = df[(df['Year'] == year) & (df['Month'] == month) & 
                           (df['Category'].isin(selected_categories))]
            else:
                sub_ts = df[(df['Year'] == year) & (df['Category'].isin(selected_categories))]
            
            if not sub_ts.empty:
                p_ts = sub_ts.pivot_table(index='City', columns='Product', values='Price',
                                         aggfunc='mean').fillna(0)
                if not p_ts.empty:
                    s_ts = MinMaxScaler()
                    p_n_ts = pd.DataFrame(s_ts.fit_transform(p_ts), index=p_ts.index, columns=p_ts.columns)
                    sim_ts = cosine_similarity(p_n_ts)
                    sim_ts = np.clip(sim_ts, -1, 1)
                    
                    G_ts, _, _ = build_graph(sim_ts, p_ts.index.tolist(), tau)
                    
                    metrics_history[period_ts] = {
                        'density': nx.density(G_ts),
                        'clustering': nx.average_clustering(G_ts),
                        'modularity': calculate_modularity(G_ts, detect_communities(G_ts)) if G_ts.number_of_nodes() > 0 else 0,
                        'avg_degree': sum(dict(G_ts.degree()).values()) / G_ts.number_of_nodes() if G_ts.number_of_nodes() > 0 else 0
                    }
        
        if metrics_history:
            fig_ts = render_time_series_dashboard({}, metrics_history)
            if fig_ts:
                st.plotly_chart(fig_ts, width='stretch')
            
            # Forecasting
            st.markdown("### FORECASTING")
            periods_ahead_input = st.number_input("Periods to Forecast", min_value=1, max_value=10, value=3, step=1, key="forecast_periods")
            
            if st.button("Generate Forecast", key="btn_forecast"):
                with st.spinner("Generating forecasts..."):
                    forecast = forecast_network_metrics(metrics_history, periods_ahead=int(periods_ahead_input))
                if forecast:
                    # Display forecasts in a formatted way
                    st.success(f"✅ Forecast generated for {len(forecast)} metric(s)")
                    
                    # Create forecast periods labels
                    last_period = sorted(periods_ts)[-1]
                    forecast_periods = []
                    for i in range(1, int(periods_ahead_input) + 1):
                        if time_view == "Monthly":
                            # Parse last period and increment
                            if '-' in last_period:
                                year, month = last_period.split('-')
                                year = int(year)
                                month = int(month)
                                month += i
                                while month > 12:
                                    month -= 12
                                    year += 1
                                forecast_periods.append(f"{year}-{month:02d}")
                            else:
                                forecast_periods.append(f"Period +{i}")
                        else:
                            year = int(last_period.replace('Year_', ''))
                            forecast_periods.append(f"Year_{year + i}")
                    
                    # Display each metric forecast
                    for metric_name, forecast_values in forecast.items():
                        st.markdown(f"#### {metric_name.upper()} Forecast")
                        
                        # Create DataFrame for table display
                        forecast_df = pd.DataFrame({
                            'Period': forecast_periods,
                            'Forecasted Value': forecast_values
                        })
                        st.dataframe(forecast_df, hide_index=True, width='stretch')
                        
                        # Create visualization
                        import plotly.graph_objects as go
                        
                        # Get historical values
                        historical_values = [metrics_history[p].get(metric_name, 0) for p in sorted(periods_ts)]
                        historical_periods = sorted(periods_ts)
                        
                        # Combine all periods for x-axis
                        all_periods = historical_periods + forecast_periods
                        # Use numeric indices for x-axis to support add_vline
                        x_indices = list(range(len(all_periods)))
                        
                        fig_forecast = go.Figure()
                        
                        # Historical data
                        hist_indices = x_indices[:len(historical_periods)]
                        fig_forecast.add_trace(go.Scatter(
                            x=hist_indices,
                            y=historical_values,
                            mode='lines+markers',
                            name='Historical',
                            line=dict(color='#3b82f6', width=2),
                            marker=dict(size=6),
                            hovertemplate='<b>%{text}</b><br>Value: %{y:.3f}<extra></extra>',
                            text=historical_periods
                        ))
                        
                        # Forecast data
                        forecast_indices = x_indices[len(historical_periods):]
                        fig_forecast.add_trace(go.Scatter(
                            x=forecast_indices,
                            y=forecast_values,
                            mode='lines+markers',
                            name='Forecast',
                            line=dict(color='#10b981', width=2, dash='dash'),
                            marker=dict(size=6, symbol='diamond'),
                            hovertemplate='<b>%{text}</b><br>Value: %{y:.3f}<extra></extra>',
                            text=forecast_periods
                        ))
                        
                        # Add vertical line separating historical and forecast
                        # Use the index position (last historical period index)
                        vline_x = len(historical_periods) - 1
                        fig_forecast.add_vline(
                            x=vline_x,
                            line_dash="dot",
                            line_color="gray",
                            annotation_text="Forecast Start"
                        )
                        
                        fig_forecast.update_layout(
                            title=f"{metric_name.upper()} - Historical vs Forecast",
                            xaxis_title="Period",
                            yaxis_title="Value",
                            height=400,
                            hovermode='x unified',
                            template='plotly_dark',
                            paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(0,0,0,0)',
                            xaxis=dict(
                                tickmode='array',
                                tickvals=x_indices,
                                ticktext=all_periods,
                                tickangle=-45
                            )
                        )
                        
                        st.plotly_chart(fig_forecast, width='stretch')
                else:
                    st.warning("⚠️ Could not generate forecast. Ensure you have sufficient historical data (at least 3 periods).")
            
            # Anomaly detection
            st.markdown("### ANOMALY DETECTION")
            threshold_input = st.slider("Z-Score Threshold", min_value=1.0, max_value=4.0, value=2.0, step=0.1, key="anomaly_threshold")
            
            if st.button("Detect Anomalies", key="btn_anomalies"):
                with st.spinner("Analyzing anomalies..."):
                    anomalies = detect_anomalous_periods(metrics_history, threshold=threshold_input)
                
                if anomalies:
                    st.success(f"✅ Anomalies detected in {len(anomalies)} metric(s)")
                    
                    # Display anomalies in a formatted way
                    for metric_name, anomalous_periods in anomalies.items():
                        st.markdown(f"#### {metric_name.upper()} Anomalies")
                        
                        if anomalous_periods:
                            # Create DataFrame
                            anomaly_df = pd.DataFrame({
                                'Period': anomalous_periods,
                                'Metric': [metric_name] * len(anomalous_periods)
                            })
                            st.dataframe(anomaly_df, hide_index=True, width='stretch')
                            
                            # Highlight anomalies in time series
                            import plotly.graph_objects as go
                            
                            periods = sorted(periods_ts)
                            values = [metrics_history[p].get(metric_name, 0) for p in periods]
                            
                            fig_anomaly = go.Figure()
                            
                            # Normal periods
                            normal_periods = [p for p in periods if p not in anomalous_periods]
                            normal_values = [metrics_history[p].get(metric_name, 0) for p in normal_periods]
                            
                            fig_anomaly.add_trace(go.Scatter(
                                x=normal_periods,
                                y=normal_values,
                                mode='lines+markers',
                                name='Normal',
                                line=dict(color='#3b82f6', width=2),
                                marker=dict(size=6)
                            ))
                            
                            # Anomalous periods
                            anomaly_values = [metrics_history[p].get(metric_name, 0) for p in anomalous_periods]
                            
                            fig_anomaly.add_trace(go.Scatter(
                                x=anomalous_periods,
                                y=anomaly_values,
                                mode='markers',
                                name='Anomaly',
                                marker=dict(size=12, color='#ef4444', symbol='x')
                            ))
                            
                            fig_anomaly.update_layout(
                                title=f"{metric_name.upper()} - Anomaly Detection (Threshold: {threshold_input}σ)",
                                xaxis_title="Period",
                                yaxis_title="Value",
                                height=400,
                                hovermode='x unified',
                                template='plotly_dark',
                                paper_bgcolor='rgba(0,0,0,0)',
                                plot_bgcolor='rgba(0,0,0,0)'
                            )
                            
                            st.plotly_chart(fig_anomaly, width='stretch')
                        else:
                            st.info(f"No anomalies detected for {metric_name} at threshold {threshold_input}σ")
                else:
                    st.info("✅ No anomalies detected in any metrics. All periods appear to be within normal statistical ranges.")
        else:
            st.warning("Insufficient historical data")
    else:
        st.info("Need multiple time periods for time series analysis.")


with tab10:
    st.markdown("## NETWORK EXPLORER")
    
    explorer_type = st.selectbox(
        "Explorer Type",
        ["Geospatial Heatmap", "Sankey Flow", "Chord Diagram", "Seriated Matrix",
         "Network Comparison", "Correlation Explorer", "Radial Network", 
         "Category Facets", "Ego Network", "Similarity Surface", "Weight Alluvial",
         "Convex Hull Network"]
    )
    
    if explorer_type == "Geospatial Heatmap":
        fig_geo = render_geospatial_heatmap(G, cities, cent_df, sim_matrix)
        if fig_geo:
            st.plotly_chart(fig_geo, width='stretch')
    
    elif explorer_type == "Sankey Flow":
        # Build community history
        if time_view == "Monthly" and len(periods_list_anim) > 1:
            history_communities = {}
            for period_sankey in periods_list_anim[:10]:
                year, month = period_sankey.split('-') if '-' in period_sankey else (period_sankey.replace('Year_', ''), None)
                year = int(year)
                month = int(month) if month else None
                
                if month:
                    sub_sankey = df[(df['Year'] == year) & (df['Month'] == month) & 
                                   (df['Category'].isin(selected_categories))]
                else:
                    sub_sankey = df[(df['Year'] == year) & (df['Category'].isin(selected_categories))]
                
                if not sub_sankey.empty:
                    p_sankey = sub_sankey.pivot_table(index='City', columns='Product', values='Price',
                                                     aggfunc='mean').fillna(0)
                    if not p_sankey.empty:
                        s_sankey = MinMaxScaler()
                        p_n_sankey = pd.DataFrame(s_sankey.fit_transform(p_sankey), index=p_sankey.index, columns=p_sankey.columns)
                        sim_sankey = cosine_similarity(p_n_sankey)
                        sim_sankey = np.clip(sim_sankey, -1, 1)
                        G_sankey, _, _ = build_graph(sim_sankey, p_sankey.index.tolist(), tau)
                        comm_sankey = detect_communities(G_sankey)
                        history_communities[period_sankey] = comm_sankey
            
            if len(history_communities) > 1:
                fig_sankey = render_community_flow_sankey(history_communities)
                if fig_sankey:
                    st.plotly_chart(fig_sankey, width='stretch')
            else:
                st.warning("Need multiple periods for Sankey diagram")
        else:
            st.info("Switch to Monthly view for community flow analysis")
    
    elif explorer_type == "Chord Diagram":
        fig_chord = render_chord_diagram(sim_matrix, cities, tau)
        if fig_chord:
            st.plotly_chart(fig_chord, width='stretch')
    
    elif explorer_type == "Seriated Matrix":
        fig_ser = render_seriated_matrix(sim_matrix, cities)
        if fig_ser:
            st.plotly_chart(fig_ser, width='stretch')
    
    elif explorer_type == "Network Comparison":
        # Compare different categories
        compare_cats = st.multiselect("Select Categories to Compare", list(CATEGORIES.keys()), 
                                      default=[selected_cat] if selected_cat in CATEGORIES else [])
        if compare_cats:
            graphs_compare = {}
            for cat_comp in compare_cats:
                sub_comp = time_subset[time_subset['Category'] == cat_comp]
                if not sub_comp.empty:
                    p_comp = sub_comp.pivot_table(index='City', columns='Product', values='Price',
                                                  aggfunc='mean').fillna(0)
                    if not p_comp.empty:
                        s_comp = MinMaxScaler()
                        p_n_comp = pd.DataFrame(s_comp.fit_transform(p_comp), index=p_comp.index, columns=p_comp.columns)
                        sim_comp = cosine_similarity(p_n_comp)
                        sim_comp = np.clip(sim_comp, -1, 1)
                        G_comp, _, _ = build_graph(sim_comp, p_comp.index.tolist(), tau)
                        graphs_compare[cat_comp] = G_comp
            
            if graphs_compare:
                fig_comp = render_network_comparison(graphs_compare)
                if fig_comp:
                    st.plotly_chart(fig_comp, width='stretch')
    
    elif explorer_type == "Correlation Explorer":
        fig_corr = render_correlation_explorer(cent_df)
        if fig_corr:
            st.plotly_chart(fig_corr, width='stretch')
    
    elif explorer_type == "Radial Network":
        fig_radial = render_radial_network(G, deg)
        if fig_radial:
            st.plotly_chart(fig_radial, width='stretch')
    
    elif explorer_type == "Category Facets":
        # Build graphs for all categories
        categories_graphs = {}
        for cat_facet in CATEGORIES.keys():
            sub_facet = time_subset[time_subset['Category'] == cat_facet]
            if not sub_facet.empty:
                p_facet = sub_facet.pivot_table(index='City', columns='Product', values='Price',
                                               aggfunc='mean').fillna(0)
                if not p_facet.empty:
                    s_facet = MinMaxScaler()
                    p_n_facet = pd.DataFrame(s_facet.fit_transform(p_facet), index=p_facet.index, columns=p_facet.columns)
                    sim_facet = cosine_similarity(p_n_facet)
                    sim_facet = np.clip(sim_facet, -1, 1)
                    G_facet, _, _ = build_graph(sim_facet, p_facet.index.tolist(), tau)
                    categories_graphs[cat_facet] = G_facet
        
        if categories_graphs:
            fig_facets = render_category_facets(categories_graphs)
            if fig_facets:
                st.plotly_chart(fig_facets, width='stretch')
    
    elif explorer_type == "Ego Network":
        selected_city_ego = st.selectbox("Select City", cities if cities else [])
        hop_depth_ego = st.slider("Hop Depth", 1, 3, 1)
        if selected_city_ego:
            fig_ego = render_ego_network(G, selected_city_ego, deg, hop_depth_ego)
            if fig_ego:
                st.plotly_chart(fig_ego, width='stretch')
    
    elif explorer_type == "Similarity Surface":
        # Build similarity history
        if len(periods_list_anim) > 1:
            sim_history = {}
            for period_surf in periods_list_anim[:10]:
                year, month = period_surf.split('-') if '-' in period_surf else (period_surf.replace('Year_', ''), None)
                year = int(year)
                month = int(month) if month else None
                
                if month:
                    sub_surf = df[(df['Year'] == year) & (df['Month'] == month) & 
                                 (df['Category'].isin(selected_categories))]
                else:
                    sub_surf = df[(df['Year'] == year) & (df['Category'].isin(selected_categories))]
                
                if not sub_surf.empty:
                    p_surf = sub_surf.pivot_table(index='City', columns='Product', values='Price',
                                                 aggfunc='mean').fillna(0)
                    if not p_surf.empty:
                        s_surf = MinMaxScaler()
                        p_n_surf = pd.DataFrame(s_surf.fit_transform(p_surf), index=p_surf.index, columns=p_surf.columns)
                        sim_surf = cosine_similarity(p_n_surf)
                        sim_surf = np.clip(sim_surf, -1, 1)
                        sim_history[period_surf] = sim_surf
            
            if sim_history:
                fig_surf = render_similarity_surface(sim_history, cities)
                if fig_surf:
                    st.plotly_chart(fig_surf, width='stretch')
        else:
            st.info("Need multiple periods for 3D surface")
    
    elif explorer_type == "Weight Alluvial":
        # Compare weighting schemes
        schemes_dict = compare_all_weighting_schemes(cent_norm)
        if schemes_dict:
            fig_alluvial = render_weight_alluvial(schemes_dict)
            if fig_alluvial:
                st.plotly_chart(fig_alluvial, width='stretch')
    
    elif explorer_type == "Convex Hull Network":
        st.markdown("### CELLULAR NETWORK VIEW")
        st.info("Visualizes connected components as distinct clusters wrapped in colored convex hulls (biological microscope effect). Watch clusters merge and split as you adjust the threshold!")
        
        # Initialize session state for hull controls
        if 'hull_show_singletons' not in st.session_state:
            st.session_state.hull_show_singletons = False
        if 'hull_tau' not in st.session_state:
            st.session_state.hull_tau = tau
        
        # Interactive controls row
        col_hull1, col_hull2, col_hull3, col_hull4 = st.columns([3, 1, 1, 1])
        
        with col_hull1:
            tau_hull = st.slider(
                f"Threshold ≥ {int(st.session_state.hull_tau * 100)}%",
                min_value=0.50,
                max_value=1.0,
                value=st.session_state.hull_tau,
                step=0.01,
                key="hull_threshold_slider",
                help="Adjust to see clusters merge (higher) or split (lower) in real-time"
            )
            st.session_state.hull_tau = tau_hull
        
        with col_hull2:
            show_singletons = st.checkbox(
                "Display singletons",
                value=st.session_state.hull_show_singletons,
                key="hull_singletons_checkbox"
            )
            st.session_state.hull_show_singletons = show_singletons
        
        with col_hull3:
            if st.button("🔄", key="hull_refresh", help="Refresh visualization"):
                st.rerun()
        
        # Rebuild graph with new threshold for animation
        G_hull, _, edge_weights_hull = build_graph(sim_matrix, cities, tau_hull)
        
        # Filter singletons if needed
        if not show_singletons:
            # Remove isolated nodes
            isolated = list(nx.isolates(G_hull))
            G_hull.remove_nodes_from(isolated)
        
        # Recalculate centralities for the new graph (optimized for speed)
        if G_hull.number_of_nodes() > 0:
            # Only calculate degree for node sizing (faster than full centralities)
            deg_hull = dict(G_hull.degree())
            # Normalize degrees for better visualization
            if deg_hull:
                max_deg = max(deg_hull.values()) if deg_hull.values() else 1
                deg_hull = {k: v / max_deg if max_deg > 0 else 0 for k, v in deg_hull.items()}
        else:
            deg_hull = {}
        
        # Display live metrics in real-time
        with col_hull4:
            n_components = nx.number_connected_components(G_hull)
            n_edges = G_hull.number_of_edges()
            density_hull = nx.density(G_hull) if G_hull.number_of_nodes() > 0 else 0
            
            st.markdown(f"""
            <div style='background: #1e293b; 
                        border: 1px solid #3b82f6;
                        border-radius: 6px;
                        padding: 12px;
                        text-align: center;'>
                <div style='font-family: "JetBrains Mono", monospace; font-size: 24px; 
                           color: #3b82f6; 
                           font-weight: 600;'>{n_components}</div>
                <div style='font-size: 11px; color: #94a3b8; 
                           margin-top: 4px;'>CLUSTERS</div>
                <div style='font-size: 10px; color: #94a3b8; 
                           margin-top: 2px;'>{n_edges} edges</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Create placeholder containers for instant updates
        chart_placeholder = st.empty()
        metrics_placeholder = st.empty()
        details_placeholder = st.empty()
        
        # Render animated hull network instantly
        if G_hull.number_of_nodes() > 0:
            with chart_placeholder.container():
                fig_hull = render_hull_network(G_hull, cities, deg_hull, show_singletons=show_singletons)
                if fig_hull:
                    # Update title with current threshold
                    fig_hull.update_layout(
                        title=f"Network Communities with Convex Hulls (τ = {tau_hull:.2f})"
                    )
                    st.plotly_chart(fig_hull, width='stretch')
        else:
            with chart_placeholder.container():
                st.warning("No connections found at this threshold. Try lowering the threshold.")
        
        # Show live cluster details
        if G_hull.number_of_edges() > 0 or (show_singletons and G_hull.number_of_nodes() > 0):
            with details_placeholder.container():
                st.markdown("#### CLUSTER DETAILS")
                components_list = list(nx.connected_components(G_hull))
                
                # Add singletons if enabled
                if show_singletons:
                    all_nodes = set(G_hull.nodes())
                    connected_nodes = set()
                    for comp in components_list:
                        connected_nodes.update(comp)
                    singletons = all_nodes - connected_nodes
                    for singleton in singletons:
                        components_list.append({singleton})
                
                cluster_data = []
                for idx, component in enumerate(components_list):
                    component_list = list(component)
                    cluster_data.append({
                        "Cluster": idx + 1,
                        "Size": len(component_list),
                        "Type": "Singleton" if len(component_list) == 1 else "Connected",
                        "Cities": ", ".join(sorted(component_list)[:5]) + ("..." if len(component_list) > 5 else "")
                    })
                
                if cluster_data:
                    cluster_df = pd.DataFrame(cluster_data)
                    st.dataframe(cluster_df, hide_index=True, width='stretch')
    
    elif explorer_type == "Physics-Based Interactive":
        st.markdown("### PHYSICS-BASED INTERACTIVE NETWORK")
        st.caption("Drag nodes to rearrange them. Scroll to zoom. Watch nodes bounce and settle into stable positions!")
        st.info("💡 **Tip:** When you adjust the threshold slider, nodes will fly in from the center and bounce into their new positions. This creates a smooth, premium animation effect even though the page technically reloads.")
        
        # Interactive threshold control for physics graph
        col_phys1, col_phys2 = st.columns([3, 1])
        
        with col_phys1:
            tau_phys = st.slider(
                "Similarity Threshold (τ)",
                min_value=0.50,
                max_value=1.0,
                value=tau,
                step=0.01,
                key="physics_threshold",
                help="Adjust to see network structure change in real-time with physics animation"
            )
        
        # Rebuild graph with new threshold
        G_phys, _, _ = build_graph(sim_matrix, cities, tau_phys)
        
        # Calculate degrees for node sizing
        if G_phys.number_of_nodes() > 0:
            deg_phys = dict(G_phys.degree())
            # Normalize degrees
            if deg_phys:
                max_deg = max(deg_phys.values()) if deg_phys.values() else 1
                deg_phys = {k: v / max_deg if max_deg > 0 else 0 for k, v in deg_phys.items()}
        else:
            deg_phys = {}
        
        # Display metrics
        with col_phys2:
            n_components_phys = nx.number_connected_components(G_phys)
            n_edges_phys = G_phys.number_of_edges()
            st.markdown(f"""
            <div style='background: #1e293b; 
                        border: 1px solid #3b82f6;
                        border-radius: 6px;
                        padding: 12px;
                        text-align: center;'>
                <div style='font-family: "JetBrains Mono", monospace; font-size: 24px; 
                           color: #3b82f6; 
                           font-weight: 600;'>{n_components_phys}</div>
                <div style='font-size: 11px; color: #94a3b8; 
                           margin-top: 4px;'>CLUSTERS</div>
                <div style='font-size: 10px; color: #94a3b8; 
                           margin-top: 2px;'>{n_edges_phys} edges</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Render physics graph
        if G_phys.number_of_nodes() > 0:
            render_physics_graph(G_phys, tau_phys, None, cities, deg_phys)
        else:
            st.warning("No connections found at this threshold. Try lowering the threshold.")
        
        # Show interaction guide
        st.markdown("#### INTERACTION GUIDE")
        col_guide1, col_guide2 = st.columns(2)
        with col_guide1:
            st.markdown("""
            **Mouse Controls:**
            - **Click & Drag:** Move nodes around
            - **Scroll:** Zoom in/out
            - **Hover:** See node details
            - **Double-click:** Focus on node
            """)
        with col_guide2:
            st.markdown("""
            **Physics Behavior:**
            - Nodes repel each other (gravity)
            - Connected nodes attract (springs)
            - Automatic stabilization
            - Smooth bounce animations
            """)


with tab11:
    st.markdown("## ACADEMIC REQUIREMENTS DEEP DIVE")
    
    # Get theme colors for this section
    colors = get_theme_colors()
    
    academic_section = st.selectbox(
        "Select Academic Section",
        ["Data Quality", "Similarity Analysis", "Threshold Optimization", 
         "Temporal Relations", "Centrality Enhancement", "Weighting Comparison"]
    )
    
    if academic_section == "Data Quality":
        st.markdown("### DATA QUALITY VALIDATION")
        
        completeness = validate_data_completeness(df)
        format_json_display(completeness, "Data Completeness")
        
        quality_report = generate_data_quality_report(df)
        st.markdown("### DATA QUALITY REPORT")
        format_json_display(quality_report, "Quality Report")
        
        st.markdown("### MISSING CITY-PRODUCT DATA HANDLING")
        st.info("""
        **💡 Quick Access:** These settings are also available in the sidebar under **"DATA PROCESSING OPTIONS"**
        for easier access during analysis.
        """)
        
        strategy_options = ['zero', 'mean', 'median', 'city_mean', 'product_mean', 'drop']
        strategy_labels = {
            'zero': 'Zero (Original - may introduce bias)',
            'mean': 'Overall Mean',
            'median': 'Overall Median',
            'city_mean': 'City Mean',
            'product_mean': 'Product Mean',
            'drop': 'Drop Incomplete Cities'
        }
        
        selected_strategy = st.selectbox(
            "Missing Data Strategy (Applied to Network Analysis)",
            strategy_options,
            index=strategy_options.index(st.session_state.missing_data_strategy),
            format_func=lambda x: strategy_labels[x]
        )
        
        st.markdown(f"**Current Strategy:** {strategy_labels[selected_strategy]}")
        st.caption(get_missing_data_strategy_description(selected_strategy))
        
        if selected_strategy != st.session_state.missing_data_strategy:
            if st.button("Apply Strategy to Network Analysis", type="primary"):
                st.session_state.missing_data_strategy = selected_strategy
                st.success(f"✅ Strategy updated to: {strategy_labels[selected_strategy]}")
                st.info("🔄 Please refresh the page or rerun the analysis to see the changes.")
                st.rerun()
        
        st.markdown("---")
        st.markdown("### MISSING DATA HANDLING (Raw Data)")
        st.info("This section is for exploring imputation strategies on the raw dataset.")
        
        imputation_strategy = st.selectbox("Imputation Strategy (For Exploration)", 
                                          ["mean", "median", "mode", "forward_fill", "interpolate"])
        if st.button("Apply Imputation to Raw Data"):
            df_imputed = handle_missing_data_advanced(df, imputation_strategy)
            st.success(f"Imputed missing values using {imputation_strategy}")
            st.dataframe(df_imputed.head(), width='stretch')
        
        st.markdown("### IMPUTATION STRATEGY COMPARISON")
        if st.button("Compare Strategies"):
            comparison = compare_imputation_strategies(df)
            format_json_display(comparison, "Strategy Comparison")
        
        st.markdown("---")
        st.markdown("### MINIMUM PRODUCTS PER CATEGORY FILTER")
        st.info("""
        **💡 Quick Access:** This filter is also available in the sidebar under **"DATA PROCESSING OPTIONS"**
        for easier access during analysis.
        
        **Academic Requirement: Minimum 5 products per category**
        
        Enable this filter to automatically exclude categories that have fewer than the minimum
        number of products in the selected time period. This ensures robust similarity calculations
        by only using categories with sufficient data.
        """)
        
        filter_enabled = st.checkbox(
            "Filter out categories with insufficient products",
            value=st.session_state.filter_min_products,
            help="When enabled, categories with fewer than the minimum products will be excluded from analysis"
        )
        
        min_products = st.number_input(
            "Minimum products required per category",
            min_value=1,
            max_value=50,
            value=st.session_state.min_products_required,
            help="Categories with fewer than this number of products will be excluded"
        )
        
        if filter_enabled != st.session_state.filter_min_products or min_products != st.session_state.min_products_required:
            if st.button("Apply Filter Settings", type="primary"):
                st.session_state.filter_min_products = filter_enabled
                st.session_state.min_products_required = int(min_products)
                st.success(f"✅ Filter settings updated")
                st.info("🔄 Please refresh the page or rerun the analysis to see the changes.")
                st.rerun()
        
        # Show validation for current time period
        st.markdown("#### Category Validation Report")
        if st.button("Validate Categories for Current Time Period"):
            validation_result = validate_category_product_count(
                time_subset, 
                selected_categories, 
                min_products=st.session_state.min_products_required
            )
            
            st.markdown(f"**Summary:**")
            st.markdown(f"- Total categories checked: {validation_result['total_categories_checked']}")
            st.markdown(f"- Valid categories: {validation_result['valid_count']}")
            st.markdown(f"- Invalid categories: {validation_result['invalid_count']}")
            
            if validation_result['valid_count'] > 0:
                st.success(f"✅ **Valid Categories ({validation_result['valid_count']}):**")
                for cat in validation_result['valid_categories']:
                    info = validation_result['validation_report'][cat]
                    st.success(f"  - {cat}: {info['product_count']} products")
            
            if validation_result['invalid_count'] > 0:
                st.warning(f"⚠️ **Invalid Categories ({validation_result['invalid_count']}):**")
                for cat in validation_result['invalid_categories'].keys():
                    info = validation_result['validation_report'][cat]
                    st.warning(f"  - {cat}: {info['product_count']} products - {info['message']}")
            
            st.markdown("**Detailed Report:**")
            format_json_display(validation_result['validation_report'], "Category Validation Details")
    
    elif academic_section == "Similarity Analysis":
        st.markdown("### COMPREHENSIVE SIMILARITY ANALYSIS")
        
        sim_method = st.selectbox("Similarity Method", ["cosine", "pearson", "euclidean", "manhattan"])
        if st.button("Calculate Similarity"):
            p_matrix = time_subset.pivot_table(index='City', columns='Product', values='Price',
                                             aggfunc='mean').fillna(0)
            if not p_matrix.empty:
                s_matrix = MinMaxScaler()
                p_n_matrix = pd.DataFrame(s_matrix.fit_transform(p_matrix), 
                                         index=p_matrix.index, columns=p_matrix.columns)
                sim_comp = calculate_similarity_comprehensive(p_n_matrix.values, method=sim_method)
                st.dataframe(pd.DataFrame(sim_comp, index=p_matrix.index, columns=p_matrix.index), 
                           width='stretch')
        
        st.markdown("### SIMILARITY RANGE VALIDATION")
        justification = justify_similarity_range(sim_matrix)
        format_json_display(justification, "Similarity Range Justification")
    
    elif academic_section == "Threshold Optimization":
        st.markdown("### AUTOMATIC THRESHOLD SELECTION")
        
        opt_method = st.selectbox("Optimization Method", ["elbow", "modularity", "percolation"])
        if st.button("Find Optimal Threshold"):
            optimal_tau = choose_optimal_threshold(sim_matrix, method=opt_method)
            st.success(f"Optimal threshold: {optimal_tau:.3f}")
            render_kpi_card("OPTIMAL τ", f"{optimal_tau:.3f}", theme=None)
        
        st.markdown("### THRESHOLD SENSITIVITY ANALYSIS")
        sensitivity = analyze_threshold_sensitivity(sim_matrix, cities)
        if not sensitivity.empty:
            st.dataframe(sensitivity, width='stretch')
    
    elif academic_section == "Temporal Relations":
        st.markdown("### FORMAL PARTIAL ORDER VERIFICATION")
        st.info("Verify that temporal relation T (G1 T G2 if edges(G1) ⊆ edges(G2)) satisfies: Reflexive, Antisymmetric (NOT symmetric), and Transitive properties.")
        
        if st.button("Verify Partial Order"):
            # Build history
            history_verify = {}
            periods_verify = periods_list_anim if 'periods_list_anim' in locals() else []
            for period_verify in periods_verify[:10]:
                year, month = period_verify.split('-') if '-' in period_verify else (period_verify.replace('Year_', ''), None)
                year = int(year)
                month = int(month) if month else None
                
                if month:
                    sub_verify = df[(df['Year'] == year) & (df['Month'] == month) & 
                                   (df['Category'].isin(selected_categories))]
                else:
                    sub_verify = df[(df['Year'] == year) & (df['Category'].isin(selected_categories))]
                
                if not sub_verify.empty:
                    p_verify = sub_verify.pivot_table(index='City', columns='Product', values='Price',
                                                     aggfunc='mean').fillna(0)
                    if not p_verify.empty:
                        s_verify = MinMaxScaler()
                        p_n_verify = pd.DataFrame(s_verify.fit_transform(p_verify), 
                                                 index=p_verify.index, columns=p_verify.columns)
                        sim_verify = cosine_similarity(p_n_verify)
                        sim_verify = np.clip(sim_verify, -1, 1)
                        G_verify, _, _ = build_graph(sim_verify, p_verify.index.tolist(), tau)
                        history_verify[period_verify] = G_verify
            
            if history_verify:
                verification = verify_partial_order_formally(history_verify)
                
                # Display results in formatted cards
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    render_kpi_card(
                        "REFLEXIVE",
                        "✓" if verification['is_reflexive'] else "✗",
                        "Every G T G",
                        accent_color=colors['accent_green'] if verification['is_reflexive'] else colors['accent_red'],
                        theme=None
                    )
                with col2:
                    render_kpi_card(
                        "ANTISYMMETRIC",
                        "✓" if verification['is_antisymmetric'] else "✗",
                        "NOT symmetric",
                        accent_color=colors['accent_green'] if verification['is_antisymmetric'] else colors['accent_red'],
                        theme=None
                    )
                with col3:
                    render_kpi_card(
                        "TRANSITIVE",
                        "✓" if verification['is_transitive'] else "✗",
                        "G1 T G2, G2 T G3 → G1 T G3",
                        accent_color=colors['accent_green'] if verification['is_transitive'] else colors['accent_red'],
                        theme=None
                    )
                with col4:
                    render_kpi_card(
                        "PARTIAL ORDER",
                        "✓" if verification['is_partial_order'] else "✗",
                        "All properties hold",
                        accent_color=colors['accent_green'] if verification['is_partial_order'] else colors['accent_red'],
                        theme=None
                    )
                
                # Display proof
                st.markdown("#### VERIFICATION PROOF")
                st.markdown(verification['proof'])
                
                # Display relation matrix
                if verification['relation_matrix']:
                    st.markdown("#### RELATION MATRIX")
                    rel_df = pd.DataFrame(
                        verification['relation_matrix'],
                        index=verification['periods'],
                        columns=verification['periods']
                    )
                    st.dataframe(rel_df.style.background_gradient(cmap='viridis'), width='stretch')
                
                # Display violations if any
                if verification['violations']:
                    st.markdown("#### VIOLATIONS")
                    for violation in verification['violations']:
                        st.error(violation)
                
                # Display symmetric pairs if any
                if verification.get('symmetric_pairs'):
                    st.markdown("#### SYMMETRIC PAIRS (Equal Graphs)")
                    for p1, p2 in verification['symmetric_pairs']:
                        st.info(f"{p1} and {p2} have identical edge sets")
        
        st.markdown("### HASSE DIAGRAM VISUALIZATION")
        st.info("Visual representation of the partial order relation T between temporal periods.")
        
        if st.button("Generate Hasse Diagram"):
            # Build history for Hasse diagram
            history_hasse = {}
            periods_hasse = periods_list_anim if 'periods_list_anim' in locals() else []
            for period_hasse in periods_hasse[:10]:
                year, month = period_hasse.split('-') if '-' in period_hasse else (period_hasse.replace('Year_', ''), None)
                year = int(year)
                month = int(month) if month else None
                
                if month:
                    sub_hasse = df[(df['Year'] == year) & (df['Month'] == month) & 
                                   (df['Category'].isin(selected_categories))]
                else:
                    sub_hasse = df[(df['Year'] == year) & (df['Category'].isin(selected_categories))]
                
                if not sub_hasse.empty:
                    p_hasse = sub_hasse.pivot_table(index='City', columns='Product', values='Price',
                                                     aggfunc='mean').fillna(0)
                    if not p_hasse.empty:
                        s_hasse = MinMaxScaler()
                        p_n_hasse = pd.DataFrame(s_hasse.fit_transform(p_hasse), 
                                                 index=p_hasse.index, columns=p_hasse.columns)
                        sim_hasse = cosine_similarity(p_n_hasse)
                        sim_hasse = np.clip(sim_hasse, -1, 1)
                        G_hasse, _, _ = build_graph(sim_hasse, p_hasse.index.tolist(), tau)
                        history_hasse[period_hasse] = G_hasse
            
            if history_hasse:
                # Generate Hasse diagram data
                from modules.graph_logic import generate_hasse_data
                import matplotlib.pyplot as plt
                nodes_hasse, edges_hasse, rel_matrix = generate_hasse_data(history_hasse)
                
                # Create Hasse diagram visualization
                H = nx.DiGraph()
                H.add_nodes_from(nodes_hasse)
                H.add_edges_from(edges_hasse)
                
                if H.number_of_nodes() > 0:
                    fig_hasse, ax_hasse = plt.subplots(figsize=(14, 10))
                    fig_hasse.patch.set_facecolor(colors['bg_main'])
                    ax_hasse.set_facecolor(colors['bg_main'])
                    
                    # Use hierarchical layout for Hasse diagram
                    pos = nx.spring_layout(H, k=3, iterations=100, seed=42)
                    
                    # Draw nodes
                    nx.draw_networkx_nodes(
                        H, pos,
                        node_color=colors['accent_blue'],
                        node_size=3000,
                        edgecolors=colors['accent_green'],
                        linewidths=2.5,
                        ax=ax_hasse
                    )
                    
                    # Draw edges (directed)
                    nx.draw_networkx_edges(
                        H, pos,
                        edge_color=colors['accent_blue'],
                        arrowsize=25,
                        arrowstyle='-|>',
                        width=2.5,
                        ax=ax_hasse,
                        connectionstyle='arc3,rad=0.1'
                    )
                    
                    # Draw labels
                    nx.draw_networkx_labels(
                        H, pos,
                        font_size=10,
                        font_weight='bold',
                        font_color=colors['text_primary'],
                        ax=ax_hasse,
                        font_family='monospace'
                    )
                    
                    ax_hasse.set_title(
                        "Hasse Diagram - Temporal Partial Order Relation T",
                        fontsize=16,
                        fontweight=600,
                        pad=20,
                        color=colors['accent_blue']
                    )
                    ax_hasse.axis('off')
                    plt.tight_layout()
                    st.pyplot(fig_hasse)
                else:
                    st.warning("No relations found to display in Hasse diagram.")
        
        st.markdown("### TEMPORAL ORDERING ANALYSIS")
        if st.button("Analyze Ordering"):
            history_ordering = {}
            periods_ord = periods_list_anim if 'periods_list_anim' in locals() else []
            for period_ord in periods_ord[:10]:
                year, month = period_ord.split('-') if '-' in period_ord else (period_ord.replace('Year_', ''), None)
                year = int(year)
                month = int(month) if month else None
                
                if month:
                    sub_ord = df[(df['Year'] == year) & (df['Month'] == month) & 
                               (df['Category'].isin(selected_categories))]
                else:
                    sub_ord = df[(df['Year'] == year) & (df['Category'].isin(selected_categories))]
                
                if not sub_ord.empty:
                    p_ord = sub_ord.pivot_table(index='City', columns='Product', values='Price',
                                               aggfunc='mean').fillna(0)
                    if not p_ord.empty:
                        s_ord = MinMaxScaler()
                        p_n_ord = pd.DataFrame(s_ord.fit_transform(p_ord), 
                                              index=p_ord.index, columns=p_ord.columns)
                        sim_ord = cosine_similarity(p_n_ord)
                        sim_ord = np.clip(sim_ord, -1, 1)
                        G_ord, _, _ = build_graph(sim_ord, p_ord.index.tolist(), tau)
                        history_ordering[period_ord] = G_ord
            
            if history_ordering:
                ordering_analysis = analyze_temporal_ordering(history_ordering)
                format_json_display(ordering_analysis, "Temporal Ordering Analysis")
    
    elif academic_section == "Centrality Enhancement":
        st.markdown("### EXTENDED CENTRALITY MEASURES")
        
        if st.button("Calculate Extended Centralities"):
            ext_cent = calculate_extended_centralities(G)
            if not ext_cent.empty:
                st.dataframe(ext_cent, width='stretch')
        
        st.markdown("### CENTRALITY STABILITY")
        if st.button("Bootstrap Centrality"):
            bootstrap_results = bootstrap_network_metrics(G, metric='density')
            format_json_display(bootstrap_results, "Bootstrap Results")
    
    elif academic_section == "Weighting Comparison":
        st.markdown("### COMPREHENSIVE WEIGHTING COMPARISON")
        st.info("""
        **D2 Requirement:** This section demonstrates entropy-based weighting for centrality metrics
        and contrasts it with equal weighting. The centrality weights (wD, wC, wB, wE) are used in
        the formation of Si,y,c and Si,y similarity matrices.
        """)
        
        st.markdown("#### Centrality Weights Used in Similarity Formation")
        if 'centrality_weights_dict' in st.session_state and st.session_state.centrality_weights_dict:
            st.markdown("**Per-Category Centrality Weights (wD, wC, wB, wE):**")
            for cat, weights in st.session_state.centrality_weights_dict.items():
                st.markdown(f"**{cat}:**")
                # Show as formatted table
                weights_df = pd.DataFrame([weights], index=[cat]).T
                weights_df.columns = ['Weight']
                weights_df.index.name = 'Centrality Measure'
                st.dataframe(weights_df, width='stretch', use_container_width=True)
        else:
            st.warning("No centrality weights computed. Enable centrality weighting in sidebar under 'DATA PROCESSING OPTIONS'.")
        
        st.markdown("---")
        schemes_comparison = compare_all_weighting_schemes(cent_norm)
        if schemes_comparison:
            schemes_df = pd.DataFrame(schemes_comparison).T
            st.dataframe(schemes_df, width='stretch')
            
            # Visualize comparison
            import plotly.express as px
            schemes_melted = schemes_df.reset_index().melt(id_vars='index', 
                                                           var_name='Category', value_name='Weight')
            fig_weights = px.bar(schemes_melted, x='index', y='Weight', color='Category',
                               title="Weighting Schemes Comparison")
            colors = get_theme_colors()
            fig_weights.update_layout(
                template=colors['plotly_template'],
                paper_bgcolor=colors['paper_bg'],
                plot_bgcolor=colors['plot_bg']
            )
            st.plotly_chart(fig_weights, width='stretch')

# Footer
render_footer()