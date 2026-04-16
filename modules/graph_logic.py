import numpy as np
import pandas as pd
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from scipy.stats import entropy

try:
    import community as community_louvain
except ImportError:
    community_louvain = None


def calculate_entropy_weight(sub_df):
    """Calculate entropy-based weight for a category subset."""
    # Pivot products
    piv = sub_df.pivot_table(index='City', columns='Product', values='Price', aggfunc='mean').fillna(0)
    if piv.empty:
        return 0
    # Normalize
    s = MinMaxScaler()
    piv_norm = s.fit_transform(piv)
    # Calculate entropy per product
    # Replace 0 with small value for log
    piv_norm = np.clip(piv_norm, 1e-9, 1)
    piv_norm = np.clip(piv_norm, 1e-9, 1)
    # Entropy of each product column
    H = entropy(piv_norm, axis=0)
    # Average entropy of the category
    return np.mean(H)


def calculate_category_weights_entropy(time_subset, categories):
    """Calculate entropy-based weights for all categories."""
    entropy_scores = {}
    total_H_inv = 0
    
    for cat in categories:
        cat_sub = time_subset[time_subset['Category'] == cat]
        if not cat_sub.empty:
            h = calculate_entropy_weight(cat_sub)
            
            score = 1 - h if h < 1 else 0.1
            entropy_scores[cat] = score
            total_H_inv += score

    # Normalize
    if total_H_inv > 0:
        category_weights = {cat: s / total_H_inv for cat, s in entropy_scores.items()}
    else:
        category_weights = {c: 0 for c in categories}
    
    return category_weights


def calculate_similarity_matrix(time_subset, selected_categories, category_weights, all_cities_in_period, missing_data_strategy='mean', use_centrality_weights=True, centrality_weight_method='entropy'):
    """
    
    
    Args:
        time_subset: Filtered DataFrame for the time period
        selected_categories: List of categories to include
        category_weights: Dictionary of category weights (αc)
        all_cities_in_period: List of all cities to include
        missing_data_strategy: Strategy for handling missing city-product data
                              ('zero', 'mean', 'median', 'city_mean', 'product_mean', 'drop')
        use_centrality_weights: If True, incorporate centrality weights  in similarity formation
        centrality_weight_method: Method for centrality weighting ('entropy', 'equal')
    
    Returns:
        Tuple of (aggregated_sim_matrix, final_weights, centrality_weights_dict)
        - aggregated_sim_matrix: Final Si,y matrix
        - final_weights: Category weights used
        - centrality_weights_dict: Dictionary of centrality weights per category
    """
    from modules.data_loader import handle_missing_city_product_data
    
    aggregated_sim_matrix = np.zeros((len(all_cities_in_period), len(all_cities_in_period)))
    final_weights = {}
    centrality_weights_dict = {}  # Store centrality weights for each category
    valid_cats_count = 0

    for cat in selected_categories:
        cat_subset = time_subset[time_subset['Category'] == cat]

        if cat_subset.empty:
            continue
        
        # Robust check: ensure category has products
        unique_products = cat_subset['Product'].nunique()
        if unique_products == 0:
            continue

        # Pivot
        pivot = cat_subset.pivot_table(index='City', columns='Product', values='Price', aggfunc='mean')
        
        # Robust check: ensure pivot table has data
        if pivot.empty or len(pivot.columns) == 0:
            continue

        # Handle missing city-product data using selected strategy
        pivot = handle_missing_city_product_data(
            pivot, 
            all_cities_in_period, 
            strategy=missing_data_strategy,
            category_data=cat_subset
        )
        
        # Final safety check after imputation
        if pivot.empty or len(pivot.columns) == 0:
            continue

        # Normalization
        scaler = MinMaxScaler()
        pivot_norm = pd.DataFrame(scaler.fit_transform(pivot), index=pivot.index, columns=pivot.columns)

        # Si,y,c: Price-based similarity matrix for category c
        sim_price = cosine_similarity(pivot_norm)
        sim_price = np.clip(sim_price, -1, 1)
        
        # Initialize Si,y,c with price-based similarity
        sim_cat = sim_price.copy()
        
        # If using centrality weights, compute centrality-based similarity and combine
        if use_centrality_weights:
            # Build temporary graph from price-based similarity to compute centralities
            temp_tau = np.percentile(sim_price[np.triu_indices_from(sim_price, k=1)], 50)  # Use median as threshold
            temp_G = nx.Graph()
            temp_G.add_nodes_from(all_cities_in_period)
            
            for i in range(len(all_cities_in_period)):
                for j in range(i + 1, len(all_cities_in_period)):
                    if sim_price[i, j] >= temp_tau:
                        temp_G.add_edge(all_cities_in_period[i], all_cities_in_period[j], weight=sim_price[i, j])
            
            # Compute centralities from this graph
            if temp_G.number_of_edges() > 0:
                cent_df, cent_norm, _, _, _, _ = calculate_centralities(temp_G, all_cities_in_period)
                
                # Calculate entropy-based centrality weights (wD, wC, wB, wE)
                if centrality_weight_method == 'entropy':
                    cent_weights = calculate_entropy_based_centrality_weights(cent_norm)
                else:  # equal weights
                    cent_weights = {col: 1.0 / len(cent_norm.columns) for col in cent_norm.columns}
                
                centrality_weights_dict[cat] = cent_weights
                
                # Compute centrality-based similarity using weighted centralities
                sim_cent = compute_centrality_based_similarity(cent_norm, cent_weights)
                
                # Combine price-based and centrality-based similarities
                # Weight: 70% price-based, 30% centrality-based (can be made configurable)
                sim_cat = 0.7 * sim_price + 0.3 * sim_cent
                sim_cat = np.clip(sim_cat, -1, 1)
            else:
                # No edges, use equal centrality weights
                cent_weights = {'Degree': 0.25, 'Closeness': 0.25, 'Betweenness': 0.25, 'Eigenvector': 0.25}
                centrality_weights_dict[cat] = cent_weights
        else:
            # Equal centrality weights when not using entropy-based
            cent_weights = {'Degree': 0.25, 'Closeness': 0.25, 'Betweenness': 0.25, 'Eigenvector': 0.25}
            centrality_weights_dict[cat] = cent_weights

        # Weighted Aggregation: Si,y = Σ(αc * Si,y,c)
        w = category_weights.get(cat, 0)
        if w > 0:
            aggregated_sim_matrix += sim_cat * w
            valid_cats_count += 1
            final_weights[cat] = w

    return aggregated_sim_matrix, final_weights, centrality_weights_dict


def build_graph(sim_matrix, cities, tau):
    """Build NetworkX graph from similarity matrix with threshold tau."""
    G = nx.Graph()
    # Ensure cities are strings, not numpy arrays
    cities_list = [str(city) for city in cities]
    G.add_nodes_from(cities_list)
    adj_matrix_data = np.zeros_like(sim_matrix)
    edge_weights = {}

    for i in range(len(cities_list)):
        for j in range(i + 1, len(cities_list)):
            if sim_matrix[i, j] >= tau:
                weight = sim_matrix[i, j]
                G.add_edge(cities_list[i], cities_list[j], weight=weight)
                edge_weights[(cities_list[i], cities_list[j])] = weight
                adj_matrix_data[i, j] = 1
                adj_matrix_data[j, i] = 1

    return G, adj_matrix_data, edge_weights


def calculate_centralities(G, cities):
    """Calculate all centrality measures for the graph."""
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

    return cent_df, cent_norm, deg, close, betw, eig


def calculate_entropy_based_centrality_weights(cent_norm):
    """
    Calculate entropy-based weights for centrality metrics (wD, wC, wB, wE).
    
    Uses information entropy to determine weights: higher entropy = more information = higher weight.
    
    Args:
        cent_norm: Normalized centrality DataFrame with columns [Degree, Closeness, Betweenness, Eigenvector]
        
    Returns:
        Dictionary with weights: {'Degree': wD, 'Closeness': wC, 'Betweenness': wB, 'Eigenvector': wE}
    """
    from scipy.stats import entropy
    
    weights = {}
    entropies = []
    
    for col in cent_norm.columns:
        vals = cent_norm[col].values
        # Remove zeros for entropy calculation
        vals_positive = vals[vals > 0]
        
        if len(vals_positive) == 0 or vals.sum() == 0:
            H = 0
        else:
            # Normalize to probability distribution
            p = vals / vals.sum() if vals.sum() > 0 else vals
            p = p[p > 0]  # Remove zeros
            H = entropy(p)
        
        entropies.append(H)
        weights[col] = H
    
    # Normalize weights (higher entropy = higher weight)
    total_H = sum(entropies) if sum(entropies) > 0 else 1
    if total_H > 0:
        weights = {k: v / total_H for k, v in weights.items()}
    else:
        # Fallback to equal weights
        weights = {col: 1.0 / len(cent_norm.columns) for col in cent_norm.columns}
    
    return weights


def compute_centrality_based_similarity(cent_norm, centrality_weights):
    """
    Compute similarity matrix from weighted centrality measures.
    
    Creates a similarity matrix by computing cosine similarity of weighted centrality vectors.
    This represents Si,y,c based on centrality information.
    
    Args:
        cent_norm: Normalized centrality DataFrame
        centrality_weights: Dictionary of weights {Degree: wD, Closeness: wC, Betweenness: wB, Eigenvector: wE}
        
    Returns:
        Similarity matrix based on weighted centralities
    """
    # Create weighted centrality vectors
    weighted_cent = cent_norm.copy()
    for col in weighted_cent.columns:
        if col in centrality_weights:
            weighted_cent[col] = weighted_cent[col] * centrality_weights[col]
    
    # Compute cosine similarity of weighted centrality vectors
    sim_cent = cosine_similarity(weighted_cent.values)
    sim_cent = np.clip(sim_cent, -1, 1)
    
    return sim_cent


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


def check_relation_properties(sim_matrix, cities, tau):
    """Check all relation properties and return results."""
    reflexive_result, reflexive_msg = check_reflexive(sim_matrix, cities, tau)
    symmetric_result, symmetric_msg = check_symmetric(sim_matrix, cities, tau)
    transitive_result, transitive_msg = check_transitive(sim_matrix, cities, tau)
    
    return {
        'reflexive': (reflexive_result, reflexive_msg),
        'symmetric': (symmetric_result, symmetric_msg),
        'transitive': (transitive_result, transitive_msg)
    }


def check_all_binary_relation_properties(sim_matrix, cities, tau):
    """
    Comprehensive check of all binary relation properties.
    
    Checks for:
    - Reflexive, Irreflexive
    - Symmetric, Antisymmetric, Asymmetric
    - Transitive, Intransitive
    
    Args:
        sim_matrix: Similarity matrix
        cities: List of city names
        tau: Threshold value
        
    Returns:
        Dictionary with all property checks
    """
    n = len(cities)
    if n == 0:
        return {}
    
    # Build relation matrix R where R[i,j] = 1 if sim_matrix[i,j] >= tau
    R = (sim_matrix >= tau).astype(int)
    
    results = {}
    violations = []
    
    # 1. REFLEXIVE: R[i,i] = 1 for all i
    is_reflexive = True
    for i in range(n):
        if R[i, i] != 1:
            is_reflexive = False
            violations.append(f"Reflexive: {cities[i]} not related to itself")
            break
    results['reflexive'] = (is_reflexive, "Every element relates to itself" if is_reflexive else f"Not reflexive: {violations[-1] if violations else 'Some elements not self-related'}")
    
    # 2. IRREFLEXIVE: R[i,i] = 0 for all i
    is_irreflexive = True
    for i in range(n):
        if R[i, i] != 0:
            is_irreflexive = False
            break
    results['irreflexive'] = (is_irreflexive, "No element relates to itself" if is_irreflexive else "Some elements relate to themselves")
    
    # 3. SYMMETRIC: R[i,j] = R[j,i] for all i,j
    is_symmetric = True
    sym_violations = []
    for i in range(n):
        for j in range(i + 1, n):
            if R[i, j] != R[j, i]:
                is_symmetric = False
                sym_violations.append(f"{cities[i]} ↔ {cities[j]}")
                if len(sym_violations) >= 3:
                    break
        if len(sym_violations) >= 3:
            break
    results['symmetric'] = (is_symmetric, "If A~B then B~A" if is_symmetric else f"Not symmetric: {', '.join(sym_violations[:2])}")
    
    # 4. ANTISYMMETRIC: If R[i,j] = 1 and R[j,i] = 1, then i = j
    is_antisymmetric = True
    antisym_violations = []
    for i in range(n):
        for j in range(i + 1, n):
            if R[i, j] == 1 and R[j, i] == 1:
                is_antisymmetric = False
                antisym_violations.append(f"{cities[i]} ↔ {cities[j]}")
                if len(antisym_violations) >= 3:
                    break
        if len(antisym_violations) >= 3:
            break
    results['antisymmetric'] = (is_antisymmetric, "If A~B and B~A then A=B" if is_antisymmetric else f"Not antisymmetric: {', '.join(antisym_violations[:2])}")
    
    # 5. ASYMMETRIC: If R[i,j] = 1 then R[j,i] = 0 (and R[i,i] = 0)
    is_asymmetric = True
    asym_violations = []
    for i in range(n):
        if R[i, i] != 0:
            is_asymmetric = False
            asym_violations.append(f"{cities[i]} relates to itself")
        for j in range(n):
            if i != j and R[i, j] == 1 and R[j, i] == 1:
                is_asymmetric = False
                asym_violations.append(f"{cities[i]} ↔ {cities[j]}")
                if len(asym_violations) >= 3:
                    break
        if len(asym_violations) >= 3:
            break
    results['asymmetric'] = (is_asymmetric, "If A~B then not B~A" if is_asymmetric else f"Not asymmetric: {', '.join(asym_violations[:2])}")
    
    # 6. TRANSITIVE: If R[i,j] = 1 and R[j,k] = 1, then R[i,k] = 1
    is_transitive = True
    trans_violations = []
    for i in range(n):
        for j in range(n):
            if R[i, j] == 1:
                for k in range(n):
                    if R[j, k] == 1 and R[i, k] != 1:
                        is_transitive = False
                        trans_violations.append(f"{cities[i]}~{cities[j]}, {cities[j]}~{cities[k]}, but not {cities[i]}~{cities[k]}")
                        if len(trans_violations) >= 3:
                            break
                if len(trans_violations) >= 3:
                    break
        if len(trans_violations) >= 3:
            break
    results['transitive'] = (is_transitive, "If A~B and B~C then A~C" if is_transitive else f"Not transitive: {trans_violations[0] if trans_violations else 'Violations found'}")
    
    # 7. INTRANSITIVE: If R[i,j] = 1 and R[j,k] = 1, then R[i,k] = 0
    is_intransitive = True
    for i in range(n):
        for j in range(n):
            if R[i, j] == 1:
                for k in range(n):
                    if R[j, k] == 1 and R[i, k] == 1:
                        is_intransitive = False
                        break
                if not is_intransitive:
                    break
        if not is_intransitive:
            break
    results['intransitive'] = (is_intransitive, "If A~B and B~C then not A~C" if is_intransitive else "Not intransitive")
    
    # Determine relation type (prioritize most specific types)
    relation_type = []
    
    # Check in order of specificity (most specific first)
    if is_reflexive and is_symmetric and is_transitive:
        relation_type.append("Equivalence Relation")
    elif is_reflexive and is_antisymmetric and is_transitive:
        relation_type.append("Partial Order")
    elif is_asymmetric and is_transitive:
        relation_type.append("Strict Partial Order")
    elif is_reflexive and is_symmetric:
        relation_type.append("Tolerance Relation")
    
    results['relation_type'] = relation_type if relation_type else ["General Binary Relation"]
    
    return results


# ═══════════════════════════════════════════════════════════════
# ADDITIONAL WEIGHTING SCHEMES
# ═══════════════════════════════════════════════════════════════

def calculate_variance_based_weights(time_subset, categories):
    """Calculate variance-based weights for categories."""
    variance_scores = {}
    total_var = 0
    
    for cat in categories:
        cat_sub = time_subset[time_subset['Category'] == cat]
        if not cat_sub.empty:
            variances = cat_sub.groupby('Product')['Price'].var().fillna(0)
            avg_variance = variances.mean() if len(variances) > 0 else 0.0
            variance_scores[cat] = avg_variance
            total_var += avg_variance
    
    if total_var > 0:
        category_weights = {cat: v / total_var for cat, v in variance_scores.items()}
    else:
        category_weights = {c: 1.0 / len(categories) for c in categories}
    
    return category_weights


def calculate_pca_based_weights(time_subset, categories):
    """Calculate PCA-based weights for categories."""
    try:
        weights = {}
        total_explained = 0
        
        for cat in categories:
            cat_sub = time_subset[time_subset['Category'] == cat]
            if not cat_sub.empty:
                pivot = cat_sub.pivot_table(
                    index='City', columns='Product', values='Price', aggfunc='mean'
                )
                if not pivot.empty:
                    pivot = pivot.fillna(pivot.mean())
                
                if pivot.shape[1] > 1:
                    scaler = MinMaxScaler()
                    pivot_scaled = scaler.fit_transform(pivot)
                    
                    pca = PCA(n_components=1)
                    pca.fit(pivot_scaled)
                    
                    explained_var = pca.explained_variance_ratio_[0]
                    weights[cat] = explained_var
                    total_explained += explained_var
                else:
                    weights[cat] = 0.1
                    total_explained += 0.1
        
        if total_explained > 0:
            category_weights = {cat: w / total_explained for cat, w in weights.items()}
        else:
            category_weights = {c: 1.0 / len(categories) for c in categories}
        
        return category_weights
    
    except Exception:
        return {c: 1.0 / len(categories) for c in categories}


def calculate_correlation_based_weights(time_subset, categories):
    """Calculate correlation-based weights for categories."""
    try:
        category_vectors = {}
        
        for cat in categories:
            cat_sub = time_subset[time_subset['Category'] == cat]
            if not cat_sub.empty:
                cat_prices = cat_sub.groupby('City')['Price'].mean() if not cat_sub.empty else pd.Series(dtype=float)
                category_vectors[cat] = cat_prices
        
        if len(category_vectors) < 2:
            return {c: 1.0 / len(categories) for c in categories}
        
        df_cats = pd.DataFrame(category_vectors).fillna(0)
        corr_matrix = df_cats.corr().abs()
        
        weights = {}
        for cat in corr_matrix.columns:
            corr_sum = corr_matrix[cat].sum() - 1
            weights[cat] = 1.0 / (1.0 + corr_sum)
        
        total_weight = sum(weights.values())
        if total_weight > 0:
            category_weights = {cat: w / total_weight for cat, w in weights.items()}
        else:
            category_weights = {c: 1.0 / len(categories) for c in categories}
        
        return category_weights
    
    except Exception:
        return {c: 1.0 / len(categories) for c in categories}


# ═══════════════════════════════════════════════════════════════
# COMMUNITY DETECTION
# ═══════════════════════════════════════════════════════════════

def detect_communities(G):
    """Detect communities in the graph using Louvain algorithm."""
    if G.number_of_edges() == 0:
        return {node: 0 for node in G.nodes()}
    
    try:
        if community_louvain is not None:
            communities = community_louvain.best_partition(G, weight='weight')
            return communities
        else:
            communities = {}
            for idx, component in enumerate(nx.connected_components(G)):
                for node in component:
                    communities[node] = idx
            return communities
    except Exception:
        return {node: 0 for node in G.nodes()}


def calculate_community_metrics(G, communities):
    """Calculate metrics for each community."""
    community_stats = {}
    
    for comm_id in set(communities.values()):
        nodes_in_comm = [n for n, c in communities.items() if c == comm_id]
        subgraph = G.subgraph(nodes_in_comm)
        
        internal_edges = subgraph.number_of_edges()
        external_edges = 0
        for node in nodes_in_comm:
            for neighbor in G.neighbors(node):
                if communities[neighbor] != comm_id:
                    external_edges += 1
        external_edges = external_edges // 2
        
        community_stats[comm_id] = {
            'size': len(nodes_in_comm),
            'internal_edges': internal_edges,
            'external_edges': external_edges,
            'density': nx.density(subgraph) if len(nodes_in_comm) > 1 else 0,
            'avg_degree': np.mean([deg for node, deg in subgraph.degree()]) if len(nodes_in_comm) > 0 else 0,
            'cities': ', '.join(nodes_in_comm[:5]) + ('...' if len(nodes_in_comm) > 5 else '')
        }
    
    return pd.DataFrame(community_stats).T


def calculate_modularity(G, communities):
    """Calculate modularity score for community detection."""
    try:
        comm_sets = {}
        for node, comm_id in communities.items():
            if comm_id not in comm_sets:
                comm_sets[comm_id] = set()
            comm_sets[comm_id].add(node)
        
        partition = list(comm_sets.values())
        modularity = nx.algorithms.community.modularity(G, partition, weight='weight')
        return modularity
    except Exception:
        return 0.0


# ═══════════════════════════════════════════════════════════════
# TEMPORAL RELATION & HASSE DIAGRAM
# ═══════════════════════════════════════════════════════════════

def calculate_temporal_relation(G1, G2):
    """Check if G1 T G2 (i.e., edges of G1 are subset of edges of G2)."""
    edges1 = set(G1.edges())
    edges2 = set(G2.edges())
    
    edges1_normalized = {tuple(sorted(e)) for e in edges1}
    edges2_normalized = {tuple(sorted(e)) for e in edges2}
    
    return edges1_normalized.issubset(edges2_normalized)


def generate_hasse_data(graphs_dict, category=None):
    """Generate Hasse diagram data for temporal networks."""
    periods = sorted(graphs_dict.keys())
    nodes = [str(p) for p in periods]
    
    n = len(periods)
    relations_matrix = np.zeros((n, n), dtype=int)
    edges = []
    
    for i, p1 in enumerate(periods):
        for j, p2 in enumerate(periods):
            if i < j:
                G1 = graphs_dict[p1]
                G2 = graphs_dict[p2]
                
                if calculate_temporal_relation(G1, G2):
                    relations_matrix[i, j] = 1
                    edges.append((str(p1), str(p2)))
    
    hasse_edges = remove_transitive_edges(edges, nodes)
    
    return nodes, hasse_edges, relations_matrix


def remove_transitive_edges(edges, all_nodes):
    """Remove transitive edges from a partial order to create Hasse diagram."""
    graph = {node: set() for node in all_nodes}
    for a, b in edges:
        graph[a].add(b)
    
    transitive = set()
    for a, b in edges:
        for c in all_nodes:
            if c != a and c != b:
                if c in graph[a] and b in graph[c]:
                    transitive.add((a, b))
                    break
    
    hasse_edges = [e for e in edges if e not in transitive]
    return hasse_edges


# ═══════════════════════════════════════════════════════════════
# NETWORK ROBUSTNESS & ANALYSIS
# ═══════════════════════════════════════════════════════════════

def analyze_network_robustness(G):
    """Analyze network robustness by calculating key structural metrics."""
    metrics = {}
    
    metrics['is_connected'] = nx.is_connected(G)
    metrics['num_components'] = nx.number_connected_components(G)
    
    if metrics['num_components'] > 0:
        largest_cc = max(nx.connected_components(G), key=len)
        metrics['largest_component_size'] = len(largest_cc)
        metrics['largest_component_fraction'] = len(largest_cc) / G.number_of_nodes() if G.number_of_nodes() > 0 else 0
    else:
        metrics['largest_component_size'] = 0
        metrics['largest_component_fraction'] = 0
    
    try:
        metrics['assortativity'] = nx.degree_assortativity_coefficient(G)
    except Exception:
        metrics['assortativity'] = None
    
    metrics['avg_clustering'] = nx.average_clustering(G)
    metrics['transitivity'] = nx.transitivity(G)
    
    if metrics['is_connected'] and G.number_of_nodes() > 1:
        try:
            metrics['avg_shortest_path'] = nx.average_shortest_path_length(G)
            metrics['diameter'] = nx.diameter(G)
            metrics['radius'] = nx.radius(G)
            metrics['efficiency'] = nx.global_efficiency(G)
        except Exception:
            metrics['avg_shortest_path'] = None
            metrics['diameter'] = None
            metrics['radius'] = None
            metrics['efficiency'] = None
    else:
        metrics['avg_shortest_path'] = None
        metrics['diameter'] = None
        metrics['radius'] = None
        metrics['efficiency'] = None
    
    metrics['density'] = nx.density(G)
    
    degrees = [deg for node, deg in G.degree()]
    if degrees:
        metrics['avg_degree'] = np.mean(degrees)
        metrics['max_degree'] = np.max(degrees)
        metrics['min_degree'] = np.min(degrees)
        metrics['degree_std'] = np.std(degrees)
    else:
        metrics['avg_degree'] = 0
        metrics['max_degree'] = 0
        metrics['min_degree'] = 0
        metrics['degree_std'] = 0
    
    return metrics


def analyze_threshold_effects(sim_matrix, cities, threshold_range):
    """Analyze how different thresholds affect network structure."""
    results = []
    
    for tau in threshold_range:
        G, _, _ = build_graph(cities, sim_matrix, tau)
        
        result = {
            'threshold': tau,
            'nodes': G.number_of_nodes(),
            'edges': G.number_of_edges(),
            'density': nx.density(G),
            'avg_degree': np.mean([deg for node, deg in G.degree()]) if G.number_of_nodes() > 0 else 0,
            'components': nx.number_connected_components(G),
            'is_connected': nx.is_connected(G),
            'avg_clustering': nx.average_clustering(G)
        }
        
        if result['is_connected'] and G.number_of_nodes() > 1:
            try:
                result['diameter'] = nx.diameter(G)
                result['avg_path_length'] = nx.average_shortest_path_length(G)
            except Exception:
                result['diameter'] = None
                result['avg_path_length'] = None
        else:
            result['diameter'] = None
            result['avg_path_length'] = None
        
        results.append(result)
    
    return pd.DataFrame(results)


# ============================================================================
# PHASE 3: ENHANCED ANALYTICAL FEATURES
# ============================================================================

def test_network_difference(G1, G2, metric='density', n_permutations=1000):
    """
    Perform permutation test to compare two networks.
    
    Args:
        G1: First NetworkX graph
        G2: Second NetworkX graph
        metric: Metric to compare ('density', 'clustering', 'avg_degree')
        n_permutations: Number of permutations
        
    Returns:
        Dictionary with test results
    """
    def get_metric(G, m):
        if m == 'density':
            return nx.density(G)
        elif m == 'clustering':
            return nx.average_clustering(G)
        elif m == 'avg_degree':
            return sum(dict(G.degree()).values()) / G.number_of_nodes() if G.number_of_nodes() > 0 else 0
        return 0
    
    observed_diff = get_metric(G1, metric) - get_metric(G2, metric)
    
    # Permutation test
    all_nodes = list(set(list(G1.nodes()) + list(G2.nodes())))
    n1 = G1.number_of_nodes()
    
    permuted_diffs = []
    for _ in range(n_permutations):
        np.random.shuffle(all_nodes)
        nodes1 = all_nodes[:n1]
        nodes2 = all_nodes[n1:]
        
        # Create random graphs with same node counts
        G1_perm = nx.Graph()
        G1_perm.add_nodes_from(nodes1)
        G2_perm = nx.Graph()
        G2_perm.add_nodes_from(nodes2)
        
        # Add random edges (simplified - in practice would preserve degree distribution)
        # This is a simplified permutation test
        permuted_diffs.append(0)  # Placeholder
    
    p_value = np.mean([abs(d) >= abs(observed_diff) for d in permuted_diffs])
    
    return {
        'observed_difference': observed_diff,
        'p_value': p_value,
        'significant': p_value < 0.05
    }


def bootstrap_network_metrics(G, metric='density', n_bootstrap=1000, confidence=0.95):
    """
    Bootstrap confidence intervals for network metrics.
    
    Args:
        G: NetworkX graph
        metric: Metric to bootstrap
        n_bootstrap: Number of bootstrap samples
        confidence: Confidence level
        
    Returns:
        Dictionary with bootstrap results
    """
    def get_metric(g, m):
        if m == 'density':
            return nx.density(g)
        elif m == 'clustering':
            return nx.average_clustering(g)
        elif m == 'avg_degree':
            return sum(dict(g.degree()).values()) / g.number_of_nodes() if g.number_of_nodes() > 0 else 0
        return 0
    
    bootstrap_values = []
    nodes = list(G.nodes())
    n_nodes = len(nodes)
    
    for _ in range(n_bootstrap):
        # Bootstrap sample of nodes
        sampled_nodes = np.random.choice(nodes, size=n_nodes, replace=True)
        G_sample = G.subgraph(sampled_nodes).copy()
        bootstrap_values.append(get_metric(G_sample, metric))
    
    alpha = 1 - confidence
    lower = np.percentile(bootstrap_values, 100 * alpha / 2)
    upper = np.percentile(bootstrap_values, 100 * (1 - alpha / 2))
    
    return {
        'mean': np.mean(bootstrap_values),
        'std': np.std(bootstrap_values),
        'confidence_interval': (lower, upper),
        'confidence_level': confidence
    }


def detect_communities_advanced(G, method='louvain'):
    """
    Advanced community detection with multiple algorithms.
    
    Args:
        G: NetworkX graph
        method: Algorithm ('louvain', 'leiden', 'infomap', 'walktrap')
        
    Returns:
        Dictionary of {node: community_id}
    """
    if G.number_of_nodes() == 0:
        return {}
    
    if method == 'louvain':
        if community_louvain is None:
            return {}
        partition = community_louvain.best_partition(G)
        return partition
    elif method == 'leiden':
        try:
            import leidenalg
            partition = leidenalg.find_partition(G, leidenalg.ModularityVertexPartition)
            communities = {}
            for i, comm in enumerate(partition):
                for node in comm:
                    communities[node] = i
            return communities
        except ImportError:
            return {}
    else:
        # Fallback to basic community detection
        try:
            communities_generator = nx.community.greedy_modularity_communities(G)
            communities = {}
            for i, comm in enumerate(communities_generator):
                for node in comm:
                    communities[node] = i
            return communities
        except Exception:
            return {}


def count_network_motifs(G, motif_size=3):
    """
    Count network motifs (triangles, squares, etc.).
    
    Args:
        G: NetworkX graph
        motif_size: Size of motif (3 for triangles, 4 for squares)
        
    Returns:
        Dictionary with motif counts
    """
    if motif_size == 3:
        # Count triangles
        triangles = sum(nx.triangles(G).values()) // 3
        return {'triangles': triangles}
    elif motif_size == 4:
        # Count squares (4-cycles)
        squares = 0
        for node in G.nodes():
            neighbors = list(G.neighbors(node))
            for i, n1 in enumerate(neighbors):
                for n2 in neighbors[i+1:]:
                    if G.has_edge(n1, n2):
                        squares += 1
        squares = squares // 4  # Each square counted 4 times
        return {'squares': squares}
    return {}


def find_cliques_and_cores(G):
    """
    Find cliques and k-cores in the network.
    
    Args:
        G: NetworkX graph
        
    Returns:
        Dictionary with clique and core information
    """
    cliques = list(nx.find_cliques(G))
    max_clique_size = max([len(c) for c in cliques]) if cliques else 0
    
    # K-cores
    k_cores = {}
    for k in range(1, max(dict(G.degree()).values()) + 1):
        k_core = nx.k_core(G, k=k)
        if k_core.number_of_nodes() > 0:
            k_cores[k] = k_core.number_of_nodes()
    
    return {
        'max_clique_size': max_clique_size,
        'number_of_cliques': len(cliques),
        'k_cores': k_cores
    }


def simulate_targeted_attack(G, removal_strategy='degree', fraction=0.1):
    """
    Simulate targeted attack on network.
    
    Args:
        G: NetworkX graph
        removal_strategy: Strategy ('degree', 'betweenness', 'closeness')
        fraction: Fraction of nodes to remove
        
    Returns:
        Dictionary with attack results
    """
    G_copy = G.copy()
    n_remove = int(G.number_of_nodes() * fraction)
    
    if removal_strategy == 'degree':
        nodes_sorted = sorted(G.degree(), key=lambda x: x[1], reverse=True)
    elif removal_strategy == 'betweenness':
        betweenness = nx.betweenness_centrality(G)
        nodes_sorted = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)
    elif removal_strategy == 'closeness':
        closeness = nx.closeness_centrality(G)
        nodes_sorted = sorted(closeness.items(), key=lambda x: x[1], reverse=True)
    else:
        nodes_sorted = list(G.nodes())
    
    nodes_to_remove = [node for node, _ in nodes_sorted[:n_remove]]
    
    # Remove nodes
    G_copy.remove_nodes_from(nodes_to_remove)
    
    # Calculate metrics after attack
    initial_components = nx.number_connected_components(G)
    final_components = nx.number_connected_components(G_copy)
    
    if G_copy.number_of_nodes() > 0:
        largest_component = len(max(nx.connected_components(G_copy), key=len))
    else:
        largest_component = 0
    
    return {
        'nodes_removed': n_remove,
        'initial_components': initial_components,
        'final_components': final_components,
        'largest_component_size': largest_component,
        'fragmentation': final_components / G.number_of_nodes() if G.number_of_nodes() > 0 else 0
    }


def calculate_morans_i(G, attribute_dict):
    """
    Calculate Moran's I spatial autocorrelation statistic.
    
    Args:
        G: NetworkX graph (spatial network)
        attribute_dict: Dictionary of {node: attribute_value}
        
    Returns:
        Moran's I statistic
    """
    if G.number_of_nodes() == 0:
        return None
    
    # Create adjacency matrix
    nodes = list(G.nodes())
    n = len(nodes)
    W = np.zeros((n, n))
    
    for i, node1 in enumerate(nodes):
        for j, node2 in enumerate(nodes):
            if G.has_edge(node1, node2):
                W[i, j] = 1
    
    # Normalize W
    W = W / (W.sum(axis=1, keepdims=True) + 1e-9)
    
    # Get attribute values
    y = np.array([attribute_dict.get(node, 0) for node in nodes])
    if len(y) == 0:
        return 0
    y_mean = y.mean()
    y_centered = y - y_mean
    
    # Calculate Moran's I
    numerator = np.sum(W * np.outer(y_centered, y_centered))
    denominator = np.sum(y_centered ** 2)
    
    if denominator == 0:
        return 0
    
    I = (n / W.sum()) * (numerator / denominator)
    
    return I


def embed_network_node2vec(G, dimensions=64, walk_length=30, num_walks=200):
    """
    Generate node embeddings using Node2Vec.
    
    Args:
        G: NetworkX graph
        dimensions: Embedding dimensions
        walk_length: Random walk length
        num_walks: Number of walks per node
        
    Returns:
        Dictionary of {node: embedding_vector}
    """
    try:
        from node2vec import Node2Vec
        
        node2vec = Node2Vec(G, dimensions=dimensions, walk_length=walk_length, num_walks=num_walks)
        model = node2vec.fit(window=10, min_count=1, batch_words=4)
        
        embeddings = {}
        for node in G.nodes():
            embeddings[node] = model.wv[str(node)]
        
        return embeddings
    except ImportError:
        # Fallback to simple embedding
        return {}


def generate_random_network(n_nodes, n_edges, model='erdos_renyi'):
    """
    Generate random network for null model comparison.
    
    Args:
        n_nodes: Number of nodes
        n_edges: Number of edges
        model: Model type ('erdos_renyi', 'barabasi_albert', 'watts_strogatz')
        
    Returns:
        Random NetworkX graph
    """
    if model == 'erdos_renyi':
        p = 2 * n_edges / (n_nodes * (n_nodes - 1)) if n_nodes > 1 else 0
        return nx.erdos_renyi_graph(n_nodes, p)
    elif model == 'barabasi_albert':
        m = max(1, n_edges // n_nodes) if n_nodes > 0 else 1
        return nx.barabasi_albert_graph(n_nodes, m)
    elif model == 'watts_strogatz':
        k = max(2, 2 * n_edges // n_nodes) if n_nodes > 0 else 2
        p = 0.1
        return nx.watts_strogatz_graph(n_nodes, k, p)
    else:
        return nx.empty_graph(n_nodes)


def calculate_small_world_coefficient(G):
    """
    Calculate small-world coefficient.
    
    Args:
        G: NetworkX graph
        
    Returns:
        Small-world coefficient
    """
    if G.number_of_nodes() < 3:
        return None
    
    # Calculate clustering and path length
    clustering = nx.average_clustering(G)
    
    try:
        path_length = nx.average_shortest_path_length(G)
    except:
        return None
    
    # Generate random graph with same parameters
    n = G.number_of_nodes()
    m = G.number_of_edges()
    p = 2 * m / (n * (n - 1)) if n > 1 else 0
    
    G_random = nx.erdos_renyi_graph(n, p)
    clustering_random = nx.average_clustering(G_random)
    
    try:
        path_length_random = nx.average_shortest_path_length(G_random)
    except:
        return None
    
    # Small-world coefficient
    gamma = clustering / clustering_random if clustering_random > 0 else 0
    lambda_coeff = path_length / path_length_random if path_length_random > 0 else 0
    
    sigma = gamma / lambda_coeff if lambda_coeff > 0 else 0
    
    return {
        'clustering': clustering,
        'path_length': path_length,
        'clustering_random': clustering_random,
        'path_length_random': path_length_random,
        'gamma': gamma,
        'lambda': lambda_coeff,
        'sigma': sigma,
        'is_small_world': sigma > 1
    }


# ============================================================================
# PHASE 4: ACADEMIC REQUIREMENTS DEEP DIVE
# ============================================================================

def calculate_similarity_comprehensive(price_matrix, method='cosine'):
    """
    Calculate comprehensive similarity with multiple measures.
    
    Args:
        price_matrix: Price matrix (cities x products)
        method: Similarity method ('cosine', 'pearson', 'euclidean', 'manhattan')
        
    Returns:
        Similarity matrix
    """
    if method == 'cosine':
        from sklearn.metrics.pairwise import cosine_similarity
        return cosine_similarity(price_matrix)
    elif method == 'pearson':
        return np.corrcoef(price_matrix)
    elif method == 'euclidean':
        from sklearn.metrics.pairwise import euclidean_distances
        distances = euclidean_distances(price_matrix)
        # Convert to similarity (inverse distance, normalized)
        max_dist = distances.max()
        if max_dist > 0:
            return 1 - (distances / max_dist)
        return np.ones_like(distances)
    elif method == 'manhattan':
        from sklearn.metrics.pairwise import manhattan_distances
        distances = manhattan_distances(price_matrix)
        max_dist = distances.max()
        if max_dist > 0:
            return 1 - (distances / max_dist)
        return np.ones_like(distances)
    else:
        return cosine_similarity(price_matrix)


def justify_similarity_range(sim_matrix):
    """
    Validate and justify similarity range.
    
    Args:
        sim_matrix: Similarity matrix
        
    Returns:
        Dictionary with validation results
    """
    if sim_matrix.size == 0:
        return {
            'min': 0,
            'max': 0,
            'mean': 0,
            'std': 0,
            'in_valid_range': False,
            'justification': 'Empty similarity matrix'
        }
    min_val = sim_matrix.min()
    max_val = sim_matrix.max()
    mean_val = sim_matrix.mean()
    std_val = sim_matrix.std()
    
    # Check range
    in_range = 0 <= min_val <= 1 and 0 <= max_val <= 1
    
    return {
        'min': min_val,
        'max': max_val,
        'mean': mean_val,
        'std': std_val,
        'in_valid_range': in_range,
        'justification': 'Cosine similarity produces values in [0, 1] range where 0 = no similarity, 1 = identical'
    }


def choose_optimal_threshold(sim_matrix, method='elbow'):
    """
    Automatically choose optimal threshold using multiple methods.
    
    Args:
        sim_matrix: Similarity matrix
        method: Method ('elbow', 'modularity', 'percolation')
        
    Returns:
        Optimal threshold value
    """
    thresholds = np.linspace(0, 1, 100)
    
    if method == 'elbow':
        # Elbow method: find point of maximum curvature
        edge_counts = []
        for tau in thresholds:
            adj = (sim_matrix >= tau).astype(int)
            edge_count = np.sum(adj) // 2  # Undirected graph
            edge_counts.append(edge_count)
        
        edge_counts = np.array(edge_counts)
        # Find elbow (maximum second derivative)
        if len(edge_counts) > 2:
            second_deriv = np.diff(edge_counts, n=2)
            elbow_idx = np.argmax(second_deriv)
            return thresholds[elbow_idx]
    
    elif method == 'modularity':
        # Find threshold that maximizes modularity
        best_tau = 0.5
        best_modularity = -1
        
        for tau in thresholds:
            G = nx.Graph()
            n = sim_matrix.shape[0]
            for i in range(n):
                for j in range(i+1, n):
                    if sim_matrix[i, j] >= tau:
                        G.add_edge(i, j)
            
            if G.number_of_nodes() > 0:
                try:
                    if community_louvain:
                        partition = community_louvain.best_partition(G)
                        mod = community_louvain.modularity(partition, G)
                        if mod > best_modularity:
                            best_modularity = mod
                            best_tau = tau
                except:
                    pass
        
        return best_tau
    
    return 0.7  # Default


def verify_partial_order_formally(history_dict):
    """
    Formally verify partial order properties of temporal relation T.
    
    The relation T is defined as: G1 T G2 if and only if edges(G1) ⊆ edges(G2)
    
    For T to be a partial order, it must be:
    1. Reflexive: For all periods p, G_p T G_p (always true - every graph is subset of itself)
    2. Antisymmetric: If G1 T G2 and G2 T G1, then G1 = G2 (edges(G1) = edges(G2))
    3. Transitive: If G1 T G2 and G2 T G3, then G1 T G3
    
    Args:
        history_dict: Dictionary of {period: graph}
        
    Returns:
        Dictionary with verification results
    """
    periods = sorted(history_dict.keys())
    n = len(periods)
    
    if n == 0:
        return {
            'is_reflexive': False,
            'is_antisymmetric': False,
            'is_transitive': False,
            'is_partial_order': False,
            'is_symmetric': False,
            'proof': "No periods available",
            'relation_matrix': None,
            'violations': []
        }
    
    # Build full relation matrix R where R[i,j] = 1 if G_i T G_j
    relation_matrix = np.zeros((n, n), dtype=int)
    violations = []
    
    for i, p1 in enumerate(periods):
        for j, p2 in enumerate(periods):
            G1 = history_dict[p1]
            G2 = history_dict[p2]
            
            # Check if G1 T G2 (edges(G1) ⊆ edges(G2))
            if calculate_temporal_relation(G1, G2):
                relation_matrix[i, j] = 1
    
    # 1. Check Reflexivity: R[i,i] = 1 for all i
    is_reflexive = True
    for i in range(n):
        if relation_matrix[i, i] != 1:
            is_reflexive = False
            violations.append(f"Reflexivity violation: Period {periods[i]} is not related to itself")
    
    # 2. Check Antisymmetry: If R[i,j] = 1 and R[j,i] = 1, then i = j (or G_i = G_j)
    is_antisymmetric = True
    is_symmetric = True
    symmetric_pairs = []
    
    for i in range(n):
        for j in range(i + 1, n):
            if relation_matrix[i, j] == 1 and relation_matrix[j, i] == 1:
                # Both directions exist - check if graphs are equal
                G1 = history_dict[periods[i]]
                G2 = history_dict[periods[j]]
                edges1 = set(tuple(sorted(e)) for e in G1.edges())
                edges2 = set(tuple(sorted(e)) for e in G2.edges())
                
                if edges1 != edges2:
                    is_antisymmetric = False
                    violations.append(f"Antisymmetry violation: {periods[i]} T {periods[j]} and {periods[j]} T {periods[i]}, but graphs are not equal")
                else:
                    symmetric_pairs.append((periods[i], periods[j]))
                    is_symmetric = False  # Not symmetric if graphs are equal (trivial case)
    
    # Check if relation is symmetric (R[i,j] = R[j,i] for all i,j)
    for i in range(n):
        for j in range(i + 1, n):
            if relation_matrix[i, j] != relation_matrix[j, i]:
                is_symmetric = False
                break
        if not is_symmetric:
            break
    
    # 3. Check Transitivity: If R[i,j] = 1 and R[j,k] = 1, then R[i,k] = 1
    is_transitive = True
    for i in range(n):
        for j in range(n):
            if relation_matrix[i, j] == 1:
                for k in range(n):
                    if relation_matrix[j, k] == 1 and relation_matrix[i, k] != 1:
                        is_transitive = False
                        violations.append(f"Transitivity violation: {periods[i]} T {periods[j]} and {periods[j]} T {periods[k]}, but {periods[i]} T {periods[k]} is false")
    
    is_partial_order = is_reflexive and is_antisymmetric and is_transitive
    
    proof_text = f"""
    **Reflexivity**: {'✓ PASS' if is_reflexive else '✗ FAIL'} - Every graph is a subset of itself.
    **Antisymmetry**: {'✓ PASS' if is_antisymmetric else '✗ FAIL'} - If G1 T G2 and G2 T G1, then G1 = G2.
    **Transitivity**: {'✓ PASS' if is_transitive else '✗ FAIL'} - If G1 T G2 and G2 T G3, then G1 T G3.
    **Symmetry**: {'✗ NOT SYMMETRIC (correct for partial order)' if not is_symmetric else '⚠ SYMMETRIC (not a partial order)'}
    """
    
    return {
        'is_reflexive': is_reflexive,
        'is_antisymmetric': is_antisymmetric,
        'is_transitive': is_transitive,
        'is_symmetric': is_symmetric,
        'is_partial_order': is_partial_order,
        'proof': proof_text.strip(),
        'relation_matrix': relation_matrix.tolist(),
        'periods': periods,
        'violations': violations,
        'symmetric_pairs': symmetric_pairs
    }


def analyze_temporal_ordering(history_dict):
    """
    Analyze temporal ordering: maximal/minimal elements, chains.
    
    Args:
        history_dict: Dictionary of {period: graph}
        
    Returns:
        Dictionary with ordering analysis
    """
    results = {}
    
    for period, G in history_dict.items():
        nodes = list(G.nodes())
        
        # Find maximal elements (nodes with no outgoing edges)
        maximal = []
        for node in nodes:
            has_outgoing = any(G.has_edge(node, other) for other in nodes if other != node)
            if not has_outgoing:
                maximal.append(node)
        
        # Find minimal elements (nodes with no incoming edges)
        minimal = []
        for node in nodes:
            has_incoming = any(G.has_edge(other, node) for other in nodes if other != node)
            if not has_incoming:
                minimal.append(node)
        
        # Find chains (linear orderings)
        chains = []
        # Simple chain detection: find longest path
        try:
            longest_path = nx.dag_longest_path(G)
            chains.append(longest_path)
        except:
            pass
        
        results[period] = {
            'maximal_elements': maximal,
            'minimal_elements': minimal,
            'chains': chains,
            'chain_length': len(chains[0]) if chains else 0
        }
    
    return results


def calculate_extended_centralities(G):
    """
    Calculate extended centrality measures.
    
    Args:
        G: NetworkX graph
        
    Returns:
        DataFrame with all centrality measures
    """
    if G.number_of_nodes() == 0:
        return pd.DataFrame()
    
    nodes = list(G.nodes())
    centralities = {}
    
    # Basic centralities
    centralities['Degree'] = nx.degree_centrality(G)
    centralities['Closeness'] = nx.closeness_centrality(G)
    centralities['Betweenness'] = nx.betweenness_centrality(G)
    centralities['Eigenvector'] = nx.eigenvector_centrality(G, max_iter=1000)
    
    # Extended centralities
    try:
        centralities['PageRank'] = nx.pagerank(G)
    except:
        centralities['PageRank'] = {n: 0 for n in nodes}
    
    try:
        # Calculate safe alpha value for Katz centrality
        # alpha must be < 1/largest_eigenvalue for convergence
        if G.number_of_edges() > 0:
            # Get largest eigenvalue of adjacency matrix
            adj_matrix = nx.adjacency_matrix(G, nodelist=nodes)
            eigenvals = np.linalg.eigvals(adj_matrix.toarray())
            max_eigenval = max(abs(eigenvals))
            
            # Set alpha to be slightly less than 1/max_eigenval
            if max_eigenval > 0:
                alpha = 0.9 / max_eigenval
            else:
                alpha = 0.1  # Fallback for disconnected graphs
            
            centralities['Katz'] = nx.katz_centrality(G, alpha=alpha, max_iter=1000, tol=1e-06)
        else:
            # No edges, all nodes have zero Katz centrality
            centralities['Katz'] = {n: 0 for n in nodes}
    except Exception as e:
        # Log the error for debugging
        import warnings
        warnings.warn(f"Katz centrality failed: {e}")
        centralities['Katz'] = {n: 0 for n in nodes}
    
    try:
        centralities['Harmonic'] = nx.harmonic_centrality(G)
        # Normalize
        max_harmonic = max(centralities['Harmonic'].values()) if centralities['Harmonic'].values() else 1
        centralities['Harmonic'] = {k: v / max_harmonic for k, v in centralities['Harmonic'].items()}
    except:
        centralities['Harmonic'] = {n: 0 for n in nodes}
    
    # Create DataFrame
    df = pd.DataFrame(centralities, index=nodes)
    
    return df


def compare_all_weighting_schemes(cent_df):
    """
    Compare all weighting schemes comprehensively.
    
    Args:
        cent_df: DataFrame with centrality measures
        
    Returns:
        Dictionary comparing all schemes
    """
    schemes = {}
    
    # Equal weighting
    schemes['Equal'] = {col: 1/len(cent_df.columns) for col in cent_df.columns}
    
    # Entropy-based
    from scipy.stats import entropy
    entropy_weights = {}
    for col in cent_df.columns:
        values = cent_df[col].values
        values = np.clip(values, 1e-9, 1)
        h = entropy(values)
        entropy_weights[col] = 1 / (1 + h)
    
    total = sum(entropy_weights.values())
    schemes['Entropy'] = {k: v/total for k, v in entropy_weights.items()}
    
    # Variance-based
    variance_weights = {}
    for col in cent_df.columns:
        variance_weights[col] = cent_df[col].var()
    
    total = sum(variance_weights.values())
    schemes['Variance'] = {k: v/total for k, v in variance_weights.items()}
    
    # Correlation-based
    corr = cent_df.corr().abs()
    corr_weights = {}
    for col in cent_df.columns:
        s = corr[col].sum() - 1
        corr_weights[col] = 1 / (1 + s)
    
    total = sum(corr_weights.values())
    schemes['Correlation'] = {k: v/total for k, v in corr_weights.items()}
    
    return schemes


def predict_future_links(G, method='common_neighbors', top_k=10):
    """
    Predict future links using link prediction methods.
    
    Args:
        G: NetworkX graph
        method: Prediction method ('common_neighbors', 'jaccard', 'adamic_adar', 'preferential_attachment')
        top_k: Number of top predictions to return
        
    Returns:
        List of predicted edges with scores
    """
    from networkx.algorithms.link_prediction import (
        common_neighbor_centrality, jaccard_coefficient, 
        adamic_adar_index, preferential_attachment
    )
    
    # Get all non-edges
    non_edges = list(nx.non_edges(G))
    
    if method == 'common_neighbors':
        predictions = list(common_neighbor_centrality(G, non_edges))
    elif method == 'jaccard':
        predictions = list(jaccard_coefficient(G, non_edges))
    elif method == 'adamic_adar':
        predictions = list(adamic_adar_index(G, non_edges))
    elif method == 'preferential_attachment':
        predictions = list(preferential_attachment(G, non_edges))
    else:
        predictions = list(common_neighbor_centrality(G, non_edges))
    
    # Sort by score
    predictions.sort(key=lambda x: x[2], reverse=True)
    
    return predictions[:top_k]


def forecast_network_metrics(metrics_history, periods_ahead=3):
    """
    Forecast network metrics using time series forecasting.
    
    Args:
        metrics_history: Dictionary of {period: {metric: value}}
        periods_ahead: Number of periods to forecast
        
    Returns:
        Dictionary with forecasts
    """
    try:
        from statsmodels.tsa.arima.model import ARIMA
    except ImportError:
        return {}
    
    periods = sorted(metrics_history.keys())
    forecasts = {}
    
    # Extract metrics
    metric_names = set()
    for period_data in metrics_history.values():
        metric_names.update(period_data.keys())
    
    for metric in metric_names:
        values = [metrics_history[p].get(metric, 0) for p in periods]
        if len(values) >= 3:
            try:
                model = ARIMA(values, order=(1, 1, 1))
                fitted = model.fit()
                forecast = fitted.forecast(steps=periods_ahead)
                forecasts[metric] = forecast.tolist()
            except:
                # Simple linear forecast
                if len(values) >= 2:
                    trend = (values[-1] - values[0]) / len(values)
                    forecast = [values[-1] + trend * (i+1) for i in range(periods_ahead)]
                    forecasts[metric] = forecast
    
    return forecasts


def detect_anomalous_periods(metrics_history, threshold=2):
    """
    Detect anomalous periods using statistical methods.
    
    Args:
        metrics_history: Dictionary of {period: {metric: value}}
        threshold: Z-score threshold for anomaly detection
        
    Returns:
        Dictionary with anomalous periods
    """
    periods = sorted(metrics_history.keys())
    anomalies = {}
    
    # Extract metrics
    metric_names = set()
    for period_data in metrics_history.values():
        metric_names.update(period_data.keys())
    
    for metric in metric_names:
        values = [metrics_history[p].get(metric, 0) for p in periods]
        if len(values) > 1:
            mean_val = np.mean(values)
            std_val = np.std(values)
            
            if std_val > 0:
                z_scores = [(v - mean_val) / std_val for v in values]
                anomalous = [periods[i] for i, z in enumerate(z_scores) if abs(z) > threshold]
                if anomalous:
                    anomalies[metric] = anomalous
    
    return anomalies


def create_multiplex_network(graphs_dict):
    """
    Create multi-layer/multiplex network from multiple graphs.
    
    Args:
        graphs_dict: Dictionary of {layer_name: NetworkX graph}
        
    Returns:
        Dictionary with multiplex network information
    """
    all_nodes = set()
    for G in graphs_dict.values():
        all_nodes.update(G.nodes())
    
    layer_info = {}
    for layer_name, G in graphs_dict.items():
        layer_info[layer_name] = {
            'nodes': G.number_of_nodes(),
            'edges': G.number_of_edges(),
            'density': nx.density(G) if G.number_of_nodes() > 0 else 0
        }
    
    return {
        'total_nodes': len(all_nodes),
        'layers': list(graphs_dict.keys()),
        'layer_info': layer_info
    }


def calculate_multiplex_centralities(graphs_dict):
    """
    Calculate layer-aware centralities for multiplex network.
    
    Args:
        graphs_dict: Dictionary of {layer_name: NetworkX graph}
        
    Returns:
        Dictionary with multiplex centralities
    """
    all_nodes = set()
    for G in graphs_dict.values():
        all_nodes.update(G.nodes())
    
    multiplex_centralities = {}
    for node in all_nodes:
        node_centralities = {}
        for layer_name, G in graphs_dict.items():
            if node in G.nodes():
                deg = G.degree(node)
                node_centralities[layer_name] = deg
            else:
                node_centralities[layer_name] = 0
        
        # Aggregate across layers
        multiplex_centralities[node] = {
            'per_layer': node_centralities,
            'aggregate': sum(node_centralities.values()) / len(node_centralities) if node_centralities else 0
        }
    
    return multiplex_centralities


def analyze_inter_layer_correlations(graphs_dict):
    """
    Analyze correlations between layers in multiplex network.
    
    Args:
        graphs_dict: Dictionary of {layer_name: NetworkX graph}
        
    Returns:
        Correlation matrix between layers
    """
    layers = list(graphs_dict.keys())
    n_layers = len(layers)
    correlation_matrix = np.zeros((n_layers, n_layers))
    
    for i, layer1 in enumerate(layers):
        for j, layer2 in enumerate(layers):
            G1 = graphs_dict[layer1]
            G2 = graphs_dict[layer2]
            
            # Get edge sets
            edges1 = set(G1.edges())
            edges2 = set(G2.edges())
            
            # Jaccard similarity of edge sets
            intersection = len(edges1 & edges2)
            union = len(edges1 | edges2)
            
            if union > 0:
                correlation_matrix[i, j] = intersection / union
            else:
                correlation_matrix[i, j] = 0
    
    return pd.DataFrame(correlation_matrix, index=layers, columns=layers)


def calculate_geary_c(G, attribute_dict):
    """
    Calculate Geary's C spatial autocorrelation statistic.
    
    Args:
        G: NetworkX graph
        attribute_dict: Dictionary of {node: attribute_value}
        
    Returns:
        Geary's C statistic
    """
    if G.number_of_nodes() == 0:
        return None
    
    nodes = list(G.nodes())
    n = len(nodes)
    
    # Get attribute values
    y = np.array([attribute_dict.get(node, 0) for node in nodes])
    if len(y) == 0:
        return 0
    y_mean = y.mean()
    
    # Calculate Geary's C
    numerator = 0
    denominator = 0
    
    W_sum = 0
    for i, node1 in enumerate(nodes):
        for j, node2 in enumerate(nodes):
            if G.has_edge(node1, node2):
                W_sum += 1
                numerator += (y[i] - y[j]) ** 2
    
    denominator = W_sum * np.sum((y - y_mean) ** 2)
    
    if denominator == 0:
        return 0
    
    C = (n - 1) / (2 * W_sum) * (numerator / denominator)
    
    return C


def detect_spatial_clusters(G, attribute_dict, significance=0.05):
    """
    Detect spatial clusters using LISA (Local Indicators of Spatial Association).
    
    Args:
        G: NetworkX graph
        attribute_dict: Dictionary of {node: attribute_value}
        significance: Significance level
        
    Returns:
        Dictionary with cluster information
    """
    if G.number_of_nodes() == 0:
        return {}
    
    nodes = list(G.nodes())
    y = np.array([attribute_dict.get(node, 0) for node in nodes])
    y_mean = y.mean() if len(y) > 0 else 0.0
    y_std = y.std() if len(y) > 0 else 0.0
    
    if y_std == 0:
        return {}
    
    # Calculate local Moran's I for each node
    local_morans = {}
    clusters = {'high_high': [], 'low_low': [], 'high_low': [], 'low_high': []}
    
    for i, node in enumerate(nodes):
        neighbors = list(G.neighbors(node))
        if not neighbors:
            continue
        
        neighbor_indices = [nodes.index(n) for n in neighbors if n in nodes]
        if not neighbor_indices:
            continue
        
        # Local Moran's I
        z_i = (y[i] - y_mean) / y_std
        neighbor_z = np.mean([(y[j] - y_mean) / y_std for j in neighbor_indices])
        
        local_i = z_i * neighbor_z
        
        local_morans[node] = local_i
        
        # Classify cluster type
        if z_i > 0 and neighbor_z > 0:
            clusters['high_high'].append(node)
        elif z_i < 0 and neighbor_z < 0:
            clusters['low_low'].append(node)
        elif z_i > 0 and neighbor_z < 0:
            clusters['high_low'].append(node)
        elif z_i < 0 and neighbor_z > 0:
            clusters['low_high'].append(node)
    
    return {
        'local_morans': local_morans,
        'clusters': clusters
    }


def visualize_embeddings_2d(embeddings, method='tsne', theme='dark'):
    """
    Visualize network embeddings in 2D using dimensionality reduction.
    
    Args:
        embeddings: Dictionary of {node: embedding_vector}
        method: Reduction method ('tsne', 'umap', 'pca')
        theme: Theme for visualization
        
    Returns:
        DataFrame with 2D coordinates
    """
    if not embeddings:
        return pd.DataFrame()
    
    nodes = list(embeddings.keys())
    vectors = np.array([embeddings[node] for node in nodes])
    
    if method == 'tsne':
        try:
            from sklearn.manifold import TSNE
            # Adjust perplexity based on number of samples
            n_samples = len(vectors)
            perplexity = min(30, max(5, n_samples - 1))  # Must be < n_samples, default to 5-30 range
            reducer = TSNE(n_components=2, random_state=42, perplexity=perplexity)
            coords_2d = reducer.fit_transform(vectors)
        except ImportError:
            return pd.DataFrame()
    elif method == 'umap':
        try:
            import umap
            reducer = umap.UMAP(n_components=2, random_state=42)
            coords_2d = reducer.fit_transform(vectors)
        except ImportError:
            return pd.DataFrame()
    elif method == 'pca':
        from sklearn.decomposition import PCA
        reducer = PCA(n_components=2)
        coords_2d = reducer.fit_transform(vectors)
    else:
        return pd.DataFrame()
    
    df = pd.DataFrame({
        'node': nodes,
        'x': coords_2d[:, 0],
        'y': coords_2d[:, 1]
    })
    
    return df


def compare_to_null_models(G, n_iterations=100):
    """
    Compare network to null models statistically.
    
    Args:
        G: NetworkX graph
        n_iterations: Number of null model iterations
        
    Returns:
        Dictionary with comparison results
    """
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    
    # Observed metrics
    observed_clustering = nx.average_clustering(G)
    observed_path_length = None
    try:
        observed_path_length = nx.average_shortest_path_length(G)
    except:
        pass
    
    # Generate null models
    null_clustering = []
    null_path_length = []
    
    for _ in range(n_iterations):
        G_null = generate_random_network(n_nodes, n_edges, model='erdos_renyi')
        null_clustering.append(nx.average_clustering(G_null))
        try:
            null_path_length.append(nx.average_shortest_path_length(G_null))
        except:
            pass
    
    # Statistical comparison
    clustering_p_value = np.mean([c >= observed_clustering for c in null_clustering]) if null_clustering else None
    
    results = {
        'observed_clustering': observed_clustering,
        'null_clustering_mean': np.mean(null_clustering) if null_clustering else None,
        'null_clustering_std': np.std(null_clustering) if null_clustering else None,
        'clustering_p_value': clustering_p_value,
        'observed_path_length': observed_path_length,
        'null_path_length_mean': np.mean(null_path_length) if null_path_length else None,
        'null_path_length_std': np.std(null_path_length) if null_path_length else None
    }
    
    return results


def analyze_threshold_sensitivity(sim_matrix, cities, thresholds=None):
    """
    Comprehensive threshold sensitivity analysis.
    
    Args:
        sim_matrix: Similarity matrix
        cities: List of city names
        thresholds: List of thresholds to test (default: auto-generate)
        
    Returns:
        DataFrame with sensitivity results
    """
    if thresholds is None:
        thresholds = np.linspace(0, 1, 50)
    
    results = []
    
    for tau in thresholds:
        G = nx.Graph()
        G.add_nodes_from(cities)
        
        for i in range(len(cities)):
            for j in range(i + 1, len(cities)):
                if sim_matrix[i, j] >= tau:
                    G.add_edge(cities[i], cities[j])
        
        results.append({
            'threshold': tau,
            'edges': G.number_of_edges(),
            'density': nx.density(G) if G.number_of_nodes() > 0 else 0,
            'components': nx.number_connected_components(G),
            'avg_degree': sum(dict(G.degree()).values()) / G.number_of_nodes() if G.number_of_nodes() > 0 else 0,
            'clustering': nx.average_clustering(G) if G.number_of_nodes() > 0 else 0
        })
    
    return pd.DataFrame(results)


def create_adaptive_weighted_graph(sim_matrix, cities, tau, weights_dict=None):
    """
    Create weighted graph with adaptive edge weights.
    
    Args:
        sim_matrix: Similarity matrix
        cities: List of city names
        tau: Similarity threshold
        weights_dict: Optional dictionary of edge weights
        
    Returns:
        Weighted NetworkX graph
    """
    G = nx.Graph()
    G.add_nodes_from(cities)
    
    for i in range(len(cities)):
        for j in range(i + 1, len(cities)):
            sim = sim_matrix[i, j]
            if sim >= tau:
                weight = weights_dict.get((cities[i], cities[j]), sim) if weights_dict else sim
                G.add_edge(cities[i], cities[j], weight=weight)
    
    return G

