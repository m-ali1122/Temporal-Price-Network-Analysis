import streamlit as st
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from scipy.stats import entropy
from scipy.spatial import ConvexHull
from typing import Dict, Any


def hex_to_rgba(hex_color: str, alpha: float = 1.0) -> str:
    """
    Convert hex color to rgba string.
    
    Args:
        hex_color: Hex color string (e.g., '#58a6ff')
        alpha: Alpha value (0.0 to 1.0)
        
    Returns:
        rgba color string (e.g., 'rgba(88, 166, 255, 0.5)')
    """
    hex_color = hex_color.lstrip('#')
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return f'rgba({r}, {g}, {b}, {alpha})'

# Typography System
TYPOGRAPHY = {
    'font_primary': "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
    'font_mono': "'JetBrains Mono', 'Fira Code', Consolas, monospace",
    'font_display': "'Sora', 'Inter', sans-serif",
    'text_xs': '0.75rem',    # 12px
    'text_sm': '0.875rem',   # 14px
    'text_base': '1rem',     # 16px
    'text_lg': '1.125rem',   # 18px
    'text_xl': '1.25rem',    # 20px
    'text_2xl': '1.5rem',    # 24px
    'text_3xl': '1.875rem',  # 30px
    'text_4xl': '2.25rem',   # 36px
    'weight_light': 300,
    'weight_normal': 400,
    'weight_medium': 500,
    'weight_semibold': 600,
    'weight_bold': 700,
    'weight_extrabold': 800,
}

# Spacing System
SPACING = {
    'xs': '0.25rem',   # 4px
    'sm': '0.5rem',    # 8px
    'md': '1rem',      # 16px
    'lg': '1.5rem',    # 24px
    'xl': '2rem',      # 32px
    '2xl': '3rem',     # 48px
    '3xl': '4rem',     # 64px
}

# Border Radius System
RADIUS = {
    'sm': '0.25rem',   # 4px
    'md': '0.5rem',    # 8px
    'lg': '0.75rem',   # 12px
    'xl': '1rem',      # 16px
    '2xl': '1.5rem',   # 24px
    'full': '9999px',
}


def get_theme_colors(theme=None) -> Dict[str, Any]:
    """
    Get comprehensive vibrant, lively color palette.
    
    Returns:
        Dictionary containing all theme colors, gradients, and shadows
    """
    # Vibrant, Lively Theme - Energetic and Modern
    return {
        # Backgrounds - Deep but vibrant base
        'bg_primary': '#0f172a',      # Deep slate with blue undertone
        'bg_secondary': '#1e293b',     # Lighter slate
        'bg_tertiary': '#334155',      # Even lighter
        'bg_hover': '#475569',         # Hover state
        'bg_main': '#0f172a',          # Main background
        'bg_surface': '#1e293b',       # Surface/card background
        
        # Borders & Dividers - Vibrant accents
        'border_subtle': '#475569',
        'border_strong': '#64748b',
        'border_accent': '#3b82f6',    # Bright blue accent
        'border': '#475569',
        
        # Text - High contrast, vibrant
        'text_primary': '#f1f5f9',      # Almost white
        'text_secondary': '#cbd5e1',   # Light gray
        'text_muted': '#94a3b8',       # Medium gray
        'text_disabled': '#64748b',    # Muted gray
        
        # Accents - Ultra vibrant, energetic colors
        'accent_primary': '#3b82f6',    # Bright Blue
        'accent_secondary': '#8b5cf6',  # Vibrant Purple
        'accent_success': '#10b981',    # Emerald Green
        'accent_warning': '#f59e0b',   # Amber
        'accent_danger': '#ef4444',    # Red
        'accent_info': '#06b6d4',      # Cyan
        'accent_blue': '#3b82f6',      # Bright Blue
        'accent_green': '#10b981',     # Emerald
        'accent_yellow': '#fbbf24',    # Golden Yellow
        'accent_red': '#ef4444',       # Red
        'accent_pink': '#ec4899',       # Pink
        'accent_orange': '#f97316',     # Orange
        
        # Gradients - Lively, energetic gradients
        'gradient_primary': 'linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%)',
        'gradient_success': 'linear-gradient(135deg, #10b981 0%, #059669 100%)',
        'gradient_danger': 'linear-gradient(135deg, #ef4444 0%, #dc2626 100%)',
        'gradient_glow': 'radial-gradient(circle at 50% 0%, rgba(59, 130, 246, 0.25), transparent 70%)',
        'gradient_vibrant': 'linear-gradient(135deg, #3b82f6 0%, #8b5cf6 50%, #ec4899 100%)',
        
        # Shadows - Colored, vibrant shadows
        'shadow_sm': '0 2px 8px rgba(59, 130, 246, 0.2)',
        'shadow_md': '0 4px 16px rgba(59, 130, 246, 0.3)',
        'shadow_lg': '0 8px 32px rgba(59, 130, 246, 0.4)',
        'shadow_glow': '0 0 24px rgba(59, 130, 246, 0.5)',
        'shadow_success': '0 4px 16px rgba(16, 185, 129, 0.3)',
        'shadow_warning': '0 4px 16px rgba(245, 158, 11, 0.3)',
        
        # Plotly - Vibrant dark theme
        'plotly_template': 'plotly_dark',
        'paper_bg': 'rgba(0,0,0,0)',
        'plot_bg': 'rgba(0,0,0,0)',
    }


def apply_custom_css(theme=None):
    """
    Apply vibrant, lively theme CSS with new design system.
    """
    # Load fonts including Sora for display
    st.markdown(
        '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&family=Sora:wght@400;500;600;700;800&display=swap" rel="stylesheet">',
        unsafe_allow_html=True
    )
    
    # Get theme colors (vibrant, lively theme)
    colors = get_theme_colors()
    
    # Extract commonly used colors
    bg_main = colors['bg_main']
    bg_surface = colors['bg_surface']
    bg_sidebar = colors['bg_primary']
    bg_hover = colors['bg_hover']
    border_color = colors['border']
    text_primary = colors['text_primary']
    text_secondary = colors['text_secondary']
    text_muted = colors['text_muted']
    accent_blue = colors['accent_blue']
    accent_green = colors['accent_green']
    accent_yellow = colors['accent_yellow']
    accent_red = colors['accent_red']
    
    # Use spacing and radius constants
    spacing_sm = SPACING['sm']
    spacing_md = SPACING['md']
    spacing_lg = SPACING['lg']
    radius_md = RADIUS['md']
    radius_lg = RADIUS['lg']
    
    # Typography sizes
    text_sm = TYPOGRAPHY['text_sm']
    text_base = TYPOGRAPHY['text_base']
    text_lg = TYPOGRAPHY['text_lg']
    text_2xl = TYPOGRAPHY['text_2xl']
    text_3xl = TYPOGRAPHY['text_3xl']
    
    # Font weights
    weight_medium = TYPOGRAPHY['weight_medium']
    weight_semibold = TYPOGRAPHY['weight_semibold']
    weight_bold = TYPOGRAPHY['weight_bold']
    
    # Font families
    font_primary = TYPOGRAPHY['font_primary']
    font_mono = TYPOGRAPHY['font_mono']
    font_display = TYPOGRAPHY['font_display']
    
    # Shadows from theme
    shadow_sm = colors['shadow_sm']
    shadow_md = colors['shadow_md']
    
    css = f"""<style>
.stApp > header {{ visibility: hidden; height: 0; }}
.stApp {{ margin-top: 0px; padding-top: 0px; }}
.block-container {{ padding-top: 2rem !important; padding-bottom: 0rem; padding-left: {spacing_lg}; padding-right: {spacing_lg}; }}
.main .block-container {{ padding-top: 2rem !important; }}
.main {{ background: {bg_main} !important; color: {text_secondary}; }}
section[data-testid="stSidebar"] {{ background: {bg_sidebar} !important; border-right: 1px solid {border_color} !important; }}
section[data-testid="stSidebar"] > div {{ padding-top: {spacing_md}; }}
body, .main, .stApp {{ font-family: {font_primary} !important; }}
h1, h2, h3, h4, h5, h6 {{ color: {text_primary} !important; font-family: {font_display} !important; text-transform: uppercase; letter-spacing: 1px; font-weight: {weight_semibold}; }}
h1 {{ font-size: {text_3xl}; margin-top: {spacing_lg}; margin-bottom: {spacing_md}; }}
h2 {{ font-size: {text_2xl}; margin-top: {spacing_lg}; margin-bottom: {spacing_md}; }}
h3 {{ font-size: {text_lg}; margin-top: {spacing_md}; margin-bottom: {spacing_sm}; }}
.streamlit-expanderHeader h1, .streamlit-expanderHeader h2, .streamlit-expanderHeader h3, .streamlit-expanderHeader h4, .streamlit-expanderHeader h5, .streamlit-expanderHeader h6 {{ text-transform: none !important; letter-spacing: normal !important; font-weight: {weight_medium} !important; font-size: {text_sm} !important; font-family: {font_primary} !important; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 0px; background-color: transparent; border-bottom: 1px solid {border_color} !important; padding-bottom: 0; margin-bottom: {spacing_lg}; }}
.stTabs [data-baseweb="tab"] {{ background: transparent !important; color: {text_muted} !important; border-radius: 0 !important; padding: {spacing_sm} {spacing_md} !important; font-weight: {weight_medium}; font-size: {text_sm}; border: none !important; border-bottom: 2px solid transparent !important; margin-right: {spacing_sm}; }}
.stTabs [data-baseweb="tab"]:hover {{ color: {text_secondary} !important; background: {bg_hover} !important; }}
.stTabs [aria-selected="true"] {{ color: {accent_blue} !important; border-bottom: 2px solid {accent_blue} !important; background: transparent !important; }}
p, span, div, label {{ color: {text_secondary} !important; }}
.stSelectbox label, .stSlider label, .stRadio label {{ color: {text_secondary} !important; font-size: {text_sm}; font-weight: {weight_medium}; }}
.stSelectbox > div > div {{ background: {bg_surface}; border: 1px solid {border_color}; color: {text_secondary}; border-radius: {radius_md}; box-shadow: {shadow_sm}; }}
.stSelectbox > div > div:hover {{ border-color: {accent_blue} !important; box-shadow: {shadow_md}; }}
.stSlider {{ color: {text_secondary}; }}
.stSlider > div > div {{ background: {bg_surface}; }}
.stInfo {{ background: {bg_surface} !important; border: 1px solid {border_color} !important; color: {text_secondary} !important; border-radius: {radius_md}; padding: {spacing_sm} {spacing_md}; box-shadow: {shadow_sm}; }}
.stSuccess {{ background: {bg_surface} !important; border: 1px solid {accent_green} !important; color: {text_secondary} !important; border-radius: {radius_md}; padding: {spacing_sm} {spacing_md}; box-shadow: {shadow_sm}; }}
.stWarning {{ background: {bg_surface} !important; border: 1px solid {accent_yellow} !important; color: {text_secondary} !important; border-radius: {radius_md}; padding: {spacing_sm} {spacing_md}; box-shadow: {shadow_sm}; }}
.stError {{ background: {bg_surface} !important; border: 1px solid {accent_red} !important; color: {text_secondary} !important; border-radius: {radius_md}; padding: {spacing_sm} {spacing_md}; box-shadow: {shadow_sm}; }}
.stDataFrame {{ background: {bg_surface} !important; border: 1px solid {border_color} !important; border-radius: {radius_md}; box-shadow: {shadow_sm}; }}
[data-testid="stExpander"] {{ background: {bg_surface} !important; border: 1px solid {border_color} !important; border-radius: {radius_md} !important; margin-bottom: {spacing_sm}; box-shadow: {shadow_sm}; }}
.streamlit-expanderHeader {{ background: {bg_surface} !important; border: none !important; border-radius: {radius_md} !important; padding: {spacing_sm} {spacing_md} !important; }}
.streamlit-expanderHeader:hover {{ background: {bg_hover} !important; }}
.streamlit-expanderHeader > div:first-child {{ color: {text_secondary} !important; font-family: {font_primary} !important; text-transform: none !important; letter-spacing: normal !important; font-weight: {weight_medium} !important; font-size: {text_sm} !important; }}
.streamlit-expanderHeader p {{ color: {text_secondary} !important; font-family: {font_primary} !important; text-transform: none !important; letter-spacing: normal !important; font-weight: {weight_medium} !important; margin: 0 !important; font-size: {text_sm} !important; }}
.streamlit-expanderHeader svg {{ fill: {text_secondary} !important; stroke: {text_secondary} !important; width: 16px; height: 16px; }}
.streamlit-expanderHeader button {{ background: transparent !important; border: none !important; color: {text_secondary} !important; }}
.streamlit-expanderContent {{ background: {bg_main} !important; padding: {spacing_md} !important; }}
.stButton > button {{ background: {bg_surface} !important; border: 1px solid {border_color} !important; color: {text_secondary} !important; border-radius: {radius_md} !important; font-weight: {weight_medium}; font-size: {text_sm}; padding: {spacing_sm} {spacing_md}; box-shadow: {shadow_sm}; transition: all 0.2s ease; }}
.stButton > button:hover {{ background: {bg_hover} !important; border-color: {accent_blue} !important; color: {accent_blue} !important; box-shadow: {shadow_md}; }}
.stRadio > div {{ background: {bg_surface}; border: 1px solid {border_color}; border-radius: {radius_md}; padding: {spacing_sm}; box-shadow: {shadow_sm}; }}
.stRadio label {{ font-size: {text_sm}; }}
div[data-baseweb="radio"] input[type="radio"]:checked + label {{ color: {accent_blue} !important; }}
div[data-baseweb="radio"] input[type="radio"]:checked ~ div {{ background-color: {accent_blue} !important; border-color: {accent_blue} !important; }}
div[data-baseweb="radio"] input[type="radio"] ~ div {{ border-color: {border_color} !important; }}
div[data-baseweb="radio"] input[type="radio"]:checked ~ div:after {{ background-color: {accent_blue} !important; }}
div[data-baseweb="radio"] input[type="radio"]:checked ~ div:before {{ background-color: {accent_blue} !important; }}
.property-box {{ background: {bg_surface} !important; border: 1px solid {border_color} !important; color: {text_secondary} !important; padding: {spacing_md}; border-radius: {radius_md}; margin: {spacing_sm} 0; box-shadow: {shadow_sm}; }}
.property-box strong {{ color: {accent_blue} !important; }}
.property-box small {{ color: {text_muted} !important; }}
.stMetric {{ background: {bg_surface} !important; border: 1px solid {border_color} !important; border-radius: {radius_md}; padding: {spacing_md}; box-shadow: {shadow_sm}; }}
</style>"""
    st.markdown(css, unsafe_allow_html=True)


def render_title(selected_year=None, theme=None):
    """Render vibrant header with Discrete Project title, authors, and fiscal year badge."""
    fiscal_year = selected_year if selected_year else "2024"
    colors = get_theme_colors()
    
    bg_badge = colors['bg_surface']
    border_color = colors['border_accent']
    text_color = colors['text_primary']
    accent_color = colors['accent_blue']
    text_secondary = colors['text_secondary']
    
    st.markdown(f"""
        <div style='padding: 40px 0 30px 0; 
                    border-bottom: 1px solid {border_color};
                    margin-bottom: 24px;
                    margin-top: 0;
                    text-align: center;
                    width: 100%;'>
            <div style='position: relative; 
                        display: flex; 
                        flex-direction: column; 
                        align-items: center; 
                        justify-content: center;
                        gap: 12px;
                        width: 100%;
                        max-width: 100%;'>
                <h1 style='font-family: "Sora", "Inter", sans-serif; 
                           font-size: 42px; 
                           font-weight: 800; 
                           color: {accent_color}; 
                           letter-spacing: 3px;
                           margin: 0;
                           padding: 0;
                           text-transform: uppercase;
                           background: linear-gradient(135deg, {accent_color} 0%, {colors['accent_secondary']} 100%);
                           -webkit-background-clip: text;
                           -webkit-text-fill-color: transparent;
                           background-clip: text;
                           text-align: center;
                           line-height: 1.2;
                           width: 100%;'>
                    Discrete Project
                </h1>
                <div style='font-family: "Inter", sans-serif; 
                           font-size: 15px; 
                           font-weight: 500; 
                           color: {text_secondary}; 
                           letter-spacing: 1px;
                           margin: 0;
                           padding: 0;
                           text-align: center;
                           opacity: 0.9;
                           width: 100%;'>
                    By Raja Muhammad Ali | Muhammad Abdullah | Ahmad Haroon
                </div>
                <div style='position: absolute;
                            top: 0;
                            right: 0;
                            background: {bg_badge}; 
                            border: 1px solid {border_color}; 
                            padding: 6px 12px; 
                            border-radius: 6px;
                            font-family: "JetBrains Mono", monospace;
                            font-size: 12px;
                            color: {accent_color};
                            margin-top: 0;
                            z-index: 10;'>
                    FY {fiscal_year}
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)


def render_kpi_card(label, value, delta=None, accent_color=None, theme=None):
    """Render a vibrant KPI card."""
    colors = get_theme_colors()
    if accent_color is None:
        accent_color = colors['accent_blue']
    
    bg_color = colors['bg_surface']
    border_color = colors['border']
    text_primary = colors['text_primary']
    text_muted = colors['text_muted']
    
    delta_html = f'<div style="color: {text_muted}; font-size: 11px; margin-top: 4px; font-family: \'Inter\', sans-serif;">{delta}</div>' if delta else ''
    
    st.markdown(f"""
        <div style='background: {bg_color};
                    border: 1px solid {border_color};
                    border-radius: 6px;
                    padding: 16px;
                    flex: 1;
                    min-width: 0;'>
            <div style='color: {text_muted}; 
                        font-size: 11px; 
                        text-transform: uppercase;
                        letter-spacing: 0.5px;
                        margin-bottom: 8px;
                        font-family: "Inter", sans-serif;
                        font-weight: 500;'>
                {label}
            </div>
            <div style='color: {text_primary}; 
                        font-size: 24px; 
                        font-weight: 600;
                        font-family: "JetBrains Mono", monospace;
                        margin: 4px 0;
                        border-left: 3px solid {accent_color};
                        padding-left: 12px;'>
                {value}
            </div>
            {delta_html}
        </div>
    """, unsafe_allow_html=True)


def render_network_visualization(G, deg, edge_weights, selected_cat, period_label, relation_props, theme=None):
    """Render the network visualization tab."""
    colors_palette = get_theme_colors()
    
    st.markdown("## NETWORK VISUALIZATION")

    col1, col2 = st.columns([3, 1])

    with col1:
        st.markdown(f"### {selected_cat.upper()} NETWORK ({period_label})")

        col_layout, col_edge = st.columns(2)
        with col_layout:
            layout_choice = st.radio("Graph Layout:", ["Spring", "Kamada-Kawai", "Circular", "Shell"], horizontal=True)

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
        fig.patch.set_facecolor(colors_palette['bg_main'])
        ax.set_facecolor(colors_palette['bg_main'])

        node_sizes = [300 + 3500 * (deg[n] ** 2) for n in G.nodes()]
        node_colors = [deg[n] for n in G.nodes()]

        if show_weights and edge_weights:
            edge_widths = [edge_weights.get((u, v), edge_weights.get((v, u), 0.5)) * 3 for u, v in G.edges()]
            nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.6, edge_color=colors_palette['accent_blue'], ax=ax)
        else:
            nx.draw_networkx_edges(G, pos, alpha=0.4, edge_color=colors_palette['accent_blue'], ax=ax)

        nodes = nx.draw_networkx_nodes(
            G, pos,
            node_size=node_sizes,
            node_color=node_colors,
            cmap=plt.cm.plasma,
            edgecolors=colors_palette['accent_blue'],
            linewidths=2,
            ax=ax,
            vmin=0,
            vmax=1
        )

        nx.draw_networkx_labels(G, pos, font_size=9, font_weight='bold', font_color=colors_palette['text_secondary'], ax=ax)

        cbar = plt.colorbar(nodes, ax=ax, label='Degree Centrality', shrink=0.8, pad=0.02)
        cbar.ax.tick_params(labelsize=9, colors=colors_palette['text_secondary'])
        cbar.ax.yaxis.label.set_color(colors_palette['text_secondary'])
        cbar.outline.set_edgecolor(colors_palette['border'])

        ax.set_title(f"City Similarity Network - {selected_cat} ({period_label})",
                     fontsize=14, fontweight=600, pad=20, color=colors_palette['accent_blue'])
        ax.axis('off')

        plt.tight_layout()
        st.pyplot(fig, facecolor=colors_palette['bg_main'])

        if show_weights:
            st.caption("Edge thickness represents similarity strength")

    with col2:
        st.markdown("### NETWORK STATS")

        render_kpi_card("Cities", str(G.number_of_nodes()), accent_color=colors_palette['accent_blue'], theme=theme)
        st.markdown("<br>", unsafe_allow_html=True)
        render_kpi_card("Connections", str(G.number_of_edges()), accent_color=colors_palette['accent_blue'], theme=theme)
        st.markdown("<br>", unsafe_allow_html=True)
        render_kpi_card("Density", f"{nx.density(G):.3f}", accent_color=colors_palette['accent_blue'], theme=theme)
        st.markdown("<br>", unsafe_allow_html=True)
        render_kpi_card("Avg Degree",
                  f"{sum(dict(G.degree()).values()) / G.number_of_nodes():.2f}" if G.number_of_nodes() > 0 else "0",
                  accent_color=colors_palette['accent_blue'], theme=theme)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**TOP 3 HUB CITIES:**")

        top_3 = sorted(deg.items(), key=lambda x: x[1], reverse=True)[:3]
        for i, (city, score) in enumerate(top_3, 1):
            st.markdown(f"{i}. **{city}** ({score:.3f})")

        st.markdown("---")
        st.markdown("**CONNECTION INFO:**")

        if G.number_of_edges() > 0:
            weights_list = list(edge_weights.values())
            st.write(f"Min: {min(weights_list):.3f}")
            st.write(f"Max: {max(weights_list):.3f}")
            st.write(f"Avg: {np.mean(weights_list):.3f}")

        st.markdown("---")
        st.markdown("**PROPERTIES:**")
        reflexive_result, _ = relation_props['reflexive']
        symmetric_result, _ = relation_props['symmetric']
        transitive_result, _ = relation_props['transitive']
        st.write(f"Reflexive: {reflexive_result}")
        st.write(f"Symmetric: {symmetric_result}")
        st.write(f"Transitive: {transitive_result}")


def render_centrality_weighting(cent_norm, theme=None):
    """Render the centrality weighting analysis tab."""
    colors_palette = get_theme_colors()
    
    st.markdown("## CENTRALITY WEIGHTING ANALYSIS")

    scheme = st.radio("Select Weighting Method:", ["Equal Weighting", "Entropy-Based", "Correlation-Based", "Interactive"], horizontal=True)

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
            st.info(f"**Entropy Weights:**\n\n" + "\n".join([f"- {k}: {v:.3f}" for k, v in weights.items()]))
        with col_info2:
            st.markdown("**About Entropy Weighting:**")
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
            st.info(f"**Correlation Weights:**\n\n" + "\n".join([f"- {k}: {v:.3f}" for k, v in weights.items()]))
        with col_info2:
            st.markdown("**About Correlation Weighting:**")
            st.write("Less correlated metrics get higher weights")

            fig_corr = px.imshow(
                corr,
                labels=dict(color="Correlation"),
                color_continuous_scale="Magma",
                title="Centrality Correlation Matrix"
            )
            fig_corr.update_layout(
                height=300,
                template=colors_palette['plotly_template'],
                paper_bgcolor=colors_palette['paper_bg'],
                plot_bgcolor=colors_palette['plot_bg'],
                font=dict(color=colors_palette['text_secondary'], family='Inter'),
                title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=14),
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=False)
            )
            st.plotly_chart(fig_corr, width='stretch')

    elif scheme == "Interactive":
        st.markdown("### ADJUST WEIGHTS MANUALLY")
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
        st.info("**Equal Weights:** All metrics weighted at 0.25")

    cent_norm['Final_Score'] = (
            cent_norm['Degree'] * weights['Degree'] +
            cent_norm['Closeness'] * weights['Closeness'] +
            cent_norm['Betweenness'] * weights['Betweenness'] +
            cent_norm['Eigenvector'] * weights['Eigenvector']
    )

    st.markdown("---")
    st.markdown("### CITY INFLUENCE RANKINGS")

    sorted_df = cent_norm.sort_values(by='Final_Score', ascending=False)
    plot_df = sorted_df.reset_index().rename(columns={'index': 'City'})

    fig_bar = px.bar(
        plot_df,
        x='City',
        y='Final_Score',
        color='Final_Score',
        color_continuous_scale='Magma',
        title=f"City Rankings using {scheme}",
        labels={'Final_Score': 'Influence Score', 'City': 'City'}
    )

    fig_bar.update_layout(
        height=500,
        xaxis_tickangle=-45,
        showlegend=False,
        hovermode='x unified',
        template=colors_palette['plotly_template'],
        paper_bgcolor=colors_palette['paper_bg'],
        plot_bgcolor=colors_palette['plot_bg'],
        font=dict(color=colors_palette['text_secondary'], family='Inter'),
        title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=14),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=False)
    )

    st.plotly_chart(fig_bar, width='stretch')

    st.markdown("### TOP 10 CITIES - DETAILED SCORES")

    top_10 = sorted_df.head(10).copy()
    top_10['Rank'] = range(1, len(top_10) + 1)
    top_10 = top_10[['Rank', 'Degree', 'Closeness', 'Betweenness', 'Eigenvector', 'Final_Score']]

    styled_df = top_10.style.background_gradient(
        subset=['Final_Score'],
        cmap='viridis'
    ).format({
        'Degree': '{:.3f}',
        'Closeness': '{:.3f}',
        'Betweenness': '{:.3f}',
        'Eigenvector': '{:.3f}',
        'Final_Score': '{:.3f}'
    })

    st.dataframe(styled_df, width='stretch')


def render_matrices(sim_matrix, adj_matrix_data, cities, tau, theme=None):
    """Render similarity and adjacency matrices tab."""
    colors_palette = get_theme_colors()
    
    st.markdown("## SIMILARITY & ADJACENCY MATRICES")

    matrix_view = st.radio("Select View:", ["Similarity Matrix", "Adjacency Matrix", "Both"], horizontal=True)

    if matrix_view in ["Similarity Matrix", "Both"]:
        st.markdown("### COSINE SIMILARITY MATRIX")

        fig_sim = px.imshow(
            sim_matrix,
            x=cities,
            y=cities,
            color_continuous_scale='Magma',
            labels=dict(color="Similarity"),
            title="City-to-City Similarity Matrix"
        )

        fig_sim.update_layout(
            height=600,
            xaxis_tickangle=-45,
            template=colors_palette['plotly_template'],
            paper_bgcolor=colors_palette['paper_bg'],
            plot_bgcolor=colors_palette['plot_bg'],
            font=dict(color=colors_palette['text_secondary'], family='Inter'),
            title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=14),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=False)
        )

        fig_sim.update_traces(
            hovertemplate='<b>%{y}</b> ↔ <b>%{x}</b><br>Similarity: %{z:.3f}<extra></extra>'
        )

        st.plotly_chart(fig_sim, width='stretch')

        col_s1, col_s2, col_s3 = st.columns(3)
        upper_tri = sim_matrix[np.triu_indices_from(sim_matrix, k=1)]
        with col_s1:
            render_kpi_card("Min Similarity", f"{upper_tri.min():.3f}", accent_color=colors_palette['accent_blue'], theme=theme)
        with col_s2:
            avg_sim = upper_tri.mean() if len(upper_tri) > 0 else 0.0
            render_kpi_card("Avg Similarity", f"{avg_sim:.3f}", accent_color=colors_palette['accent_green'], theme=theme)
        with col_s3:
            render_kpi_card("Max Similarity", f"{upper_tri.max():.3f}", accent_color=colors_palette['accent_blue'], theme=theme)

    if matrix_view in ["Adjacency Matrix", "Both"]:
        st.markdown("---")
        st.markdown("### BINARY ADJACENCY MATRIX")
        st.caption(f"Connections at threshold τ = {tau}")

        adj_df = pd.DataFrame(adj_matrix_data, index=cities, columns=cities, dtype=int)
        
        adj_colors = [colors_palette['bg_main'], colors_palette['accent_blue']]

        fig_adj = px.imshow(
            adj_df,
            x=cities,
            y=cities,
            color_continuous_scale=adj_colors,
            labels=dict(color="Connected"),
            title=f"Adjacency Matrix (τ ≥ {tau})"
        )

        fig_adj.update_layout(
            height=600,
            xaxis_tickangle=-45,
            template=colors_palette['plotly_template'],
            paper_bgcolor=colors_palette['paper_bg'],
            plot_bgcolor=colors_palette['plot_bg'],
            font=dict(color=colors_palette['text_secondary'], family='Inter'),
            title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=14),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=False)
        )

        fig_adj.update_traces(
            hovertemplate='<b>%{y}</b> ↔ <b>%{x}</b><br>Connected: %{z}<extra></extra>'
        )

        st.plotly_chart(fig_adj, width='stretch')


def render_radar_chart(cent_norm, theme=None):
    """Render radar chart for top 5 cities."""
    colors_palette = get_theme_colors()
    
    if len(cent_norm) > 0:
        top_5_cities = cent_norm.nlargest(5, 'Degree').index

        fig_radar = go.Figure()

        colors = ['#58a6ff', '#2ea043', '#f85149', '#d29922', '#bc8cff'] if theme == 'dark' else ['#0969da', '#1a7f37', '#cf222e', '#9a6700', '#8250df']
        for idx, city in enumerate(top_5_cities):
            fig_radar.add_trace(go.Scatterpolar(
                r=[cent_norm.loc[city, 'Degree'],
                   cent_norm.loc[city, 'Closeness'],
                   cent_norm.loc[city, 'Betweenness'],
                   cent_norm.loc[city, 'Eigenvector']],
                theta=['Degree', 'Closeness', 'Betweenness', 'Eigenvector'],
                fill='toself',
                name=city,
                line=dict(color=colors[idx % len(colors)], width=2)
            ))

        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 1], gridcolor=colors_palette['border'], linecolor=colors_palette['border']),
                angularaxis=dict(gridcolor=colors_palette['border'], linecolor=colors_palette['border'])
            ),
            showlegend=True,
            height=400,
            title="Top 5 Cities - Centrality Comparison",
            template=colors_palette['plotly_template'],
            paper_bgcolor=colors_palette['paper_bg'],
            plot_bgcolor=colors_palette['plot_bg'],
            font=dict(color=colors_palette['text_secondary'], family='Inter'),
            title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=14)
        )

        return fig_radar
    return None


def render_degree_distribution(G, theme=None):
    """Render degree distribution histogram."""
    colors_palette = get_theme_colors()
    
    if G.number_of_nodes() > 0:
        degrees = [d for n, d in G.degree()]
        fig_hist = px.histogram(
            x=degrees,
            nbins=20,
            title="Degree Distribution",
            labels={'x': 'Degree', 'y': 'Count'},
            color_discrete_sequence=[colors_palette['accent_blue']]
        )
        fig_hist.update_layout(
            height=250, 
            showlegend=False,
            template=colors_palette['plotly_template'],
            paper_bgcolor=colors_palette['paper_bg'],
            plot_bgcolor=colors_palette['plot_bg'],
            font=dict(color=colors_palette['text_secondary'], family='Inter'),
            title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=14),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=False)
        )
        return fig_hist
    return None


def render_hasse_diagram(history, tau, theme=None):
    """Render Hasse diagram for temporal subset relations."""
    colors_palette = get_theme_colors()
    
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
        fig_h.patch.set_facecolor(colors_palette['bg_main'])
        ax_h.set_facecolor(colors_palette['bg_main'])

        pos = nx.spring_layout(H, k=2, iterations=50, seed=42)

        nx.draw_networkx_nodes(H, pos, node_color=colors_palette['accent_blue'],
                               node_size=3500, edgecolors=colors_palette['accent_green'],
                               linewidths=2, ax=ax_h)
        nx.draw_networkx_edges(H, pos, edge_color=colors_palette['accent_blue'],
                               arrowsize=20, arrowstyle='-|>',
                               width=2, ax=ax_h, connectionstyle='arc3,rad=0.1')
        nx.draw_networkx_labels(H, pos, font_size=10,
                                font_weight='bold', font_color=colors_palette['text_secondary'], ax=ax_h)

        ax_h.set_title("Temporal Hasse Diagram - Subset Relations",
                      fontsize=14, fontweight=600, pad=20, color=colors_palette['accent_blue'])
        ax_h.axis('off')
        plt.tight_layout()
        return fig_h, True
    return None, False


def render_edge_counts_chart(history, theme=None):
    """Render bar chart of edge counts over time."""
    colors_palette = get_theme_colors()
    
    edge_counts = {k: len(v) for k, v in history.items()}

    fig_counts = px.bar(
        x=list(edge_counts.keys()),
        y=list(edge_counts.values()),
        labels={'x': 'Period', 'y': 'Number of Connections'},
        title='Network Connections Over Time',
        color=list(edge_counts.values()),
        color_continuous_scale='Magma'
    )
    fig_counts.update_layout(
        xaxis_tickangle=-45,
        template=colors_palette['plotly_template'],
        paper_bgcolor=colors_palette['paper_bg'],
        plot_bgcolor=colors_palette['plot_bg'],
        font=dict(color=colors_palette['text_secondary'], family='Inter'),
        title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=14),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=False)
    )
    return fig_counts


def render_comparison_chart(comp_df, theme=None):
    """Render comparison chart for period comparison."""
    colors_palette = get_theme_colors()
    
    fig_comp = go.Figure()

    metrics_to_plot = ['Connections', 'Density', 'Avg Clustering']
    colors = [colors_palette['accent_blue'], colors_palette['accent_green'], colors_palette['accent_red']]
    for idx, metric in enumerate(metrics_to_plot):
        fig_comp.add_trace(go.Scatter(
            x=comp_df['Period'],
            y=comp_df[metric],
            mode='lines+markers',
            name=metric,
            line=dict(width=2, color=colors[idx]),
            marker=dict(size=8, color=colors[idx])
        ))

    fig_comp.update_layout(
        title="Network Evolution Over Time",
        xaxis_title="Period",
        yaxis_title="Value",
        height=450,
        hovermode='x unified',
        template=colors_palette['plotly_template'],
        paper_bgcolor=colors_palette['paper_bg'],
        plot_bgcolor=colors_palette['plot_bg'],
        font=dict(color=colors_palette['text_secondary'], family='Inter'),
        title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=14),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=False)
    )

    return fig_comp


def render_threshold_analysis(sim_matrix, cities, tau, G, theme=None):
    """Render threshold sensitivity analysis."""
    colors_palette = get_theme_colors()
    
    st.markdown("## THRESHOLD SENSITIVITY ANALYSIS")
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

        st.markdown("### THRESHOLD IMPACT SUMMARY")
        st.dataframe(
            results_df.style.background_gradient(subset=['Edges', 'Density'], cmap='viridis'),
            width='stretch'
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
            fig_edges.update_traces(line_color=colors_palette['accent_blue'], line_width=2)
            fig_edges.update_layout(
                template=colors_palette['plotly_template'],
                paper_bgcolor=colors_palette['paper_bg'],
                plot_bgcolor=colors_palette['plot_bg'],
                font=dict(color=colors_palette['text_secondary'], family='Inter'),
                title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=14),
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=False)
            )
            st.plotly_chart(fig_edges, width='stretch')

        with col_v2:
            fig_density = px.line(
                results_df,
                x='Threshold (τ)',
                y='Density',
                markers=True,
                title='Network Density vs Threshold',
                labels={'Density': 'Network Density'}
            )
            fig_density.update_traces(line_color=colors_palette['accent_green'], line_width=2)
            fig_density.update_layout(
                template=colors_palette['plotly_template'],
                paper_bgcolor=colors_palette['paper_bg'],
                plot_bgcolor=colors_palette['plot_bg'],
                font=dict(color=colors_palette['text_secondary'], family='Inter'),
                title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=14),
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=False)
            )
            st.plotly_chart(fig_density, width='stretch')

        st.markdown("### MULTI-METRIC COMPARISON")

        fig_multi = go.Figure()

        colors_multi = [colors_palette['accent_blue'], colors_palette['accent_green'], colors_palette['accent_red']]
        for idx, col in enumerate(['Edges', 'Density', 'Avg Degree']):
            if results_df[col].max() > 0:
                normalized = results_df[col] / results_df[col].max()
                fig_multi.add_trace(go.Scatter(
                    x=results_df['Threshold (τ)'],
                    y=normalized,
                    mode='lines+markers',
                    name=col,
                    line=dict(width=2, color=colors_multi[idx]),
                    marker=dict(size=6, color=colors_multi[idx])
                ))

        fig_multi.update_layout(
            title="Normalized Metrics Comparison",
            xaxis_title="Threshold (τ)",
            yaxis_title="Normalized Value (0-1)",
            height=400,
            hovermode='x unified',
            template=colors_palette['plotly_template'],
            paper_bgcolor=colors_palette['paper_bg'],
            plot_bgcolor=colors_palette['plot_bg'],
            font=dict(color=colors_palette['text_secondary'], family='Inter'),
            title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=14),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=False)
        )

        st.plotly_chart(fig_multi, width='stretch')

        st.markdown("### INSIGHTS")
        st.write(f"""
        - **Current threshold (τ = {tau})** produces a network with **{G.number_of_edges()} edges**
        - Lower thresholds create **denser networks** with more connections
        - Higher thresholds create **sparse networks** focusing on strong similarities
        - Consider the trade-off between network connectivity and relationship strength
        """)
    else:
        st.warning("Please select at least one threshold to analyze")


def render_footer(theme=None):
    """Render the footer."""
    colors_palette = get_theme_colors()
    
    st.markdown("---")
    st.markdown(f"""
        <div style='background: {colors_palette['bg_surface']};
                    border: 1px solid {colors_palette['border']};
                    padding: 20px; 
                    border-radius: 6px; 
                    text-align: center; 
                    color: {colors_palette['text_secondary']}; 
                    margin-top: 40px;'>
            <h3 style='margin: 0; color: {colors_palette['accent_blue']}; font-family: "Inter", sans-serif; font-size: 14px; letter-spacing: 1px;'>CPI NETWORK ANALYSIS DASHBOARD</h3>
            <p style='margin: 5px 0; font-size: 12px; color: {colors_palette['text_muted']};'>Data Source: Pakistan Bureau of Statistics</p>
            <p style='margin: 15px 0 0 0; font-size: 11px; color: {colors_palette['text_muted']};'>
                Design and developed by: Muhammad Abdullah | Syed Ahmed Haroon Tahir | Raja Ali
            </p>
        </div>
    """, unsafe_allow_html=True)


def render_3d_network(G, cities, centrality_measure, selected_cat, period_label, theme=None):
    """Render 3D interactive network visualization."""
    colors_palette = get_theme_colors()
    
    if G.number_of_nodes() == 0:
        st.warning("No nodes to display in 3D network.")
        return
    
    st.markdown("## 3D INTERACTIVE NETWORK")
    st.info("Rotate, zoom, and pan to explore the network in 3D space")
    
    # Get 3D layout
    try:
        pos_3d = nx.spring_layout(G, dim=3, seed=42, k=1.5)
    except Exception:
        pos_3d = {}
        for i, city in enumerate(cities):
            angle = 2 * np.pi * i / len(cities)
            pos_3d[city] = (np.cos(angle), np.sin(angle), i * 0.1)
    
    # Extract coordinates
    x_nodes = [pos_3d.get(city, (0, 0, 0))[0] for city in cities if city in G.nodes()]
    y_nodes = [pos_3d.get(city, (0, 0, 0))[1] for city in cities if city in G.nodes()]
    z_nodes = [pos_3d.get(city, (0, 0, 0))[2] for city in cities if city in G.nodes()]
    node_cities = [city for city in cities if city in G.nodes()]
    
    # Node sizes based on centrality
    node_sizes = [centrality_measure.get(city, 0) * 30 + 5 for city in node_cities]
    node_colors = [centrality_measure.get(city, 0) for city in node_cities]
    
    # Edge color with theme
    edge_color = f"rgba({88 if theme == 'dark' else 9}, {166 if theme == 'dark' else 105}, {255 if theme == 'dark' else 218}, 0.3)"
    node_border = colors_palette['accent_blue']
    text_color = colors_palette['text_primary']
    
    # Create nodes trace
    node_trace = go.Scatter3d(
        x=x_nodes, y=y_nodes, z=z_nodes,
        mode='markers+text',
        marker=dict(
            size=node_sizes,
            color=node_colors,
            colorscale='Plasma',  # More vibrant colorscale
            showscale=True,
            colorbar=dict(
                title=dict(text="Centrality", font=dict(color=colors_palette['text_secondary'], size=12)),
                tickfont=dict(color=colors_palette['text_secondary'], size=10),
                thickness=15,
                len=0.6
            ),
            line=dict(width=2.5, color=node_border),
            opacity=0.95
        ),
        text=node_cities,
        textposition="middle center",
        textfont=dict(size=8, color=text_color),
        hoverinfo='text',
        hovertemplate='<b>%{text}</b><br>Centrality: %{marker.color:.3f}<extra></extra>'
    )
    
    # Create edges
    edge_x, edge_y, edge_z = [], [], []
    for edge in G.edges():
        if edge[0] in pos_3d and edge[1] in pos_3d:
            x0, y0, z0 = pos_3d[edge[0]]
            x1, y1, z1 = pos_3d[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            edge_z.extend([z0, z1, None])
    
    edge_trace = go.Scatter3d(
        x=edge_x, y=edge_y, z=edge_z,
        mode='lines',
        line=dict(
            color=edge_color, 
            width=2.5,
            dash='solid'
        ),
        hoverinfo='none',
        opacity=0.6
    )
    
    # Create figure
    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        title=f"{selected_cat.upper()} - 3D Network ({period_label})",
        scene=dict(
            xaxis=dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title=''),
            yaxis=dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title=''),
            zaxis=dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title=''),
            bgcolor=colors_palette['plot_bg']
        ),
        showlegend=False,
        hovermode='closest',
        height=700,
        template=colors_palette['plotly_template'],
        paper_bgcolor=colors_palette['paper_bg'],
        plot_bgcolor=colors_palette['plot_bg'],
        font=dict(color=colors_palette['text_secondary'], family='Inter'),
        title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=16)
    )
    
    st.plotly_chart(fig, width='stretch')


def render_geographic_map(G, cities, cent_df, theme=None):
    """Render geographic map visualization with city coordinates."""
    colors_palette = get_theme_colors()
    
    try:
        from modules.city_coordinates import get_coordinates
    except ImportError:
        st.error("City coordinates module not found. Please ensure city_coordinates.py exists.")
        return
    
    if G.number_of_nodes() == 0:
        st.warning("No nodes to display on map.")
        return
    
    st.markdown("## GEOGRAPHIC VISUALIZATION")
    st.info("Network connections overlaid on Pakistan map")
    
    # Get coordinates
    lats, lons, city_names, node_sizes, node_colors = [], [], [], [], []
    for city in cities:
        if city in G.nodes():
            coords = get_coordinates(city)
            if coords:
                lats.append(coords[0])
                lons.append(coords[1])
                city_names.append(city)
                node_sizes.append(cent_df.loc[city, 'Degree'] * 20 + 5 if city in cent_df.index else 10)
                node_colors.append(cent_df.loc[city, 'Betweenness'] if city in cent_df.index else 0)
    
    if not lats:
        st.warning("No city coordinates found for the cities in the network.")
        return
    
    # Map colors based on theme
    if theme == 'dark':
        land_color = '#1a1a2e'
        ocean_color = '#0a0a1a'
        country_color = '#30363d'
        coastline_color = colors_palette['accent_blue']
        edge_color = 'rgba(88, 166, 255, 0.4)'
    else:
        land_color = '#f0f0f0'
        ocean_color = '#e0e0e0'
        country_color = '#d0d7de'
        coastline_color = colors_palette['accent_blue']
        edge_color = 'rgba(9, 105, 218, 0.4)'
    
    # Create map with nodes
    fig = go.Figure()
    
    # Add nodes
    fig.add_trace(go.Scattergeo(
        lat=lats,
        lon=lons,
        text=city_names,
        mode='markers+text',
        marker=dict(
            size=node_sizes,
            color=node_colors,
            colorscale='Plasma',  # More vibrant
            showscale=True,
            colorbar=dict(
                title=dict(text="Betweenness", font=dict(color=colors_palette['text_secondary'], size=12)),
                tickfont=dict(color=colors_palette['text_secondary'], size=10),
                thickness=15,
                len=0.6
            ),
            line=dict(width=2.5, color=colors_palette['accent_blue']),
            opacity=0.95
        ),
        textposition="top center",
        textfont=dict(size=9, color=colors_palette['text_primary']),
        hoverinfo='text',
        hovertemplate='<b>%{text}</b><br>Lat: %{lat:.2f}, Lon: %{lon:.2f}<extra></extra>'
    ))
    
    # Add edges (connections)
    for edge in G.edges():
        city1, city2 = edge
        coords1 = get_coordinates(city1)
        coords2 = get_coordinates(city2)
        if coords1 and coords2:
            fig.add_trace(go.Scattergeo(
                lat=[coords1[0], coords2[0]],
                lon=[coords1[1], coords2[1]],
                mode='lines',
                line=dict(width=1, color=edge_color),
                hoverinfo='skip',
                showlegend=False
            ))
    
    fig.update_geos(
        center=dict(lat=30, lon=70),
        projection_scale=4.5,
        showland=True,
        landcolor=land_color,
        showocean=True,
        oceancolor=ocean_color,
        showlakes=True,
        lakecolor=ocean_color,
        showcountries=True,
        countrycolor=country_color,
        showcoastlines=True,
        coastlinecolor=coastline_color,
        bgcolor=colors_palette['plot_bg']
    )
    
    fig.update_layout(
        title="Network Geographic Distribution",
        height=600,
        template=colors_palette['plotly_template'],
        paper_bgcolor=colors_palette['paper_bg'],
        plot_bgcolor=colors_palette['plot_bg'],
        font=dict(color=colors_palette['text_secondary'], family='Inter'),
        title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=16)
    )
    
    st.plotly_chart(fig, width='stretch')


def render_community_detection(G, communities, cent_df, theme=None):
    """Render community detection visualization."""
    colors_palette = get_theme_colors()
    
    if not communities or G.number_of_nodes() == 0:
        st.warning("No communities detected or graph is empty.")
        return
    
    st.markdown("## COMMUNITY DETECTION")
    
    # Calculate modularity
    try:
        from modules.graph_logic import calculate_modularity
        modularity = calculate_modularity(G, communities)
    except Exception:
        modularity = 0.0
    
    col1, col2 = st.columns(2)
    with col1:
        n_communities = len(set(communities.values()))
        render_kpi_card(
            label="COMMUNITIES DETECTED",
            value=str(n_communities),
            delta=f"Modularity: {modularity:.3f}",
            accent_color=colors_palette['accent_green'],
            theme=theme
        )
    
    with col2:
        avg_comm_size = G.number_of_nodes() / n_communities if n_communities > 0 else 0
        render_kpi_card(
            label="AVG COMMUNITY SIZE",
            value=f"{avg_comm_size:.1f}",
            delta=f"{G.number_of_nodes()} total nodes",
            accent_color=colors_palette['accent_blue'],
            theme=theme
        )
    
    # Community statistics
    try:
        from modules.graph_logic import calculate_community_metrics
        comm_metrics = calculate_community_metrics(G, communities)
        
        st.markdown("### COMMUNITY STATISTICS")
        st.dataframe(
            comm_metrics.style.background_gradient(subset=['size', 'density'], cmap='viridis'),
            width='stretch'
        )
    except Exception:
        pass
    
    # Visualize communities with colors
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor(colors_palette['bg_main'])
    ax.set_facecolor(colors_palette['bg_main'])
    
    pos = nx.spring_layout(G, seed=42, k=1)
    
    # Enhanced color map for communities - use more vibrant colors
    unique_communities = list(set(communities.values()))
    # Use a more vibrant colormap
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_communities)))
    node_colors = [colors[unique_communities.index(communities.get(node, 0))] for node in G.nodes()]
    
    # Draw network with enhanced styling
    nx.draw_networkx_nodes(
        G, pos, 
        node_color=node_colors, 
        node_size=600,  # Larger nodes
        ax=ax, 
        alpha=0.95,
        edgecolors=colors_palette['accent_blue'],
        linewidths=2.5
    )
    nx.draw_networkx_edges(
        G, pos, 
        edge_color=colors_palette['accent_blue'], 
        width=1.5, 
        ax=ax,
        alpha=0.5
    )
    nx.draw_networkx_labels(
        G, pos, 
        font_size=9, 
        font_color=colors_palette['text_primary'], 
        ax=ax, 
        font_weight='bold',
        font_family='monospace'
    )
    
    ax.set_title("Community Detection Visualization", color=colors_palette['accent_blue'], fontsize=14, fontweight=600, pad=20)
    ax.axis('off')
    plt.tight_layout()
    
    st.pyplot(fig)


# ============================================================================
# PHASE 2: ADVANCED VISUALIZATIONS
# ============================================================================

def render_animated_network(history_graphs, cities, deg_dict, selected_cat, theme=None):
    """
    Render animated network evolution over time using Plotly frames.
    
    Args:
        history_graphs: Dictionary of {period_label: NetworkX graph}
        cities: List of city names
        deg_dict: Dictionary of {period: {city: degree}}
        selected_cat: Selected category name
        theme: Theme ('dark' or 'light')
        
    Returns:
        Plotly figure with animation
    """
    colors_palette = get_theme_colors()
    
    if not history_graphs:
        st.warning("No historical graphs available for animation.")
        return None
    
    # Animation controls
    col1, col2, col3 = st.columns(3)
    with col1:
        fps = st.slider("Animation Speed (FPS)", 1, 10, 3)
    with col2:
        auto_play = st.checkbox("Auto-play", value=True)
    with col3:
        show_metrics = st.checkbox("Show Metrics Overlay", value=True)
    
    # Prepare frames
    frames = []
    periods = sorted(history_graphs.keys())
    
    # Get all unique nodes across all graphs for consistent layout
    all_nodes = set()
    for G in history_graphs.values():
        all_nodes.update(G.nodes())
    all_nodes = sorted(list(all_nodes))
    
    # Calculate consistent layout using the largest graph
    if all_nodes:
        largest_graph = max(history_graphs.values(), key=lambda g: g.number_of_nodes())
        if largest_graph.number_of_nodes() > 0:
            # Use the largest graph for layout reference
            pos = nx.spring_layout(largest_graph, seed=42, k=1.5, iterations=50)
            # Extend positions for nodes not in largest graph
            for node in all_nodes:
                if node not in pos:
                    pos[node] = (0, 0)
        else:
            pos = {node: (0, 0) for node in all_nodes}
    else:
        return None
    
    # Calculate frame duration in milliseconds
    frame_duration = max(100, int(1000 / fps))
    
    for period in periods:
        G = history_graphs[period]
        
        # Get node positions (use consistent layout)
        node_x = [pos.get(node, (0, 0))[0] for node in all_nodes]
        node_y = [pos.get(node, (0, 0))[1] for node in all_nodes]
        
        # Node sizes and colors based on degree
        deg = deg_dict.get(period, {})
        node_sizes = []
        node_colors = []
        node_texts = []
        
        for node in all_nodes:
            node_deg = deg.get(node, 0)
            # Normalize degree for sizing (avoid division by zero)
            max_deg = max(deg.values()) if deg.values() else 1
            normalized_deg = node_deg / max_deg if max_deg > 0 else 0
            node_sizes.append(300 + 1500 * (normalized_deg ** 0.5))
            node_colors.append(node_deg)
            node_texts.append(node if node in G.nodes() else '')
        
        # Edges - only show edges that exist in this period
        edge_x, edge_y = [], []
        for edge in G.edges():
            if edge[0] in pos and edge[1] in pos:
                x0, y0 = pos[edge[0]]
                x1, y1 = pos[edge[1]]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])
        
        # Create frame
        frame_data = [
            go.Scatter(
                x=edge_x, y=edge_y,
                mode='lines',
                line=dict(width=1.5, color=hex_to_rgba(colors_palette['accent_blue'], 0.4)),
                hoverinfo='none',
                showlegend=False
            ),
            go.Scatter(
                x=node_x, y=node_y,
                mode='markers+text',
                marker=dict(
                    size=node_sizes,
                    color=node_colors,
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Degree"),
                    line=dict(width=2, color=colors_palette['accent_blue']),
                    cmin=0
                ),
                text=node_texts,
                textposition="middle center",
                textfont=dict(size=9, color=colors_palette['text_primary']),
                hoverinfo='text',
                showlegend=False,
                name=period
            )
        ]
        
        # Add metrics overlay if requested
        if show_metrics:
            metrics_text = f"Period: {period}<br>"
            metrics_text += f"Nodes: {G.number_of_nodes()}<br>"
            metrics_text += f"Edges: {G.number_of_edges()}<br>"
            if deg:
                metrics_text += f"Max Degree: {max(deg.values()) if deg.values() else 0}"
            
            frame_data.append(
                go.Scatter(
                    x=[None], y=[None],
                    mode='text',
                    text=[metrics_text],
                    textposition="top right",
                    textfont=dict(size=10, color=colors_palette['text_secondary']),
                    showlegend=False,
                    hoverinfo='skip'
                )
            )
        
        frames.append(go.Frame(
            data=frame_data,
            name=str(period),
            layout=go.Layout(
                title_text=f"{selected_cat} Network - {period}",
                xaxis=dict(range=[min(node_x) - 0.1, max(node_x) + 0.1] if node_x else None, showgrid=False, zeroline=False),
                yaxis=dict(range=[min(node_y) - 0.1, max(node_y) + 0.1] if node_y else None, showgrid=False, zeroline=False)
            )
        ))
    
    # Initial frame
    if frames:
        initial_frame = frames[0]
        fig = go.Figure(
            data=initial_frame.data,
            frames=frames
        )
        
        # Set consistent axis ranges
        all_x = [pos[node][0] for node in all_nodes] if all_nodes else [0]
        all_y = [pos[node][1] for node in all_nodes] if all_nodes else [0]
        
        # Animation buttons and slider
        play_button = {
            'label': '▶ Play',
            'method': 'animate',
            'args': [None, {
                'frame': {'duration': frame_duration, 'redraw': True},
                'fromcurrent': True,
                'transition': {'duration': 200}
            }]
        }
        
        pause_button = {
            'label': '⏸ Pause',
            'method': 'animate',
            'args': [[None], {
                'frame': {'duration': 0, 'redraw': False},
                'mode': 'immediate',
                'transition': {'duration': 0}
            }]
        }
        
        buttons = [play_button, pause_button]
        
        # Auto-play if requested
        if auto_play:
            buttons.insert(0, play_button)
        
        fig.update_layout(
            updatemenus=[{
                'type': 'buttons',
                'showactive': False,
                'buttons': buttons,
                'x': 0.1,
                'y': 0,
                'xanchor': 'left',
                'yanchor': 'bottom'
            }],
            sliders=[{
                'active': 0,
                'currentvalue': {'prefix': 'Period: ', 'font': {'size': 12}},
                'steps': [
                    {
                        'args': [[str(period)], {
                            'frame': {'duration': 200, 'redraw': True},
                            'mode': 'immediate',
                            'transition': {'duration': 200}
                        }],
                        'label': str(period),
                        'method': 'animate'
                    }
                    for period in periods
                ],
                'transition': {'duration': 200},
                'x': 0.1,
                'xanchor': 'left',
                'y': 0,
                'yanchor': 'top',
                'pad': {'b': 10, 't': 50}
            }],
            template=colors_palette['plotly_template'],
            paper_bgcolor=colors_palette['paper_bg'],
            plot_bgcolor=colors_palette['plot_bg'],
            font=dict(color=colors_palette['text_secondary'], family='Inter'),
            height=700,
            xaxis=dict(
                range=[min(all_x) - 0.1, max(all_x) + 0.1] if all_x else None,
                showgrid=False,
                zeroline=False,
                showticklabels=False
            ),
            yaxis=dict(
                range=[min(all_y) - 0.1, max(all_y) + 0.1] if all_y else None,
                showgrid=False,
                zeroline=False,
                showticklabels=False
            ),
            title=dict(
                text=f"{selected_cat} Network Evolution",
                font=dict(size=16, color=colors_palette['text_primary'])
            )
        )
        
        return fig
    
    return None


def render_animated_bar_chart(history_graphs, deg_dict, selected_cat, theme=None):
    """
    Render animated bar chart showing degree centrality over time.
    
    Args:
        history_graphs: Dictionary of {period_label: NetworkX graph}
        deg_dict: Dictionary of {period: {city: degree}}
        selected_cat: Selected category name
        theme: Theme ('dark' or 'light')
        
    Returns:
        Plotly figure with animated bar chart
    """
    colors_palette = get_theme_colors()
    
    if not history_graphs:
        return None
    
    periods = sorted(history_graphs.keys())
    
    # Get all cities across all periods
    all_cities = set()
    for deg in deg_dict.values():
        all_cities.update(deg.keys())
    all_cities = sorted(list(all_cities))
    
    if not all_cities:
        return None
    
    # Prepare frames
    frames = []
    max_degree = 0
    
    for period in periods:
        deg = deg_dict.get(period, {})
        degrees = [deg.get(city, 0) for city in all_cities]
        max_degree = max(max_degree, max(degrees) if degrees else 0)
        
        # Sort cities by degree for this period
        city_degree_pairs = [(city, deg.get(city, 0)) for city in all_cities]
        city_degree_pairs.sort(key=lambda x: x[1], reverse=True)
        sorted_cities = [city for city, _ in city_degree_pairs]
        sorted_degrees = [deg for _, deg in city_degree_pairs]
        
        frame_data = [go.Bar(
            x=sorted_cities,
            y=sorted_degrees,
            marker=dict(
                color=sorted_degrees,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Degree"),
                cmin=0,
                cmax=max_degree if max_degree > 0 else 1,
                line=dict(width=1, color=colors_palette['accent_blue'])
            ),
            text=sorted_degrees,
            texttemplate='%{text:.0f}',
            textposition='outside',
            name=period
        )]
        
        frames.append(go.Frame(
            data=frame_data,
            name=str(period),
            layout=go.Layout(
                title_text=f"Degree Centrality - {period}",
                yaxis=dict(range=[0, max_degree * 1.1] if max_degree > 0 else [0, 1])
            )
        ))
    
    if not frames:
        return None
    
    # Initial frame
    initial_frame = frames[0]
    fig = go.Figure(
        data=initial_frame.data,
        frames=frames
    )
    
    frame_duration = 500  # 500ms per frame
    
    fig.update_layout(
            updatemenus=[{
                'type': 'buttons',
                'showactive': False,
                'buttons': [
                    {
                    'label': '▶ Play',
                        'method': 'animate',
                        'args': [None, {
                        'frame': {'duration': frame_duration, 'redraw': True},
                            'fromcurrent': True,
                        'transition': {'duration': 200}
                        }]
                    },
                    {
                    'label': '⏸ Pause',
                        'method': 'animate',
                        'args': [[None], {
                            'frame': {'duration': 0, 'redraw': False},
                            'mode': 'immediate',
                            'transition': {'duration': 0}
                        }]
                    }
            ],
            'x': 0.1,
            'y': 0,
            'xanchor': 'left',
            'yanchor': 'bottom'
            }],
            sliders=[{
                'active': 0,
            'currentvalue': {'prefix': 'Period: ', 'font': {'size': 12}},
                'steps': [
                    {
                    'args': [[str(period)], {
                        'frame': {'duration': 200, 'redraw': True},
                            'mode': 'immediate',
                        'transition': {'duration': 200}
                        }],
                    'label': str(period),
                        'method': 'animate'
                    }
                    for period in periods
                ],
            'transition': {'duration': 200},
            'x': 0.1,
            'xanchor': 'left',
            'y': 0,
            'yanchor': 'top',
            'pad': {'b': 10, 't': 50}
            }],
            template=colors_palette['plotly_template'],
            paper_bgcolor=colors_palette['paper_bg'],
            plot_bgcolor=colors_palette['plot_bg'],
            font=dict(color=colors_palette['text_secondary'], family='Inter'),
        height=500,
        xaxis=dict(
            title="City",
            tickangle=-45,
            showgrid=False
        ),
        yaxis=dict(
            title="Degree Centrality",
            range=[0, max_degree * 1.1] if max_degree > 0 else [0, 1],
            showgrid=True
        ),
        title=dict(
            text=f"{selected_cat} - Degree Centrality Over Time",
            font=dict(size=16, color=colors_palette['text_primary'])
        )
    )
    
    return fig


def render_animated_graph_metrics(history_graphs, deg_dict, selected_cat, theme=None):
    """
    Render animated line chart showing graph metrics over time.
    
    Args:
        history_graphs: Dictionary of {period_label: NetworkX graph}
        deg_dict: Dictionary of {period: {city: degree}}
        selected_cat: Selected category name
        theme: Theme ('dark' or 'light')
        
    Returns:
        Plotly figure with animated metrics chart
    """
    colors_palette = get_theme_colors()
    
    if not history_graphs:
        return None
    
    periods = sorted(history_graphs.keys())
    
    # Calculate metrics for each period
    metrics_data = {
        'nodes': [],
        'edges': [],
        'density': [],
        'avg_degree': [],
        'max_degree': []
    }
    
    for period in periods:
        G = history_graphs[period]
        deg = deg_dict.get(period, {})
        
        n_nodes = G.number_of_nodes()
        n_edges = G.number_of_edges()
        density = nx.density(G) if n_nodes > 1 else 0
        avg_degree = np.mean(list(deg.values())) if deg.values() else 0
        max_degree = max(deg.values()) if deg.values() else 0
        
        metrics_data['nodes'].append(n_nodes)
        metrics_data['edges'].append(n_edges)
        metrics_data['density'].append(density)
        metrics_data['avg_degree'].append(avg_degree)
        metrics_data['max_degree'].append(max_degree)
    
    # Prepare frames (cumulative data up to each period)
    frames = []
    
    for i, period in enumerate(periods):
        # Data up to current period
        periods_so_far = periods[:i+1]
        
        frame_data = [
            go.Scatter(
                x=periods_so_far,
                y=[metrics_data['nodes'][j] for j in range(len(periods_so_far))],
                mode='lines+markers',
                name='Nodes',
                line=dict(color=colors_palette['accent_blue'], width=3),
                marker=dict(size=8)
            ),
            go.Scatter(
                x=periods_so_far,
                y=[metrics_data['edges'][j] for j in range(len(periods_so_far))],
                mode='lines+markers',
                name='Edges',
                line=dict(color=colors_palette['accent_green'], width=3),
                marker=dict(size=8)
            ),
            go.Scatter(
                x=periods_so_far,
                y=[metrics_data['density'][j] * 100 for j in range(len(periods_so_far))],  # Scale for visibility
                mode='lines+markers',
                name='Density (×100)',
                line=dict(color=colors_palette['accent_yellow'], width=3),
                marker=dict(size=8)
            ),
            go.Scatter(
                x=periods_so_far,
                y=[metrics_data['avg_degree'][j] for j in range(len(periods_so_far))],
                mode='lines+markers',
                name='Avg Degree',
                line=dict(color=colors_palette['accent_red'], width=3),
                marker=dict(size=8)
            ),
            go.Scatter(
                x=periods_so_far,
                y=[metrics_data['max_degree'][j] for j in range(len(periods_so_far))],
                mode='lines+markers',
                name='Max Degree',
                line=dict(color=colors_palette['accent_secondary'], width=3),
                marker=dict(size=8)
            )
        ]
        
        frames.append(go.Frame(
            data=frame_data,
            name=str(period)
        ))
    
    if not frames:
        return None
    
    # Initial frame
    initial_frame = frames[0]
    fig = go.Figure(
        data=initial_frame.data,
        frames=frames
    )
    
    frame_duration = 500
    
    # Calculate max values for y-axis
    max_nodes = max(metrics_data['nodes']) if metrics_data['nodes'] else 1
    max_edges = max(metrics_data['edges']) if metrics_data['edges'] else 1
    max_density = max(metrics_data['density']) * 100 if metrics_data['density'] else 1
    max_avg_deg = max(metrics_data['avg_degree']) if metrics_data['avg_degree'] else 1
    max_max_deg = max(metrics_data['max_degree']) if metrics_data['max_degree'] else 1
    
    fig.update_layout(
                updatemenus=[{
                    'type': 'buttons',
                    'showactive': False,
                    'buttons': [
                        {
                    'label': '▶ Play',
                            'method': 'animate',
                            'args': [None, {
                        'frame': {'duration': frame_duration, 'redraw': True},
                                'fromcurrent': True,
                        'transition': {'duration': 200}
                    }]
                },
                {
                    'label': '⏸ Pause',
                    'method': 'animate',
                    'args': [[None], {
                        'frame': {'duration': 0, 'redraw': False},
                        'mode': 'immediate',
                        'transition': {'duration': 0}
                    }]
                }
            ],
            'x': 0.1,
            'y': 0,
            'xanchor': 'left',
            'yanchor': 'bottom'
        }],
        sliders=[{
            'active': 0,
            'currentvalue': {'prefix': 'Period: ', 'font': {'size': 12}},
            'steps': [
                {
                    'args': [[str(period)], {
                        'frame': {'duration': 200, 'redraw': True},
                        'mode': 'immediate',
                        'transition': {'duration': 200}
                    }],
                    'label': str(period),
                    'method': 'animate'
                }
                for period in periods
            ],
            'transition': {'duration': 200},
            'x': 0.1,
            'xanchor': 'left',
            'y': 0,
            'yanchor': 'top',
            'pad': {'b': 10, 't': 50}
        }],
        template=colors_palette['plotly_template'],
        paper_bgcolor=colors_palette['paper_bg'],
        plot_bgcolor=colors_palette['plot_bg'],
        font=dict(color=colors_palette['text_secondary'], family='Inter'),
        height=500,
        xaxis=dict(
            title="Time Period",
            showgrid=True
        ),
        yaxis=dict(
            title="Metric Value",
            showgrid=True
        ),
        title=dict(
            text=f"{selected_cat} - Network Metrics Over Time",
            font=dict(size=16, color=colors_palette['text_primary'])
        ),
        legend=dict(
            x=0.02,
            y=0.98,
            bgcolor='rgba(0,0,0,0)',
            bordercolor=colors_palette['border_accent']
        )
    )
    
    return fig


def render_time_series_dashboard(history_graphs, metrics_history, theme=None):
    """
    Render time series dashboard with multiple metrics, trends, and forecasting.
    
    Args:
        history_graphs: Dictionary of {period: NetworkX graph}
        metrics_history: Dictionary of {period: {metric_name: value}}
        theme: Theme ('dark' or 'light')
        
    Returns:
        Plotly figure with time series
    """
    colors_palette = get_theme_colors()
    
    st.markdown("## TIME SERIES DASHBOARD")
    
    if not metrics_history:
        st.warning("No historical metrics available.")
        return None
    
    periods = sorted(metrics_history.keys())
    
    # Extract metrics
    density_vals = [metrics_history[p].get('density', 0) for p in periods]
    clustering_vals = [metrics_history[p].get('clustering', 0) for p in periods]
    modularity_vals = [metrics_history[p].get('modularity', 0) for p in periods]
    avg_degree_vals = [metrics_history[p].get('avg_degree', 0) for p in periods]
    
    # Create subplots
    from plotly.subplots import make_subplots
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Network Density', 'Average Clustering', 'Modularity', 'Average Degree'),
        vertical_spacing=0.12,
        horizontal_spacing=0.1
    )
    
    # Density
    fig.add_trace(
        go.Scatter(
            x=periods, y=density_vals,
            mode='lines+markers',
            name='Density',
            line=dict(color=colors_palette['accent_blue'], width=2),
            marker=dict(size=6)
        ),
        row=1, col=1
    )
    
    # Clustering
    fig.add_trace(
        go.Scatter(
            x=periods, y=clustering_vals,
            mode='lines+markers',
            name='Clustering',
            line=dict(color=colors_palette['accent_green'], width=2),
            marker=dict(size=6)
        ),
        row=1, col=2
    )
    
    # Modularity
    fig.add_trace(
        go.Scatter(
            x=periods, y=modularity_vals,
            mode='lines+markers',
            name='Modularity',
            line=dict(color=colors_palette['accent_yellow'], width=2),
            marker=dict(size=6)
        ),
        row=2, col=1
    )
    
    # Average Degree
    fig.add_trace(
        go.Scatter(
            x=periods, y=avg_degree_vals,
            mode='lines+markers',
            name='Avg Degree',
            line=dict(color=colors_palette['accent_red'], width=2),
            marker=dict(size=6)
        ),
        row=2, col=2
    )
    
    # Update layout
    fig.update_layout(
        height=700,
        template=colors_palette['plotly_template'],
        paper_bgcolor=colors_palette['paper_bg'],
        plot_bgcolor=colors_palette['plot_bg'],
        font=dict(color=colors_palette['text_secondary'], family='Inter'),
        showlegend=False
    )
    
    # Update axes
    for i in range(1, 5):
        fig.update_xaxes(
            showgrid=False,
            gridcolor=colors_palette['border'],
            tickfont=dict(color=colors_palette['text_muted']),
            row=(i-1)//2 + 1,
            col=(i-1)%2 + 1
        )
        fig.update_yaxes(
            showgrid=True,
            gridcolor=colors_palette['border'],
            tickfont=dict(color=colors_palette['text_muted']),
            row=(i-1)//2 + 1,
            col=(i-1)%2 + 1
        )
    
    return fig


def render_geospatial_heatmap(G, cities, cent_df, sim_matrix, theme=None):
    """
    Render geospatial heatmap with interpolation showing price similarity across Pakistan.
    
    Args:
        G: NetworkX graph
        cities: List of city names
        cent_df: DataFrame with centrality measures
        sim_matrix: Similarity matrix
        theme: Theme ('dark' or 'light')
        
    Returns:
        Plotly figure with heatmap
    """
    colors_palette = get_theme_colors()
    
    st.markdown("## GEOSPATIAL HEATMAP WITH INTERPOLATION")
    
    try:
        from modules.city_coordinates import get_coordinates
        from scipy.interpolate import griddata
    except ImportError:
        st.error("Required modules not found. Please ensure city_coordinates.py exists and scipy is installed.")
        return None
    
    if G.number_of_nodes() == 0:
        st.warning("No nodes to display on map.")
        return None
    
    # Get coordinates and similarity values
    coords_list = []
    sim_values = []
    
    for i, city1 in enumerate(cities):
        coords = get_coordinates(city1)
        if coords:
            coords_list.append(coords)
            # Average similarity to all other cities
            avg_sim = np.mean([sim_matrix[i, j] for j in range(len(cities)) if i != j])
            sim_values.append(avg_sim)
    
    if not coords_list:
        st.warning("No city coordinates found.")
        return None
    
    # Interpolation method
    interp_method = st.selectbox("Interpolation Method", ["IDW (Inverse Distance Weighting)", "Linear", "Cubic"])
    
    # Create grid for interpolation
    lats = [c[0] for c in coords_list]
    lons = [c[1] for c in coords_list]
    
    # Create grid
    lat_min, lat_max = min(lats), max(lats)
    lon_min, lon_max = min(lons), max(lons)
    
    lat_range = lat_max - lat_min
    lon_range = lon_max - lon_min
    
    # Expand grid slightly
    lat_min -= lat_range * 0.1
    lat_max += lat_range * 0.1
    lon_min -= lon_range * 0.1
    lon_max += lon_range * 0.1
    
    grid_lat = np.linspace(lat_min, lat_max, 50)
    grid_lon = np.linspace(lon_min, lon_max, 50)
    grid_lat_2d, grid_lon_2d = np.meshgrid(grid_lat, grid_lon)
    
    # Interpolate
    points = np.array([[lat, lon] for lat, lon in zip(lats, lons)])
    values = np.array(sim_values)
    
    if interp_method == "IDW (Inverse Distance Weighting)":
        # Simple IDW implementation
        grid_values = np.zeros_like(grid_lat_2d)
        for i in range(len(grid_lat)):
            for j in range(len(grid_lon)):
                lat_val, lon_val = grid_lat_2d[i, j], grid_lon_2d[i, j]
                distances = np.sqrt((np.array(lats) - lat_val)**2 + (np.array(lons) - lon_val)**2)
                distances = np.clip(distances, 1e-6, None)  # Avoid division by zero
                weights = 1 / (distances ** 2)
                grid_values[i, j] = np.sum(weights * values) / np.sum(weights)
    else:
        method = 'linear' if interp_method == "Linear" else 'cubic'
        grid_values = griddata(points, values, (grid_lat_2d, grid_lon_2d), method=method, fill_value=np.mean(values))
    
    # Create heatmap
    fig = go.Figure()
    
    # Add heatmap
    fig.add_trace(go.Contour(
        z=grid_values,
        x=grid_lon,
        y=grid_lat,
        colorscale='Viridis',
        showscale=True,
        contours=dict(showlines=True, start=0, end=1, size=0.1),
        colorbar=dict(title=dict(text="Similarity", font=dict(color=colors_palette['text_secondary'])), tickfont=dict(color=colors_palette['text_secondary']))
    ))
    
    # Add city points
    fig.add_trace(go.Scatter(
        x=lons,
        y=lats,
        mode='markers+text',
        marker=dict(
            size=10,
            color=sim_values,
            colorscale='Viridis',
            showscale=False,
            line=dict(width=2, color=colors_palette['accent_blue'])
        ),
        text=cities,
        textposition="top center",
        textfont=dict(size=9, color=colors_palette['text_primary']),
        hoverinfo='text',
        hovertemplate='<b>%{text}</b><br>Avg Similarity: %{marker.color:.3f}<extra></extra>'
    ))
    
    # Update layout
    fig.update_layout(
        title="Price Similarity Heatmap - Pakistan",
        xaxis_title="Longitude",
        yaxis_title="Latitude",
        height=700,
        template=colors_palette['plotly_template'],
        paper_bgcolor=colors_palette['paper_bg'],
        plot_bgcolor=colors_palette['plot_bg'],
        font=dict(color=colors_palette['text_secondary'], family='Inter'),
        title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=16)
    )
    
    return fig


def render_community_flow_sankey(history_communities, theme=None):
    """
    Render Sankey diagram showing city flow between communities over time.
    
    Args:
        history_communities: Dictionary of {period: {city: community_id}}
        theme: Theme ('dark' or 'light')
        
    Returns:
        Plotly Sankey figure
    """
    colors_palette = get_theme_colors()
    
    st.markdown("## COMMUNITY FLOW SANKEY DIAGRAM")
    
    if not history_communities or len(history_communities) < 2:
        st.warning("Need at least 2 time periods to show flow.")
        return None
    
    periods = sorted(history_communities.keys())
    
    # Build flow data
    source = []
    target = []
    value = []
    label = []
    
    # Create node labels (period-community pairs)
    node_map = {}
    node_idx = 0
    
    for period in periods:
        communities = history_communities[period]
        unique_comms = set(communities.values())
        for comm_id in unique_comms:
            node_label = f"{period}_C{comm_id}"
            if node_label not in node_map:
                node_map[node_label] = node_idx
                label.append(node_label)
                node_idx += 1
    
    # Track flows between periods
    flow_counts = {}
    
    for i in range(len(periods) - 1):
        period1 = periods[i]
        period2 = periods[i + 1]
        
        comm1 = history_communities[period1]
        comm2 = history_communities[period2]
        
        # Count cities moving between communities
        for city in comm1.keys():
            if city in comm2:
                source_comm = comm1[city]
                target_comm = comm2[city]
                source_label = f"{period1}_C{source_comm}"
                target_label = f"{period2}_C{target_comm}"
                
                if source_label in node_map and target_label in node_map:
                    key = (node_map[source_label], node_map[target_label])
                    flow_counts[key] = flow_counts.get(key, 0) + 1
    
    # Build source, target, value lists
    for (s, t), count in flow_counts.items():
        source.append(s)
        target.append(t)
        value.append(count)
    
    if not source:
        st.warning("No community transitions detected.")
        return None
    
    # Create Sankey diagram
    fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color=colors_palette['border'], width=0.5),
            label=label,
            color=[colors_palette['accent_blue']] * len(label)
        ),
        link=dict(
            source=source,
            target=target,
            value=value,
            color=[colors_palette['accent_green']] * len(source)
        )
    )])
    
    fig.update_layout(
        title="City Flow Between Communities Over Time",
        height=600,
        template=colors_palette['plotly_template'],
        paper_bgcolor=colors_palette['paper_bg'],
        plot_bgcolor=colors_palette['plot_bg'],
        font=dict(color=colors_palette['text_secondary'], family='Inter'),
        title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=16)
    )
    
    return fig


def render_chord_diagram(sim_matrix, cities, tau, theme=None):
    """
    Render circular/chord diagram showing city-to-city similarity.
    
    Args:
        sim_matrix: Similarity matrix
        cities: List of city names
        tau: Similarity threshold
        theme: Theme ('dark' or 'light')
        
    Returns:
        Plotly figure with chord diagram
    """
    colors_palette = get_theme_colors()
    
    st.markdown("## CIRCULAR/CHORD DIAGRAM")
    
    if len(cities) == 0:
        st.warning("No cities to display.")
        return None
    
    # Filter by threshold
    threshold = st.slider("Similarity Threshold", 0.0, 1.0, tau, 0.01)
    
    # Calculate angles for circular layout
    n = len(cities)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    
    # Node positions on circle
    radius = 1.0
    node_x = radius * np.cos(angles)
    node_y = radius * np.sin(angles)
    
    # Create figure
    fig = go.Figure()
    
    # Add arcs for high-similarity pairs
    arc_x, arc_y = [], []
    
    for i in range(n):
        for j in range(i + 1, n):
            sim = sim_matrix[i, j]
            if sim >= threshold:
                # Create arc
                arc_angles = np.linspace(angles[i], angles[j], 30)
                arc_x.extend(radius * np.cos(arc_angles))
                arc_y.extend(radius * np.sin(arc_angles))
                arc_x.append(None)
                arc_y.append(None)
    
    # Add arcs
    if arc_x:
        fig.add_trace(go.Scatter(
            x=arc_x,
            y=arc_y,
            mode='lines',
            line=dict(width=2, color=colors_palette['accent_blue']),
            hoverinfo='skip',
            showlegend=False
        ))
    
    # Add nodes
    fig.add_trace(go.Scatter(
        x=node_x,
        y=node_y,
        mode='markers+text',
        marker=dict(
            size=15,
            color=colors_palette['accent_blue'],
            line=dict(width=2, color=colors_palette['accent_green'])
        ),
        text=cities,
        textposition="middle center",
        textfont=dict(size=10, color=colors_palette['text_primary']),
        hoverinfo='text',
        showlegend=False
    ))
    
    fig.update_layout(
        title="City Similarity Chord Diagram",
        height=700,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        template=colors_palette['plotly_template'],
        paper_bgcolor=colors_palette['paper_bg'],
        plot_bgcolor=colors_palette['plot_bg'],
        font=dict(color=colors_palette['text_secondary'], family='Inter'),
        title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=16)
    )
    
    return fig


def render_seriated_matrix(sim_matrix, cities, theme=None):
    """
    Render seriated similarity matrix with reordering to reveal block structure.
    
    Args:
        sim_matrix: Similarity matrix
        cities: List of city names
        theme: Theme ('dark' or 'light')
        
    Returns:
        Plotly figure with seriated matrix
    """
    colors_palette = get_theme_colors()
    
    st.markdown("## SERIATED MATRIX PLOT")
    
    seriation_method = st.selectbox("Seriation Method", ["Hierarchical Clustering", "Spectral", "None"])
    
    if seriation_method == "None":
        ordered_cities = cities
        ordered_matrix = sim_matrix
    elif seriation_method == "Hierarchical Clustering":
        from scipy.cluster.hierarchy import linkage, leaves_list
        from scipy.spatial.distance import squareform
        
        # Convert similarity to distance
        dist_matrix = 1 - sim_matrix
        # Ensure diagonal is exactly zero (required by squareform)
        np.fill_diagonal(dist_matrix, 0.0)
        # Ensure non-negative (distance can't be negative)
        dist_matrix = np.maximum(dist_matrix, 0.0)
        dist_condensed = squareform(dist_matrix, checks=False)
        
        # Hierarchical clustering
        linkage_matrix = linkage(dist_condensed, method='ward')
        order = leaves_list(linkage_matrix)
        
        ordered_cities = [cities[i] for i in order]
        ordered_matrix = sim_matrix[np.ix_(order, order)]
    else:  # Spectral
        from scipy.linalg import eigh
        
        # Use Fiedler vector (second smallest eigenvector)
        laplacian = np.diag(np.sum(sim_matrix, axis=1)) - sim_matrix
        eigenvals, eigenvecs = eigh(laplacian)
        fiedler = eigenvecs[:, 1]
        
        order = np.argsort(fiedler)
        ordered_cities = [cities[i] for i in order]
        ordered_matrix = sim_matrix[np.ix_(order, order)]
    
    # Create heatmap
    fig = px.imshow(
        ordered_matrix,
        x=ordered_cities,
        y=ordered_cities,
        color_continuous_scale='Magma',
        labels=dict(color="Similarity"),
        title=f"Seriated Similarity Matrix ({seriation_method})"
    )
    
    fig.update_layout(
        height=700,
        xaxis_tickangle=-45,
        template=colors_palette['plotly_template'],
        paper_bgcolor=colors_palette['paper_bg'],
        plot_bgcolor=colors_palette['plot_bg'],
        font=dict(color=colors_palette['text_secondary'], family='Inter'),
        title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=16),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=False)
    )
    
    return fig


def render_network_comparison(graphs_dict, theme=None):
    """
    Render side-by-side network comparison.
    
    Args:
        graphs_dict: Dictionary of {label: NetworkX graph}
        theme: Theme ('dark' or 'light')
        
    Returns:
        Plotly figure with subplots
    """
    colors_palette = get_theme_colors()
    
    st.markdown("## NETWORK COMPARISON")
    
    if len(graphs_dict) == 0:
        st.warning("No graphs to compare.")
        return None
    
    labels = list(graphs_dict.keys())
    n_graphs = len(labels)
    
    # Determine grid size
    if n_graphs <= 4:
        rows, cols = 2, 2
    elif n_graphs <= 9:
        rows, cols = 3, 3
    else:
        rows, cols = 4, 4
    
    from plotly.subplots import make_subplots
    
    fig = make_subplots(
        rows=rows, cols=cols,
        subplot_titles=labels[:rows*cols],
        vertical_spacing=0.1,
        horizontal_spacing=0.1
    )
    
    for idx, (label, G) in enumerate(list(graphs_dict.items())[:rows*cols]):
        if G.number_of_nodes() == 0:
            continue
        
        row = (idx // cols) + 1
        col = (idx % cols) + 1
        
        # Layout
        pos = nx.spring_layout(G, seed=42)
        
        # Node positions
        node_x = [pos[node][0] for node in G.nodes()]
        node_y = [pos[node][1] for node in G.nodes()]
        
        # Edges
        edge_x, edge_y = [], []
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        
        # Add edges
        fig.add_trace(
            go.Scatter(
                x=edge_x, y=edge_y,
                mode='lines',
                line=dict(width=1, color=hex_to_rgba(colors_palette['accent_blue'], 0.3)),
                hoverinfo='none',
                showlegend=False
            ),
            row=row, col=col
        )
        
        # Add nodes
        fig.add_trace(
            go.Scatter(
                x=node_x, y=node_y,
                mode='markers',
                marker=dict(
                    size=8,
                    color=colors_palette['accent_blue'],
                    line=dict(width=1, color=colors_palette['accent_green'])
                ),
                hoverinfo='skip',
                showlegend=False
            ),
            row=row, col=col
        )
    
    fig.update_layout(
        height=800,
        template=colors_palette['plotly_template'],
        paper_bgcolor=colors_palette['paper_bg'],
        plot_bgcolor=colors_palette['plot_bg'],
        font=dict(color=colors_palette['text_secondary'], family='Inter'),
        showlegend=False
    )
    
    # Update axes
    for i in range(1, rows*cols + 1):
        row = (i - 1) // cols + 1
        col = (i - 1) % cols + 1
        fig.update_xaxes(showgrid=False, showticklabels=False, row=row, col=col)
        fig.update_yaxes(showgrid=False, showticklabels=False, row=row, col=col)
    
    return fig


def render_correlation_explorer(cent_df, theme=None):
    """
    Render interactive correlation explorer with scatter plot matrix.
    
    Args:
        cent_df: DataFrame with centrality measures
        theme: Theme ('dark' or 'light')
        
    Returns:
        Plotly figure with scatter matrix
    """
    colors_palette = get_theme_colors()
    
    st.markdown("## CORRELATION EXPLORER")
    
    if cent_df.empty:
        st.warning("No centrality data available.")
        return None
    
    # Select columns to include
    available_cols = list(cent_df.columns)
    selected_cols = st.multiselect("Select Centrality Measures", available_cols, default=available_cols[:4])
    
    if not selected_cols:
        st.warning("Please select at least one centrality measure.")
        return None
    
    # Create scatter matrix
    fig = px.scatter_matrix(
        cent_df[selected_cols],
        dimensions=selected_cols,
        title="Centrality Correlation Matrix"
    )
    
    fig.update_layout(
        height=700,
        template=colors_palette['plotly_template'],
        paper_bgcolor=colors_palette['paper_bg'],
        plot_bgcolor=colors_palette['plot_bg'],
        font=dict(color=colors_palette['text_secondary'], family='Inter'),
        title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=16)
    )
    
    return fig


def render_radial_network(G, deg, theme=None):
    """
    Render radial network visualization with central hubs.
    
    Args:
        G: NetworkX graph
        deg: Dictionary of {node: degree}
        theme: Theme ('dark' or 'light')
        
    Returns:
        Plotly figure with radial layout
    """
    colors_palette = get_theme_colors()
    
    st.markdown("## RADIAL NETWORK VISUALIZATION")
    
    if G.number_of_nodes() == 0:
        st.warning("No nodes to display.")
        return None
    
    # Sort nodes by degree
    sorted_nodes = sorted(deg.items(), key=lambda x: x[1], reverse=True)
    
    # Place top nodes in center
    center_count = min(3, len(sorted_nodes))
    center_nodes = [node for node, _ in sorted_nodes[:center_count]]
    outer_nodes = [node for node, _ in sorted_nodes[center_count:]]
    
    # Calculate positions
    pos = {}
    
    # Center nodes at origin
    for i, node in enumerate(center_nodes):
        angle = 2 * np.pi * i / center_count if center_count > 0 else 0
        pos[node] = (0.2 * np.cos(angle), 0.2 * np.sin(angle))
    
    # Outer nodes in circles
    n_outer = len(outer_nodes)
    if n_outer > 0:
        layers = int(np.ceil(np.sqrt(n_outer / 4)))
        for layer in range(1, layers + 1):
            layer_nodes = outer_nodes[(layer-1)*4:layer*4]
            n_in_layer = len(layer_nodes)
            for i, node in enumerate(layer_nodes):
                angle = 2 * np.pi * i / n_in_layer if n_in_layer > 0 else 0
                radius = 0.5 + 0.3 * layer
                pos[node] = (radius * np.cos(angle), radius * np.sin(angle))
    
    # Create figure
    fig = go.Figure()
    
    # Add edges
    edge_x, edge_y = [], []
    for edge in G.edges():
        if edge[0] in pos and edge[1] in pos:
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
    
    # Enhanced edges with gradient effect
    fig.add_trace(go.Scatter(
        x=edge_x, y=edge_y,
        mode='lines',
        line=dict(
            width=1.5, 
            color=hex_to_rgba(colors_palette['accent_blue'], 0.4),
            shape='spline'
        ),
        hoverinfo='none',
        showlegend=False
    ))
    
    # Add nodes with enhanced styling
    node_x = [pos[node][0] for node in G.nodes() if node in pos]
    node_y = [pos[node][1] for node in G.nodes() if node in pos]
    node_sizes = [max(15, min(50, 20 + 30 * (deg.get(node, 0) ** 0.7))) for node in G.nodes() if node in pos]
    node_colors = [deg.get(node, 0) for node in G.nodes() if node in pos]
    node_labels = [node for node in G.nodes() if node in pos]
    
    # Use a more vibrant colorscale
    fig.add_trace(go.Scatter(
        x=node_x, y=node_y,
        mode='markers+text',
        marker=dict(
            size=node_sizes,
            color=node_colors,
            colorscale='Plasma',  # More vibrant than Viridis
            showscale=True,
            colorbar=dict(
                title=dict(text="Degree", font=dict(color=colors_palette['text_secondary'], size=12)),
                tickfont=dict(color=colors_palette['text_secondary'], size=10),
                thickness=15,
                len=0.6
            ),
            line=dict(
                width=3, 
                color=colors_palette['accent_green'],
                colorscale=None
            ),
            opacity=0.95
        ),
        text=node_labels,
        textposition="middle center",
        textfont=dict(
            size=10, 
            color=colors_palette['text_primary'],
            family='monospace',
            weight='bold'
        ),
        hoverinfo='text',
        hovertemplate='<b>%{text}</b><br>Degree: %{marker.color:.3f}<extra></extra>',
        showlegend=False
    ))
    
    fig.update_layout(
        title=dict(
            text="Radial Network Layout",
            font=dict(color=colors_palette['accent_blue'], family='Inter', size=18, weight='bold'),
            x=0.5,
            xanchor='center'
        ),
        height=700,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        template=colors_palette['plotly_template'],
        paper_bgcolor=colors_palette['paper_bg'],
        plot_bgcolor=colors_palette['plot_bg'],
        font=dict(color=colors_palette['text_secondary'], family='Inter'),
        hovermode='closest',
        margin=dict(l=20, r=20, t=60, b=20)
    )
    
    return fig


def render_category_facets(categories_graphs, theme=None):
    """
    Render small multiples/facet grid showing all categories.
    
    Args:
        categories_graphs: Dictionary of {category: NetworkX graph}
        theme: Theme ('dark' or 'light')
        
    Returns:
        Plotly figure with subplots
    """
    colors_palette = get_theme_colors()
    
    st.markdown("## CATEGORY FACET GRID")
    
    if not categories_graphs:
        st.warning("No category graphs available.")
        return None
    
    categories = list(categories_graphs.keys())
    n_cats = len(categories)
    
    # Determine grid
    cols = 3
    rows = int(np.ceil(n_cats / cols))
    
    from plotly.subplots import make_subplots
    
    fig = make_subplots(
        rows=rows, cols=cols,
        subplot_titles=categories,
        vertical_spacing=0.15,
        horizontal_spacing=0.1
    )
    
    for idx, (category, G) in enumerate(categories_graphs.items()):
        if G.number_of_nodes() == 0:
            continue
        
        row = (idx // cols) + 1
        col = (idx % cols) + 1
        
        # Layout
        pos = nx.spring_layout(G, seed=42, k=0.5)
        
        # Node positions
        node_x = [pos[node][0] for node in G.nodes()]
        node_y = [pos[node][1] for node in G.nodes()]
        
        # Edges
        edge_x, edge_y = [], []
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        
        # Add edges
        fig.add_trace(
            go.Scatter(
                x=edge_x, y=edge_y,
                mode='lines',
                line=dict(width=0.5, color=hex_to_rgba(colors_palette['accent_blue'], 0.2)),
                hoverinfo='none',
                showlegend=False
            ),
            row=row, col=col
        )
        
        # Add nodes
        fig.add_trace(
            go.Scatter(
                x=node_x, y=node_y,
                mode='markers',
                marker=dict(
                    size=6,
                    color=colors_palette['accent_blue'],
                    line=dict(width=1, color=colors_palette['accent_green'])
                ),
                hoverinfo='skip',
                showlegend=False
            ),
            row=row, col=col
        )
    
    fig.update_layout(
        height=300 * rows,
        template=colors_palette['plotly_template'],
        paper_bgcolor=colors_palette['paper_bg'],
        plot_bgcolor=colors_palette['plot_bg'],
        font=dict(color=colors_palette['text_secondary'], family='Inter'),
        showlegend=False
    )
    
    # Update axes
    for i in range(1, rows*cols + 1):
        row = (i - 1) // cols + 1
        col = (i - 1) % cols + 1
        fig.update_xaxes(showgrid=False, showticklabels=False, row=row, col=col)
        fig.update_yaxes(showgrid=False, showticklabels=False, row=row, col=col)
    
    return fig


def render_ego_network(G, selected_city, deg, hop_depth=1, theme=None):
    """
    Render ego network for a selected city.
    
    Args:
        G: NetworkX graph
        selected_city: City to focus on
        deg: Dictionary of {node: degree}
        hop_depth: Number of hops to include (1, 2, or 3)
        theme: Theme ('dark' or 'light')
        
    Returns:
        Plotly figure with ego network
    """
    colors_palette = get_theme_colors()
    
    st.markdown("## EGO NETWORK EXPLORER")
    
    if selected_city not in G.nodes():
        st.warning(f"City {selected_city} not found in network.")
        return None
    
    # Get ego network
    ego_G = nx.ego_graph(G, selected_city, radius=hop_depth)
    
    if ego_G.number_of_nodes() == 0:
        st.warning("No ego network found.")
        return None
    
    # Layout with selected city in center
    pos = nx.spring_layout(ego_G, seed=42, k=1)
    # Force selected city to center
    pos[selected_city] = (0, 0)
    
    # Node positions
    node_x = [pos[node][0] for node in ego_G.nodes()]
    node_y = [pos[node][1] for node in ego_G.nodes()]
    node_sizes = [400 if node == selected_city else 200 for node in ego_G.nodes()]
    node_colors = [deg.get(node, 0) for node in ego_G.nodes()]
    node_labels = [node for node in ego_G.nodes()]
    
    # Edges
    edge_x, edge_y = [], []
    for edge in ego_G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
    
    # Create figure
    fig = go.Figure()
    
    # Enhanced edges with better styling
    fig.add_trace(go.Scatter(
        x=edge_x, y=edge_y,
        mode='lines',
        line=dict(
            width=2.5, 
            color=hex_to_rgba(colors_palette['accent_blue'], 0.5),
            shape='spline'
        ),
        hoverinfo='none',
        showlegend=False
    ))
    
    # Enhanced nodes with better styling
    node_border_colors = [
        colors_palette['accent_green'] if node == selected_city else colors_palette['accent_blue']
        for node in ego_G.nodes()
    ]
    node_border_widths = [4 if node == selected_city else 2.5 for node in ego_G.nodes()]
    
    fig.add_trace(go.Scatter(
        x=node_x, y=node_y,
        mode='markers+text',
        marker=dict(
            size=node_sizes,
            color=node_colors,
            colorscale='Plasma',  # More vibrant
            showscale=True,
            colorbar=dict(
                title=dict(text="Degree", font=dict(color=colors_palette['text_secondary'], size=12)),
                tickfont=dict(color=colors_palette['text_secondary'], size=10),
                thickness=15,
                len=0.6
            ),
            line=dict(
                width=node_border_widths,
                color=node_border_colors
            ),
            opacity=0.95
        ),
        text=node_labels,
        textposition="middle center",
        textfont=dict(
            size=11, 
            color=colors_palette['text_primary'],
            family='monospace',
            weight='bold'
        ),
        hoverinfo='text',
        hovertemplate='<b>%{text}</b><br>Degree: %{marker.color:.3f}<extra></extra>',
        showlegend=False
    ))
    
    fig.update_layout(
        title=f"Ego Network: {selected_city} ({hop_depth}-hop neighborhood)",
        height=600,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        template=colors_palette['plotly_template'],
        paper_bgcolor=colors_palette['paper_bg'],
        plot_bgcolor=colors_palette['plot_bg'],
        font=dict(color=colors_palette['text_secondary'], family='Inter'),
        title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=16)
    )
    
    return fig


def render_similarity_surface(sim_history, cities, theme=None):
    """
    Render 3D surface plot of similarity evolution over time.
    
    Args:
        sim_history: Dictionary of {period: similarity_matrix}
        cities: List of city names
        theme: Theme ('dark' or 'light')
        
    Returns:
        Plotly 3D surface figure
    """
    colors_palette = get_theme_colors()
    
    st.markdown("## 3D SIMILARITY SURFACE")
    
    if not sim_history:
        st.warning("No historical similarity data available.")
        return None
    
    periods = sorted(sim_history.keys())
    
    # Create 3D surface
    # X: city pairs, Y: time periods, Z: similarity values
    n_cities = len(cities)
    n_pairs = n_cities * (n_cities - 1) // 2
    
    # Flatten similarity matrices
    z_data = []
    for period in periods:
        sim_matrix = sim_history[period]
        # Get upper triangle
        upper_tri = sim_matrix[np.triu_indices_from(sim_matrix, k=1)]
        z_data.append(upper_tri)
    
    z_data = np.array(z_data)
    
    # Create surface
    fig = go.Figure(data=[go.Surface(
        z=z_data,
        x=list(range(n_pairs)),
        y=list(range(len(periods))),
        colorscale='Viridis',
        showscale=True,
        colorbar=dict(title=dict(text="Similarity", font=dict(color=colors_palette['text_secondary'])), 
                     tickfont=dict(color=colors_palette['text_secondary']))
    )])
    
    fig.update_layout(
        title="Similarity Evolution Over Time (3D Surface)",
        scene=dict(
            xaxis_title="City Pairs",
            yaxis_title="Time Period",
            zaxis_title="Similarity",
            bgcolor=colors_palette['plot_bg']
        ),
        height=700,
        template=colors_palette['plotly_template'],
        paper_bgcolor=colors_palette['paper_bg'],
        plot_bgcolor=colors_palette['plot_bg'],
        font=dict(color=colors_palette['text_secondary'], family='Inter'),
        title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=16)
    )
    
    return fig


def render_weight_alluvial(weighting_schemes, theme=None):
    """
    Render alluvial diagram showing weight flow across methods.
    
    Args:
        weighting_schemes: Dictionary of {method_name: {category: weight}}
        theme: Theme ('dark' or 'light')
        
    Returns:
        Plotly Sankey figure
    """
    colors_palette = get_theme_colors()
    
    st.markdown("## WEIGHT ALLUVIAL DIAGRAM")
    
    if not weighting_schemes:
        st.warning("No weighting schemes available.")
        return None
    
    methods = list(weighting_schemes.keys())
    categories = set()
    for scheme in weighting_schemes.values():
        categories.update(scheme.keys())
    categories = sorted(list(categories))
    
    # Build Sankey data
    source = []
    target = []
    value = []
    label = []
    
    # Create nodes (method-category pairs)
    node_map = {}
    node_idx = 0
    
    for method in methods:
        for category in categories:
            node_label = f"{method}_{category}"
            if node_label not in node_map:
                node_map[node_label] = node_idx
                label.append(f"{method}\n{category}")
                node_idx += 1
    
    # Create flows between methods for same category
    for cat_idx, category in enumerate(categories):
        for method_idx in range(len(methods) - 1):
            source_method = methods[method_idx]
            target_method = methods[method_idx + 1]
            
            source_label = f"{source_method}_{category}"
            target_label = f"{target_method}_{category}"
            
            if source_label in node_map and target_label in node_map:
                weight = weighting_schemes[source_method].get(category, 0)
                source.append(node_map[source_label])
                target.append(node_map[target_label])
                value.append(weight)
    
    if not source:
        st.warning("No weight flows to display.")
        return None
    
    # Create Sankey
    fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color=colors_palette['border'], width=0.5),
            label=label,
            color=[colors_palette['accent_blue']] * len(label)
        ),
        link=dict(
            source=source,
            target=target,
            value=value,
            color=[colors_palette['accent_green']] * len(source)
        )
    )])
    
    fig.update_layout(
        title="Category Weight Flow Across Methods",
        height=600,
        template=colors_palette['plotly_template'],
        paper_bgcolor=colors_palette['paper_bg'],
        plot_bgcolor=colors_palette['plot_bg'],
        font=dict(color=colors_palette['text_secondary'], family='Inter'),
        title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=16)
    )
    
    return fig


def render_hull_network(G, cities=None, deg=None, theme=None, show_singletons=True):
    """
    Render network with convex hulls wrapping connected components (cellular effect).
    
    Creates a biological microscope-like view where each cluster of connected nodes
    is wrapped in a semi-transparent colored polygon (convex hull).
    
    Args:
        G: NetworkX graph
        cities: Optional list of city names (for labels)
        deg: Optional dictionary of {node: degree} (for node sizing)
        theme: Theme ('dark' or 'light')
        
    Returns:
        Plotly figure with hull-wrapped clusters
    """
    colors_palette = get_theme_colors()
    
    # Handle empty graph
    if G.number_of_nodes() == 0:
        st.warning("No nodes to display in hull network.")
        return None
    
    # Generate fixed layout (consistent seed for smooth transitions)
    # Use fewer iterations for faster rendering during slider updates
    pos = nx.spring_layout(G, seed=42, k=1.5, iterations=30)
    
    # Get connected components (clusters)
    components = list(nx.connected_components(G))
    
    # Filter out singletons if not showing them (for hull rendering)
    components_for_hulls = components if show_singletons else [comp for comp in components if len(comp) > 1]
    
    # Enhanced vibrant color palette for clusters
    cluster_colors = [
        '#58a6ff',  # Bright Blue
        '#2ea043',  # Growth Green
        '#f85149',  # Vibrant Red
        '#d29922',  # Golden Yellow
        '#bc8cff',  # Purple
        '#ff7f0e',  # Orange
        '#17becf',  # Cyan
        '#9467bd',  # Deep Purple
        '#e377c2',  # Pink
        '#1f77b4',  # Royal Blue
        '#2ca02c',  # Forest Green
        '#d62728',  # Crimson
        '#ffbb78',  # Peach
        '#98df8a',  # Light Green
        '#ff9896',  # Coral
        '#c5b0d5',  # Lavender
        '#c49c94',  # Rose
        '#f7b6d3',  # Light Pink
        '#dbdb8d',  # Yellow
        '#9edae5'   # Sky Blue
    ]
    
    # Create figure
    fig = go.Figure()
    
    # LAYER 1: CONVEX HULLS (Background)
    for idx, component in enumerate(components_for_hulls):
        component = list(component)
        n_nodes = len(component)
        
        if n_nodes == 0:
            continue
        elif n_nodes == 1:
            # Single node: draw as small circle if singletons enabled
            if show_singletons:
                node = component[0]
                x, y = pos[node]
                color = cluster_colors[idx % len(cluster_colors)]
                if isinstance(color, str) and color.startswith('#'):
                    fill_color = hex_to_rgba(color, 0.3)
                else:
                    fill_color = 'rgba(88, 166, 255, 0.3)'
                
                fig.add_trace(go.Scatter(
                    x=[x],
                    y=[y],
                    mode='markers',
                    marker=dict(
                        size=20,
                        color=fill_color,
                        line=dict(width=2, color=color if isinstance(color, str) and color.startswith('#') else '#58a6ff')
                    ),
                    hoverinfo='skip',
                    showlegend=False
                ))
            continue
        elif n_nodes == 2:
            # Two nodes: draw thick translucent line to simulate wrapper
            node1, node2 = component[0], component[1]
            x1, y1 = pos[node1]
            x2, y2 = pos[node2]
            
            color = cluster_colors[idx % len(cluster_colors)]
            
            # Convert color to rgba format
            if isinstance(color, str) and color.startswith('#'):
                line_color = hex_to_rgba(color, 0.25)
                fill_color = hex_to_rgba(color, 0.15)
            elif isinstance(color, tuple) and len(color) == 3:
                # RGB tuple: (r, g, b)
                line_color = f'rgba({color[0]}, {color[1]}, {color[2]}, 0.25)'
                fill_color = f'rgba({color[0]}, {color[1]}, {color[2]}, 0.15)'
            else:
                # Default fallback
                line_color = f'rgba(88, 166, 255, 0.25)'
                fill_color = f'rgba(88, 166, 255, 0.15)'
            
            fig.add_trace(go.Scatter(
                x=[x1, x2],
                y=[y1, y2],
                mode='lines',
                line=dict(width=15, color=line_color),
                fill='toself',
                fillcolor=fill_color,
                hoverinfo='skip',
                showlegend=False
            ))
        else:
            # Three or more nodes: create convex hull
            # Extract coordinates
            coords = np.array([[pos[node][0], pos[node][1]] for node in component])
            
            try:
                # Compute convex hull
                hull = ConvexHull(coords)
                
                # Get hull vertices in correct order (closed loop)
                hull_vertices = hull.vertices.tolist()
                # Close the loop by adding first vertex at the end
                hull_vertices.append(hull_vertices[0])
                
                # Extract ordered coordinates
                hull_coords = coords[hull_vertices]
                hull_x = hull_coords[:, 0].tolist()
                hull_y = hull_coords[:, 1].tolist()
                
                # Get color for this cluster
                color = cluster_colors[idx % len(cluster_colors)]
                
                # Convert color to rgba format
                if isinstance(color, str) and color.startswith('#'):
                    fill_color = hex_to_rgba(color, 0.2)
                    line_color = hex_to_rgba(color, 0.3)
                elif isinstance(color, tuple) and len(color) == 3:
                    # RGB tuple: (r, g, b)
                    fill_color = f'rgba({color[0]}, {color[1]}, {color[2]}, 0.2)'
                    line_color = f'rgba({color[0]}, {color[1]}, {color[2]}, 0.3)'
                else:
                    # Default fallback
                    fill_color = 'rgba(88, 166, 255, 0.2)'
                    line_color = 'rgba(88, 166, 255, 0.3)'
                
                # Draw hull polygon
                fig.add_trace(go.Scatter(
                    x=hull_x,
                    y=hull_y,
                    mode='lines',
                    fill='toself',
                    line=dict(width=0, color=line_color),
                    fillcolor=fill_color,
                    hoverinfo='skip',
                    showlegend=False
                ))
                
            except Exception as e:
                # Fallback: if ConvexHull fails (e.g., collinear points), skip hull
                st.warning(f"Could not compute hull for cluster {idx}: {str(e)}")
                continue
    
    # LAYER 2: EDGES (Middle)
    edge_x, edge_y = [], []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
    
    # Enhanced edges with better styling
    fig.add_trace(go.Scatter(
        x=edge_x,
        y=edge_y,
        mode='lines',
        line=dict(
            width=1.5, 
            color=hex_to_rgba(colors_palette['accent_blue'], 0.3),
            shape='spline'
        ),
        hoverinfo='none',
        showlegend=False
    ))
    
    # LAYER 3: NODES (Foreground)
    # Filter nodes based on singletons setting
    nodes_to_display = list(G.nodes())
    if not show_singletons:
        # Only show nodes that are part of connected components (size > 1)
        connected_nodes = set()
        for comp in components:
            if len(comp) > 1:
                connected_nodes.update(comp)
        nodes_to_display = [n for n in nodes_to_display if n in connected_nodes]
    
    if not nodes_to_display:
        return fig
    
    node_x = [pos[node][0] for node in nodes_to_display]
    node_y = [pos[node][1] for node in nodes_to_display]
    
    # Node sizing based on degree if provided (more reasonable sizes)
    if deg:
        node_sizes = [max(8, min(30, 10 + 15 * (deg.get(node, 0) ** 0.5))) for node in nodes_to_display]
        node_colors = [deg.get(node, 0) for node in nodes_to_display]
    else:
        node_sizes = [12] * len(nodes_to_display)
        node_colors = [colors_palette['accent_blue']] * len(nodes_to_display)
    
    # Node labels
    node_labels = [str(node) for node in nodes_to_display]
    
    # Enhanced hover information
    hover_texts = []
    for node in nodes_to_display:
        node_deg = deg.get(node, 0) if deg else 0
        neighbors = list(G.neighbors(node))
        hover_text = f"<b>{node}</b><br>"
        hover_text += f"Degree: {node_deg:.2f}<br>"
        hover_text += f"Neighbors: {len(neighbors)}<br>"
        if neighbors:
            hover_text += f"Connected to: {', '.join(neighbors[:3])}"
            if len(neighbors) > 3:
                hover_text += f" (+{len(neighbors) - 3} more)"
        else:
            hover_text += "Isolated node"
        hover_texts.append(hover_text)
    
    # Enhanced nodes with better styling
    fig.add_trace(go.Scatter(
        x=node_x,
        y=node_y,
        mode='markers+text',
        marker=dict(
            size=node_sizes,
            color=node_colors if isinstance(node_colors[0], (int, float)) else colors_palette['accent_blue'],
            colorscale='Plasma' if isinstance(node_colors[0], (int, float)) else None,  # More vibrant
            showscale=isinstance(node_colors[0], (int, float)),
            colorbar=dict(
                title=dict(text="Degree", font=dict(color=colors_palette['text_secondary'], size=12)),
                tickfont=dict(color=colors_palette['text_secondary'], size=10),
                thickness=15,
                len=0.6
            ) if isinstance(node_colors[0], (int, float)) else None,
            line=dict(
                width=3, 
                color=colors_palette['accent_green']
            ),
            opacity=0.95
        ),
        text=node_labels,
        textposition="middle center",
        textfont=dict(
            size=11, 
            color=colors_palette['text_primary'],
            family='monospace',
            weight='bold'
        ),
        hovertemplate='%{hovertext}<extra></extra>',
        hovertext=hover_texts,
        showlegend=False
    ))
    
    # Update layout with enhanced styling
    fig.update_layout(
        title="Network Communities with Convex Hulls (Cellular View)",
        height=700,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        template=colors_palette['plotly_template'],
        paper_bgcolor=colors_palette['paper_bg'],
        plot_bgcolor=colors_palette['plot_bg'],
        font=dict(color=colors_palette['text_secondary'], family='Inter'),
        title_font=dict(color=colors_palette['accent_blue'], family='Inter', size=16),
        hovermode='closest',
        # Enhanced hover and interaction
        dragmode='pan'
    )
    
    return fig
