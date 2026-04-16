import streamlit as st
import pandas as pd
import numpy as np

# Set the page configuration
st.set_page_config(
    page_title="Streamlit Test App",
    layout="wide"
)

# --- Title and Header ---
st.title("✅ Streamlit Environment Test App")
st.markdown("This script confirms your Streamlit installation is working properly.")

# --- Section 1: Simple Text and Metrics ---
st.header("1. Core Functions Check")
col1, col2, col3 = st.columns(3)

with col1:
    st.metric(label="Current Status", value="Running")

with col2:
    st.metric(label="Python Version", value="3.x")

with col3:
    # A simple button to test interactivity
    if st.button('Click Me!'):
        st.success('Button clicked successfully!')
    else:
        st.info('Try clicking the button above.')

# --- Section 2: Data & Visualization Check ---
st.header("2. Data & Charting Check")

st.write("Generating a small DataFrame and chart...")

# Create a sample DataFrame
data = pd.DataFrame(
    np.random.randn(20, 3),
    columns=['A', 'B', 'C']
)

# Display the data
st.dataframe(data.head())

# Display a chart
st.line_chart(data)

# --- Footer ---
st.divider()
st.caption("Test complete! If you see all elements above, Streamlit is functional.")