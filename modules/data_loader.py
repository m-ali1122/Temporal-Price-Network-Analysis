import pandas as pd
import numpy as np
import streamlit as st


# Categories dictionary
CATEGORIES = {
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


@st.cache_data
def load_data(file_path='data/data.xlsx'):
    """Load and return the Excel data file."""
    try:
        df = pd.read_excel(file_path, sheet_name='Sheet1')
        
        # Remove any "Unnamed" columns (index columns from Excel)
        df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
        
        df['Product'] = df['Product'].astype(str).str.strip()
        df['City'] = df['City'].astype(str).str.strip()
        return df
    except Exception as e:
        st.error(f"❌ Error loading data: {e}")
        return None


def clean_month_data(df):
    """Clean and map month values from text to integers."""
    try:
        # 1. Ensure Year is numeric
        df['Year'] = pd.to_numeric(df['Year'], errors='coerce').fillna(0).astype(int)

        # 2. Handle Month Mapping (Text -> Number)
        if 'Month' in df.columns:
            # Dictionary to map text months to integers
            month_map = {
                'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4, 'May': 5, 'Jun': 6,
                'Jul': 7, 'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12,
                'January': 1, 'February': 2, 'March': 3, 'April': 4, 'May': 5, 'June': 6,
                'July': 7, 'August': 8, 'September': 9, 'October': 10, 'November': 11, 'December': 12
            }

            # Function to clean and map month values
            def clean_month(val):
                if pd.isna(val):
                    return 0
                # If it's already a number, return it
                if isinstance(val, (int, float)):
                    return int(val)
                # If it's a string digit "12", return int
                if str(val).isdigit():
                    return int(val)
                # If it's text "Aug", map it
                clean_str = str(val).strip().title()[:3]  # Normalize to "Aug", "Sep"
                return month_map.get(clean_str, 0)  # Return 0 if not found

            df['Month'] = df['Month'].apply(clean_month)

        # Remove invalid rows
        df = df[df['Year'] > 0]
        return df
    except Exception as e:
        st.error(f"Error processing data types: {e}")
        return df


def add_category_mapping(df):
    """Add Category column to dataframe based on product."""
    # Reverse mapping
    product_to_cat = {}
    for cat, prods in CATEGORIES.items():
        for p in prods:
            product_to_cat[p] = cat
    df['Category'] = df['Product'].map(product_to_cat)
    return df


def get_product_to_category_map():
    """Return a dictionary mapping products to categories."""
    product_to_cat = {}
    for cat, prods in CATEGORIES.items():
        for p in prods:
            product_to_cat[p] = cat
    return product_to_cat


def filter_data_by_time(df, time_view, selected_year, selected_month=None):
    """Filter dataframe by time period."""
    if time_view == "Monthly" and selected_month is not None:
        time_subset = df[(df['Year'] == selected_year) & (df['Month'] == selected_month)]
    else:
        time_subset = df[df['Year'] == selected_year]
    return time_subset


# ============================================================================
# PHASE 4: ACADEMIC REQUIREMENTS - DATA QUALITY ENHANCEMENTS
# ============================================================================

def validate_data_completeness(df):
    """
    Comprehensive data completeness validation.
    
    Args:
        df: DataFrame to validate
        
    Returns:
        Dictionary with validation results
    """
    import numpy as np
    
    # Filter out Unnamed columns (index columns from Excel)
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    
    total_cells = df.shape[0] * df.shape[1]
    missing_cells = df.isnull().sum().sum()
    completeness = 1 - (missing_cells / total_cells) if total_cells > 0 else 0
    
    # Per-column completeness
    column_completeness = {}
    for col in df.columns:
        missing = df[col].isnull().sum()
        total = len(df)
        column_completeness[col] = {
            'missing': missing,
            'completeness': 1 - (missing / total) if total > 0 else 0
        }
    
    return {
        'overall_completeness': completeness,
        'missing_cells': missing_cells,
        'total_cells': total_cells,
        'column_completeness': column_completeness,
        'is_complete': completeness >= 0.95
    }


def generate_data_quality_report(df):
    """
    Generate comprehensive data quality report.
    
    Args:
        df: DataFrame to analyze
        
    Returns:
        Dictionary with quality metrics
    """
    import numpy as np
    
    # Filter out Unnamed columns (index columns from Excel)
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    
    report = {
        'shape': df.shape,
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'duplicate_rows': df.duplicated().sum(),
        'numeric_stats': {}
    }
    
    # Numeric statistics
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        col_data = df[col].dropna()
        if len(col_data) > 0:
            report['numeric_stats'][col] = {
                'mean': col_data.mean(),
                'std': col_data.std(),
            'min': df[col].min(),
            'max': df[col].max(),
                'median': col_data.median(),
                'q25': col_data.quantile(0.25),
                'q75': col_data.quantile(0.75)
            }
        else:
            report['numeric_stats'][col] = {
                'mean': 0, 'std': 0, 'min': 0, 'max': 0, 'median': 0, 'q25': 0, 'q75': 0
            }
    
    return report


def handle_missing_data_advanced(df, strategy='mean'):

    df_imputed = df.copy()
    
    if strategy == 'mean':
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            col_mean = df_imputed[col].mean()
            if pd.notna(col_mean):
                df_imputed[col] = df_imputed[col].fillna(col_mean)
    elif strategy == 'median':
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df_imputed[numeric_cols] = df_imputed[numeric_cols].fillna(df_imputed[numeric_cols].median())
    elif strategy == 'mode':
        for col in df.columns:
            mode_val = df[col].mode()
            if len(mode_val) > 0:
                df_imputed[col] = df_imputed[col].fillna(mode_val[0])
    elif strategy == 'forward_fill':
        df_imputed = df_imputed.fillna(method='ffill')
    elif strategy == 'interpolate':
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df_imputed[numeric_cols] = df_imputed[numeric_cols].interpolate()
    
    return df_imputed


def compare_imputation_strategies(df, strategies=['mean', 'median', 'mode']):
    """
    Compare different imputation strategies.
    
    Args:
        df: DataFrame with missing values
        strategies: List of strategies to compare
        
    Returns:
        Dictionary comparing strategies
    """
    import numpy as np
    
    results = {}
    
    for strategy in strategies:
        df_imputed = handle_missing_data_advanced(df, strategy)
        numeric_df = df_imputed.select_dtypes(include=[np.number])
        mean_vals = {}
        std_vals = {}
        for col in numeric_df.columns:
            col_data = numeric_df[col].dropna()
            if len(col_data) > 0:
                mean_vals[col] = col_data.mean()
                std_vals[col] = col_data.std()
            else:
                mean_vals[col] = 0
                std_vals[col] = 0
        results[strategy] = {
            'remaining_missing': df_imputed.isnull().sum().sum(),
            'mean_values': mean_vals,
            'std_values': std_vals
        }
    
    return results


def handle_missing_city_product_data(pivot_df, all_cities, strategy='mean', category_data=None):
    """
    Handle missing city-product combinations in pivot tables with various strategies.
    
    This function addresses the issue where some cities may not have data for certain
    products, which was previously filled with zeros. Now it applies proper imputation.
    
    Args:
        pivot_df: Pivot table with City as index, Product as columns, Price as values
        all_cities: List of all cities that should be present (complete set)
        strategy: Imputation strategy ('zero', 'mean', 'median', 'city_mean', 'product_mean', 'drop')
        category_data: Optional original category subset DataFrame for context-based imputation
        
    Returns:
        DataFrame with missing values handled according to strategy
    """
    # Ensure all cities are present (reindex)
    pivot_filled = pivot_df.reindex(all_cities)
    
    if strategy == 'zero':
        # Original behavior: fill with 0
        pivot_filled = pivot_filled.fillna(0)
        
    elif strategy == 'mean':
        # Fill with overall mean price across all cities and products
        valid_values = pivot_filled.values[~pd.isna(pivot_filled.values)]
        if len(valid_values) > 0:
            overall_mean = np.nanmean(valid_values)
            if pd.notna(overall_mean):
                pivot_filled = pivot_filled.fillna(overall_mean)
            else:
                pivot_filled = pivot_filled.fillna(0)
        else:
            pivot_filled = pivot_filled.fillna(0)
            
    elif strategy == 'median':
        # Fill with overall median price
        valid_values = pivot_filled.values[~pd.isna(pivot_filled.values)]
        if len(valid_values) > 0:
            overall_median = np.nanmedian(valid_values)
            if pd.notna(overall_median):
                pivot_filled = pivot_filled.fillna(overall_median)
            else:
                pivot_filled = pivot_filled.fillna(0)
        else:
            pivot_filled = pivot_filled.fillna(0)
            
    elif strategy == 'city_mean':
        # Fill missing products for each city with that city's mean price
        for city in pivot_filled.index:
            city_mean = pivot_filled.loc[city].mean()
            if pd.notna(city_mean):
                pivot_filled.loc[city] = pivot_filled.loc[city].fillna(city_mean)
            else:
                pivot_filled.loc[city] = pivot_filled.loc[city].fillna(0)
                
    elif strategy == 'product_mean':
        # Fill missing cities for each product with that product's mean price
        for product in pivot_filled.columns:
            product_mean = pivot_filled[product].mean()
            if pd.notna(product_mean):
                pivot_filled[product] = pivot_filled[product].fillna(product_mean)
            else:
                pivot_filled[product] = pivot_filled[product].fillna(0)
                
    elif strategy == 'drop':
        # Drop cities that have any missing products (strict approach)
        pivot_filled = pivot_filled.dropna(axis=0, how='any')
        # Then fill remaining missing with product mean
        for product in pivot_filled.columns:
            product_mean = pivot_filled[product].mean()
            if pd.notna(product_mean):
                pivot_filled[product] = pivot_filled[product].fillna(product_mean)
            else:
                pivot_filled[product] = pivot_filled[product].fillna(0)
    
    # Final safety: any remaining NaN values (shouldn't happen, but just in case)
    pivot_filled = pivot_filled.fillna(0)
    
    return pivot_filled


def get_missing_data_strategy_description(strategy):
    """
    Get a human-readable description of each missing data strategy.
    
    Args:
        strategy: Strategy name
        
    Returns:
        Description string
    """
    descriptions = {
        'zero': 'Fill missing values with 0 (original behavior - may introduce bias)',
        'mean': 'Fill missing values with overall mean price across all cities and products',
        'median': 'Fill missing values with overall median price (more robust to outliers)',
        'city_mean': 'Fill missing products for each city with that city\'s average price',
        'product_mean': 'Fill missing cities for each product with that product\'s average price',
        'drop': 'Drop cities with any missing products (strictest approach - may reduce dataset)'
    }
    return descriptions.get(strategy, 'Unknown strategy')


def validate_category_product_count(time_subset, categories, min_products=5):
    """
    Validate categories to ensure they have at least the minimum number of products.
    
    This function checks each category in the time subset to see if it has enough
    unique products to meet the minimum requirement. This is important for robust
    similarity calculations.
    
    Args:
        time_subset: DataFrame filtered for the time period
        categories: List of category names to validate
        min_products: Minimum number of products required per category (default: 5)
        
    Returns:
        Dictionary with:
            - 'valid_categories': List of categories that meet the requirement
            - 'invalid_categories': Dictionary mapping invalid categories to their product counts
            - 'validation_report': Detailed report for each category
    """
    validation_report = {}
    valid_categories = []
    invalid_categories = {}
    
    for cat in categories:
        cat_subset = time_subset[time_subset['Category'] == cat]
        
        if cat_subset.empty:
            validation_report[cat] = {
                'status': 'empty',
                'product_count': 0,
                'unique_products': [],
                'message': f'Category "{cat}" has no data in the selected time period'
            }
            invalid_categories[cat] = 0
            continue
        
        # Count unique products in this category for this time period
        unique_products = cat_subset['Product'].nunique()
        product_list = sorted(cat_subset['Product'].unique().tolist())
        
        if unique_products >= min_products:
            validation_report[cat] = {
                'status': 'valid',
                'product_count': unique_products,
                'unique_products': product_list,
                'message': f'Category "{cat}" has {unique_products} products (meets minimum of {min_products})'
            }
            valid_categories.append(cat)
        else:
            validation_report[cat] = {
                'status': 'invalid',
                'product_count': unique_products,
                'unique_products': product_list,
                'message': f'Category "{cat}" has only {unique_products} products (minimum required: {min_products})'
            }
            invalid_categories[cat] = unique_products
    
    return {
        'valid_categories': valid_categories,
        'invalid_categories': invalid_categories,
        'validation_report': validation_report,
        'min_products_required': min_products,
        'total_categories_checked': len(categories),
        'valid_count': len(valid_categories),
        'invalid_count': len(invalid_categories)
    }


def filter_categories_by_product_count(time_subset, categories, min_products=5, strict=True):
    """
    Filter categories to only include those with at least minimum products.
    
    Args:
        time_subset: DataFrame filtered for the time period
        categories: List of category names to filter
        min_products: Minimum number of products required per category (default: 5)
        strict: If True, only return categories meeting the requirement. If False, return all with warnings.
        
    Returns:
        Tuple of (filtered_categories, validation_info)
        - filtered_categories: List of categories that meet the requirement
        - validation_info: Dictionary with validation details
    """
    validation_result = validate_category_product_count(time_subset, categories, min_products)
    
    if strict:
        filtered = validation_result['valid_categories']
    else:
        # Return all categories but with validation info
        filtered = categories
    
    return filtered, validation_result