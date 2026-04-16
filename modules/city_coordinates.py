"""
Pakistan City Coordinates
=========================
GPS coordinates for major Pakistani cities used in geographic visualization.

Data source: OpenStreetMap / Google Maps
"""

PAKISTAN_CITY_COORDINATES = {
    # Major Cities
    'Karachi': {'lat': 24.8607, 'lon': 67.0011, 'region': 'Sindh'},
    'Lahore': {'lat': 31.5204, 'lon': 74.3587, 'region': 'Punjab'},
    'Islamabad': {'lat': 33.6844, 'lon': 73.0479, 'region': 'Capital'},
    'Rawalpindi': {'lat': 33.5651, 'lon': 73.0169, 'region': 'Punjab'},
    'Faisalabad': {'lat': 31.4504, 'lon': 73.1350, 'region': 'Punjab'},
    'Multan': {'lat': 30.1575, 'lon': 71.5249, 'region': 'Punjab'},
    'Peshawar': {'lat': 34.0151, 'lon': 71.5249, 'region': 'KPK'},
    'Quetta': {'lat': 30.1798, 'lon': 66.9750, 'region': 'Balochistan'},
    
    # Secondary Cities
    'Sialkot': {'lat': 32.4945, 'lon': 74.5229, 'region': 'Punjab'},
    'Gujranwala': {'lat': 32.1617, 'lon': 74.1883, 'region': 'Punjab'},
    'Hyderabad': {'lat': 25.3960, 'lon': 68.3578, 'region': 'Sindh'},
    'Sukkur': {'lat': 27.7058, 'lon': 68.8574, 'region': 'Sindh'},
    'Sargodha': {'lat': 32.0836, 'lon': 72.6711, 'region': 'Punjab'},
    'Bahawalpur': {'lat': 29.3956, 'lon': 71.6836, 'region': 'Punjab'},
    'Dera Ghazi Khan': {'lat': 30.0562, 'lon': 70.6341, 'region': 'Punjab'},
    'Abbottabad': {'lat': 34.1495, 'lon': 73.2172, 'region': 'KPK'},
    'Mardan': {'lat': 34.1989, 'lon': 72.0458, 'region': 'KPK'},
    'Mingora': {'lat': 34.7798, 'lon': 72.3602, 'region': 'KPK'},
    'Larkana': {'lat': 27.5600, 'lon': 68.2140, 'region': 'Sindh'},
    'Nawabshah': {'lat': 26.2442, 'lon': 68.4100, 'region': 'Sindh'},
    'Mirpur Khas': {'lat': 25.5276, 'lon': 69.0111, 'region': 'Sindh'},
    'Khanewal': {'lat': 30.3017, 'lon': 71.9321, 'region': 'Punjab'},
    'Sheikhupura': {'lat': 31.7131, 'lon': 73.9850, 'region': 'Punjab'},
    'Jhang': {'lat': 31.2681, 'lon': 72.3181, 'region': 'Punjab'},
    'Rahim Yar Khan': {'lat': 28.4202, 'lon': 70.2952, 'region': 'Punjab'},
    'Sahiwal': {'lat': 30.6682, 'lon': 73.1114, 'region': 'Punjab'},
    'Okara': {'lat': 30.8081, 'lon': 73.4596, 'region': 'Punjab'},
    'Wah Cantt': {'lat': 33.7951, 'lon': 72.7269, 'region': 'Punjab'},
    'Dera Ismail Khan': {'lat': 31.8311, 'lon': 70.9017, 'region': 'KPK'},
    'Kohat': {'lat': 33.5889, 'lon': 71.4427, 'region': 'KPK'},
    'Bannu': {'lat': 32.9850, 'lon': 70.6042, 'region': 'KPK'},
    'Swat': {'lat': 35.2227, 'lon': 72.4258, 'region': 'KPK'},
    'Muzaffarabad': {'lat': 34.3700, 'lon': 73.4711, 'region': 'AJK'},
    'Gilgit': {'lat': 35.9208, 'lon': 74.3078, 'region': 'GB'}
}

def get_coordinates(city_name):
    """
    Get coordinates for a specific city.
    
    Args:
        city_name (str): Name of the city
    
    Returns:
        tuple: (lat, lon) or None if not found
    """
    city_data = PAKISTAN_CITY_COORDINATES.get(city_name)
    if city_data:
        return (city_data['lat'], city_data['lon'])
    return None

def get_region(city_name):
    """
    Get region/province for a specific city.
    
    Args:
        city_name (str): Name of the city
    
    Returns:
        str: Region name or "Unknown"
    """
    city_data = PAKISTAN_CITY_COORDINATES.get(city_name)
    if city_data:
        return city_data['region']
    return "Unknown"

def get_all_cities():
    """
    Get list of all cities with coordinates.
    
    Returns:
        list: List of city names
    """
    return list(PAKISTAN_CITY_COORDINATES.keys())

def get_cities_by_region(region):
    """
    Get all cities in a specific region.
    
    Args:
        region (str): Region name
    
    Returns:
        list: List of city names in that region
    """
    return [city for city, data in PAKISTAN_CITY_COORDINATES.items() 
            if data['region'] == region]

def calculate_distance(city1, city2):
    """
    Calculate approximate distance between two cities using Haversine formula.
    
    Args:
        city1 (str): First city name
        city2 (str): Second city name
    
    Returns:
        float: Distance in kilometers
    """
    from math import radians, cos, sin, asin, sqrt
    
    coords1 = get_coordinates(city1)
    coords2 = get_coordinates(city2)
    
    if not coords1 or not coords2:
        return None
    
    lat1, lon1 = coords1
    lat2, lon2 = coords2
    
    # Convert to radians
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    
    # Haversine formula
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    
    # Radius of earth in kilometers
    r = 6371
    
    return c * r






