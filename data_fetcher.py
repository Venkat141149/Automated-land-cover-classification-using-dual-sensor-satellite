import ee

def fetch_satellite_data(roi, start_str, end_str):
    """Fetches and fuses Landsat and Sentinel data."""
    # Optical Data
    landsat = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2').filterBounds(roi).filterDate(start_str, end_str).median().clip(roi)
    
    # Radar Data
    s1_collection = ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(roi).filterDate(start_str, end_str).filter(ee.Filter.eq('instrumentMode', 'IW'))
    asc_count = s1_collection.filter(ee.Filter.eq('orbitProperties_pass', 'ASCENDING')).size().getInfo()
    sar = s1_collection.filter(ee.Filter.eq('orbitProperties_pass', 'ASCENDING' if asc_count > 0 else 'DESCENDING')).mean().clip(roi)
    
    # Fuse them
    l8_bands = landsat.select(['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7']).rename(['Blue', 'Green', 'Red', 'NIR', 'SWIR1', 'SWIR2'])
    s1_bands = sar.select(['VV', 'VH'])
    
    return l8_bands.addBands(s1_bands)