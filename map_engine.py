import ee
import folium
from streamlit_folium import st_folium

def draw_interactive_map(lat, lon, zoom_level, fused_image, classified_image):
    """Builds the Folium map and adds the satellite layers."""
    m = folium.Map(location=[lat, lon], zoom_start=zoom_level)
    
    def add_ee_layer(ee_image_object, vis_params, name):
        map_id_dict = ee.Image(ee_image_object).getMapId(vis_params)
        folium.raster_layers.TileLayer(
            tiles=map_id_dict['tile_fetcher'].url_format, attr='Google Earth Engine', name=name, overlay=True, control=True
        ).add_to(m)
    
    class_vis = {'min': 10, 'max': 100, 'palette': ['006400', 'ffbb22', 'ffff4c', 'f096ff', 'fa0000', 'b4b4b4', 'f0f0f0', '0064c8', '0096a0', '00cf75', 'fae6a0']}
    
    add_ee_layer(fused_image.select(['Red', 'Green', 'Blue']), {'min': 0, 'max': 0.3}, "Raw Satellite Data")
    add_ee_layer(classified_image, class_vis, "AI Classification")
    
    folium.LayerControl().add_to(m)
    return st_folium(m, width=900, height=600, returned_objects=["last_clicked"])