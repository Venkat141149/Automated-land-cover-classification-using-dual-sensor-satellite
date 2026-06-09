import streamlit as st
import ee
import pandas as pd
from geopy.geocoders import Nominatim
import datetime

# --- IMPORTING YOUR CUSTOM MODULES ---
from data_fetcher import fetch_satellite_data
from ml_model import train_and_classify, calculate_area
from map_engine import draw_interactive_map

# ==========================================
# 1. INITIALIZATION & SETUP
# ==========================================
st.set_page_config(page_title="Land Cover AI", layout="wide")
st.title("🌍 Automated Land Cover Classification System")

try:
    # REPLACE WITH YOUR ACTUAL GOOGLE CLOUD PROJECT ID!
    ee.Initialize(project='multi-sensor-486312') 
except Exception:
    st.error("⚠️ Earth Engine not initialized! Run 'earthengine authenticate' in terminal.")
    st.stop()

# ==========================================
# 2. SIDEBAR UI
# ==========================================
st.sidebar.header("System Parameters")
target_location = st.sidebar.text_input("Target Location", value="Visakhapatnam")
col1, col2 = st.sidebar.columns(2)
start_date = col1.date_input("Start Date", datetime.date(2023, 1, 1))
end_date = col2.date_input("End Date", datetime.date(2023, 12, 31))
radius_km = st.sidebar.slider("Analysis Radius (km)", min_value=5, max_value=40, value=15, step=1)
run_button = st.sidebar.button("Fetch & Classify Data", type="primary", width="stretch")

st.sidebar.markdown("---")
st.sidebar.caption("System Architecture: Landsat-8 & Sentinel-1 Data Fusion with Random Forest Classification.")

# ==========================================
# 3. SESSION STATE (Fixes the vanishing map bug)
# ==========================================
if "run_started" not in st.session_state:
    st.session_state.run_started = False

if run_button:
    st.session_state.run_started = True

# ==========================================
# 4. MAIN EXECUTION
# ==========================================
if st.session_state.run_started:
    with st.spinner(f"Geocoding {target_location} and crunching satellite data..."):
        geolocator = Nominatim(user_agent="land_cover_app")
        location = geolocator.geocode(target_location)
        
        if location:
            lat, lon = location.latitude, location.longitude
            roi = ee.Geometry.Point([lon, lat]).buffer(radius_km * 1000)
            
            # --- Fetch Data & Run AI ---
            fused_image = fetch_satellite_data(roi, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))
            classified_image, accuracy_score = train_and_classify(fused_image, roi)
            
            # --- UI: Success Message & Accuracy Metric ---
            st.success(f"✅ Map Generated for {target_location}!")
            st.metric(
                label="🎯 Random Forest Model Accuracy (Tested on Unseen Data)", 
                value=f"{accuracy_score * 100:.2f}%"
            )
            
            # --- UI: Custom HTML Legend ---
            st.markdown("""
            <div style="background-color: #1e1e1e; padding: 15px; border-radius: 8px; border: 1px solid #444; margin-top: 15px; margin-bottom: 15px;">
                <p style="margin-top: 0px; margin-bottom: 10px; font-weight: bold; color: white;">🌍 Land Cover Classifications</p>
                <div style="display: flex; flex-wrap: wrap; gap: 15px; font-size: 14px; color: #ddd;">
                    <div style="display: flex; align-items: center;"><div style="width: 16px; height: 16px; background-color: #006400; margin-right: 8px; border-radius: 4px;"></div> Trees / Forest</div>
                    <div style="display: flex; align-items: center;"><div style="width: 16px; height: 16px; background-color: #ffbb22; margin-right: 8px; border-radius: 4px;"></div> Shrubland</div>
                    <div style="display: flex; align-items: center;"><div style="width: 16px; height: 16px; background-color: #ffff4c; margin-right: 8px; border-radius: 4px;"></div> Grassland</div>
                    <div style="display: flex; align-items: center;"><div style="width: 16px; height: 16px; background-color: #f096ff; margin-right: 8px; border-radius: 4px;"></div> Cropland / Agriculture</div>
                    <div style="display: flex; align-items: center;"><div style="width: 16px; height: 16px; background-color: #fa0000; margin-right: 8px; border-radius: 4px;"></div> Built-up (Urban/Buildings)</div>
                    <div style="display: flex; align-items: center;"><div style="width: 16px; height: 16px; background-color: #b4b4b4; margin-right: 8px; border-radius: 4px;"></div> Barren / Sparse Veg</div>
                    <div style="display: flex; align-items: center;"><div style="width: 16px; height: 16px; background-color: #0064c8; margin-right: 8px; border-radius: 4px;"></div> Open Water</div>
                    <div style="display: flex; align-items: center;"><div style="width: 16px; height: 16px; background-color: #0096a0; margin-right: 8px; border-radius: 4px;"></div> Wetlands</div>
                    <div style="display: flex; align-items: center;"><div style="width: 16px; height: 16px; background-color: #00cf75; margin-right: 8px; border-radius: 4px;"></div> Mangroves</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            st.divider()
            
            # Dictionary to translate AI codes to English labels
            class_dictionary = {
                10: 'Trees / Forest', 20: 'Shrubland', 30: 'Grassland',
                40: 'Cropland / Agriculture', 50: 'Built-up (Urban/Buildings)', 
                60: 'Barren / Sparse Veg', 80: 'Open Water', 
                90: 'Wetlands', 95: 'Mangroves'
            }

            # --- UI: Area Analytics Chart ---
            st.markdown("### 📊 Land Cover Area Analytics")
            raw_areas = calculate_area(classified_image, roi)
            
            if raw_areas:
                chart_data = []
                for group in raw_areas:
                    class_code = group['classification']
                    area_sq_km = group['sum'] / 1_000_000 
                    land_type = class_dictionary.get(class_code, f"Class {class_code}")
                    chart_data.append({"Land Cover Type": land_type, "Area (sq km)": area_sq_km})
                    
                df = pd.DataFrame(chart_data)
                st.bar_chart(data=df, x="Land Cover Type", y="Area (sq km)", width="stretch")
            
            st.divider()

            # --- UI: Render Map ---
            zoom_level = 11 if radius_km <= 15 else 10
            map_data = draw_interactive_map(lat, lon, zoom_level, fused_image, classified_image)
            
            # --- UI: Inspector Tool ---
            if map_data and map_data.get("last_clicked"):
                click_lat = map_data["last_clicked"]["lat"]
                click_lon = map_data["last_clicked"]["lng"]
                
                point = ee.Geometry.Point([click_lon, click_lat])
                pixel_value = classified_image.reduceRegion(
                    reducer=ee.Reducer.first(),
                    geometry=point,
                    scale=30
                ).getInfo()
                
                class_code = pixel_value.get('classification')
                if class_code:
                    land_type = class_dictionary.get(class_code, "Unknown Class")
                    st.success(f"📍 **Inspector:** You clicked on **{land_type}** at coordinates ({click_lat:.4f}, {click_lon:.4f})")
            
        else:
            st.error(f"❌ Could not find coordinates for '{target_location}'. Please check your spelling.")
else:
    st.info("👈 Use the sidebar to select your parameters and click 'Fetch & Classify Data' to begin.")