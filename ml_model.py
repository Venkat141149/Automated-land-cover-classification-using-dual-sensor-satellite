import ee

def train_and_classify(fused_image, roi):
    """Trains the Random Forest AI, tests it, and returns the accuracy score."""
    bands = ['Blue', 'Green', 'Red', 'NIR', 'SWIR1', 'SWIR2', 'VV', 'VH']
    worldcover = ee.ImageCollection("ESA/WorldCover/v200").first().clip(roi)
    
    # 1. Sample the points (Increased slightly to 100 points per class for better math)
    points = fused_image.select(bands).addBands(worldcover).stratifiedSample(
        numPoints=100, classBand='Map', region=roi, scale=30
    )
    
    # 2. Add a random column to every pixel (assigns a random decimal between 0 and 1)
    points_with_random = points.randomColumn('random')
    
    # 3. The 80/20 Split! 
    # Grab everything less than 0.8 (80%) for training
    training_data = points_with_random.filter(ee.Filter.lt('random', 0.8))
    # Grab everything 0.8 or higher (20%) for testing
    testing_data = points_with_random.filter(ee.Filter.gte('random', 0.8))
    
    # 4. Train the classifier ONLY on the 80% training data
    rf_classifier = ee.Classifier.smileRandomForest(30).train(
        features=training_data, 
        classProperty='Map', 
        inputProperties=bands
    )
    
    # 5. Administer the Test! Have the AI guess the classes for the hidden 20%
    validated = testing_data.classify(rf_classifier)
    
    # Compare the AI's predictions ('classification') against the real answers ('Map')
    test_accuracy = validated.errorMatrix('Map', 'classification')
    
    # Pull the final percentage from Google's servers down to your Python app
    accuracy_score = test_accuracy.accuracy().getInfo()
    
    # 6. Classify the final full-screen image
    classified_image = fused_image.select(bands).classify(rf_classifier)
    
    # We now return TWO things: The map, AND the score.
    return classified_image, accuracy_score
def calculate_area(classified_image, roi):
    """Calculates the total area (in square kilometers) for each land cover class."""
    # Create an image where the value of each pixel is its area in square meters
    pixel_area = ee.Image.pixelArea()
    
    # Combine the area image with our AI classifications
    area_by_class = pixel_area.addBands(classified_image)
    
    # Group the pixels by class and sum up the total area
    areas = area_by_class.reduceRegion(
        reducer=ee.Reducer.sum().group(groupField=1, groupName='classification'),
        geometry=roi,
        scale=30, # 30-meter resolution
        maxPixels=1e9
    ).getInfo()
    
    return areas.get('groups', [])