import cv2
import numpy as np
import os
import glob

# --- Configuration Constants ---
INPUT_FILE = 'dataset/task1.jpeg'
ASSETS_PATH = 'dataset'             
RESULT_PATH = 'static/task1_result.jpeg'
CONFIDENCE_LEVEL = 0.3

# Files to exclude from the template matching process
SKIP_LIST = [
    'task1.jpeg',       
    'task2.jpeg',    
    'task1_result.jpeg', 
    'result.jpeg',
    '.DS_Store'           
]

def load_image_grayscale(filepath):
    """Helper to load image and return both color and gray versions."""
    if not os.path.exists(filepath):
        return None, None
    img = cv2.imread(filepath)
    if img is None: return None, None
    return img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def execute_object_search():
    print(">>> Initiating Object Detection Sequence...")

    # Load main scene
    scene_color, scene_gray = load_image_grayscale(INPUT_FILE)
    if scene_color is None:
        print(f"CRITICAL: Cannot find input file at {INPUT_FILE}")
        return

    # Canvas for drawing boxes
    annotation_layer = scene_color.copy()

    # Fetch templates
    search_pattern = os.path.join(ASSETS_PATH, "*")
    potential_files = glob.glob(search_pattern)
    active_templates = []

    for path in potential_files:
        fname = os.path.basename(path)
        is_image = fname.lower().endswith(('.jpg', '.png', '.jpeg'))
        if is_image and fname not in SKIP_LIST:
            active_templates.append(path)

    print(f"Loaded {len(active_templates)} templates for scanning.")

    # Processing Loop
    for t_path in active_templates:
        base_name = os.path.basename(t_path).split('.')[0]
        
        # Load template
        _, t_gray = load_image_grayscale(t_path)
        if t_gray is None: continue
        
        h_t, w_t = t_gray.shape[:2]

        # Basic size validation
        if h_t > scene_gray.shape[0] or w_t > scene_gray.shape[1]:
            print(f" - Skipped {base_name} (Dimensions too large)")
            continue

        highest_score_data = None # Stores (score, point, w, h)

        # Multi-scale matching
        scale_steps = np.linspace(0.8, 1.2, 10)
        for s in scale_steps:
            scaled_w = int(w_t * s)
            scaled_h = int(h_t * s)
            
            # Boundary check
            if scaled_w > scene_gray.shape[1] or scaled_h > scene_gray.shape[0]:
                continue

            scaled_template = cv2.resize(t_gray, (scaled_w, scaled_h))
            
            # Correlation
            match_matrix = cv2.matchTemplate(scene_gray, scaled_template, cv2.TM_CCOEFF_NORMED)
            (_, val_max, _, loc_max) = cv2.minMaxLoc(match_matrix)

            if highest_score_data is None or val_max > highest_score_data[0]:
                highest_score_data = (val_max, loc_max, scaled_w, scaled_h)

        # Draw result if threshold met
        if highest_score_data:
            (final_score, (x_pos, y_pos), width, height) = highest_score_data
            if final_score >= CONFIDENCE_LEVEL:
                print(f" [MATCH FOUND] Object: {base_name} | Confidence: {int(final_score*100)}%")
                
                # Draw Green Box
                cv2.rectangle(annotation_layer, (x_pos, y_pos), (x_pos + width, y_pos + height), (0, 255, 0), 3)
                
                # Add Label
                cv2.putText(annotation_layer, base_name, (x_pos, y_pos - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Export
    cv2.imwrite(RESULT_PATH, annotation_layer)
    print(f"Sequence Complete. Output saved to: {RESULT_PATH}")

    # Visualization
    h, w = annotation_layer.shape[:2]
    preview_dim = (int(w*0.3), int(h*0.3))
    preview_img = cv2.resize(annotation_layer, preview_dim)
    
    cv2.imshow("Detection Monitor", preview_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    execute_object_search()