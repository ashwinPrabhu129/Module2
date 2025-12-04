import os
import glob
import cv2
import numpy as np
import shutil
from flask import Flask, render_template, request, url_for

# Initialize Flask application
server = Flask(__name__)

class SecureVisionEngine:
    def __init__(self, base_directory):
        self.base_dir = base_directory
        self.public_folder = os.path.join(self.base_dir, 'static')
        self.data_folder = os.path.join(self.base_dir, 'dataset')
        
        # Operational parameters
        self.conf_threshold = 0.35
        self.excluded_files = {
            'task1.jpeg', 'task2.jpeg', 'task1_result.jpeg', 
            'result.jpeg', '.DS_Store'
        }
        
        self._init_storage()

    def _init_storage(self):
        """Creates necessary folders if they don't exist."""
        if not os.path.exists(self.public_folder):
            os.makedirs(self.public_folder)

    def stage_input_image(self):
        """Moves the primary source image to the public folder for rendering."""
        source_path = os.path.join(self.data_folder, 'task1.jpeg')
        dest_path = os.path.join(self.public_folder, 'original_scene.jpg')
        
        if os.path.exists(source_path):
            shutil.copy(source_path, dest_path)
            return 'original_scene.jpg'
        return None

    def run_masking_protocol(self):
        """Orchestrates the finding and blurring of objects."""
        target_file = os.path.join(self.data_folder, 'task1.jpeg')
        if not os.path.exists(target_file):
            return None

        # Read and prepare images
        original_rgb = cv2.imread(target_file)
        grayscale_view = cv2.cvtColor(original_rgb, cv2.COLOR_BGR2GRAY)
        
        # Create a working copy for modifications
        final_canvas = original_rgb.copy()
        
        # Retrieve all object templates
        object_library = self._scan_library()
        
        print(f"[LOG] Processing {len(object_library)} reference objects...")

        for obj_name, obj_path in object_library:
            self._scan_and_blur(grayscale_view, final_canvas, obj_path, obj_name)

        # Export final result
        filename = 'result.jpg'
        cv2.imwrite(os.path.join(self.public_folder, filename), final_canvas)
        return filename

    def _scan_library(self):
        """Locates valid image assets in the dataset folder."""
        library_path = glob.glob(os.path.join(self.data_folder, "*"))
        valid_assets = []
        for file_p in library_path:
            fname = os.path.basename(file_p)
            if fname not in self.excluded_files and fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                valid_assets.append((fname, file_p))
        return valid_assets

    def _scan_and_blur(self, gray_scene, output_img, ref_path, ref_name):
        """Matches a template at multiple scales and applies privacy blur."""
        ref_img = cv2.imread(ref_path, 0)
        if ref_img is None: return

        h_ref, w_ref = ref_img.shape[:2]
        
        # Sanity check: Template shouldn't be larger than scene
        if h_ref > gray_scene.shape[0] or w_ref > gray_scene.shape[1]:
            return

        # Variable to hold the highest confidence match
        top_match = None # (confidence, bounds)

        # Iterate through different sizes (Scale Pyramid)
        size_multipliers = np.linspace(0.8, 1.2, 10)
        
        for mult in size_multipliers:
            curr_w = int(w_ref * mult)
            curr_h = int(h_ref * mult)
            
            if curr_w > gray_scene.shape[1] or curr_h > gray_scene.shape[0]:
                continue

            resized_ref = cv2.resize(ref_img, (curr_w, curr_h))
            
            # Pattern Matching
            match_map = cv2.matchTemplate(gray_scene, resized_ref, cv2.TM_CCOEFF_NORMED)
            (_, max_score, _, max_pt) = cv2.minMaxLoc(match_map)

            if top_match is None or max_score > top_match[0]:
                top_match = (max_score, (max_pt[0], max_pt[1], curr_w, curr_h))

        # Apply changes if confidence is met
        if top_match:
            certainty, (x, y, w, h) = top_match
            if certainty >= self.conf_threshold:
                print(f" > Masking: {ref_name} [Score: {certainty:.2f}]")
                self._obscure_area(output_img, x, y, w, h)
                # Visual indicator
                cv2.rectangle(output_img, (x, y), (x+w, y+h), (0, 0, 255), 3)

    def _obscure_area(self, img_arr, left, top, width, height):
        """Applies a heavy Gaussian blur to the region of interest."""
        sub_img = img_arr[top:top+height, left:left+width]
        masked = cv2.GaussianBlur(sub_img, (51, 51), 30)
        img_arr[top:top+height, left:left+width] = masked

# --- Application Entry Point ---
vision_system = SecureVisionEngine(os.path.dirname(os.path.abspath(__file__)))

@server.route('/', methods=['GET', 'POST'])
def home():
    payload = {
        'original': None,
        'result': None
    }
    
    # Pre-load the view
    src_img = vision_system.stage_input_image()
    if src_img:
        payload['original'] = url_for('static', filename=src_img)

    if request.method == 'POST':
        processed_img = vision_system.run_masking_protocol()
        if processed_img:
            payload['result'] = url_for('static', filename=processed_img)

    return render_template('index.html', **payload)

if __name__ == '__main__':
    server.run(debug=True)