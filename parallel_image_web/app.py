import os
import cv2
import time
import psutil
from multiprocessing import Pool, cpu_count
from flask import Flask, render_template, request, send_from_directory

app = Flask(__name__)

# Folders
UPLOAD_FOLDER = 'uploads'
PROCESSED_FOLDER = 'static/processed'

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

# ---------- Image Processing Functions ---------- #

def apply_blur(img):
    return cv2.GaussianBlur(img, (5, 5), 0)

def apply_edge_detection(img):
    return cv2.Canny(img, 100, 200)

def resize_image(img, size=(256, 256)):
    return cv2.resize(img, size)

def process_image(filename):
    input_path = os.path.join(UPLOAD_FOLDER, filename)
    img = cv2.imread(input_path)
    if img is None:
        return None

    # Apply processing
    img = apply_blur(img)
    img = apply_edge_detection(img)
    img = resize_image(img)

    processed_filename = f"processed_{filename}"
    processed_path = os.path.join(PROCESSED_FOLDER, processed_filename)
    cv2.imwrite(processed_path, img)

    # Return both original and processed filenames
    return (filename, processed_filename)

def parallel_process(filenames):
    with Pool(processes=cpu_count()) as pool:
        results = pool.map(process_image, filenames)
    return [r for r in results if r]

# ---------- Flask Routes ---------- #

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_images():
    uploaded_files = request.files.getlist('images')
    filenames = []

    for file in uploaded_files:
        if file.filename != '':
            path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(path)
            filenames.append(file.filename)

    if not filenames:
        return "No images uploaded!", 400

    start = time.time()
    results = parallel_process(filenames)
    end = time.time()

    metrics = {
        "time": round(end - start, 2),
        "cpu": psutil.cpu_percent(),
        "cores": cpu_count(),
        "count": len(results)
    }

    # Prepare image URLs for display
    image_data = []
    for original, processed in results:
        image_data.append({
            "original": f"/{UPLOAD_FOLDER}/{original}",
            "processed": f"/static/processed/{processed}"
        })

    return render_template('result.html', images=image_data, metrics=metrics)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

if __name__ == "__main__":
    app.run(debug=True)
