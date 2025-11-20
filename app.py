from flask import Flask, render_template, request, flash, redirect, url_for, Response
from werkzeug.utils import secure_filename
import os
import cv2
import numpy as np
from keras.models import load_model
import tensorflow as tf
import time

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov'}
MODEL_PATH = 'model/violence_detection_model.h5'

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Global variables for live monitoring
camera = None
is_monitoring = False
violence_detected = False
last_violence_time = 0
violence_cooldown = 5  # seconds between violence alerts

# Load the model at startup
try:
    model = load_model(MODEL_PATH)
    print("Model loaded successfully")
except Exception as e:
    print(f"Error loading model: {str(e)}")
    model = None

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_frame(frame):
    # Resize frame to match model input size
    frame = cv2.resize(frame, (224, 224))
    # Convert to RGB
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Normalize pixel values
    frame = frame / 255.0
    # Add batch dimension
    frame = np.expand_dims(frame, axis=0)
    return frame

def process_frame(frame):
    if model is None:
        return False, frame
    
    # Preprocess frame
    processed_frame = preprocess_frame(frame)
    
    # Predict
    prediction = model.predict(processed_frame, verbose=0)
    
    # If prediction indicates violence
    is_violence = prediction[0][0] > 0.5  # Adjust threshold as needed
    
    # Add text to frame
    if is_violence:
        cv2.putText(frame, "VIOLENCE DETECTED!", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    else:
        cv2.putText(frame, "No violence detected", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    return is_violence, frame

def generate_frames():
    global camera, is_monitoring, violence_detected, last_violence_time
    
    while is_monitoring:
        if camera is None:
            break
            
        success, frame = camera.read()
        if not success:
            break
            
        # Process frame
        is_violence, processed_frame = process_frame(frame)
        
        # Handle violence detection
        current_time = time.time()
        if is_violence and (current_time - last_violence_time) > violence_cooldown:
            violence_detected = True
            last_violence_time = current_time
            # TODO: Add alert mechanism here (email, SMS, etc.)
        
        # Convert frame to JPEG
        ret, buffer = cv2.imencode('.jpg', processed_frame)
        frame = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

def start_camera():
    global camera, is_monitoring
    camera = cv2.VideoCapture(0)  # Use default camera
    is_monitoring = True

def stop_camera():
    global camera, is_monitoring
    is_monitoring = False
    if camera is not None:
        camera.release()
        camera = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_live', methods=['POST'])
def start_live():
    global is_monitoring
    if not is_monitoring:
        start_camera()
        flash('Live monitoring started')
    return redirect(url_for('home'))

@app.route('/stop_live', methods=['POST'])
def stop_live():
    global is_monitoring
    if is_monitoring:
        stop_camera()
        flash('Live monitoring stopped')
    return redirect(url_for('home'))

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'video' not in request.files:
        flash('No video file uploaded')
        return redirect(url_for('home'))
    
    file = request.files['video']
    if file.filename == '':
        flash('No selected file')
        return redirect(url_for('home'))
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Process the video
        result = process_video(filepath)
        flash(result)
        
        # Clean up
        if os.path.exists(filepath):
            os.remove(filepath)
            
        return redirect(url_for('home'))
    else:
        flash('Allowed video types are: mp4, avi, mov')
        return redirect(url_for('home'))

def process_video(video_path):
    try:
        if model is None:
            return "Error: Model not loaded"
            
        # Initialize video capture
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return "Error: Could not open video file"
        
        violence_detected = False
        frame_count = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        while frame_count < min(30, total_frames):  # Process first 30 frames or all frames if less
            ret, frame = cap.read()
            if not ret:
                break
                
            # Preprocess frame
            processed_frame = preprocess_frame(frame)
            
            # Predict
            prediction = model.predict(processed_frame, verbose=0)
            
            # If prediction indicates violence (assuming binary classification)
            if prediction[0][0] > 0.5:  # Adjust threshold as needed
                violence_detected = True
                break
                
            frame_count += 1
            
        cap.release()
        
        if violence_detected:
            return "Violence detected in video"
        else:
            return "No violence detected in video"
            
    except Exception as e:
        return f"Error processing video: {str(e)}"

if __name__ == '__main__':
    # Create required directories
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs('model', exist_ok=True)
    
    app.run(debug=True, host='0.0.0.0', port=5000) 