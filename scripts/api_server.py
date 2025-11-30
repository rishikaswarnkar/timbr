from flask import Flask, request, jsonify, send_file
from flask_cors import CORS # <-- 1. Import CORS
import os
import tempfile
import json
from werkzeug.utils import secure_filename
#import torch
import librosa
import numpy as np
from datetime import datetime
import shutil

app = Flask(__name__)
CORS(app) # <-- 2. Enable CORS for your entire app
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size

# Create directories
os.makedirs('uploads', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('outputs', exist_ok=True)
@app.route('/', methods=['GET'])
def root():
    """Root endpoint - shows server info"""
    return jsonify({
        "message": "DiffSinger AI Voice Server",
        "status": "running",
        "endpoints": ["/health", "/status", "/train_voice_model", "/generate_vocals"],
        "timestamp": datetime.now().isoformat()
    })
@app.route('/status', methods=['GET'])
@app.route('/health', methods=['GET'])
def health_check():
    """Check if the server is running"""
    gpu_available = torch.cuda.is_available()
    return jsonify({
        "status": "running",
        "gpu_available": gpu_available,
        "gpu_count": torch.cuda.device_count() if gpu_available else 0,
        "timestamp": datetime.now().isoformat()
    })
@app.route('/upload_voice_sample', methods=['POST'])
def upload_voice_sample():
    """Upload voice sample files for training"""
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file provided"}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        # Create uploads directory if it doesn't exist
        uploads_dir = os.path.join(os.getcwd(), 'uploads')
        os.makedirs(uploads_dir, exist_ok=True)
        
        # Generate unique filename
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{secure_filename(file.filename)}"
        file_path = os.path.join(uploads_dir, filename)
        
        # Save the file
        file.save(file_path)
        
        print(f"✅ Voice sample uploaded: {filename}")
        print(f"📁 Saved to: {file_path}")
        
        # FIXED: Return the relative path that can be found later
        relative_path = os.path.join('uploads', filename)

        return jsonify({
            "success": True,
            "message": "File uploaded successfully",
            "file_url": f"/uploads/{filename}",
            "file_path": file_path,
            "filename": filename
        })
        
    except Exception as e:
        print(f"❌ Upload error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serve uploaded files"""
    uploads_dir = os.path.join(os.getcwd(), 'uploads')
    return send_from_directory(uploads_dir, filename)

@app.route('/train_voice_modelsample', methods=['POST'])
def train_voice_modelsample():
    """Train a new voice model from uploaded samples"""
    try:
        data = request.get_json()
        model_name = data.get('model_name', 'default_model')
        voice_samples = data.get('voice_samples', [])
        
        if not voice_samples:
            return jsonify({"error": "No voice samples provided"}), 400
        
        # Simulate training process (replace with real DiffSinger training)
        model_id = f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Process each voice sample
        processed_samples = []
        for i, sample in enumerate(voice_samples):
            # Download and process the audio file
            # This is where you'd implement real audio processing
            processed_samples.append({
                "sample_id": f"sample_{i}",
                "processed": True,
                "duration": 30.0  # Mock duration
            })
        
        # Return training result
        return jsonify({
            "model_id": model_id,
            "status": "training_started",
            "processed_samples": processed_samples,
            "estimated_completion": "15 minutes"
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/generate_vocals', methods=['POST'])
def generate_vocals():
    """Generate vocals using a trained model"""
    try:
        data = request.get_json()
        model_id = data.get('model_id')
        lyrics = data.get('lyrics', '')
        melody_url = data.get('melody_url')
        settings = data.get('settings', {})
        
        if not model_id or not lyrics:
            return jsonify({"error": "model_id and lyrics are required"}), 400
        
        # Simulate vocal generation (replace with real DiffSinger generation)
        output_id = f"vocals_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Mock generated files
        generated_files = {
            "main_vocal": f"http://localhost:8000/download/{output_id}_main.wav",
            "harmonies": [],
            "doubles": []
        }
        
        if settings.get('create_harmonies'):
            generated_files["harmonies"] = [
                f"http://localhost:8000/download/{output_id}_harmony_1.wav",
                f"http://localhost:8000/download/{output_id}_harmony_2.wav"
            ]
        
        if settings.get('create_doubles'):
            generated_files["doubles"] = [
                f"http://localhost:8000/download/{output_id}_double.wav"
            ]
        
        return jsonify({
            "generation_id": output_id,
            "status": "completed",
            "generated_files": generated_files,
            "duration": 45.0
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/download/<filename>')
def download_file(filename):
    """Serve generated audio files"""
    # For now, serve a sample audio file
    # In real implementation, serve the actual generated file
    sample_audio = "sample_audio.wav"  # You'll need to provide this
    if os.path.exists(sample_audio):
        return send_file(sample_audio, as_attachment=True, download_name=filename)
    else:
        return jsonify({"error": "File not found"}), 404
'''
@app.route('/train_voice_model', methods=['POST'])
def train_voice_model():
    """Start training a voice model with uploaded samples"""
    try:
        data = request.get_json()
        model_name = data.get('model_name', 'default_model')
        voice_samples = data.get('voice_samples', [])
        
        if not voice_samples:
            return jsonify({"error": "No voice samples provided"}), 400
        
        model_id = f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        print(f"🎤 Starting DiffSinger training for model: {model_name}")
        print(f"📊 Training with {len(voice_samples)} samples")
        
        # Get the server's working directory
        base_dir = os.getcwd()
        print(f"📁 Server base directory: {base_dir}")
        
        # Validate all sample files exist
        # Validate all sample files exist
        missing_files = []
        corrected_samples = []
        
        for sample in voice_samples:
            # Get the file path from the sample
            file_path = sample.get('url') or sample.get('file_path', '')
            
            # Convert to absolute path
            if file_path.startswith('/'):
                # Remove leading slash for relative path
                file_path = file_path.lstrip('/')
            
            absolute_path = os.path.join(base_dir, file_path)
            print(f"🔍 Checking file: {absolute_path}")
            
            if not os.path.exists(absolute_path):
                missing_files.append(absolute_path)
            else:
                print(f"✅ File found: {absolute_path}")
                # Update sample with correct path
                corrected_sample = sample.copy()
                corrected_sample['absolute_path'] = absolute_path
                corrected_samples.append(corrected_sample)
        
        if missing_files:
            print(f"❌ Missing files: {missing_files}")
            return jsonify({
                "error": f"Missing sample files: {missing_files}"
            }), 400
        
        # Create model directory
        model_dir = os.path.join(base_dir, 'models', model_id)
        os.makedirs(model_dir, exist_ok=True)
        print(f"📁 Created model directory: {model_dir}")
        
        # Copy samples to model directory
        training_samples = []
        for i, sample in enumerate(corrected_samples):
            src_path = sample['absolute_path']
            dst_filename = f"sample_{i}_{os.path.basename(src_path)}"
            dst_path = os.path.join(model_dir, dst_filename)
            
            print(f"📋 Copying: {src_path} -> {dst_path}")
            shutil.copy2(src_path, dst_path)
            
            training_samples.append({
                "sample_id": f"sample_{i}",
                "file_path": dst_path,
                "file_name": os.path.basename(src_path)
            })
        
        # Save training metadata
        training_metadata = {
            "model_id": model_id,
            "model_name": model_name,
            "created_at": datetime.now().isoformat(),
            "samples": training_samples,
            "status": "training",
            "progress": 0
        }
        
        metadata_path = os.path.join(model_dir, 'metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(training_metadata, f, indent=2)
        
        print(f"✅ Training initiated for model: {model_id}")
        
        return jsonify({
            "success": True,
            "model_id": model_id,
            "message": f"Training started for {model_name}",
            "samples_count": len(training_samples)
        })
        
    except Exception as e:
        print(f"❌ Training error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route('/training_status/<model_id>', methods=['GET'])
def get_training_status(model_id):
    """Get the status of a training model"""
    try:
        model_dir = os.path.join('models', model_id)
        metadata_path = os.path.join(model_dir, 'metadata.json')
        
        if not os.path.exists(metadata_path):
            return jsonify({"error": "Model not found"}), 404
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        # Simulate training progress (you can replace this with actual DiffSinger training logic)
        current_time = datetime.now()
        created_time = datetime.fromisoformat(metadata['created_at'])
        elapsed_minutes = (current_time - created_time).total_seconds() / 60
        
        # Simple progress simulation: 10% every 30 seconds for demo
        progress = min(100, int(elapsed_minutes * 2))
        
        if progress >= 100:
            status = "completed"
            # Create a dummy model file to show completion
            model_file_path = os.path.join(model_dir, 'voice_model.pt')
            if not os.path.exists(model_file_path):
                # Create empty model file for demo
                with open(model_file_path, 'w') as f:
                    f.write(f"# Trained model for {metadata['model_name']}\n")
        else:
            status = "training"
        
        return jsonify({
            "model_id": model_id,
            "status": status,
            "progress": progress,
            "logs": [f"Training {metadata['model_name']}... {progress}% complete"],
            "voice_characteristics": {
                "pitch_range": "Medium (A2-F4)",
                "gender": "Custom",
                "accent": "User Voice"
            } if status == "completed" else None,
            "model_path": os.path.join(model_dir, 'voice_model.pt') if status == "completed" else None
        })
        
    except Exception as e:
        print(f"❌ Status check error: {e}")
        return jsonify({"error": str(e)}), 500
'''
############################TRAINING LOGIC ################
########do not touch ######################################
import subprocess
import threading
import time

# Global dictionary to track training processes
training_processes = {}

@app.route('/train_voice_model', methods=['POST'])
def train_voice_model():
    """Start actual DiffSinger training"""
    try:
        data = request.get_json()
        model_name = data.get('model_name', 'default_model')
        voice_samples = data.get('voice_samples', [])
        
        if not voice_samples:
            return jsonify({"error": "No voice samples provided"}), 400
        
        model_id = f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # ... (keep existing file validation and copying logic) ...
        
        # Save initial training metadata
        training_metadata = {
            "model_id": model_id,
            "model_name": model_name,
            "created_at": datetime.now().isoformat(),
            "samples": training_samples,
            "status": "preparing",
            "progress": 0,
            "training_logs": ["🚀 Initializing DiffSinger training..."]
        }
        
        metadata_path = os.path.join(model_dir, 'metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(training_metadata, f, indent=2)
        
        # Start actual DiffSinger training in background thread
        training_thread = threading.Thread(
            target=start_diffsinger_training,
            args=(model_id, model_dir, training_samples, model_name)
        )
        training_thread.daemon = True
        training_thread.start()
        
        # Store training process info
        training_processes[model_id] = {
            "thread": training_thread,
            "start_time": datetime.now(),
            "status": "preparing"
        }
        
        return jsonify({
            "success": True,
            "model_id": model_id,
            "message": f"DiffSinger training started for {model_name}"
        })
        
    except Exception as e:
        print(f"❌ Training error: {e}")
        return jsonify({"error": str(e)}), 500

def start_diffsinger_training(model_id, model_dir, training_samples, model_name):
    """Run actual DiffSinger training process"""
    try:
        # Update status to training
        update_training_metadata(model_id, {
            "status": "training",
            "progress": 5,
            "training_logs": ["🎵 Preprocessing audio samples..."]
        })
        
        # Step 1: Preprocess audio samples for DiffSinger
        preprocess_samples_for_diffsinger(model_id, model_dir, training_samples)
        
        # Step 2: Run DiffSinger training
        run_diffsinger_training(model_id, model_dir, model_name)
        
    except Exception as e:
        print(f"❌ Training failed for {model_id}: {e}")
        update_training_metadata(model_id, {
            "status": "failed",
            "training_logs": [f"❌ Training failed: {str(e)}"]
        })

def preprocess_samples_for_diffsinger(model_id, model_dir, training_samples):
    """Preprocess audio samples for DiffSinger training"""
    update_training_metadata(model_id, {
        "progress": 15,
        "training_logs": ["🔄 Converting audio format..."]
    })
    
    # Create necessary directories
    processed_dir = os.path.join(model_dir, 'processed_samples')
    os.makedirs(processed_dir, exist_ok=True)
    
    for i, sample in enumerate(training_samples):
        # Convert to format required by DiffSinger (usually 22050 Hz, mono)
        input_file = sample['file_path']
        output_file = os.path.join(processed_dir, f"processed_{i}.wav")
        
        # Use ffmpeg to convert audio
        subprocess.run([
            'ffmpeg', '-i', input_file,
            '-ar', '22050',  # Sample rate
            '-ac', '1',      # Mono
            '-y',            # Overwrite
            output_file
        ], check=True, capture_output=True)
        
        progress = 15 + (i + 1) * 10 // len(training_samples)
        update_training_metadata(model_id, {
            "progress": progress,
            "training_logs": [f"🎵 Processed sample {i+1}/{len(training_samples)}"]
        })

def run_diffsinger_training(model_id, model_dir, model_name):
    """Run the actual DiffSinger training process"""
    
    # Step 1: Create training config
    config_path = create_diffsinger_config(model_id, model_dir, model_name)
    
    update_training_metadata(model_id, {
        "progress": 30,
        "training_logs": ["⚙️ Starting DiffSinger training process..."]
    })
    
    # Step 2: Run DiffSinger training command
    # Replace this with your actual DiffSinger training command
    training_command = [
        'python', 'train.py',  # DiffSinger training script
        '--config', config_path,
        '--model_name', model_name,
        '--gpu', '0'  # GPU ID if available
    ]
    
    # Run training process and monitor progress
    process = subprocess.Popen(
        training_command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        cwd='path/to/diffsinger'  # Replace with your DiffSinger directory
    )
    
    training_processes[model_id]["process"] = process
    
    # Monitor training progress
    monitor_training_progress(model_id, process)

def monitor_training_progress(model_id, process):
    """Monitor DiffSinger training progress"""
    
    while process.poll() is None:  # While process is running
        line = process.stdout.readline()
        if line:
            print(f"Training output: {line.strip()}")
            
            # Parse DiffSinger output for progress
            progress = parse_training_progress(line)
            if progress:
                update_training_metadata(model_id, {
                    "progress": progress,
                    "training_logs": [line.strip()]
                })
        
        time.sleep(1)  # Check every second
    
    # Training completed
    if process.returncode == 0:
        update_training_metadata(model_id, {
            "status": "completed",
            "progress": 100,
            "training_logs": ["✅ DiffSinger training completed successfully!"],
            "voice_characteristics": {
                "pitch_range": "Custom Range",
                "vocal_style": "DiffSinger Trained",
                "accent": "User Voice",
                "gender": "Custom Voice",
                "timbre": "Trained from samples"
            }
        })
    else:
        error_output = process.stderr.read()
        update_training_metadata(model_id, {
            "status": "failed",
            "training_logs": [f"❌ Training failed: {error_output}"]
        })

def parse_training_progress(output_line):
    """Parse training progress from DiffSinger output"""
    # Example: parse lines like "Epoch 50/200 - Progress: 25%"
    import re
    
    # Look for progress patterns in DiffSinger output
    if "Epoch" in output_line:
        match = re.search(r'Epoch (\d+)/(\d+)', output_line)
        if match:
            current_epoch = int(match.group(1))
            total_epochs = int(match.group(2))
            progress = 30 + int((current_epoch / total_epochs) * 65)  # 30-95% for training
            return min(progress, 95)
    
    return None

def create_diffsinger_config(model_id, model_dir, model_name):
    """Create DiffSinger training configuration"""
    
    config = {
        "model_name": model_name,
        "data_dir": os.path.join(model_dir, 'processed_samples'),
        "output_dir": os.path.join(model_dir, 'checkpoints'),
        "epochs": 200,
        "batch_size": 4,
        "learning_rate": 0.0002,
        # Add other DiffSinger config parameters
    }
    
    config_path = os.path.join(model_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    return config_path

def update_training_metadata(model_id, updates):
    """Update training metadata file"""
    try:
        model_dir = os.path.join('models', model_id)
        metadata_path = os.path.join(model_dir, 'metadata.json')
        
        # Read existing metadata
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        # Update with new data
        metadata.update(updates)
        metadata['updated_at'] = datetime.now().isoformat()
        
        # Save updated metadata
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
            
    except Exception as e:
        print(f"❌ Failed to update metadata for {model_id}: {e}")

@app.route('/training_status/<model_id>', methods=['GET'])
def get_training_status(model_id):
    """Get real training status from DiffSinger"""
    try:
        model_dir = os.path.join('models', model_id)
        metadata_path = os.path.join(model_dir, 'metadata.json')
        
        if not os.path.exists(metadata_path):
            return jsonify({"error": "Model not found"}), 404
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        # Return actual training status
        return jsonify({
            "model_id": model_id,
            "status": metadata.get("status", "unknown"),
            "progress": metadata.get("progress", 0),
            "logs": metadata.get("training_logs", []),
            "voice_characteristics": metadata.get("voice_characteristics"),
            "model_path": os.path.join(model_dir, 'checkpoints', 'model.pt') if metadata.get("status") == "completed" else None
        })
        
    except Exception as e:
        print(f"❌ Status check error: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print("🎤 Starting DiffSinger API Server...")
    #print("🔥 GPU Available:", torch.cuda.is_available())
    print("📡 Server will run at: http://localhost:8000")
    
    app.run(host='0.0.0.0', port=8000, debug=True)