# -*- coding: utf-8 -*-
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import torch
from torchvision import transforms
from PIL import Image
import io
import json
import os

from model import CustomCNN, ImprovedCNN, create_transfer_model  # Import all model architectures

app = Flask(__name__)
CORS(app)

def load_breed_mappings():
    try:
        with open('breed_mappings.json', 'r') as f:
            breed_to_idx = json.load(f)
        idx_to_breed = {int(v): k for k, v in breed_to_idx.items()}
        return breed_to_idx, idx_to_breed
    except FileNotFoundError:
        return {}, {}

def load_model():
    breed_to_idx, idx_to_breed = load_breed_mappings()
    num_classes = len(breed_to_idx) if breed_to_idx else 120

    if os.path.exists('best_model_info.json'):
        try:
            with open('best_model_info.json') as f:
                info = json.load(f)
            
            if info['model_name'] == "CustomCNN":
                model = CustomCNN(num_classes=num_classes)
            elif info['model_name'] == "ImprovedCNN":
                model = ImprovedCNN(num_classes=num_classes)
            else:
                model = create_transfer_model(num_classes=num_classes)
            
            if os.path.exists('best_model.pth'):
                model.load_state_dict(torch.load('best_model.pth', map_location='cpu'))
                print(f"✅ Loaded {info['model_name']} from best_model.pth")
            else:
                print("⚠️ best_model.pth not found — using untrained model")
                
        except Exception as e:
            print(f"⚠️ Error loading best model: {e}")
            model = CustomCNN(num_classes=num_classes)
    else:
        model = CustomCNN(num_classes=num_classes)
        if os.path.exists('best_model_full.pth'):
            model.load_state_dict(torch.load('best_model_full.pth', map_location='cpu'))
            print("✅ Loaded model from best_model_full.pth")
        else:
            print("⚠️ No model files found — using untrained model")
    
    model.eval()
    return model, idx_to_breed

model, idx_to_breed = load_model()

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400

    try:
        image = Image.open(io.BytesIO(file.read())).convert('RGB')
        image = preprocess(image).unsqueeze(0)

        with torch.no_grad():
            outputs = model(image)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_class = probabilities.argmax(dim=1).item()
            confidence = probabilities[0][predicted_class].item()

            breed_name = idx_to_breed.get(predicted_class, f"Unknown_{predicted_class}")

            top5_prob, top5_idx = torch.topk(probabilities, 5)
            top5_predictions = [
                {
                    'breed': idx_to_breed.get(idx.item(), f"Unknown_{idx.item()}"),
                    'confidence': round(prob.item(), 4)
                }
                for prob, idx in zip(top5_prob[0], top5_idx[0])
            ]

        return jsonify({
            'predicted_breed': breed_name,
            'confidence': round(confidence, 4),
            'class_id': predicted_class,
            'top5_predictions': top5_predictions
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'model_loaded': True}), 200

@app.route('/breeds', methods=['GET'])
def get_breeds():
    breed_to_idx, _ = load_breed_mappings()
    return jsonify({'breeds': list(breed_to_idx.keys())}), 200

@app.route('/test')
def test():
    return "Flask is running!"

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)