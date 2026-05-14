import os
# Import transformers FIRST to avoid hang with Flask on macOS
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# --- Configuration ---
MODEL_PATH = "./bert_sentiment_model"
LABELS = ["Negative", "Neutral", "Positive"]

# --- Load Model & Tokenizer ---
print("Loading SOTA RoBERTa model...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()  # Set to evaluation mode
    print("Model loaded successfully!")
except Exception as e:
    print(f"CRITICAL ERROR: Failed to load model from {MODEL_PATH}")
    print(f"Error details: {e}")
    model = None
    tokenizer = None

def predict_sentiment(text):
    if not model or not tokenizer:
        return {"error": "Model not loaded"}

    # Tokenize
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    
    # Inference
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=1)
    
    # Get Result
    confidence, predicted_class_idx = torch.max(probs, dim=1)
    predicted_label = LABELS[predicted_class_idx.item()]
    confidence_score = confidence.item()

    return {
        "label": predicted_label,
        "confidence": confidence_score,
        "probs": {
            "Negative": probs[0][0].item(),
            "Neutral": probs[0][1].item(),
            "Positive": probs[0][2].item()
        }
    }

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    text = data.get('text', '')
    
    if not text:
        return jsonify({"error": "No text provided"}), 400

    result = predict_sentiment(text)
    
    if "error" in result:
        return jsonify(result), 500

    # Simple "Explainability" (Perturbation)
    # We remove words one by one to see which one flips the sentiment or drops confidence most
    words = text.split()
    impact_scores = []
    
    if len(words) > 1:
        base_conf = result['confidence']
        base_label = result['label']
        
        for i in range(len(words)):
            # Create text without this word
            new_text = " ".join(words[:i] + words[i+1:])
            new_res = predict_sentiment(new_text)
            
            # Calculate impact (how much confidence dropped for the original label)
            # If label changed, impact is massive (1.0)
            if new_res['label'] != base_label:
                impact = 1.0
            else:
                impact = base_conf - new_res['probs'][base_label]
            
            impact_scores.append((words[i], impact))
            
        # Sort by impact
        impact_scores.sort(key=lambda x: x[1], reverse=True)
        result['key_factors'] = impact_scores[:3] # Top 3 influential words

    return jsonify(result)

if __name__ == '__main__':
    # use_reloader=False is crucial to avoid hanging with torch/transformers
    app.run(debug=True, port=5001, use_reloader=False)
