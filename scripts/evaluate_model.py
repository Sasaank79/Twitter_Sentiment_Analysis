import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# --- Configuration ---
MODEL_PATH = "./bert_sentiment_model"
LABELS = ["Negative", "Neutral", "Positive"]

# --- Load Model ---
print(f"Loading model from {MODEL_PATH}...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    exit(1)

# --- Brutal Test Cases ---
test_cases = [
    "I absolutely love this new feature! It is fantastic.",
    "I hate this, it is the worst experience ever.",
    "The movie was okay, not great but not bad.",
    "Great, another delay. Just what I needed.",
    "I am going to the store to buy milk.",
    "This is not bad at all.",
    "I'm not sure how I feel about this."
]

print("\n--- Running Brutal Test Cases ---\n")

for text in test_cases:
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
    
    print(f"Text:       {text}")
    print(f"Prediction: {predicted_label} ({confidence_score:.2%})")
    print(f"Probs:      Neg: {probs[0][0]:.2f}, Neu: {probs[0][1]:.2f}, Pos: {probs[0][2]:.2f}")
    print("-" * 50)
