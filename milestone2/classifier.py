"""
SupportPilot - Ticket Category Classifier
-----------------------------------------
Loads the saved TF-IDF + Logistic Regression pipeline and predicts the
IT support category along with model probability confidence.

Note:
- Trained on a small synthetic dataset (50 tickets, 10 per category).
- Test accuracy on this small synthetic dataset does NOT guarantee
  real-world production performance.
"""

import os
import joblib
import numpy as np
from preprocess import clean_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "ticket_classifier.pkl")

# In-memory cache for the trained pipeline, TF-IDF vectorizer, and NumPy LR weights
_cached_model = None
_cached_tfidf_step = None
_cached_coef_T = None
_cached_intercept = None
_cached_classes = None


def load_model(model_path=MODEL_PATH):
    """
    Load the saved TF-IDF + Logistic Regression pipeline from disk.
    Extracts LogisticRegression coef_, intercept_, and classes_ as contiguous
    NumPy arrays for zero-overhead inference without per-call sklearn validation.
    """
    global _cached_model, _cached_tfidf_step, _cached_coef_T, _cached_intercept, _cached_classes
    if _cached_model is None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Saved model not found at '{model_path}'. "
                "Please run 'python train_model.py' inside the milestone1 directory first."
            )
        _cached_model = joblib.load(model_path)
        _cached_tfidf_step = _cached_model.named_steps.get("tfidf")
        lr_step = _cached_model.named_steps.get("classifier")
        if lr_step is not None:
            _cached_coef_T = np.ascontiguousarray(lr_step.coef_.T)
            _cached_intercept = np.ascontiguousarray(lr_step.intercept_)
            _cached_classes = lr_step.classes_
    return _cached_model


# Pre-load and cache the trained pipeline once at module/application startup
model = load_model()


def combine_ticket_text(ticket="", title=None, description=None):
    """Combine ticket title and description into a single cleaned text string."""
    parts = []
    if title is not None:
        parts.append(str(title))
    if ticket is not None and str(ticket).strip():
        parts.append(str(ticket))
    if description is not None:
        parts.append(str(description))

    raw_combined = " ".join(part.strip() for part in parts if part and str(part).strip())
    return clean_text(raw_combined)


def classify_ticket(ticket="", description=None, *, title=None):
    """
    Predict the IT support category and confidence score for a ticket.

    Supports:
    - classify_ticket("single combined text")
    - classify_ticket("title text", "description text")
    - classify_ticket(title="title text", description="description text")

    Uses the in-memory cached model instance for sub-millisecond execution.
    Safely handles empty, invalid, or completely unknown (out-of-vocabulary) inputs.
    """
    cleaned_text = combine_ticket_text(ticket=ticket, title=title, description=description)

    # Safe handling for empty or whitespace-only input
    if not cleaned_text:
        return {
            "ticket": "",
            "category": "Unknown",
            "confidence": 0.0,
        }

    # Use in-memory cached TF-IDF vectorizer + NumPy weights
    clf = _cached_model if _cached_model is not None else load_model()
    tfidf_step = _cached_tfidf_step if _cached_tfidf_step is not None else clf.named_steps.get("tfidf")

    if tfidf_step is not None and _cached_coef_T is not None:
        transformed = tfidf_step.transform([cleaned_text])
        if transformed.nnz == 0:
            return {
                "ticket": cleaned_text,
                "category": "Unknown",
                "confidence": 0.0,
            }

        # Direct sparse matrix multiplication + NumPy softmax (identical to predict_proba)
        logits = np.asarray(transformed.dot(_cached_coef_T) + _cached_intercept).ravel()
        shifted = logits - np.max(logits)
        exp_logits = np.exp(shifted)
        probs = exp_logits / np.sum(exp_logits)
        best_idx = int(np.argmax(probs))

        return {
            "ticket": cleaned_text,
            "category": str(_cached_classes[best_idx]),
            "confidence": round(float(probs[best_idx] * 100.0), 2),
        }

    # Fallback path if model is not a standard Pipeline
    prediction = clf.predict([cleaned_text])[0]
    probabilities = clf.predict_proba([cleaned_text])[0]
    confidence = float(max(probabilities) * 100)

    return {
        "ticket": cleaned_text,
        "category": str(prediction),
        "confidence": round(confidence, 2),
    }


if __name__ == "__main__":
    print("SupportPilot Ticket Classifier (type 'exit' as title to quit)")
    while True:
        ticket_title = input("\nEnter ticket title (or type exit): ").strip()
        if ticket_title.lower() == "exit":
            break
        ticket_description = input("Enter ticket description (optional): ").strip()
        result = classify_ticket(title=ticket_title, description=ticket_description)
        print("\nClassification Result")
        print("Processed Text:", result["ticket"] or "(empty)")
        print("Category:", result["category"])
        print("Confidence:", f"{result['confidence']}%")
