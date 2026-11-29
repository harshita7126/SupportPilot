"""
SupportPilot Milestone 2 - Real Kaggle Data Ingestion, Retraining & DB Seeding
----------------------------------------------------------------------------
Locates the Kaggle customer support dataset in the workspace (supporting both
raw Kaggle CSV with subject/body/answer/language/tag_1..tag_8 and the cleaned
English Kaggle CSV `milestone1/tickets_kaggle_cleaned.csv`), maps rows into the
5 core IT categories (Network, VPN, Password, Software, Hardware), retrains
`models/ticket_classifier.pkl`, clears old rows from `tickets.db`, and seeds
held-out real English Kaggle tickets through the live Milestone 2 RAG pipeline.
"""

import json
import os
import re
import sys
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

M2_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(M2_DIR)
sys.path.insert(0, M2_DIR)

from preprocess import clean_text
from severity import calculate_severity, calculate_priority
import database
import classifier as m2_classifier
from rag import get_retriever, run_rag_pipeline

MODEL_PATH = os.path.join(M2_DIR, "models", "ticket_classifier.pkl")
KAGGLE_TRAINING_CSV = os.path.join(M2_DIR, "data", "kaggle_it_tickets.csv")

# Ordered precedence rules so specific technical domains (VPN, Password, Hardware)
# are matched before broader Network or Software terms.
CATEGORY_PATTERNS = [
    ("VPN", re.compile(r"\b(vpn|virtual private network|anyconnect|globalprotect|tunnel)\b", re.I)),
    ("Password", re.compile(r"\b(password|login|sign[- ]?in|credential|mfa|2fa|two-factor|lockout|locked out|authentication)\b", re.I)),
    ("Hardware", re.compile(r"\b(hardware|laptop|keyboard|monitor|screen|printer|battery|mouse|usb|display|macbook|webcam)\b", re.I)),
    ("Network", re.compile(r"\b(network|wifi|wi-fi|connectivity|dns|firewall|outage|ethernet|lan|router|bandwidth|ip address)\b", re.I)),
    ("Software", re.compile(r"\b(software|crash|crashes|crashing|application|update|bug|install|installation|excel|outlook|browser|saas)\b", re.I)),
]

PRIORITY_MAP_FROM_KAGGLE = {
    "critical": ("Critical", "P1"),
    "high": ("High", "P2"),
    "medium": ("Medium", "P3"),
    "low": ("Low", "P4"),
}


def find_kaggle_csv():
    """Locate the Kaggle CSV inside the SupportPilot workspace."""
    candidates = [
        os.path.join(ROOT_DIR, "milestone1", "tickets_kaggle_cleaned.csv"),
        os.path.join(M2_DIR, "tickets_kaggle_cleaned.csv"),
        os.path.join(ROOT_DIR, "tickets_kaggle_cleaned.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("Could not locate Kaggle CSV in SupportPilot workspace.")


def map_row_to_category(text, tags_text=""):
    """Map a Kaggle ticket into one of the 5 core IT categories."""
    combined = f"{tags_text} {text}".strip()
    for category, pattern in CATEGORY_PATTERNS:
        if pattern.search(combined):
            return category
    return None


def split_title_and_description(raw_text):
    """Extract a concise title and body description from a Kaggle ticket text."""
    text = str(raw_text).replace("\\n", "\n").strip()
    if "\n" in text:
        first_line, rest = text.split("\n", 1)
        title = first_line.strip()[:110]
        desc = rest.strip() or text
    else:
        # Split before greeting if present (e.g., "VPN Access Issue Customer Support, ...")
        greeting_match = re.search(r"\b(Dear\s+(?:Customer\s+)?Support|Hello|Hi|Customer\s+Support)\b", text)
        if greeting_match and greeting_match.start() > 5:
            title = text[:greeting_match.start()].strip(" -:,.")[:110]
            desc = text[greeting_match.start():].strip()
        else:
            title = text[:80].strip()
            desc = text
    return title or "IT Support Request", desc or title


def load_and_prepare_kaggle_data(csv_path, max_per_category=200):
    """
    Load the Kaggle CSV, filter to English rows, drop missing text,
    map into the 5 core categories, and balance up to `max_per_category` per class.
    """
    df = pd.read_csv(csv_path)
    print(f"Loaded Kaggle CSV: {csv_path} ({len(df)} total rows)")

    # Support raw Kaggle schema (subject, body, answer, language, tag_1..tag_8)
    if {"subject", "body", "language"}.issubset(df.columns):
        df = df[df["language"] == "en"].copy()
        df = df.dropna(subset=["subject", "body"]).copy()
        if "answer" in df.columns:
            df = df.dropna(subset=["answer"]).copy()
        tag_cols = [c for c in df.columns if c.startswith("tag_")]
        df["tags_text"] = df[tag_cols].fillna("").agg(" ".join, axis=1) if tag_cols else ""
        df["raw_text"] = df["subject"].astype(str) + "\n" + df["body"].astype(str)
    elif "text" in df.columns:
        df = df.dropna(subset=["text"]).copy()
        df["tags_text"] = ""
        df["raw_text"] = df["text"].astype(str)
    else:
        raise ValueError(f"Unsupported CSV columns: {df.columns.tolist()}")

    df["category"] = [
        map_row_to_category(t, tg) for t, tg in zip(df["raw_text"], df["tags_text"])
    ]
    df = df.dropna(subset=["category"]).copy()
    df["cleaned_text"] = df["raw_text"].apply(clean_text)
    df = df[df["cleaned_text"] != ""].drop_duplicates(subset=["cleaned_text"]).copy()

    # Balance up to max_per_category real records per category (no synthetic duplication)
    balanced_parts = []
    for cat in ["Network", "VPN", "Password", "Software", "Hardware"]:
        cat_df = df[df["category"] == cat]
        if len(cat_df) > max_per_category:
            cat_df = cat_df.sample(n=max_per_category, random_state=42)
        balanced_parts.append(cat_df)
        print(f"  Category '{cat}': {len(cat_df)} real Kaggle rows selected")

    balanced_df = pd.concat(balanced_parts, ignore_index=True)
    return balanced_df


def train_and_save_model(train_df):
    """Train TF-IDF + LogisticRegression on real English Kaggle data and save model."""
    X = train_df["cleaned_text"]
    y = train_df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), max_features=8000)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", C=2.0)),
    ])
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print("\n=== Retrained Model Evaluation (Real Kaggle English Split) ===")
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")
    print(f"Test Accuracy: {acc * 100:.2f}%")
    print(classification_report(y_test, preds))

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved updated model to: {MODEL_PATH}")

    # Refresh in-memory classifier cache so seeding uses the new model immediately
    m2_classifier._cached_model = None
    m2_classifier.load_model(MODEL_PATH)
    return acc


def seed_heldout_tickets(heldout_df):
    """Clear old rows in milestone2/tickets.db and seed held-out real Kaggle tickets."""
    database.create_table()
    database.clear_all_tickets()
    get_retriever()

    # Warm up NumPy/SciPy buffers before measuring real ticket latencies
    w_cls = m2_classifier.classify_ticket(title="Warmup WiFi", description="Corporate WiFi check")
    run_rag_pipeline({
        "title": "Warmup WiFi",
        "description": "Corporate WiFi check",
        "category": w_cls["category"],
        "severity": "Medium",
        "priority": "P3",
    })

    print(f"\n=== Seeding {len(heldout_df)} Held-Out Real Kaggle Tickets into tickets.db ===")
    for _, row in heldout_df.iterrows():
        title, description = split_title_and_description(row["raw_text"])

        import time
        t0 = time.perf_counter()
        cls_res = m2_classifier.classify_ticket(title=title, description=description)

        # Use Kaggle priority if available, else rule-based severity
        kaggle_prio = str(row.get("priority", "")).strip().lower()
        if kaggle_prio in PRIORITY_MAP_FROM_KAGGLE:
            severity, priority = PRIORITY_MAP_FROM_KAGGLE[kaggle_prio]
        else:
            severity = calculate_severity(description, title=title)
            priority = calculate_priority(severity)
        m1_ms = round((time.perf_counter() - t0) * 1000, 2)

        rag_res = run_rag_pipeline({
            "title": title,
            "description": description,
            "category": cls_res["category"],
            "severity": severity,
            "priority": priority,
        })

        ticket_id = database.save_ticket({
            "employee_name": "Kaggle Enterprise Ticket",
            "employee_email": "support@enterprise.org",
            "employee_id": f"KGL-{row.name}",
            "department": str(row.get("queue", "IT Support")),
            "title": title,
            "description": description,
            "category": cls_res["category"],
            "category_auto": True,
            "confidence": cls_res["confidence"],
            "severity": severity,
            "priority": priority,
            "processing_time_ms": m1_ms,
            "resolution_text": rag_res["resolution_text"],
            "resolution_json": rag_res["resolution"],
            "retrieved_kb_json": rag_res["retrieved_docs"],
            "stage_timings_json": rag_res["stage_timings"],
            "augmented_context": rag_res["augmented_context"],
            "keywords_json": rag_res["keywords"],
            "search_query": rag_res["search_query"],
            "rag_status": rag_res["rag_status"],
            "rag_response_time_ms": rag_res["rag_response_time_ms"],
            "feedback_status": "Pending",
            "source_type": "kaggle_import",
        })
        total_ms = round(m1_ms + rag_res["rag_response_time_ms"], 2)
        print(
            f"  Seeded #T-2026-{ticket_id:04d} | True={row['category']} -> Pred={cls_res['category']} ({cls_res['confidence']}%) | "
            f"RAG={rag_res['rag_status']} | Total={total_ms:.2f} ms"
        )


def restore_kaggle_baseline():
    """Clear tickets.db and re-seed the 13 held-out real Kaggle tickets from data/kaggle_it_tickets.csv."""
    if not os.path.exists(KAGGLE_TRAINING_CSV):
        raise FileNotFoundError(f"Kaggle dataset not found at '{KAGGLE_TRAINING_CSV}'.")

    full_df = pd.read_csv(KAGGLE_TRAINING_CSV)
    heldout_parts = []
    for cat in ["Network", "VPN", "Password", "Software", "Hardware"]:
        cat_df = full_df[full_df["category"] == cat]
        n_hold = 2 if cat in ("VPN", "Password") else 3
        heldout_parts.append(cat_df.sample(n=n_hold, random_state=99))

    heldout_df = pd.concat(heldout_parts)
    seed_heldout_tickets(heldout_df)
    return len(heldout_df)


def main():
    csv_path = find_kaggle_csv()
    full_df = load_and_prepare_kaggle_data(csv_path, max_per_category=200)

    # Save balanced Kaggle IT dataset for reproducibility
    os.makedirs(os.path.dirname(KAGGLE_TRAINING_CSV), exist_ok=True)
    full_df[["raw_text", "cleaned_text", "category", "priority", "queue"]].to_csv(
        KAGGLE_TRAINING_CSV, index=False
    )

    # Hold out 2-3 real tickets per category (12 total) for DB seeding, train on the rest
    heldout_parts = []
    train_indices = []
    for cat in ["Network", "VPN", "Password", "Software", "Hardware"]:
        cat_df = full_df[full_df["category"] == cat]
        n_hold = 2 if cat == "VPN" else 3
        if cat == "Password":
            n_hold = 2
        hold = cat_df.sample(n=n_hold, random_state=99)
        heldout_parts.append(hold)
        train_indices.extend(cat_df.drop(hold.index).index.tolist())

    heldout_df = pd.concat(heldout_parts)
    train_df = full_df.loc[train_indices].copy()

    train_and_save_model(train_df)
    seed_heldout_tickets(heldout_df)
    print("\nKaggle integration & Milestone 2 seeding complete!")


if __name__ == "__main__":
    main()
