import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent
NLP_DIR = PROJECT_ROOT / "models_nlp"
RAG_DOCS_DIR = PROJECT_ROOT / "rag_docs"
VECTORSTORE_DIR = NLP_DIR / "vectorstore"
STORE_DIR = PROJECT_ROOT / "runtime_store"
STORE_DIR.mkdir(parents=True, exist_ok=True)

CHAT_LOG_PATH = STORE_DIR / "chat_history.jsonl"
DETECTION_LOG_PATH = STORE_DIR / "detection_history.jsonl"
_store_lock = threading.Lock()

KB_CSV = NLP_DIR / "farmerchat_v7_reviewed.csv"
if not KB_CSV.exists():
    KB_CSV = PROJECT_ROOT / "raw" / "05_FarmerChat_NLP" / "farmerchat_v7_reviewed.csv"

DEFAULT_SECTIONS = {
    "Crop Disease": "Leaf Disease Detector (YOLOv8 Scanner & Treatment Advisory)",
    "Irrigation": "Smart Irrigation & Water Management Scheduler",
    "Fertilizer": "Soil Nutrition & Fertilizer Dosage Advisor",
    "Crop Recommendation": "Telangana Crop & Variety Selection Engine",
    "Pest Management": "Integrated Pest & Weed Control Guide",
    "Crop Management": "Sowing, Cultivation & Harvest Planner",
    "Other / General": "General Agri-Helpline & Mandi Market Desk",
}

KEEP_WORDS = {"how", "much", "which", "when"}
CUSTOM_STOPS = (set(ENGLISH_STOP_WORDS) - KEEP_WORDS) | {"telangana", "india", "hyderabad"}

CROP_ALIASES = {
    "rice": ["rice", "paddy"],
    "cotton": ["cotton"],
    "chilli": ["chilli", "chili", "pepper", "capsicum"],
    "banana": ["banana"],
    "groundnut": ["groundnut", "peanut"],
    "cauliflower": ["cauliflower"],
    "radish": ["radish"],
    "maize": ["maize", "corn"],
    "tomato": ["tomato"],
    "potato": ["potato"],
}

DISEASE_SYMPTOMS = {
    "spot", "spots", "blight", "rust", "mildew", "wilt", "rot",
    "curl", "lesion", "lesions", "mosaic", "fungus", "fungal",
    "bacterial", "disease", "infected", "yellowing", "blast",
}

AGRI_KEYWORDS = {
    "crop", "crops", "farm", "farmer", "farming", "agriculture", "agricultural",
    "soil", "fertilizer", "urea", "dap", "mop", "potash", "npk", "irrigation",
    "water", "drip", "sprinkler", "mandi", "market", "price", "msp", "yield",
    "harvest", "sowing", "seed", "seeds", "nursery", "paddy", "rice", "cotton",
    "chilli", "chili", "banana", "groundnut", "cauliflower", "radish", "maize",
    "tomato", "potato", "leaf", "leaves", "pest", "pests", "insect", "weed",
    "fungus", "fungal", "bacterial", "disease", "spot", "blight", "rust",
    "mildew", "wilt", "rot", "curl", "yellowing", "blast", "scanner", "yolo",
    "pjtau", "kharif", "rabi", "telangana", "karimnagar",
}

OFF_TOPIC_PATTERNS = [
    r"\bc\+\+\b", r"\bpython\b", r"\bjava\b", r"\bjavascript\b", r"\bhtml\b",
    r"\bcss\b", r"\bsql\b", r"\bprogramming\b", r"\bcode\b", r"\balgorithm\b",
    r"\bmovie\b", r"\bsong\b", r"\bcricket\b", r"\bfootball\b", r"\bnews\b",
    r"\bstock\b", r"\bcrypto\b", r"\bjoke\b", r"\bpoem\b",
]

SPECIFIC_DISEASE_GUIDANCE = {
    "brown spot": (
        "Rice Brown Spot (Bipolaris oryzae) Treatment & Prevention:\n"
        "• Immediate Action: Pause nitrogen (urea) top-dressing and drain excess stagnant water.\n"
        "• Nutrient Correction: Brown Spot is strongly linked to potassium deficiency—apply Muriate of Potash (MOP) if the crop is in the vegetative or tillering stage.\n"
        "• Targeted Fungicide: Spray Mancozeb 75% WP (2.5 g/L of water) or Propiconazole 25% EC (1 ml/L) at early symptom onset; repeat after 10–14 days if needed.\n"
        "• Prevention: Use certified seed treated with Pseudomonas fluorescens (10 g/kg) or Carbendazim + Mancozeb (2 g/kg) next season, and destroy infected stubble."
    ),
    "bacterial leaf blight": (
        "Rice Bacterial Leaf Blight Treatment & Prevention:\n"
        "• Immediate Action: Drain standing water from the field immediately and stop nitrogen fertilizer application.\n"
        "• Nutrient Correction: Apply potash (MOP) to strengthen leaf tissue resistance.\n"
        "• Targeted Control: Avoid fungal sprays (ineffective against bacteria). Apply Copper Hydroxide 77% WP (2 g/L) or Copper Oxychloride 50% WP (2.5 g/L) on early-infected patches.\n"
        "• Prevention: Avoid clipping seedling tips during transplanting and keep field bunds free of weed hosts."
    ),
    "leaf spot": (
        "Leaf Spot Treatment & Prevention:\n"
        "• Immediate Action: Prune and destroy heavily spotted lower leaves to reduce spore spread and avoid overhead irrigation.\n"
        "• Targeted Treatment: Spray Mancozeb 75% WP (2.5 g/L of water) or Carbendazim 50% WP (1 g/L) for fungal spots; if water-soaked bacterial lesions appear, use Copper Oxychloride 50% WP (2.5–3 g/L).\n"
        "• Prevention: Maintain proper plant spacing for airflow, use disease-free seeds, and follow crop rotation."
    ),
    "downy mildew": (
        "Downy Mildew Treatment & Prevention:\n"
        "• Immediate Action: Remove infected outer leaves and avoid late-evening overhead watering.\n"
        "• Targeted Fungicide: Spray Metalaxyl 8% + Mancozeb 64% WP (2 g/L of water) or Cymoxanil + Mancozeb at early yellowing.\n"
        "• Prevention: Ensure well-drained raised beds and follow a 2–3 year non-host crop rotation."
    ),
    "early rust": (
        "Rust Disease Treatment & Prevention:\n"
        "• Immediate Action: Inspect lower leaves early for orange-brown pustules and avoid excessive nitrogen.\n"
        "• Targeted Fungicide: Spray Hexaconazole 5% EC (2 ml/L of water), Propiconazole 25% EC (1 ml/L), or Chlorothalonil 75% WP (2 g/L).\n"
        "• Prevention: Remove volunteer plants after harvest and rotate with cereal crops."
    ),
}

CROP_DISEASE_ADVISORIES = {
    "rice": (
        "Your Rice symptoms indicate a possible leaf disease (such as Brown Spot or Leaf Blight).\n"
        "• Immediate Action: Pause urea/nitrogen top-dressing, drain stagnant water, and apply balanced Muriate of Potash (MOP) if soil potassium is low.\n"
        "• Scanner Confirmation: Upload a clear close-up photo of the affected leaf to the 'rice' YOLOv8 scanner to distinguish fungal Brown Spot (treat with Mancozeb 2.5 g/L or Propiconazole 1 ml/L) from Bacterial Leaf Blight (manage water & copper bactericide).\n"
        "• Prevention: Treat seeds with Pseudomonas fluorescens (10 g/kg) or Carbendazim (2 g/kg) before sowing."
    ),
    "cotton": (
        "Your Cotton symptoms indicate a possible leaf disease (such as Bacterial Blight or Alternaria Leaf Spot).\n"
        "• Immediate Action: Remove severely infected lower leaves and avoid overhead irrigation.\n"
        "• Scanner Confirmation: Upload a leaf photo to the 'cotton' YOLOv8 scanner. For fungal spots, spray Mancozeb 75% WP (2.5 g/L); for Bacterial Blight, spray Copper Oxychloride 50% WP (3 g/L).\n"
        "• Prevention: Practice crop rotation, destroy post-harvest cotton stalks, and maintain balanced NPK nutrition."
    ),
    "chilli": (
        "Your Chilli symptoms indicate a possible leaf disease (such as Cercospora Leaf Spot or Leaf Curl).\n"
        "• Immediate Action: Remove severely affected leaves/plants early and control whiteflies or thrips using yellow/blue sticky traps.\n"
        "• Scanner Confirmation: Upload a close-up leaf photo to the 'multicrop' YOLOv8 scanner. For fungal spots, spray Mancozeb (2.5 g/L) or Copper Oxychloride (2.5 g/L).\n"
        "• Prevention: Use virus-free seedlings and keep field borders weed-free."
    ),
    "banana": (
        "Your Banana symptoms indicate a possible leaf disease (such as Sigatoka or Cordana Leaf Spot).\n"
        "• Immediate Action: Prune and destroy heavily yellowed/spotted older leaves to reduce spore load.\n"
        "• Scanner Confirmation: Upload a close-up leaf photo to the 'multicrop' YOLOv8 scanner. Spray Propiconazole 25% EC (1 ml/L) or Mancozeb 75% WP (2.5 g/L) with a sticker/wetting agent.\n"
        "• Prevention: Ensure good field drainage, proper spacing, and adequate potassium fertilization."
    ),
    "cauliflower": (
        "Your Cauliflower symptoms indicate a possible leaf disease (such as Alternaria Leaf Spot or Downy Mildew).\n"
        "• Immediate Action: Remove infected outer leaves and avoid overhead watering late in the day.\n"
        "• Scanner Confirmation: Upload a close-up leaf photo to the 'multicrop' YOLOv8 scanner. Spray Mancozeb 75% WP (2 g/L) or Metalaxyl + Mancozeb (2 g/L).\n"
        "• Prevention: Follow a 2–3 year non-brassica crop rotation and use treated seeds."
    ),
    "groundnut": (
        "Your Groundnut symptoms indicate a possible leaf disease (such as Tikka Leaf Spot or Rust).\n"
        "• Immediate Action: Monitor lower canopy leaves at 30–35 days after sowing.\n"
        "• Scanner Confirmation: Upload a close-up leaf photo to the 'multicrop' YOLOv8 scanner. Spray Chlorothalonil 75% WP (2 g/L) or Hexaconazole 5% EC (2 ml/L).\n"
        "• Prevention: Remove volunteer groundnut plants and rotate with cereals."
    ),
    "radish": (
        "Your Radish symptoms indicate a possible leaf disease (such as Alternaria Blight or White Rust).\n"
        "• Immediate Action: Thin dense rows to improve airflow and reduce leaf wetness.\n"
        "• Scanner Confirmation: Upload a close-up leaf photo to the 'multicrop' YOLOv8 scanner. Spray Mancozeb 75% WP (2 g/L) respecting pre-harvest intervals.\n"
        "• Prevention: Sow clean seed on well-drained beds and rotate crops."
    ),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    tmp_path = path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(path)


def append_chat_record(record: Dict[str, Any]) -> None:
    with _store_lock:
        with CHAT_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def get_recent_chats(session_id: Optional[str] = None, limit: int = 10) -> List[Dict[str, Any]]:
    with _store_lock:
        items = _read_jsonl(CHAT_LOG_PATH)
    if session_id:
        items = [x for x in items if x.get("session_id") == session_id]
    return items[-limit:]


def upsert_detection_record(record: Dict[str, Any]) -> Dict[str, Any]:
    with _store_lock:
        items = _read_jsonl(DETECTION_LOG_PATH)
        for idx, existing in enumerate(items):
            if existing.get("id") == record["id"]:
                merged = {**existing, **record, "updated_at": utc_now()}
                items[idx] = merged
                _write_jsonl(DETECTION_LOG_PATH, items)
                return merged
        record.setdefault("created_at", utc_now())
        record["updated_at"] = record["created_at"]
        items.append(record)
        _write_jsonl(DETECTION_LOG_PATH, items)
        return record


def list_detection_records(session_id: Optional[str] = None, limit: int = 25) -> List[Dict[str, Any]]:
    with _store_lock:
        items = _read_jsonl(DETECTION_LOG_PATH)
    if session_id:
        items = [x for x in items if x.get("session_id") == session_id]
    return list(reversed(items[-limit:]))


def preprocess_text(text: str) -> str:
    tokens = re.findall(r"[a-z]{2,}", str(text).lower())
    return " ".join(tok for tok in tokens if tok not in CUSTOM_STOPS)


def detect_crop(query: str) -> Optional[str]:
    normalized = query.lower().replace("_", " ")
    words = set(re.findall(r"[a-z]+", normalized))
    for crop, aliases in CROP_ALIASES.items():
        if words.intersection(aliases):
            return crop
    return None


def suggest_crop_detector(crop: Optional[str]) -> Optional[str]:
    if not crop:
        return None
    if crop == "rice":
        return "rice"
    if crop == "cotton":
        return "cotton"
    if crop in {"banana", "cauliflower", "chilli", "groundnut", "radish"}:
        return "multicrop"
    return "plantdoc"


def is_agriculture_query(query: str, detected_crop: Optional[str], category: str) -> bool:
    q_lower = query.lower().strip()
    words = set(re.findall(r"[a-z]+", q_lower))
    if any(re.search(pat, q_lower) for pat in OFF_TOPIC_PATTERNS) and not detected_crop:
        if not words.intersection(AGRI_KEYWORDS):
            return False

    if detected_crop or words.intersection(AGRI_KEYWORDS) or words.intersection(DISEASE_SYMPTOMS):
        return True

    if len(words) <= 5 and category != "Other / General":
        return True

    return False


def compute_grounded_confidence(
    is_agri: bool,
    model_prob: float,
    detected_crop: Optional[str],
    matched_scan_conf: float,
    retrieved_sources: List[Dict[str, str]],
) -> float:
    if not is_agri:
        return 0.0

    crop_bonus = 0.15 if detected_crop else 0.0
    rag_bonus = min(0.15, 0.05 * len(retrieved_sources))
    if matched_scan_conf > 0.0:
        blended = (0.45 * model_prob) + (0.35 * matched_scan_conf) + crop_bonus + rag_bonus
    else:
        blended = (0.65 * model_prob) + crop_bonus + rag_bonus
    return round(float(min(0.99, max(0.05, blended))), 4)


def clean_advisory_text(text: str) -> str:
    cleaned = re.sub(r"^Hello!\s*\[XXX\][.,!]?\s*", "", text.strip(), flags=re.IGNORECASE)
    return cleaned.replace("[XXX]", "Farmer").strip()


def build_disease_advisory(query: str, detected_crop: Optional[str], yolo_model: str) -> str:
    q_norm = query.lower().replace("_", " ")
    for disease_key, guidance in SPECIFIC_DISEASE_GUIDANCE.items():
        if disease_key in q_norm:
            return guidance

    if detected_crop and detected_crop in CROP_DISEASE_ADVISORIES:
        return CROP_DISEASE_ADVISORIES[detected_crop]

    crop_label = detected_crop.capitalize() if detected_crop else "crop"
    return (
        f"Your {crop_label} symptoms indicate a possible leaf disease (such as Brown Spot or Leaf Blight). "
        f"Upload a clear close-up photo of the affected leaf to the '{yolo_model}' YOLOv8 scanner for exact "
        "diagnosis and targeted fungicide/nutrient treatment."
    )


tfidf_vec = joblib.load(NLP_DIR / "tfidf_vectorizer.pkl")
intent_clf = joblib.load(NLP_DIR / "farmerchat_intent_classifier.pkl")
router_path = NLP_DIR / "cropguard_section_router.pkl"
section_router = joblib.load(router_path) if router_path.exists() else DEFAULT_SECTIONS

kb_df, kb_matrix = None, None
if KB_CSV.exists():
    raw_df = pd.read_csv(KB_CSV)
    if {"query", "response", "final_category"}.issubset(raw_df.columns):
        kb_df = (
            raw_df[["query", "response", "final_category"]]
            .dropna()
            .drop_duplicates(subset=["query"])
            .reset_index(drop=True)
        )
        kb_df["search_blob"] = (kb_df["query"] + " " + kb_df["response"]).str.lower()
        kb_matrix = tfidf_vec.transform(kb_df["query"].apply(preprocess_text))

# Keep FAISS + HuggingFaceEmbeddings opt-in so 512 MiB Render instances stay within RAM
USE_FAISS_RAG = os.getenv("USE_FAISS_RAG", "false").lower() in {"1", "true", "yes"}
rag_vectorstore = None
if USE_FAISS_RAG and VECTORSTORE_DIR.exists():
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings

    rag_embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    rag_vectorstore = FAISS.load_local(
        str(VECTORSTORE_DIR),
        rag_embeddings,
        allow_dangerous_deserialization=True,
    )

# Lightweight TF-IDF chunk index over rag_docs/*.txt for low-memory deployments
rag_doc_records: List[Dict[str, str]] = []
rag_doc_vectorizer: Optional[TfidfVectorizer] = None
rag_doc_matrix = None

if RAG_DOCS_DIR.exists():
    for txt_path in sorted(RAG_DOCS_DIR.glob("*.txt")):
        raw = txt_path.read_text(encoding="utf-8").strip()
        if not raw:
            continue
        crop_guess = next(
            (c for c in CROP_ALIASES if c in txt_path.stem.lower()),
            "general",
        )
        for para in [p.strip() for p in raw.split("\n\n") if p.strip()]:
            rag_doc_records.append(
                {
                    "source": txt_path.name,
                    "crop": crop_guess,
                    "text": para,
                }
            )
    if rag_doc_records:
        rag_doc_vectorizer = TfidfVectorizer(stop_words="english")
        rag_doc_matrix = rag_doc_vectorizer.fit_transform(
            [f"{r['crop']} {r['text']}" for r in rag_doc_records]
        )

gemini_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
rag_llm = (
    ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2, api_key=gemini_api_key)
    if gemini_api_key
    else None
)

RAG_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are CropGuard Agri-Advisor for Telangana farmers. "
        "Use the retrieved agronomic context below to provide clear, practical, structured guidance. "
        "Remind the farmer to verify exact leaf symptoms with the '{yolo_model}' YOLOv8 scanner or local PJTAU extension guidance when helpful.\n\n"
        "Retrieved Context:\n{context}",
    ),
    ("human", "Crop: {crop} | Category: {category}\nQuestion: {query}"),
])


def retrieve_rag_context(
    query: str, detected_crop: Optional[str], k: int = 3
) -> Tuple[str, List[Dict[str, str]]]:
    if rag_vectorstore is not None:
        docs = []
        if detected_crop:
            try:
                docs = rag_vectorstore.similarity_search(query, k=k, filter={"crop": detected_crop})
            except Exception:
                docs = []

        if len(docs) < 2:
            extra = rag_vectorstore.similarity_search(query, k=k)
            seen = {d.page_content for d in docs}
            for d in extra:
                if d.page_content not in seen:
                    docs.append(d)
                    seen.add(d.page_content)
                if len(docs) >= k:
                    break

        sources: List[Dict[str, str]] = []
        context_parts: List[str] = []
        for doc in docs[:k]:
            src = str(doc.metadata.get("source", "knowledge_base"))
            crop_meta = str(doc.metadata.get("crop", "general"))
            snippet = " ".join(doc.page_content.split())[:220]
            sources.append({"source": src, "crop": crop_meta, "snippet": snippet})
            context_parts.append(f"[{src} | crop={crop_meta}]\n{doc.page_content}")

        return "\n\n".join(context_parts), sources

    if not rag_doc_records or rag_doc_vectorizer is None or rag_doc_matrix is None:
        return "", []

    q_tfidf = rag_doc_vectorizer.transform([f"{detected_crop or ''} {query}"])
    sims = cosine_similarity(q_tfidf, rag_doc_matrix).ravel()
    if detected_crop:
        for idx, rec in enumerate(rag_doc_records):
            if rec["crop"] == detected_crop:
                sims[idx] += 0.25

    top_indices = np.argsort(sims)[::-1][:k]
    sources = []
    context_parts = []
    for idx in top_indices:
        rec = rag_doc_records[int(idx)]
        snippet = " ".join(rec["text"].split())[:220]
        sources.append({"source": rec["source"], "crop": rec["crop"], "snippet": snippet})
        context_parts.append(f"[{rec['source']} | crop={rec['crop']}]\n{rec['text']}")

    return "\n\n".join(context_parts), sources


app = FastAPI(title="CropGuard AI - NLP, RAG & History API", version="1.5")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    query: str
    session_id: Optional[str] = "default"
    search_history: Optional[List[str]] = None


class DetectionRecordInput(BaseModel):
    id: Optional[str] = None
    session_id: Optional[str] = "default"
    filename: Optional[str] = None
    selected_crop: Optional[str] = "auto"
    model_used: str
    confidence_threshold_used: float = 0.35
    total_detections: int = 0
    detections: List[Dict[str, Any]] = []
    notes: Optional[str] = None
    verified_disease: Optional[str] = None


class DetectionUpdateInput(BaseModel):
    selected_crop: Optional[str] = None
    verified_disease: Optional[str] = None
    notes: Optional[str] = None
    detections: Optional[List[Dict[str, Any]]] = None


@app.get("/")
@app.get("/health")
def health_check():
    return {
        "service": "nlp_api",
        "status": "online",
        "categories": list(intent_clf.classes_),
        "rag_vectorstore_loaded": rag_vectorstore is not None,
        "rag_doc_chunks_loaded": len(rag_doc_records),
        "rag_llm_enabled": rag_llm is not None,
        "stored_chats": len(_read_jsonl(CHAT_LOG_PATH)),
        "stored_detections": len(_read_jsonl(DETECTION_LOG_PATH)),
    }


@app.post("/api/nlp/chat")
def classify_and_chat(req: ChatRequest):
    session_id = req.session_id or "default"
    past_chats = get_recent_chats(session_id=session_id, limit=6)
    past_scans = list_detection_records(session_id=session_id, limit=5)

    q_tokens = set(re.findall(r"[a-z]+", req.query.lower().replace("_", " ")))
    q_vec = tfidf_vec.transform([preprocess_text(req.query)])

    probs = intent_clf.predict_proba(q_vec)[0]
    raw_category = str(intent_clf.classes_[probs.argmax()])
    raw_prob = round(float(probs.max()), 4)
    raw_crop = detect_crop(req.query)

    is_agri = is_agriculture_query(req.query, raw_crop, raw_category)

    if not is_agri:
        off_topic_reply = (
            "I can only help with chat regarding agriculture—such as crop diseases, "
            "soil and fertilizer guidance, irrigation, pests, or Telangana farming."
        )
        chat_entry = {
            "id": str(uuid.uuid4()),
            "session_id": session_id,
            "timestamp": utc_now(),
            "query": req.query,
            "is_agricultural": False,
            "detected_crop": None,
            "predicted_category": "Off-Topic / Non-Agriculture",
            "confidence": 0.0,
            "relevant_section": None,
            "suggested_yolo_model": None,
            "context_scan_used": None,
            "response": off_topic_reply,
            "retrieved_sources": [],
            "internal_debug": {
                "raw_intent_category": raw_category,
                "raw_intent_confidence": raw_prob,
                "history_records_checked": len(past_chats) + len(past_scans),
            },
        }
        append_chat_record(chat_entry)
        return {
            **chat_entry,
            "history_context_used": 0,
        }

    category = raw_category
    if category == "Other / General" and q_tokens.intersection(DISEASE_SYMPTOMS):
        category = "Crop Disease"

    routed_section = section_router.get(category, DEFAULT_SECTIONS["Other / General"])

    # Prefer crop in current query; fall back to recent agricultural chat or scan crop if omitted
    detected_crop = raw_crop
    if not detected_crop:
        for past in reversed(past_chats):
            if past.get("is_agricultural", True) and past.get("detected_crop") and past["detected_crop"] != "general":
                detected_crop = past["detected_crop"]
                break
    if not detected_crop and past_scans:
        scan_crop = (past_scans[0].get("selected_crop") or "").lower()
        if scan_crop in CROP_ALIASES:
            detected_crop = scan_crop

    matched_scan_label: Optional[str] = None
    matched_scan_conf: float = 0.0
    if past_scans and detected_crop:
        top_scan = past_scans[0]
        scan_crop = (top_scan.get("selected_crop") or "").lower()
        det_names: List[str] = []
        for det in top_scan.get("detections", []):
            if det.get("disease_class"):
                det_names.append(str(det["disease_class"]).replace("_", " "))
            try:
                matched_scan_conf = max(matched_scan_conf, float(det.get("confidence", 0.0)))
            except (TypeError, ValueError):
                pass
        if scan_crop == detected_crop or any(detected_crop in d.lower() for d in det_names):
            matched_scan_label = ", ".join(det_names) if det_names else scan_crop.capitalize()

    context_snippets: List[str] = [req.query]
    for item in past_chats:
        if item.get("is_agricultural", True) and item.get("query"):
            context_snippets.append(item["query"])
    for term in (req.search_history or [])[-6:]:
        if term:
            context_snippets.append(term)
    if matched_scan_label:
        context_snippets.append(matched_scan_label)

    enriched_text = " ".join(context_snippets).replace("_", " ")
    ctx_vec = tfidf_vec.transform([preprocess_text(enriched_text)])

    yolo_model = suggest_crop_detector(detected_crop) or "plantdoc"
    rag_context, retrieved_sources = retrieve_rag_context(req.query, detected_crop, k=3)
    grounded_confidence = compute_grounded_confidence(
        is_agri=True,
        model_prob=raw_prob,
        detected_crop=detected_crop,
        matched_scan_conf=matched_scan_conf,
        retrieved_sources=retrieved_sources,
    )

    advisory = ""
    if rag_llm is not None and rag_context:
        try:
            chain = RAG_PROMPT | rag_llm
            ai_msg = chain.invoke(
                {
                    "context": rag_context,
                    "crop": detected_crop or "general",
                    "category": category,
                    "query": req.query,
                    "yolo_model": yolo_model,
                }
            )
            advisory = str(ai_msg.content).strip()
        except Exception:
            advisory = ""

    if not advisory and kb_df is not None and kb_matrix is not None:
        mask = pd.Series(True, index=kb_df.index)
        if detected_crop:
            aliases = CROP_ALIASES[detected_crop]
            pattern = r"\b(?:" + "|".join(aliases) + r")\b"
            crop_mask = kb_df["search_blob"].str.contains(pattern, regex=True)
            if crop_mask.any():
                mask &= crop_mask

        cat_mask = mask & (kb_df["final_category"] == category)
        if cat_mask.any():
            mask = cat_mask

        candidate_idx = np.where(mask.to_numpy())[0]
        if len(candidate_idx) > 0:
            q_sims = cosine_similarity(q_vec, kb_matrix[candidate_idx]).ravel()
            c_sims = cosine_similarity(ctx_vec, kb_matrix[candidate_idx]).ravel()
            blended_sims = 0.7 * q_sims + 0.3 * c_sims
            best_local = int(blended_sims.argmax())
            if blended_sims[best_local] >= 0.20:
                advisory = clean_advisory_text(str(kb_df.loc[candidate_idx[best_local], "response"]))

    if not advisory:
        if category == "Crop Disease":
            advisory = build_disease_advisory(req.query, detected_crop, yolo_model)
        else:
            crop_label = detected_crop.capitalize() if detected_crop else "crop"
            advisory = (
                f"Routed to {routed_section} for {crop_label}. "
                "Provide crop variety, growth stage, or upload a leaf image for tailored guidance."
            )

    chat_entry = {
        "id": str(uuid.uuid4()),
        "session_id": session_id,
        "timestamp": utc_now(),
        "query": req.query,
        "is_agricultural": True,
        "detected_crop": detected_crop or "general",
        "predicted_category": category,
        "confidence": grounded_confidence,
        "relevant_section": routed_section,
        "suggested_yolo_model": yolo_model if detected_crop else None,
        "context_scan_used": matched_scan_label,
        "response": advisory,
        "retrieved_sources": retrieved_sources,
        "internal_debug": {
            "raw_intent_category": raw_category,
            "raw_intent_confidence": raw_prob,
            "matched_scan_confidence": round(matched_scan_conf, 4) if matched_scan_conf else None,
            "rag_sources_count": len(retrieved_sources),
        },
    }
    append_chat_record(chat_entry)

    return {
        **chat_entry,
        "history_context_used": len(past_chats) + (1 if matched_scan_label else 0),
    }


@app.get("/api/history/chats")
def get_chat_history(session_id: Optional[str] = None, limit: int = 25):
    return {"items": get_recent_chats(session_id=session_id, limit=limit)}


@app.post("/api/history/detections")
def create_or_save_detection(payload: DetectionRecordInput):
    record = payload.model_dump()
    record["id"] = payload.id or str(uuid.uuid4())
    record["session_id"] = payload.session_id or "default"
    saved = upsert_detection_record(record)
    return {"item": saved}


@app.get("/api/history/detections")
def get_detections(session_id: Optional[str] = None, limit: int = 25):
    return {"items": list_detection_records(session_id=session_id, limit=limit)}


@app.patch("/api/history/detections/{scan_id}")
def update_detection(scan_id: str, updates: DetectionUpdateInput):
    with _store_lock:
        items = _read_jsonl(DETECTION_LOG_PATH)
        for idx, item in enumerate(items):
            if item.get("id") == scan_id:
                patch = {k: v for k, v in updates.model_dump().items() if v is not None}
                if "verified_disease" in patch and patch["verified_disease"]:
                    patch["user_verified"] = True
                items[idx] = {**item, **patch, "updated_at": utc_now()}
                _write_jsonl(DETECTION_LOG_PATH, items)
                return {"item": items[idx]}
    raise HTTPException(status_code=404, detail=f"Detection record '{scan_id}' not found.")