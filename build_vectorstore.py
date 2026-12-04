from pathlib import Path
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_ROOT = Path(__file__).resolve().parent
NLP_DIR = PROJECT_ROOT / "models_nlp"
RAG_DOCS_DIR = PROJECT_ROOT / "rag_docs"
VECTORSTORE_DIR = NLP_DIR / "vectorstore"

KB_CSV_CANDIDATES = [
    NLP_DIR / "farmerchat_v7_reviewed.csv",
    PROJECT_ROOT / "raw" / "05_FarmerChat_NLP" / "farmerchat_v7_reviewed.csv",
]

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


def detect_crop_tag(text: str) -> str:
    lower = text.lower().replace("_", " ")
    for crop, aliases in CROP_ALIASES.items():
        for alias in aliases:
            if alias in lower:
                return crop
    return "general"


def load_csv_documents() -> list[Document]:
    csv_path = next((p for p in KB_CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        print("Warning: farmerchat_v7_reviewed.csv not found; skipping CSV documents.")
        return []

    df = pd.read_csv(csv_path)
    if not {"query", "response"}.issubset(df.columns):
        print(f"Warning: {csv_path} missing required columns; skipping.")
        return []

    df = df.dropna(subset=["query", "response"]).reset_index(drop=True)
    docs: list[Document] = []
    for idx, row in df.iterrows():
        q = str(row["query"]).strip()
        a = str(row["response"]).replace("[XXX]", "Farmer").strip()
        if not q or not a:
            continue
        cat = (
            str(row["final_category"]).strip()
            if "final_category" in df.columns and pd.notna(row["final_category"])
            else "General"
        )
        content = f"Question: {q}\nAdvisory: {a}"
        docs.append(
            Document(
                page_content=content,
                metadata={
                    "source": csv_path.name,
                    "row_id": int(idx),
                    "category": cat,
                    "crop": detect_crop_tag(content),
                },
            )
        )
    print(f"Loaded {len(docs)} Q&A records from {csv_path.name}")
    return docs


def load_rag_doc_chunks() -> list[Document]:
    if not RAG_DOCS_DIR.exists():
        print(f"Note: {RAG_DOCS_DIR} does not exist; skipping .txt advisory files.")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    docs: list[Document] = []
    for file_path in sorted(RAG_DOCS_DIR.glob("*.txt")):
        raw_text = file_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            continue
        crop_tag = detect_crop_tag(f"{file_path.stem} {raw_text[:250]}")
        chunks = splitter.split_text(raw_text)
        for chunk_idx, chunk in enumerate(chunks):
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "source": file_path.name,
                        "chunk_id": chunk_idx,
                        "category": "Crop Disease",
                        "crop": crop_tag,
                    },
                )
            )
        print(f"Loaded {len(chunks)} chunks from {file_path.name} (crop={crop_tag})")
    return docs


def main() -> None:
    all_docs = load_csv_documents() + load_rag_doc_chunks()
    if not all_docs:
        raise RuntimeError("No documents found to index in FAISS.")

    print(f"Total documents/chunks to embed: {len(all_docs)}")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    vectorstore = FAISS.from_documents(all_docs, embeddings)
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(VECTORSTORE_DIR))
    print(f"Successfully saved FAISS vector store to: {VECTORSTORE_DIR}")


if __name__ == "__main__":
    main()
