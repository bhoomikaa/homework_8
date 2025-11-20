# dag_bhoomika_pinecone_medium.py
from airflow import DAG
from airflow.decorators import task
from airflow.models import Variable
from airflow.utils.trigger_rule import TriggerRule
from datetime import datetime
import os, math, json
import pandas as pd
import requests

from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

# ---- Config (Airflow Variables + sensible defaults) ----
DATA_URL = Variable.get(
    "bhoomika_medium_data_url",
    default_var="https://s3-geospatial.s3.us-west-2.amazonaws.com/medium_data.csv",
)
PINECONE_API_KEY = Variable.get("pinecone_api_key1")
INDEX_NAME = Variable.get("pinecone_index_name", default_var="semantic-search-fast")

MODEL_NAME = Variable.get("st_model_name", default_var="sentence-transformers/all-MiniLM-L6-v2")
INDEX_DIM = int(Variable.get("pinecone_index_dim", default_var="384"))
INDEX_METRIC = Variable.get("pinecone_index_metric", default_var="dotproduct")
INDEX_REGION = Variable.get("pinecone_region", default_var="us-east-1")

# Local paths (kept small & explicit)
BASE_DIR = "/opt/airflow/include/bhoomika"
RAW_CSV = f"{BASE_DIR}/medium_data.csv"
PROC_PARQUET = f"{BASE_DIR}/medium_proc.parquet"

def pc_client() -> Pinecone:
    return Pinecone(api_key=PINECONE_API_KEY)

def _mkdir():
    os.makedirs(BASE_DIR, exist_ok=True)

with DAG(
    dag_id="pinecone_medium_bhoomika",
    start_date=datetime(2025, 10, 1),
    schedule=None,
    catchup=False,
    tags=["pinecone", "sentence-transformers", "bhoomika"],
) as dag:

    @task
    def fetch():
        _mkdir()
        r = requests.get(DATA_URL, timeout=60)
        r.raise_for_status()
        with open(RAW_CSV, "wb") as f:
            f.write(r.content)
        df = pd.read_csv(RAW_CSV)
        print(f"[BHOOMIKA] downloaded rows: {len(df)}")
        return RAW_CSV  # small XCom

    @task
    def prep(csv_path: str):
        df = pd.read_csv(csv_path)

        # Ensure required columns; fill safe defaults
        for c in ("title", "subtitle"):
            if c not in df.columns:
                df[c] = ""

        # Primary key as string
        if "id" not in df.columns:
            df["id"] = range(1, len(df) + 1)
        df["id"] = df["id"].astype(str)

        # Metadata dict: title + subtitle
        df["metadata"] = (
            df[["title", "subtitle"]]
            .fillna("")
            .agg(lambda r: {"title": (r["title"] + " " + r["subtitle"]).strip()}, axis=1)
        )

        # De-dup by id to avoid accidental double upserts
        before = len(df)
        df = df.drop_duplicates(subset=["id"])
        print(f"[BHOOMIKA] deduped: {before - len(df)} rows")

        _mkdir()
        df.to_parquet(PROC_PARQUET, index=False)
        print(f"[BHOOMIKA] processed rows: {len(df)}")
        return PROC_PARQUET

    @task
    def ensure_index():
        pc = pc_client()
        names = [i["name"] for i in pc.list_indexes()]
        if INDEX_NAME in names:
            # Leave existing (faster iterative runs). Comment next line to recreate each time.
            print(f"[BHOOMIKA] index exists: {INDEX_NAME}")
            return INDEX_NAME

        pc.create_index(
            name=INDEX_NAME,
            dimension=INDEX_DIM,
            metric=INDEX_METRIC,
            spec=ServerlessSpec(cloud="aws", region=INDEX_REGION),
        )
        print(f"[BHOOMIKA] index created: {INDEX_NAME}")
        return INDEX_NAME

    @task
    def embed_and_upsert(proc_path: str, index_name: str):
        df = pd.read_parquet(proc_path)

        # Build input texts from metadata
        texts = [m.get("title", "") if isinstance(m, dict) else "" for m in df["metadata"]]

        model = SentenceTransformer(MODEL_NAME)
        # Batch encode to keep memory steady
        BATCH = 256
        all_vecs = []
        for i in range(0, len(texts), BATCH):
            chunk = texts[i : i + BATCH]
            emb = model.encode(chunk, show_progress_bar=False, batch_size=64)
            # ensure lists (jsonable)
            all_vecs.extend([e.tolist() for e in emb])

        df["values"] = all_vecs

        pc = pc_client()
        index = pc.Index(index_name)

        # Upsert in small pages
        PAGE = 100
        total = len(df)
        for p in range(math.ceil(total / PAGE)):
            part = df.iloc[p * PAGE : (p + 1) * PAGE]
            items = [
                {"id": rid, "values": vec, "metadata": meta if isinstance(meta, dict) else {}}
                for rid, vec, meta in part[["id", "values", "metadata"]].itertuples(index=False)
            ]
            index.upsert(vectors=items)
        print(f"[BHOOMIKA] upserted: {total}")

    @task(trigger_rule=TriggerRule.ALL_SUCCESS)
    def probe_search():
        pc = pc_client()
        index = pc.Index(INDEX_NAME)

        model = SentenceTransformer(MODEL_NAME)
        query_text = "ethics in artificial intelligence"
        qv = model.encode(query_text).tolist()

        res = index.query(vector=qv, top_k=5, include_metadata=True, include_values=False)
        print("[BHOOMIKA] query:", query_text)
        for m in (res.get("matches") or []):
            title = (m.get("metadata") or {}).get("title")
            print(f"  -> {m.get('id')} | {title}")

    data = fetch()
    processed = prep(data)
    idx = ensure_index()
    upserted = embed_and_upsert(processed, idx)
    upserted >> probe_search()