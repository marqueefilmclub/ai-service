import os
import tempfile
import logging
import requests
from typing import Optional, List
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl
import psycopg2
import psycopg2.extras
from psycopg2.pool import SimpleConnectionPool
from dotenv import load_dotenv
from deepface import DeepFace

# Load configurations
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ai-service")

app = FastAPI(
    title="Revela / Spotme AI Face Recognition Service",
    description="Python microservice powered by FastAPI, DeepFace (RetinaFace + ArcFace) and pgvector for Supabase.",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_headers=["*"],
    allow_methods=["*"]
)

# Connect to database via pooling
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    logger.error("Missing DATABASE_URL environment variable! Database connection will fail.")
    db_pool = None
else:
    try:
        # Create connection pool
        db_pool = SimpleConnectionPool(
            minconn=1,
            maxconn=15,
            dsn=DATABASE_URL
        )
        logger.info("Successfully established PostgreSQL connection pool.")
    except Exception as e:
        logger.exception("Failed to initialize database connection pool:")
        db_pool = None

# Input schemas
class IndexRequest(BaseModel):
    photo_id: str
    event_id: str
    image_url: HttpUrl

class SearchRequest(BaseModel):
    event_id: str
    selfie_url: HttpUrl
    threshold: Optional[float] = 0.65 # Cosine Similarity threshold (1 - Cosine Distance)

def get_db_connection():
    if not db_pool:
        raise HTTPException(status_code=500, detail="Database connection pool unconfigured.")
    try:
        return db_pool.getconn()
    except Exception as e:
        logger.error(f"Failed to acquire DB connection: {e}")
        raise HTTPException(status_code=500, detail="Database connection unavailable.")

def release_db_connection(conn):
    if db_pool and conn:
        db_pool.putconn(conn)

def download_image(url: str) -> str:
    """Downloads image to a temporary file and returns the path."""
    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        
        # Create a temp file
        temp_dir = tempfile.gettempdir()
        _, ext = os.path.splitext(url.split('?')[0])
        if not ext or len(ext) > 5:
            ext = ".jpg" # Default fallback
            
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=ext, dir=temp_dir)
        temp_file.write(response.content)
        temp_file.close()
        return temp_file.name
    except Exception as e:
        logger.error(f"Error downloading image from {url}: {e}")
        raise HTTPException(status_code=400, detail=f"Failed to download image: {str(e)}")

def cleanup_file(filepath: str):
    """Removes a file safely from disk."""
    if filepath and os.path.exists(filepath):
        try:
            os.remove(filepath)
            logger.info(f"Cleaned up temp file: {filepath}")
        except Exception as e:
            logger.warning(f"Failed to delete temp file {filepath}: {e}")

# Pre-warm model on startup
@app.on_event("startup")
def prewarm_models():
    """Forces DeepFace to download and warm up ArcFace and RetinaFace weights on launch."""
    logger.info("Initializing models...")
    try:
        # Create a tiny dummy black square for pre-warming
        import numpy as np
        import cv2
        dummy_img = np.zeros((112, 112, 3), dtype=np.uint8)
        
        # Run a represent represent represent to warm weights
        DeepFace.represent(
            img_path=dummy_img,
            model_name="ArcFace",
            detector_backend="skip", # skip detector for prewarm to save time
            enforce_detection=False
        )
        logger.info("DeepFace models loaded and warmed successfully.")
    except Exception as e:
        logger.warning(f"Model pre-warm warning (expected if downloading weights): {e}")

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "database_connected": db_pool is not None,
        "preloaded_models": ["ArcFace", "RetinaFace"]
    }

@app.post("/index")
def index_photo(payload: IndexRequest, background_tasks: BackgroundTasks):
    """
    Photographer uploads a photo:
    Downloads image, runs RetinaFace + ArcFace, and stores 512-dim embeddings in Supabase pgvector.
    """
    temp_path = download_image(str(payload.image_url))
    background_tasks.add_task(cleanup_file, temp_path)

    conn = None
    try:
        logger.info(f"Processing photo {payload.photo_id} for event {payload.event_id}")
        
        # 1. Run face representation extraction
        # deepface represent returns a list of faces detected with their embeddings & coordinates
        faces = DeepFace.represent(
            img_path=temp_path,
            model_name="ArcFace",
            detector_backend="retinaface",
            enforce_detection=False
        )
        
        if not faces or (len(faces) == 1 and faces[0].get("facial_area", {}).get("w", 0) == 0):
            logger.info(f"No faces detected in photo {payload.photo_id}")
            return {
                "success": True,
                "faces_detected": 0,
                "message": "No faces detected in the provided image."
            }

        logger.info(f"Detected {len(faces)} face(s) in photo {payload.photo_id}")

        # 2. Open DB connection and insert embeddings
        conn = get_db_connection()
        cur = conn.cursor()
        
        inserted_count = 0
        for face in faces:
            embedding = face["embedding"]
            bbox = face["facial_area"] # coordinates: x, y, w, h
            confidence = face.get("face_confidence", 1.0)
            
            # Filter extremely low confidence false detections if retinaface has confidence
            if confidence < 0.1:
                continue

            # Embeddings list must have length 512 for ArcFace
            if len(embedding) != 512:
                logger.error(f"Incorrect embedding dimensions! Expected 512, got {len(embedding)}")
                continue

            # Convert embedding list to standard pgvector format string: '[0.1, 0.2, ...]'
            vector_str = "[" + ",".join(map(str, embedding)) + "]"
            
            # Serialize bbox coordinates to JSON
            import json
            bbox_json = json.dumps(bbox)

            cur.execute(
                """
                INSERT INTO public.face_embeddings (photo_id, event_id, embedding, bounding_box)
                VALUES (%s, %s, %s::vector, %s)
                """,
                (payload.photo_id, payload.event_id, vector_str, bbox_json)
            )
            inserted_count += 1
            
        conn.commit()
        cur.close()
        
        logger.info(f"Successfully indexed {inserted_count} face embeddings for photo {payload.photo_id}")
        return {
            "success": True,
            "faces_detected": inserted_count,
            "photo_id": payload.photo_id
        }

    except Exception as e:
        if conn:
            conn.rollback()
        logger.exception(f"Error indexing photo {payload.photo_id}:")
        raise HTTPException(status_code=500, detail=f"Indexing failed: {str(e)}")
    finally:
        release_db_connection(conn)

@app.post("/search")
def search_selfie(payload: SearchRequest, background_tasks: BackgroundTasks):
    """
    Guest uploads a selfie:
    Extracts ArcFace embedding from selfie, runs pgvector similarity search, and returns matched photo details.
    """
    temp_path = download_image(str(payload.selfie_url))
    background_tasks.add_task(cleanup_file, temp_path)

    conn = None
    try:
        logger.info(f"Searching matches in event {payload.event_id} using selfie")

        # 1. Generate ArcFace embedding for the selfie
        faces = DeepFace.represent(
            img_path=temp_path,
            model_name="ArcFace",
            detector_backend="retinaface",
            enforce_detection=False
        )

        if not faces:
            raise HTTPException(status_code=400, detail="No faces detected in the uploaded selfie. Try again with a clearer image.")

        # Find the largest/most prominent face in the selfie if multiple exist
        selfie_face = max(faces, key=lambda f: f.get("facial_area", {}).get("w", 0) * f.get("facial_area", {}).get("h", 0))
        embedding = selfie_face["embedding"]

        if len(embedding) != 512:
            raise HTTPException(status_code=500, detail="Generated selfie embedding has invalid dimensions.")

        vector_str = "[" + ",".join(map(str, embedding)) + "]"
        
        # 2. Calculate thresholds:
        # pgvector Cosine Distance operator is `<=>`
        # Cosine Similarity is `1 - Cosine Distance`.
        # Threshold: 1 - cosine_distance >= threshold  -->  cosine_distance <= 1 - threshold
        dist_threshold = 1.0 - payload.threshold
        logger.info(f"Performing pgvector search with Cosine Similarity threshold >= {payload.threshold} (distance <= {dist_threshold})")

        # 3. Query PostgreSQL to run vector similarity matches scoped by event
        conn = get_db_connection()
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor if hasattr(psycopg2.extras, 'RealDictCursor') else None)
        
        # Use simple psycopg2 dictionary loading or standard list fetching if RealDictCursor isn't explicitly imported
        # Let's perform query
        cur.execute(
            """
            SELECT 
              ep.id,
              ep.storage_path,
              ep.public_url,
              ep.original_filename,
              ep.uploaded_at,
              1 - (fe.embedding <=> %s::vector) AS similarity
            FROM public.face_embeddings fe
            JOIN public.event_photos ep ON ep.id = fe.photo_id
            WHERE fe.event_id = %s
              AND (fe.embedding <=> %s::vector) <= %s
            ORDER BY fe.embedding <=> %s::vector ASC
            LIMIT 50
            """,
            (vector_str, payload.event_id, vector_str, dist_threshold, vector_str)
        )
        
        rows = cur.fetchall()
        cur.close()

        # Format rows neatly (avoid duplicate photos if multiple faces from the same photo match!)
        seen_photos = set()
        unique_matches = []

        for row in rows:
            # Row mapping (supporting RealDictCursor or tuple)
            if isinstance(row, dict):
                photo_id = row["id"]
                storage_path = row["storage_path"]
                public_url = row["public_url"]
                original_filename = row["original_filename"]
                uploaded_at = row["uploaded_at"]
                similarity = float(row["similarity"])
            else:
                # Fallback tuple
                photo_id, storage_path, public_url, original_filename, uploaded_at, similarity = row
                uploaded_at = str(uploaded_at)
                similarity = float(similarity)

            if photo_id not in seen_photos:
                seen_photos.add(photo_id)
                unique_matches.append({
                    "id": photo_id,
                    "storage_path": storage_path,
                    "public_url": public_url,
                    "original_filename": original_filename,
                    "uploaded_at": str(uploaded_at),
                    "similarity": similarity
                })

        logger.info(f"Found {len(unique_matches)} unique matching photos for guest in event {payload.event_id}")
        return {
            "success": True,
            "count": len(unique_matches),
            "matches": unique_matches
        }

    except HTTPException as he:
        raise he
    except Exception as e:
        logger.exception(f"Error matching selfie in event {payload.event_id}:")
        raise HTTPException(status_code=500, detail=f"Similarity search failed: {str(e)}")
    finally:
        release_db_connection(conn)
