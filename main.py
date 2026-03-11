from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import bcrypt
import tempfile
import os
import shutil

from database import (
    init_db, generate_company_id,
    save_admin, get_admin_by_company_id, get_admin_by_phone,
    save_voiceprint, get_voiceprint, has_voiceprint,
    save_verification, get_verification_history
)
from voice_engine import get_embedding, full_verify

app = FastAPI(title="ShieldVoice API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize DB on startup
init_db()

# Serve static files from the 'frontend' directory for CSS/JS/Assets if needed
app.mount("/frontend", StaticFiles(directory="frontend"), name="frontend")

@app.get("/")
async def root():
    return FileResponse("frontend/index.html")


# ─────────────────────────────────────────────
#  ADMIN REGISTRATION
# ─────────────────────────────────────────────
@app.post("/api/register")
async def register(
    owner_name: str = Form(...),
    business_name: str = Form(...),
    industry: str = Form(...),
    phone: str = Form(...),
    password: str = Form(...),
):
    # Check if phone already registered
    existing = get_admin_by_phone(phone)
    if existing:
        raise HTTPException(status_code=400, detail="Phone number already registered.")

    # Generate company ID
    company_id = generate_company_id(business_name, industry)

    # Hash password
    password_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()

    # Save to DB
    save_admin(company_id, owner_name, business_name, industry, phone, password_hash)

    return {
        "success": True,
        "company_id": company_id,
        "owner_name": owner_name,
        "business_name": business_name,
        "message": f"Registration successful! Your Company ID is {company_id}"
    }


# ─────────────────────────────────────────────
#  ADMIN LOGIN
# ─────────────────────────────────────────────
@app.post("/api/login")
async def login(
    company_id: str = Form(...),
    password: str = Form(...),
):
    admin = get_admin_by_company_id(company_id)
    if not admin:
        raise HTTPException(status_code=404, detail="Company ID not found.")

    if not bcrypt.checkpw(password.encode(), admin["password_hash"].encode()):
        raise HTTPException(status_code=401, detail="Incorrect password.")

    voiceprint_enrolled = has_voiceprint(company_id)

    return {
        "success": True,
        "company_id": company_id,
        "owner_name": admin["owner_name"],
        "business_name": admin["business_name"],
        "industry": admin["industry"],
        "voiceprint_enrolled": voiceprint_enrolled,
    }


# ─────────────────────────────────────────────
#  VOICE ENROLLMENT (Admin uploads real voice)
# ─────────────────────────────────────────────
@app.post("/api/enroll")
async def enroll(
    company_id: str = Form(...),
    audio: UploadFile = File(...),
):
    admin = get_admin_by_company_id(company_id)
    if not admin:
        raise HTTPException(status_code=404, detail="Company ID not found.")

    # Save uploaded file temporarily
    suffix = os.path.splitext(audio.filename)[-1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(audio.file, tmp)
        tmp_path = tmp.name

    try:
        embedding = get_embedding(tmp_path)
        save_voiceprint(company_id, embedding)
    finally:
        os.unlink(tmp_path)

    return {
        "success": True,
        "message": f"Voiceprint enrolled successfully for {admin['owner_name']}.",
        "company_id": company_id,
    }


# ─────────────────────────────────────────────
#  VOICE VERIFICATION (Employee uploads suspicious call)
# ─────────────────────────────────────────────
@app.post("/api/verify")
async def verify(
    company_id: str = Form(...),
    audio: UploadFile = File(...),
):
    # Check company exists
    admin = get_admin_by_company_id(company_id)
    if not admin:
        raise HTTPException(status_code=404, detail="Company ID not found.")

    # Check voiceprint enrolled
    enrolled_embedding = get_voiceprint(company_id)
    if enrolled_embedding is None:
        raise HTTPException(status_code=400, detail="No voiceprint enrolled for this company yet. Ask the admin to enroll first.")

    # Save uploaded file temporarily
    suffix = os.path.splitext(audio.filename)[-1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(audio.file, tmp)
        tmp_path = tmp.name

    try:
        result = full_verify(enrolled_embedding, tmp_path)
    finally:
        os.unlink(tmp_path)

    # Save to audit log
    save_verification(
        company_id,
        result["similarity_score"],
        result["anomaly_score"],
        result["risk_level"],
        result["verdict"],
    )

    return {
        "success": True,
        "company_id": company_id,
        "owner_name": admin["owner_name"],
        "business_name": admin["business_name"],
        **result,
    }


# ─────────────────────────────────────────────
#  VERIFICATION HISTORY (Admin dashboard)
# ─────────────────────────────────────────────
@app.get("/api/history/{company_id}")
async def history(company_id: str):
    admin = get_admin_by_company_id(company_id)
    if not admin:
        raise HTTPException(status_code=404, detail="Company ID not found.")

    logs = get_verification_history(company_id)
    return {
        "success": True,
        "company_id": company_id,
        "business_name": admin["business_name"],
        "history": logs,
    }


# ─────────────────────────────────────────────
#  HEALTH CHECK
# ─────────────────────────────────────────────
@app.get("/api/health")
def health():
    return {"status": "ShieldVoice API is running"}