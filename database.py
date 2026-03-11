import sqlite3
import numpy as np
import random

DB_PATH = "shieldvoice.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS admins (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            company_id    TEXT UNIQUE NOT NULL,
            owner_name    TEXT NOT NULL,
            business_name TEXT NOT NULL,
            industry      TEXT NOT NULL,
            phone         TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS voiceprints (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            company_id  TEXT UNIQUE NOT NULL,
            embedding   BLOB NOT NULL,
            enrolled_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (company_id) REFERENCES admins(company_id)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS verifications (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            company_id    TEXT NOT NULL,
            similarity    REAL,
            anomaly_score INTEGER,
            risk_level    TEXT,
            verdict       TEXT,
            verified_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (company_id) REFERENCES admins(company_id)
        )
    """)

    conn.commit()
    conn.close()


def generate_company_id(business_name: str, industry: str) -> str:
    biz_code = business_name.strip()[:3].upper()
    industry_code = industry.strip()[:2].upper()
    random_digits = random.randint(1000, 9999)
    return f"{biz_code}-{industry_code}-{random_digits}"


def save_admin(company_id, owner_name, business_name, industry, phone, password_hash):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO admins (company_id, owner_name, business_name, industry, phone, password_hash)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (company_id, owner_name, business_name, industry, phone, password_hash))
    conn.commit()
    conn.close()


def get_admin_by_company_id(company_id: str):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM admins WHERE company_id = ?", (company_id,))
    row = cursor.fetchone()
    conn.close()
    if row:
        return {
            "id": row[0],
            "company_id": row[1],
            "owner_name": row[2],
            "business_name": row[3],
            "industry": row[4],
            "phone": row[5],
            "password_hash": row[6],
        }
    return None


def get_admin_by_phone(phone: str):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM admins WHERE phone = ?", (phone,))
    row = cursor.fetchone()
    conn.close()
    if row:
        return {
            "id": row[0],
            "company_id": row[1],
            "owner_name": row[2],
            "business_name": row[3],
            "industry": row[4],
            "phone": row[5],
            "password_hash": row[6],
        }
    return None


def save_voiceprint(company_id: str, embedding: np.ndarray):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    embedding_bytes = embedding.astype(np.float32).tobytes()
    cursor.execute("""
        INSERT OR REPLACE INTO voiceprints (company_id, embedding)
        VALUES (?, ?)
    """, (company_id, embedding_bytes))
    conn.commit()
    conn.close()


def get_voiceprint(company_id: str):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT embedding FROM voiceprints WHERE company_id = ?", (company_id,))
    row = cursor.fetchone()
    conn.close()
    if row is None:
        return None
    return np.frombuffer(row[0], dtype=np.float32)


def has_voiceprint(company_id: str) -> bool:
    return get_voiceprint(company_id) is not None


def save_verification(company_id, similarity, anomaly_score, risk_level, verdict):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO verifications (company_id, similarity, anomaly_score, risk_level, verdict)
        VALUES (?, ?, ?, ?, ?)
    """, (company_id, similarity, anomaly_score, risk_level, verdict))
    conn.commit()
    conn.close()


def get_verification_history(company_id: str):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT similarity, anomaly_score, risk_level, verdict, verified_at
        FROM verifications WHERE company_id = ?
        ORDER BY verified_at DESC LIMIT 20
    """, (company_id,))
    rows = cursor.fetchall()
    conn.close()
    return [
        {
            "similarity": r[0],
            "anomaly_score": r[1],
            "risk_level": r[2],
            "verdict": r[3],
            "verified_at": r[4],
        }
        for r in rows
    ]