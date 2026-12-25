
import sqlite3
import hashlib
import secrets
import hmac

from pathlib import Path
from datetime import datetime, timezone

from fastapi import HTTPException, Request
from pydantic import BaseModel, Field

from config import config


# ============================================================
# DATABASE
# ============================================================

DATA_DIR = Path(config.DATA_DIR).resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)

AUTH_DB = DATA_DIR / "users.db"


def get_connection():
    connection = sqlite3.connect(AUTH_DB)
    connection.row_factory = sqlite3.Row
    return connection


def init_auth_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()


# ============================================================
# PASSWORD SECURITY
# ============================================================

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)

    password_hash = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=2**14,
        r=8,
        p=1,
        dklen=32,
    )

    return salt.hex() + "$" + password_hash.hex()


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, hash_hex = stored_hash.split("$", 1)

        salt = bytes.fromhex(salt_hex)
        expected_hash = bytes.fromhex(hash_hex)

        actual_hash = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=2**14,
            r=8,
            p=1,
            dklen=32,
        )

        return hmac.compare_digest(
            actual_hash,
            expected_hash,
        )

    except (ValueError, TypeError):
        return False


# ============================================================
# REQUEST MODELS
# ============================================================

class RegisterRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class ResetPasswordRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    new_password: str = Field(min_length=8, max_length=128)
    confirm_password: str = Field(min_length=8, max_length=128)


# ============================================================
# EMAIL VALIDATION
# ============================================================

def validate_email(email: str) -> str:
    email = email.strip().lower()

    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(
            status_code=400,
            detail="Enter a valid email address.",
        )

    return email


# ============================================================
# USER REGISTRATION
# ============================================================

def register_user(email: str, password: str):

    email = validate_email(email)

    user_id = secrets.token_hex(16)
    password_hash = hash_password(password)

    created_at = datetime.now(
        timezone.utc
    ).isoformat()

    try:
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO users (
                    id,
                    email,
                    password_hash,
                    created_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    user_id,
                    email,
                    password_hash,
                    created_at,
                ),
            )
            conn.commit()

    except sqlite3.IntegrityError:
        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists.",
        )

    return {
        "id": user_id,
        "email": email,
    }


# ============================================================
# RESET USER PASSWORD
# ============================================================

def reset_user_password(email: str, new_password: str):

    email = validate_email(email)

    new_password_hash = hash_password(new_password)

    with get_connection() as conn:

        user = conn.execute(
            """
            SELECT id
            FROM users
            WHERE email = ?
            """,
            (email,),
        ).fetchone()

        if not user:
            raise HTTPException(
                status_code=404,
                detail="No account found with this email address.",
            )

        conn.execute(
            """
            UPDATE users
            SET password_hash = ?
            WHERE email = ?
            """,
            (
                new_password_hash,
                email,
            ),
        )

        conn.commit()

    return {
        "success": True,
        "message": "Password reset successfully. Please log in with your new password.",
    }


# ============================================================
# USER LOGIN
# ============================================================

def authenticate_user(email: str, password: str):

    email = email.strip().lower()

    with get_connection() as conn:
        user = conn.execute(
            """
            SELECT id, email, password_hash
            FROM users
            WHERE email = ?
            """,
            (email,),
        ).fetchone()

    if not user or not verify_password(
        password,
        user["password_hash"],
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password.",
        )

    return {
        "id": user["id"],
        "email": user["email"],
    }


# ============================================================
# SESSION AUTHENTICATION
# ============================================================

def get_current_user(request: Request):

    user_id = request.session.get("user_id")

    if not user_id:
        raise HTTPException(
            status_code=401,
            detail="Please log in to continue.",
        )

    with get_connection() as conn:
        user = conn.execute(
            """
            SELECT id, email
            FROM users
            WHERE id = ?
            """,
            (user_id,),
        ).fetchone()

    if not user:
        request.session.clear()

        raise HTTPException(
            status_code=401,
            detail="Your session is invalid. Please log in again.",
        )

    return {
        "id": user["id"],
        "email": user["email"],
    }
