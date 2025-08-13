from typing import Optional, Dict, Any
from fastapi import HTTPException, Cookie
from database_unified import get_db, User, UserSession, hash_password, verify_password, generate_session_token
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

def get_current_user(session_token: Optional[str]) -> Optional[Dict[str, Any]]:
    """Get current user from session token."""
    if not session_token:
        return None
    try:
        with next(get_db()) as db:
            sess = db.query(UserSession).filter(UserSession.session_token == session_token).first()
            if not sess:
                return None
            user = db.query(User).filter(User.id == sess.user_id).first()
            if not user or not user.is_active:
                return None
            return {"id": user.id, "username": user.username, "email": user.email}
    except Exception as e:
        logger.error(f"Error getting current user: {e}")
        return None

def authenticate_user(username: str, password: str) -> Optional[str]:
    """Authenticate user and return session token."""
    try:
        with next(get_db()) as db:
            user = db.query(User).filter(User.username == username).first()
            if not user:
                # Auto-register simple flow for demo
                pwd_hash, salt = hash_password(password)
                user = User(
                    username=username, 
                    email=f"{username}@example.com", 
                    password_hash=pwd_hash, 
                    salt=salt, 
                    is_active=True
                )
                db.add(user)
                db.flush()
            else:
                if not verify_password(password, user.password_hash, user.salt):
                    return None

            # Create session
            token = generate_session_token()
            sess = UserSession(
                user_id=user.id, 
                session_token=token, 
                expires_at=datetime.utcnow() + timedelta(hours=8)
            )
            db.add(sess)
            db.commit()
            return token
    except Exception as e:
        logger.error(f"Error authenticating user: {e}")
        return None

def logout_user(session_token: Optional[str]) -> bool:
    """Logout user by invalidating session."""
    try:
        with next(get_db()) as db:
            if session_token:
                db.query(UserSession).filter(UserSession.session_token == session_token).delete()
                db.commit()
        return True
    except Exception as e:
        logger.error(f"Error logging out user: {e}")
        return False
