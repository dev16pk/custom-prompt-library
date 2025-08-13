import sqlite3
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, Float, JSON, ForeignKey, Boolean, Enum, UniqueConstraint, Table
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime
import enum
import hashlib
import secrets
from typing import List, Optional

Base = declarative_base()

# Enums
class UserRole(enum.Enum):
    ADMIN = "admin"
    TEAM_LEAD = "team_lead"
    SENIOR_DEVELOPER = "senior_developer"
    DEVELOPER = "developer"
    INTERN = "intern"
    GUEST = "guest"

class SecurityLevel(enum.Enum):
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"

class AgentType(enum.Enum):
    OPTIMIZER = "optimizer"
    REVIEWER = "reviewer"
    SECURITY_SCANNER = "security_scanner"

# Core Models
class Prompt(Base):
    __tablename__ = "prompts"
    
    id = Column(Integer, primary_key=True, index=True)
    original_text = Column(Text, nullable=False)
    processed_text = Column(Text, nullable=False)
    title = Column(String(200), nullable=False)
    description = Column(Text)
    
    # Metadata fields
    keywords = Column(JSON)
    tech_stack = Column(JSON)
    entities = Column(JSON)
    intent = Column(String(100))
    category = Column(String(50))
    process_flow = Column(String(100))
    difficulty_level = Column(String(20))
    
    # Usage and quality metrics
    usage_count = Column(Integer, default=0)
    effectiveness_rating = Column(Float, default=0.0)
    success_rate = Column(Float, default=0.0)
    
    # Enterprise fields (optional)
    creator_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    security_level = Column(Enum(SecurityLevel), default=SecurityLevel.INTERNAL)
    is_approved = Column(Boolean, default=True)  # Default approved for non-enterprise
    approved_by_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    approved_at = Column(DateTime, nullable=True)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    last_used = Column(DateTime)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    tags = relationship("PromptTag", back_populates="prompt")
    threads = relationship("PromptThread", secondary=lambda: prompt_thread_association, back_populates="prompts")
    embeddings = relationship("PromptEmbedding", back_populates="prompt", uselist=False)
    creator = relationship("User", foreign_keys=[creator_id], back_populates="prompts")
    approver = relationship("User", foreign_keys=[approved_by_id])

class Tag(Base):
    __tablename__ = "tags"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(50), unique=True, nullable=False)
    category = Column(String(30))
    usage_count = Column(Integer, default=0)
    
    prompts = relationship("PromptTag", back_populates="tag")

class PromptTag(Base):
    __tablename__ = "prompt_tags"
    
    id = Column(Integer, primary_key=True, index=True)
    prompt_id = Column(Integer, ForeignKey("prompts.id"))
    tag_id = Column(Integer, ForeignKey("tags.id"))
    relevance_score = Column(Float, default=1.0)
    
    prompt = relationship("Prompt", back_populates="tags")
    tag = relationship("Tag", back_populates="prompts")

class PromptThread(Base):
    __tablename__ = "prompt_threads"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200))
    description = Column(Text)
    category = Column(String(50))
    created_at = Column(DateTime, default=datetime.utcnow)
    
    prompts = relationship("Prompt", secondary=lambda: prompt_thread_association, back_populates="threads")

# Association table for many-to-many relation between prompts and threads
prompt_thread_association = Table(
    "prompt_thread_association",
    Base.metadata,
    Column("prompt_id", Integer, ForeignKey("prompts.id"), primary_key=True),
    Column("thread_id", Integer, ForeignKey("prompt_threads.id"), primary_key=True),
)

class PromptEmbedding(Base):
    __tablename__ = "prompt_embeddings"
    
    id = Column(Integer, primary_key=True, index=True)
    prompt_id = Column(Integer, ForeignKey("prompts.id"), unique=True)
    embedding = Column(JSON)
    model_name = Column(String(100))
    created_at = Column(DateTime, default=datetime.utcnow)
    
    prompt = relationship("Prompt", back_populates="embeddings")

class SearchHistory(Base):
    __tablename__ = "search_history"
    
    id = Column(Integer, primary_key=True, index=True)
    query = Column(Text, nullable=False)
    results_count = Column(Integer)
    selected_prompt_id = Column(Integer, ForeignKey("prompts.id"))
    search_type = Column(String(30))
    timestamp = Column(DateTime, default=datetime.utcnow)

# Enterprise Models (optional - only used when enterprise features are enabled)
class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(50), unique=True, nullable=False, index=True)
    email = Column(String(100), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    salt = Column(String(32), nullable=False)
    full_name = Column(String(100))
    role = Column(Enum(UserRole), default=UserRole.DEVELOPER)
    
    # Status and metadata
    is_active = Column(Boolean, default=True)
    is_verified = Column(Boolean, default=False)
    last_login = Column(DateTime)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Security settings
    two_factor_enabled = Column(Boolean, default=False)
    failed_login_attempts = Column(Integer, default=0)
    locked_until = Column(DateTime)
    
    # Preferences
    preferences = Column(JSON)
    
    # Relationships
    prompts = relationship("Prompt", back_populates="creator", foreign_keys="Prompt.creator_id")
    sessions = relationship("UserSession", back_populates="user")

class UserSession(Base):
    __tablename__ = "user_sessions"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    session_token = Column(String(255), unique=True, nullable=False)
    expires_at = Column(DateTime, nullable=False)
    ip_address = Column(String(45))
    user_agent = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    user = relationship("User", back_populates="sessions")

class AIAgent(Base):
    __tablename__ = "ai_agents"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    agent_type = Column(Enum(AgentType), nullable=False)
    is_active = Column(Boolean, default=True)
    config = Column(JSON)
    
    # Performance metrics
    tasks_completed = Column(Integer, default=0)
    success_rate = Column(Float, default=0.0)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    last_run = Column(DateTime)
    
    activities = relationship("AgentActivity", back_populates="agent")

class AgentActivity(Base):
    __tablename__ = "agent_activities"
    
    id = Column(Integer, primary_key=True, index=True)
    agent_id = Column(Integer, ForeignKey("ai_agents.id"))
    prompt_id = Column(Integer, ForeignKey("prompts.id"))
    
    activity_type = Column(String(50))
    input_data = Column(JSON)
    output_data = Column(JSON)
    success = Column(Boolean)
    error_message = Column(Text)
    
    # Results
    suggestions = Column(JSON)
    optimizations = Column(JSON)
    security_findings = Column(JSON)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    agent = relationship("AIAgent", back_populates="activities")

class AgentCommunication(Base):
    __tablename__ = "agent_communications"
    
    id = Column(Integer, primary_key=True, index=True)
    sender_agent_id = Column(Integer, ForeignKey("ai_agents.id"))
    receiver_agent_id = Column(Integer, ForeignKey("ai_agents.id"))
    
    message_type = Column(String(50))
    message_content = Column(JSON)
    context_data = Column(JSON)
    
    is_read = Column(Boolean, default=False)
    response_required = Column(Boolean, default=False)
    priority = Column(String(20), default="normal")
    
    created_at = Column(DateTime, default=datetime.utcnow)
    read_at = Column(DateTime)
    
    sender = relationship("AIAgent", foreign_keys=[sender_agent_id])
    receiver = relationship("AIAgent", foreign_keys=[receiver_agent_id])

class PromptApproval(Base):
    __tablename__ = "prompt_approvals"

    id = Column(Integer, primary_key=True, index=True)
    local_prompt_id = Column(Integer, index=True)
    is_approved = Column(Boolean, default=False)
    approver_user_id = Column(Integer, ForeignKey("users.id"))
    approved_at = Column(DateTime)
    created_at = Column(DateTime, default=datetime.utcnow)

    approver = relationship("User")

class PromptTemplate(Base):
    __tablename__ = "prompt_templates"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    description = Column(Text)
    template_content = Column(Text, nullable=False)
    variables = Column(JSON)
    
    category = Column(String(50))
    creator_id = Column(Integer, ForeignKey("users.id"))
    is_public = Column(Boolean, default=False)
    
    usage_count = Column(Integer, default=0)
    rating = Column(Float, default=0.0)
    
    created_at = Column(DateTime, default=datetime.utcnow)

class SecurityAuditLog(Base):
    __tablename__ = "security_audit_logs"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    action = Column(String(100), nullable=False)
    resource_type = Column(String(50))
    resource_id = Column(Integer)
    
    ip_address = Column(String(45))
    user_agent = Column(Text)
    success = Column(Boolean)
    risk_level = Column(String(20))
    
    details = Column(JSON)
    error_message = Column(Text)
    
    created_at = Column(DateTime, default=datetime.utcnow)

# Database setup
DATABASE_URL = "sqlite:///./prompt_library.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def create_tables():
    """Create all tables in the unified database."""
    Base.metadata.create_all(bind=engine)

def get_db():
    """Get database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Utility functions for user management
def hash_password(password: str, salt: str = None) -> tuple:
    """Hash password with salt"""
    if salt is None:
        salt = secrets.token_hex(16)
    
    password_hash = hashlib.pbkdf2_hmac(
        'sha256',
        password.encode('utf-8'),
        salt.encode('utf-8'),
        100000
    )
    return password_hash.hex(), salt

def verify_password(password: str, hash_str: str, salt: str) -> bool:
    """Verify password against hash"""
    password_hash, _ = hash_password(password, salt)
    return password_hash == hash_str

def generate_session_token() -> str:
    """Generate secure session token"""
    return secrets.token_urlsafe(32)
