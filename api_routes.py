from fastapi import APIRouter, HTTPException, Depends, Request, Form, File, UploadFile, Cookie
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import json
import re
from datetime import datetime, timedelta

from security import enforce_client_mode_policies
from agents import run_default_agents, Orchestrator
from auth import get_current_user, authenticate_user, logout_user
from database_unified import get_db, Prompt as DBPrompt, PromptApproval, PromptTemplate, SecurityAuditLog

# Import shared instances
from shared_instances import library, mode_manager

# Chat history detection and extraction functions
def _is_cursor_chat_history(data: Dict[str, Any]) -> bool:
    """Detect if this is a Cursor chat history export."""
    # Cursor chat history typically has conversations, messages, or similar structure
    if isinstance(data, dict):
        # Check for common Cursor chat export keys
        cursor_keys = ["conversations", "chats", "history", "sessions"]
        for key in cursor_keys:
            if key in data:
                return True
        
        # Check if it has message-like structure
        if "messages" in data or "conversation" in data:
            return True
            
        # Check for nested structure with user/assistant messages
        for key, value in data.items():
            if isinstance(value, list) and len(value) > 0:
                first_item = value[0]
                if isinstance(first_item, dict) and ("role" in first_item or "type" in first_item or "author" in first_item):
                    return True
    return False

def _is_copilot_chat_history(data: Dict[str, Any]) -> bool:
    """Detect if this is a GitHub Copilot chat history export."""
    if isinstance(data, dict):
        # Check for GitHub Copilot specific keys
        copilot_keys = ["copilot", "github", "assistant_responses", "user_queries"]
        for key in copilot_keys:
            if key in data:
                return True
                
        # Check for typical copilot message structure
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and ("copilot" in str(item).lower() or "github" in str(item).lower()):
                    return True
    return False

def _extract_cursor_prompts(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract prompts from Cursor chat history format."""
    prompts = []
    
    def extract_from_messages(messages: List[Dict], conversation_title: str = ""):
        for i, msg in enumerate(messages):
            if isinstance(msg, dict):
                # Extract user messages (prompts)
                role = msg.get("role", msg.get("type", msg.get("author", ""))).lower()
                content = msg.get("content", msg.get("text", msg.get("message", "")))
                
                if role in ["user", "human", "prompt"] and content:
                    prompt_title = f"{conversation_title} - Message {i+1}" if conversation_title else f"Cursor Prompt {len(prompts)+1}"
                    
                    prompts.append({
                        "title": prompt_title,
                        "text": content,
                        "description": f"Imported from Cursor chat history",
                        "tags": ["cursor", "chat-history", "imported"],
                        "source": "cursor",
                        "timestamp": msg.get("timestamp", msg.get("created_at", ""))
                    })
    
    # Handle different structures
    if "conversations" in data:
        for conv in data["conversations"]:
            title = conv.get("title", conv.get("name", ""))
            messages = conv.get("messages", [])
            extract_from_messages(messages, title)
    elif "messages" in data:
        extract_from_messages(data["messages"])
    elif "chats" in data:
        for chat in data["chats"]:
            title = chat.get("title", "")
            messages = chat.get("messages", chat.get("history", []))
            extract_from_messages(messages, title)
    else:
        # Try to find any array that looks like messages
        for key, value in data.items():
            if isinstance(value, list) and len(value) > 0:
                extract_from_messages(value, key)
    
    return prompts

def _extract_copilot_prompts(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract prompts from GitHub Copilot chat history format."""
    prompts = []
    
    def extract_from_interactions(interactions: List[Dict], session_title: str = ""):
        for i, interaction in enumerate(interactions):
            if isinstance(interaction, dict):
                # Look for user queries/prompts
                user_input = (
                    interaction.get("user_input") or 
                    interaction.get("query") or 
                    interaction.get("prompt") or
                    interaction.get("question")
                )
                
                if user_input:
                    prompt_title = f"{session_title} - Query {i+1}" if session_title else f"Copilot Prompt {len(prompts)+1}"
                    
                    prompts.append({
                        "title": prompt_title,
                        "text": user_input,
                        "description": f"Imported from GitHub Copilot chat history",
                        "tags": ["copilot", "github", "chat-history", "imported"],
                        "source": "copilot",
                        "timestamp": interaction.get("timestamp", interaction.get("created_at", ""))
                    })
    
    # Handle different Copilot export structures
    if "sessions" in data:
        for session in data["sessions"]:
            title = session.get("title", session.get("name", ""))
            interactions = session.get("interactions", session.get("messages", []))
            extract_from_interactions(interactions, title)
    elif "interactions" in data:
        extract_from_interactions(data["interactions"])
    elif "queries" in data:
        for i, query in enumerate(data["queries"]):
            if isinstance(query, str):
                prompts.append({
                    "title": f"Copilot Query {i+1}",
                    "text": query,
                    "description": "Imported from GitHub Copilot",
                    "tags": ["copilot", "github", "imported"],
                    "source": "copilot"
                })
    
    return prompts

# Pydantic models for API
class PromptCreate(BaseModel):
    raw_prompt: str
    tags: Optional[List[str]] = None
    title: Optional[str] = None
    description: Optional[str] = None
    effectiveness_rating: Optional[float] = None

class PromptSearch(BaseModel):
    query: str
    search_type: str = "semantic"
    filters: Optional[Dict] = None
    limit: int = 20

class PromptRating(BaseModel):
    rating: float

class ContextUpdate(BaseModel):
    team: Optional[str] = None
    project_code: Optional[str] = None
    cross_team_sharing: Optional[bool] = None

# Create router
router = APIRouter()

def audit_log(action: str, resource_type: str = "system", resource_id: Optional[int] = None, 
              success: bool = True, details: Optional[Dict[str, Any]] = None, risk_level: str = "low"):
    """Log security audit event."""
    try:
        with next(get_db()) as db:
            log = SecurityAuditLog(
                user_id=None,
                action=action,
                resource_type=resource_type,
                resource_id=resource_id,
                ip_address=None,
                user_agent=None,
                success=success,
                risk_level=risk_level,
                details=details or {},
            )
            db.add(log)
            db.commit()
    except Exception:
        pass

# API endpoints
@router.post("/api/prompts")
async def create_prompt(prompt: PromptCreate):
    """Add a new prompt to the library."""
    payload = prompt.dict()
    if mode_manager.is_client_mode():
        payload = enforce_client_mode_policies(payload)

    # Apply context auto-tags
    context_tags = mode_manager.derive_required_tags()
    merged_tags = list(set((payload.get("tags") or []) + context_tags.get("auto_tags", [])))

    result = library.add_prompt(
        raw_prompt=payload.get("raw_prompt"),
        user_provided_tags=merged_tags,
        user_provided_title=payload.get("title"),
        user_provided_description=payload.get("description"),
        effectiveness_rating=payload.get("effectiveness_rating"),
    )
    
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["error"])

    # Run background agent pipeline
    approval_required = False
    approval_reason = None
    try:
        with next(get_db()) as db:
            created = db.query(DBPrompt).filter(DBPrompt.id == result["prompt_id"]).first()
            if created:
                agent_results = run_default_agents(db, created, mode_manager.is_client_mode())
                result["agent_results"] = agent_results
                
                # Orchestrate cross-agent communications
                orchestrator = Orchestrator()
                orchestration_summary = orchestrator.orchestrate_prompt(db, created, mode_manager.is_client_mode())
                result["agent_orchestration"] = orchestration_summary
                
                # In client mode, require approval if security findings present
                if mode_manager.is_client_mode():
                    sec = agent_results.get("security_scanner") or {}
                    findings_list = (sec.get("findings") or [])
                    if findings_list:
                        approval_required = True
                        approval_reason = "security_findings"
                        try:
                            with next(get_db()) as edb:
                                existing = edb.query(PromptApproval).filter(PromptApproval.local_prompt_id == created.id).first()
                                if not existing:
                                    pa = PromptApproval(local_prompt_id=created.id, is_approved=False)
                                    edb.add(pa)
                                    edb.commit()
                        except Exception:
                            pass
                        audit_log("approval_required", resource_type="prompt", resource_id=created.id, 
                                success=True, risk_level="high", details={"reason": approval_reason, "findings": findings_list})
    except Exception:
        pass

    if approval_required:
        result["approval_required"] = True
        result["approval_reason"] = approval_reason
    
    audit_log("create_prompt", resource_type="prompt", resource_id=result.get("prompt_id"), success=True)
    return result

@router.post("/api/search")
async def search_prompts(search: PromptSearch):
    """Search for prompts."""
    filters = search.filters or {}
    context_tags = mode_manager.derive_required_tags()
    if context_tags.get("required_tags"):
        filters["required_tags"] = context_tags["required_tags"]

    result = library.search_prompts(
        query=search.query,
        search_type=search.search_type,
        filters=filters,
        limit=search.limit
    )
    
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["error"])
    
    return result

@router.get("/api/prompts/{prompt_id}")
async def get_prompt(prompt_id: int):
    """Get detailed information about a specific prompt."""
    result = library.get_prompt_details(prompt_id)
    
    if not result["success"]:
        raise HTTPException(status_code=404, detail=result["error"])
    
    return result

@router.put("/api/prompts/{prompt_id}/rating")
async def update_prompt_rating(prompt_id: int, rating: PromptRating):
    """Update the effectiveness rating for a prompt."""
    result = library.update_prompt_rating(prompt_id, rating.rating)
    
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["error"])
    
    return result

@router.get("/api/statistics")
async def get_statistics():
    """Get library statistics."""
    result = library.get_library_statistics()
    
    if not result["success"]:
        raise HTTPException(status_code=500, detail=result["error"])
    
    return result

@router.post("/api/reorganize-threads")
async def reorganize_threads():
    """Reorganize all prompts into threads."""
    result = library.reorganize_threads()
    
    if not result["success"]:
        raise HTTPException(status_code=500, detail=result["error"])
    
    return result

@router.get("/api/suggestions/{query}")
async def get_search_suggestions(query: str):
    """Get search suggestions for autocomplete."""
    with next(get_db()) as db:
        suggestions = library.tagging_system.get_tag_suggestions(db, query, limit=10)
    
    return {"suggestions": [s["name"] for s in suggestions]}

# Context and mode endpoints
@router.get("/api/context")
async def get_context():
    return {"success": True, "context": mode_manager.get_state(), "catalog": mode_manager.get_catalog()}

@router.post("/api/context")
async def update_context(update: ContextUpdate):
    if update.team is not None:
        mode_manager.set_team(update.team if update.team else None)
    if update.project_code is not None:
        selected = None
        if str(update.project_code).strip() != "":
            for p in mode_manager.get_catalog().get("projects", []):
                if p["code"] == update.project_code:
                    selected = p
                    break
        mode_manager.set_project(selected)
    if update.cross_team_sharing is not None:
        mode_manager.set_cross_team_sharing(bool(update.cross_team_sharing))
    return {"success": True, "context": mode_manager.get_state()}

@router.post("/api/toggle-client-mode")
async def toggle_client_mode():
    new_state = mode_manager.toggle_client_mode()
    audit_log("toggle_client_mode", success=True, details={"client_mode": new_state})
    return {"success": True, "client_mode": new_state}

# Authentication endpoints
@router.post("/login")
async def login(username: str = Form(...), password: str = Form(...)):
    token = authenticate_user(username, password)
    if not token:
        audit_log("login_failed", resource_type="user", success=False, risk_level="medium", details={"username": username})
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    audit_log("login_success", resource_type="user", success=True, details={"username": username})
    resp = RedirectResponse(url="/", status_code=302)
    resp.set_cookie(key="session_token", value=token, httponly=True, samesite="lax")
    return resp

@router.post("/logout")
async def logout(session_token: Optional[str] = Cookie(default=None)):
    logout_user(session_token)
    audit_log("logout", resource_type="user", success=True)
    resp = RedirectResponse(url="/", status_code=302)
    resp.delete_cookie("session_token")
    return resp

# Approval endpoints
@router.post("/api/prompts/{prompt_id}/approve")
async def approve_prompt(prompt_id: int, session_token: Optional[str] = Cookie(default=None)):
    user = get_current_user(session_token)
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")
    
    try:
        with next(get_db()) as db:
            approval = db.query(PromptApproval).filter(PromptApproval.local_prompt_id == prompt_id).first()
            if not approval:
                approval = PromptApproval(local_prompt_id=prompt_id)
                db.add(approval)
                db.flush()
            
            approval.is_approved = True
            approval.approver_user_id = user["id"]
            approval.approved_at = datetime.utcnow()
            db.commit()
            audit_log("approve_prompt", resource_type="prompt", resource_id=prompt_id, 
                     success=True, details={"approver": user["username"]})
            return {"success": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Export/Import functionality
@router.get("/api/export")
async def export_library():
    """Export the entire library as JSON."""
    try:
        if mode_manager.is_client_mode():
            audit_log("export_attempt_blocked", resource_type="export", success=False, 
                     risk_level="high", details={"reason": "client_mode"})
            raise HTTPException(status_code=403, detail="Export disabled in client mode")
        
        with next(get_db()) as db:
            prompts = db.query(DBPrompt).all()
            export_data = {
                "prompts": [],
                "export_timestamp": datetime.utcnow().isoformat(),
                "version": "1.0.0"
            }
            
            for prompt in prompts:
                prompt_tags = [tag.tag.name for tag in prompt.tags]
                prompt_data = {
                    "title": prompt.title,
                    "description": prompt.description,
                    "original_text": prompt.original_text,
                    "processed_text": prompt.processed_text,
                    "keywords": prompt.keywords,
                    "tech_stack": prompt.tech_stack,
                    "intent": prompt.intent,
                    "category": prompt.category,
                    "process_flow": prompt.process_flow,
                    "difficulty_level": prompt.difficulty_level,
                    "effectiveness_rating": prompt.effectiveness_rating,
                    "usage_count": prompt.usage_count,
                    "created_at": prompt.created_at.isoformat() if prompt.created_at else None,
                    "tags": prompt_tags
                }
                export_data["prompts"].append(prompt_data)
            
            return export_data
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Export failed: {str(e)}")

@router.post("/api/import")
async def import_library(file: UploadFile = File(...)):
    """Import prompts from a JSON file."""
    try:
        # Import is always allowed now
        
        if not file.filename.endswith('.json'):
            raise HTTPException(status_code=400, detail="File must be a JSON file")
        
        content = await file.read()
        
        # Handle different encodings including UTF-16 with BOM
        import_data = None
        encodings_to_try = ['utf-8', 'utf-8-sig', 'utf-16', 'utf-16-le', 'utf-16-be', 'latin-1']
        
        for encoding in encodings_to_try:
            try:
                decoded_content = content.decode(encoding)
                import_data = json.loads(decoded_content)
                break
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
        
        if import_data is None:
            raise HTTPException(status_code=400, detail="Unable to decode file. Please ensure it's a valid JSON file with proper encoding.")
        
        # Handle different JSON formats
        prompts_to_import = []
        
        # Detect and handle chat history formats
        if _is_cursor_chat_history(import_data):
            prompts_to_import = _extract_cursor_prompts(import_data)
        elif _is_copilot_chat_history(import_data):
            prompts_to_import = _extract_copilot_prompts(import_data)
        elif "prompts" in import_data:
            # Standard format with prompts array
            prompts_to_import = import_data["prompts"]
        elif isinstance(import_data, list):
            # Direct array of prompts
            prompts_to_import = import_data
        elif isinstance(import_data, dict):
            # Check for common keys that might contain prompts
            for key in ["data", "items", "entries", "library", "conversations", "messages", "history", "chats"]:
                if key in import_data and isinstance(import_data[key], list):
                    prompts_to_import = import_data[key]
                    break
            
            # If no array found, treat the object as a single prompt
            if not prompts_to_import:
                prompts_to_import = [import_data]
        else:
            raise HTTPException(status_code=400, detail="Invalid JSON format. Expected object with 'prompts' array or direct array of prompts.")
        
        if not prompts_to_import:
            raise HTTPException(status_code=400, detail="No prompts found in the import file")
        
        imported_count = 0
        errors = []
        
        for i, prompt_data in enumerate(prompts_to_import):
            try:
                # Handle different prompt formats
                raw_prompt = (
                    prompt_data.get("raw_prompt") or
                    prompt_data.get("original_text") or 
                    prompt_data.get("processed_text") or 
                    prompt_data.get("text") or 
                    prompt_data.get("content") or 
                    prompt_data.get("prompt") or
                    str(prompt_data) if isinstance(prompt_data, str) else None
                )
                
                if not raw_prompt:
                    errors.append(f"Prompt {i+1}: No text content found")
                    continue
                
                result = library.add_prompt(
                    raw_prompt=raw_prompt,
                    user_provided_tags=prompt_data.get("tags") or prompt_data.get("categories"),
                    user_provided_title=prompt_data.get("title") or prompt_data.get("name"),
                    user_provided_description=prompt_data.get("description") or prompt_data.get("desc"),
                    effectiveness_rating=prompt_data.get("effectiveness_rating") or prompt_data.get("rating")
                )
                
                if result["success"]:
                    imported_count += 1
                else:
                    errors.append(f"Prompt {i+1} '{prompt_data.get('title', 'Unknown')}': {result['error']}")
            
            except Exception as e:
                errors.append(f"Error importing prompt {i+1} '{prompt_data.get('title', 'Unknown')}': {str(e)}")
        
        return {
            "success": True,
            "imported_count": imported_count,
            "total_prompts": len(prompts_to_import),
            "errors": errors,
            "message": f"Successfully imported {imported_count} out of {len(prompts_to_import)} prompts"
        }
    
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"Invalid JSON file: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Import failed: {str(e)}")

# Team Templates endpoints
@router.post("/team-templates")
async def create_team_template(name: str = Form(...), description: str = Form(""), 
                              content: str = Form(...), session_token: Optional[str] = Cookie(default=None)):
    user = get_current_user(session_token)
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")
    
    with next(get_db()) as db:
        tpl = PromptTemplate(name=name, description=description, template_content=content)
        db.add(tpl)
        db.commit()
    return RedirectResponse(url="/team-templates", status_code=302)

@router.post("/team-templates/{template_id}")
async def update_team_template(template_id: int, name: str = Form(...), description: str = Form(""), 
                              content: str = Form(...), session_token: Optional[str] = Cookie(default=None)):
    user = get_current_user(session_token)
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")
    
    with next(get_db()) as db:
        tpl = db.query(PromptTemplate).filter(PromptTemplate.id == template_id).first()
        if not tpl:
            raise HTTPException(status_code=404, detail="Template not found")
        tpl.name = name
        tpl.description = description
        tpl.template_content = content
        db.commit()
    return RedirectResponse(url="/team-templates", status_code=302)

@router.post("/team-templates/{template_id}/delete")
async def delete_team_template(template_id: int, session_token: Optional[str] = Cookie(default=None)):
    user = get_current_user(session_token)
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized")
    
    with next(get_db()) as db:
        db.query(PromptTemplate).filter(PromptTemplate.id == template_id).delete()
        db.commit()
    return RedirectResponse(url="/team-templates", status_code=302)
