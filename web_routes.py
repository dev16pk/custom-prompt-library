from fastapi import APIRouter, Request, Form, HTTPException, Cookie
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from typing import Optional
from datetime import datetime, timedelta

from security import enforce_client_mode_policies
from agents import run_default_agents, Orchestrator
from auth import get_current_user
from database_unified import get_db, Prompt as DBPrompt, PromptApproval, PromptTemplate, SecurityAuditLog

# Import shared instances
from shared_instances import library, mode_manager

# Initialize templates
templates = Jinja2Templates(directory="templates")

# Create router
router = APIRouter()

@router.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Main dashboard page."""
    stats = library.get_library_statistics()
    user = get_current_user(request.cookies.get("session_token"))
    return templates.TemplateResponse("index.html", {
        "request": request,
        "stats": stats.get("statistics", {}),
        "title": "Prompt Library Dashboard",
        "client_mode": mode_manager.is_client_mode(),
        "context": mode_manager.get_state(),
        "catalog": mode_manager.get_catalog(),
        "current_user": user,
    })

@router.get("/search", response_class=HTMLResponse)
async def search_page(request: Request):
    """Search interface page."""
    user = get_current_user(request.cookies.get("session_token"))
    return templates.TemplateResponse("search.html", {
        "request": request,
        "title": "Search Prompts",
        "client_mode": mode_manager.is_client_mode(),
        "context": mode_manager.get_state(),
        "current_user": user,
    })

@router.get("/add", response_class=HTMLResponse)
async def add_prompt_page(request: Request):
    """Add new prompt page."""
    user = get_current_user(request.cookies.get("session_token"))
    return templates.TemplateResponse("add_prompt.html", {
        "request": request,
        "title": "Add New Prompt",
        "client_mode": mode_manager.is_client_mode(),
        "context": mode_manager.get_state(),
        "current_user": user,
    })

@router.get("/prompt/{prompt_id}", response_class=HTMLResponse)
async def prompt_details_page(request: Request, prompt_id: int):
    """Prompt details page."""
    details = library.get_prompt_details(prompt_id)
    if not details["success"]:
        raise HTTPException(status_code=404, detail="Prompt not found")
    
    user = get_current_user(request.cookies.get("session_token"))
    
    # Fetch approval status if exists
    approval_status = None
    try:
        with next(get_db()) as db:
            approval = db.query(PromptApproval).filter(PromptApproval.local_prompt_id == prompt_id).first()
            if approval:
                approval_status = {"is_approved": bool(approval.is_approved), "approved_at": approval.approved_at}
    except Exception:
        approval_status = None
    
    return templates.TemplateResponse("prompt_details.html", {
        "request": request,
        "prompt": details["prompt"],
        "similar_prompts": details["similar_prompts"],
        "title": f"Prompt: {details['prompt']['title']}",
        "client_mode": mode_manager.is_client_mode(),
        "context": mode_manager.get_state(),
        "current_user": user,
        "approval_status": approval_status,
    })

@router.get("/threads", response_class=HTMLResponse)
async def threads_page(request: Request):
    """Threads management page."""
    user = get_current_user(request.cookies.get("session_token"))
    return templates.TemplateResponse("threads.html", {
        "request": request,
        "title": "Prompt Threads",
        "client_mode": mode_manager.is_client_mode(),
        "context": mode_manager.get_state(),
        "current_user": user,
    })

@router.get("/analytics", response_class=HTMLResponse)
async def analytics_page(request: Request):
    """Analytics and statistics page."""
    stats = library.get_library_statistics()
    user = get_current_user(request.cookies.get("session_token"))
    return templates.TemplateResponse("analytics.html", {
        "request": request,
        "stats": stats.get("statistics", {}),
        "title": "Library Analytics",
        "client_mode": mode_manager.is_client_mode(),
        "context": mode_manager.get_state(),
        "current_user": user,
    })

@router.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request, "title": "Login"})

# Form-based endpoints for web interface
@router.post("/add-prompt", response_class=HTMLResponse)
async def add_prompt_form(
    request: Request,
    prompt_text: str = Form(...),
    title: Optional[str] = Form(None),
    description: Optional[str] = Form(None),
    tags: Optional[str] = Form(None),
    rating: Optional[str] = Form(None)
):
    """Handle prompt addition from web form."""
    try:
        # Parse tags if provided
        tag_list = None
        if tags:
            tag_list = [tag.strip() for tag in tags.split(",") if tag.strip()]
        
        # Apply client-mode redaction before persisting
        redacted = prompt_text
        if mode_manager.is_client_mode():
            redacted = enforce_client_mode_policies({"raw_prompt": prompt_text}).get("raw_prompt", prompt_text)

        # Merge context auto-tags
        context_tags = mode_manager.derive_required_tags()
        if context_tags.get("auto_tags"):
            tag_list = list(set((tag_list or []) + context_tags["auto_tags"]))

        # Parse rating if provided
        parsed_rating = None
        try:
            if rating is not None and str(rating).strip() != "":
                parsed_rating = float(rating)
        except Exception:
            parsed_rating = None

        result = library.add_prompt(
            raw_prompt=redacted,
            user_provided_tags=tag_list,
            user_provided_title=title if title else None,
            user_provided_description=description if description else None,
            effectiveness_rating=parsed_rating
        )
        
        if result["success"]:
            # Redirect to the new prompt details page
            prompt_id = result["prompt_id"]
            
            # Run agents and surface insights on success page
            agent_results = {}
            orchestration_summary = None
            try:
                with next(get_db()) as db:
                    created = db.query(DBPrompt).filter(DBPrompt.id == prompt_id).first()
                    if created:
                        agent_results = run_default_agents(db, created, mode_manager.is_client_mode())
                        orchestrator = Orchestrator()
                        orchestration_summary = orchestrator.orchestrate_prompt(db, created, mode_manager.is_client_mode())
            except Exception:
                agent_results = {}
            
            return templates.TemplateResponse("add_success.html", {
                "request": request,
                "prompt_id": prompt_id,
                "processing_info": result["processing_info"],
                "thread_info": result.get("thread_info", {"existing_thread": False}),
                "similar_prompts": result.get("similar_prompts", []),
                "agent_results": agent_results,
                "agent_orchestration": orchestration_summary,
                "title": "Prompt Added Successfully",
                "client_mode": mode_manager.is_client_mode(),
                "context": mode_manager.get_state(),
                "catalog": mode_manager.get_catalog(),
            })
        else:
            return templates.TemplateResponse("add_prompt.html", {
                "request": request,
                "error": result["error"],
                "title": "Add New Prompt"
            })
    
    except Exception as e:
        return templates.TemplateResponse("add_prompt.html", {
            "request": request,
            "error": f"An error occurred: {str(e)}",
            "title": "Add New Prompt"
        })

@router.post("/search-prompts", response_class=HTMLResponse)
async def search_prompts_form(
    request: Request,
    query: str = Form(...),
    search_type: str = Form("semantic"),
    category: Optional[str] = Form(None),
    tech_stack: Optional[str] = Form(None),
    difficulty: Optional[str] = Form(None),
    min_rating: Optional[float] = Form(None)
):
    """Handle search from web form."""
    try:
        # Build filters
        filters = {}
        if category and category != "all":
            filters["category"] = category
        if tech_stack and tech_stack != "all":
            filters["tech_stack"] = [tech_stack]
        if difficulty and difficulty != "all":
            filters["difficulty_level"] = difficulty
        if min_rating is not None:
            filters["min_rating"] = min_rating
        
        inject_filters = filters if filters else {}
        context_tags = mode_manager.derive_required_tags()
        if context_tags.get("required_tags"):
            inject_filters["required_tags"] = context_tags["required_tags"]

        result = library.search_prompts(
            query=query,
            search_type=search_type,
            filters=inject_filters if inject_filters else None,
            limit=20
        )
        
        return templates.TemplateResponse("search_results.html", {
            "request": request,
            "query": query,
            "search_type": search_type,
            "results": result.get("results", []),
            "total_results": result.get("total_results", 0),
            "suggestions": result.get("suggestions", []),
            "title": f"Search Results for '{query}'",
            "client_mode": mode_manager.is_client_mode(),
            "context": mode_manager.get_state(),
            "catalog": mode_manager.get_catalog(),
        })
    
    except Exception as e:
        return templates.TemplateResponse("search.html", {
            "request": request,
            "error": f"Search error: {str(e)}",
            "title": "Search Prompts"
        })

# Admin pages
@router.get("/admin/audit", response_class=HTMLResponse)
async def audit_page(request: Request, session_token: Optional[str] = Cookie(default=None)):
    user = get_current_user(session_token)
    if not user:
        return RedirectResponse("/login")
    
    try:
        with next(get_db()) as db:
            logs = db.query(SecurityAuditLog).order_by(SecurityAuditLog.created_at.desc()).limit(200).all()
            return templates.TemplateResponse("audit.html", {
                "request": request, 
                "logs": logs, 
                "title": "Security Audit", 
                "client_mode": mode_manager.is_client_mode(), 
                "context": mode_manager.get_state(), 
                "current_user": user
            })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/admin/approvals", response_class=HTMLResponse)
async def approvals_page(request: Request, session_token: Optional[str] = Cookie(default=None)):
    user = get_current_user(session_token)
    if not user:
        return RedirectResponse("/login")
    
    try:
        with next(get_db()) as db:
            approvals = db.query(PromptApproval).order_by(PromptApproval.created_at.desc()).limit(200).all()
            return templates.TemplateResponse("approvals.html", {
                "request": request, 
                "approvals": approvals, 
                "title": "Prompt Approvals", 
                "client_mode": mode_manager.is_client_mode(), 
                "context": mode_manager.get_state(), 
                "current_user": user
            })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/team-templates", response_class=HTMLResponse)
async def list_team_templates(request: Request, session_token: Optional[str] = Cookie(default=None)):
    user = get_current_user(session_token)
    if not user:
        return RedirectResponse("/login")
    
    with next(get_db()) as db:
        templates_list = db.query(PromptTemplate).order_by(PromptTemplate.created_at.desc()).all()
        return templates.TemplateResponse("team_templates.html", {
            "request": request, 
            "templates": templates_list, 
            "title": "Team Templates", 
            "client_mode": mode_manager.is_client_mode(), 
            "context": mode_manager.get_state(), 
            "current_user": user
        })

@router.get("/team-templates/new", response_class=HTMLResponse)
async def new_team_template(request: Request, session_token: Optional[str] = Cookie(default=None)):
    user = get_current_user(session_token)
    if not user:
        return RedirectResponse("/login")
    
    return templates.TemplateResponse("team_template_form.html", {
        "request": request, 
        "title": "New Template", 
        "template": None, 
        "client_mode": mode_manager.is_client_mode(), 
        "context": mode_manager.get_state(), 
        "current_user": user
    })

@router.get("/team-templates/{template_id}/edit", response_class=HTMLResponse)
async def edit_team_template(template_id: int, request: Request, session_token: Optional[str] = Cookie(default=None)):
    user = get_current_user(session_token)
    if not user:
        return RedirectResponse("/login")
    
    with next(get_db()) as db:
        tpl = db.query(PromptTemplate).filter(PromptTemplate.id == template_id).first()
        if not tpl:
            raise HTTPException(status_code=404, detail="Template not found")
        
        return templates.TemplateResponse("team_template_form.html", {
            "request": request, 
            "title": "Edit Template", 
            "template": tpl, 
            "client_mode": mode_manager.is_client_mode(), 
            "context": mode_manager.get_state(), 
            "current_user": user
        })

@router.get("/team-templates/{template_id}/apply")
async def apply_team_template(template_id: int):
    """Redirect to /add with template id as query parameter."""
    return RedirectResponse(url=f"/add?template_id={template_id}")

@router.get("/admin/compliance", response_class=HTMLResponse)
async def compliance_page(request: Request, session_token: Optional[str] = Cookie(default=None)):
    user = get_current_user(session_token)
    if not user:
        return RedirectResponse("/login")
    
    now = datetime.utcnow()
    with next(get_db()) as db:
        total_toggles = db.query(SecurityAuditLog).filter(SecurityAuditLog.action == "toggle_client_mode").count()
        blocked_exports = db.query(SecurityAuditLog).filter(SecurityAuditLog.action == "export_attempt_blocked").count()
        approvals_total = db.query(PromptApproval).count()
        approvals_approved = db.query(PromptApproval).filter(PromptApproval.is_approved == True).count()
        prompts_created_30d = db.query(SecurityAuditLog).filter(
            SecurityAuditLog.action == "create_prompt", 
            SecurityAuditLog.created_at >= (now - timedelta(days=30))
        ).count()
        
        report = {
            "client_mode_toggles": total_toggles,
            "blocked_exports": blocked_exports,
            "approvals": {"total": approvals_total, "approved": approvals_approved, "pending": approvals_total - approvals_approved},
            "prompts_created_30d": prompts_created_30d,
        }
        
        return templates.TemplateResponse("compliance.html", {
            "request": request, 
            "title": "Compliance Report", 
            "report": report, 
            "client_mode": mode_manager.is_client_mode(), 
            "context": mode_manager.get_state(), 
            "current_user": user
        })

@router.get("/admin/audit.csv")
async def audit_csv():
    import csv
    from io import StringIO
    
    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(["created_at", "action", "resource_type", "resource_id", "success", "risk_level", "details"])
    
    with next(get_db()) as db:
        logs = db.query(SecurityAuditLog).order_by(SecurityAuditLog.created_at.desc()).limit(1000).all()
        for log in logs:
            writer.writerow([log.created_at, log.action, log.resource_type, log.resource_id, log.success, log.risk_level, str(log.details)])
    
    return HTMLResponse(content=output.getvalue(), media_type="text/csv")
