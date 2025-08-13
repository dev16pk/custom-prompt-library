from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session
from database_unified import Prompt
from security import redact_sensitive
from database_unified import (
    get_db as get_enterprise_db,
    AIAgent,
    AgentActivity,
    AgentCommunication,
)
import json


class BaseAgent:
    def __init__(self, name: str):
        self.name = name

    def run(self, db: Session, prompt: Prompt) -> Dict[str, Any]:
        raise NotImplementedError


class OptimizerAgent(BaseAgent):
    def __init__(self):
        super().__init__("optimizer")

    def run(self, db: Session, prompt: Prompt) -> Dict[str, Any]:
        text = prompt.processed_text or prompt.original_text
        if not text:
            return {"success": False, "message": "empty"}
        # naive optimization: trim whitespace and ensure imperative tone marker
        optimized = text.strip()
        if not optimized.endswith("."):
            optimized += "."
        gain = min(max((len(text) - len(optimized)) / max(len(text), 1), 0.0), 0.15)
        return {
            "success": True,
            "optimized_text": optimized,
            "optimization_score": round(0.7 + gain, 2),
            "notes": ["Whitespace normalization", "Tone normalization"],
        }


class ReviewerAgent(BaseAgent):
    def __init__(self):
        super().__init__("reviewer")

    def run(self, db: Session, prompt: Prompt) -> Dict[str, Any]:
        text = prompt.processed_text or prompt.original_text or ""
        flags: List[str] = []
        if len(text) < 40:
            flags.append("too_short")
        if len(text) > 4000:
            flags.append("too_long")
        if "please" not in text.lower():
            flags.append("missing_politeness")
        return {"success": True, "flags": flags, "quality": 1 - min(len(flags) * 0.2, 0.8)}


class SecurityScannerAgent(BaseAgent):
    def __init__(self):
        super().__init__("security_scanner")

    def run(self, db: Session, prompt: Prompt) -> Dict[str, Any]:
        original = prompt.original_text or ""
        redacted = redact_sensitive(original)
        findings = []
        if redacted != original:
            findings.append("sensitive_content_redacted")
        return {"success": True, "findings": findings, "redacted_preview": redacted[:200]}


def run_default_agents(db: Session, prompt: Prompt, client_mode: bool) -> Dict[str, Any]:
    """
    Execute a small pipeline of agents. In client mode, include security scanner first.
    """
    agents: List[BaseAgent] = []
    if client_mode:
        agents.append(SecurityScannerAgent())
    agents.extend([ReviewerAgent(), OptimizerAgent()])

    results: Dict[str, Any] = {"ran": []}
    for agent in agents:
        try:
            res = agent.run(db, prompt)
            results[agent.name] = res
            results["ran"].append(agent.name)
        except Exception as exc:  # pragma: no cover
            results[agent.name] = {"success": False, "error": str(exc)}
            results["ran"].append(agent.name)

    return results


class Orchestrator:
    """
    Simple orchestration layer that coordinates agents and records
    inter-agent communications in the enterprise database.
    """

    def __init__(self):
        self.security_scanner = SecurityScannerAgent()
        self.reviewer = ReviewerAgent()
        self.optimizer = OptimizerAgent()

    def _ensure_agent(self, edb, name: str, agent_type: str = "suggester") -> int:
        existing = edb.query(AIAgent).filter(AIAgent.name == name).first()
        if existing:
            return existing.id
        agent = AIAgent(name=name, agent_type=agent_type, is_active=True)
        edb.add(agent)
        edb.flush()
        return agent.id

    def _send_message(
        self,
        edb,
        sender_id: int,
        receiver_id: int,
        message_type: str,
        content: Dict[str, Any],
        response_required: bool = False,
        priority: str = "normal",
    ):
        comm = AgentCommunication(
            sender_agent_id=sender_id,
            receiver_agent_id=receiver_id,
            message_type=message_type,
            message_content=content,
            context_data={},
            response_required=response_required,
            priority=priority,
        )
        edb.add(comm)
        edb.flush()
        return comm.id

    def _record_activity(
        self,
        edb,
        agent_id: int,
        prompt_id: int,
        activity_type: str,
        input_data: Optional[Dict[str, Any]],
        output_data: Optional[Dict[str, Any]],
        success: bool,
        suggestions: Optional[Dict[str, Any]] = None,
        optimizations: Optional[Dict[str, Any]] = None,
        security_findings: Optional[List[str]] = None,
        error_message: Optional[str] = None,
    ) -> int:
        activity = AgentActivity(
            agent_id=agent_id,
            prompt_id=prompt_id,
            activity_type=activity_type,
            input_data=input_data or {},
            output_data=output_data or {},
            success=success,
            error_message=error_message,
            suggestions=suggestions,
            optimizations=optimizations,
            security_findings={"findings": security_findings} if security_findings else None,
        )
        edb.add(activity)
        edb.flush()
        return activity.id

    def orchestrate_prompt(self, db: Session, prompt: Prompt, client_mode: bool) -> Dict[str, Any]:
        summary: Dict[str, Any] = {"messages": 0, "steps": []}
        with next(get_enterprise_db()) as edb:
            # Ensure agents are registered
            sec_id = self._ensure_agent(edb, "security_scanner", "security_scanner")
            rev_id = self._ensure_agent(edb, "reviewer", "reviewer")
            opt_id = self._ensure_agent(edb, "optimizer", "optimizer")

            # Step 1: Security scan
            sec_res = self.security_scanner.run(db, prompt)
            summary["steps"].append({"agent": "security_scanner", "result": sec_res})
            try:
                self._record_activity(
                    edb,
                    agent_id=sec_id,
                    prompt_id=prompt.id,
                    activity_type="scan",
                    input_data={"prompt_preview": (prompt.processed_text or prompt.original_text or "")[:200]},
                    output_data=sec_res,
                    success=bool(sec_res.get("success")),
                    security_findings=sec_res.get("findings"),
                )
            except Exception:
                pass
            if sec_res.get("findings"):
                alert_id = self._send_message(
                    edb,
                    sender_id=sec_id,
                    receiver_id=rev_id,
                    message_type="alert",
                    content={
                        "prompt_id": prompt.id,
                        "findings": sec_res.get("findings"),
                        "note": "Sensitive content flagged",
                    },
                    response_required=True,
                    priority="high",
                )
                summary["messages"] += 1

            # Step 2: Review
            rev_res = self.reviewer.run(db, prompt)
            summary["steps"].append({"agent": "reviewer", "result": rev_res})
            try:
                self._record_activity(
                    edb,
                    agent_id=rev_id,
                    prompt_id=prompt.id,
                    activity_type="review",
                    input_data={"prompt_preview": (prompt.processed_text or prompt.original_text or "")[:200]},
                    output_data=rev_res,
                    success=bool(rev_res.get("success", True)),
                    suggestions={"flags": rev_res.get("flags", [])},
                )
            except Exception:
                pass
            flags = rev_res.get("flags", [])
            if flags:
                # Ask optimizer to improve based on flags
                request_id = self._send_message(
                    edb,
                    sender_id=rev_id,
                    receiver_id=opt_id,
                    message_type="request",
                    content={
                        "prompt_id": prompt.id,
                        "improvement_targets": flags,
                        "guidance": "Normalize tone and improve clarity",
                    },
                    response_required=True,
                )
                summary["messages"] += 1

            # Step 3: Optimization
            opt_res = self.optimizer.run(db, prompt)
            summary["steps"].append({"agent": "optimizer", "result": opt_res})
            try:
                self._record_activity(
                    edb,
                    agent_id=opt_id,
                    prompt_id=prompt.id,
                    activity_type="optimize",
                    input_data={"targets": flags},
                    output_data=opt_res,
                    success=bool(opt_res.get("success")),
                    optimizations={
                        "notes": opt_res.get("notes"),
                        "optimization_score": opt_res.get("optimization_score"),
                    },
                )
            except Exception:
                pass
            # Notify reviewer of optimization summary
            response_id = self._send_message(
                edb,
                sender_id=opt_id,
                receiver_id=rev_id,
                message_type="response",
                content={
                    "prompt_id": prompt.id,
                    "optimization_score": opt_res.get("optimization_score"),
                    "notes": opt_res.get("notes"),
                },
                response_required=False,
            )
            summary["messages"] += 1

            # Mark the last request (if any) as read/handled
            try:
                if 'request_id' in locals():
                    from datetime import datetime as _dt
                    req = edb.query(AgentCommunication).filter(AgentCommunication.id == request_id).first()
                    if req:
                        req.is_read = True
                        req.read_at = _dt.utcnow()
                edb.commit()
            except Exception:
                edb.rollback()

            edb.commit()

        return summary


