from typing import Optional, Dict, Any
from threading import RLock
import json
import os


class ModeManager:
    """
    Persistent mode/context manager for multi-developer scenarios.
    Tracks selected project, team, and client security mode.
    State is persisted to a JSON file.
    """

    def __init__(self):
        self._lock = RLock()
        self._state_file = "mode_state.json"
        self._default_state = {
            "client_mode": False,
            "project": None,            # e.g., { code, name }
            "team": None,               # e.g., "frontend"
            "cross_team_sharing": True,
            "enterprise_mode": False,
            "metadata": {},            # arbitrary metadata
        }
        self._state = self._load_state()

        # Demo data for teams and projects; in production, load from DB
        self._catalog = {
            "teams": [
                "frontend",
                "backend",
                "devops",
                "qa",
                "integration",
                "microservices",
                "salesforce",
                "aws",
                "sap",
                "data",
                "ml_ai",
            ],
            "projects": [
                {"code": "POC-INT", "name": "Internal POC", "mode": "non_client"},
                {"code": "CLI-ACME", "name": "Acme Corp", "mode": "client"},
                {"code": "ENT-PLAT", "name": "Enterprise Platform", "mode": "enterprise"},
            ],
        }

    def _load_state(self) -> Dict[str, Any]:
        """Load state from JSON file, or return default state if file doesn't exist."""
        try:
            if os.path.exists(self._state_file):
                with open(self._state_file, 'r', encoding='utf-8') as f:
                    loaded_state = json.load(f)
                    # Merge with default state to ensure all keys exist
                    state = self._default_state.copy()
                    state.update(loaded_state)
                    return state
        except Exception as e:
            print(f"Warning: Could not load state from {self._state_file}: {e}")
        
        return self._default_state.copy()

    def _save_state(self):
        """Save current state to JSON file."""
        try:
            with open(self._state_file, 'w', encoding='utf-8') as f:
                json.dump(self._state, f, indent=2)
        except Exception as e:
            print(f"Warning: Could not save state to {self._state_file}: {e}")

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            # Return a shallow copy to avoid external mutation
            return dict(self._state)

    def get_catalog(self) -> Dict[str, Any]:
        return self._catalog

    def set_team(self, team: Optional[str]):
        with self._lock:
            self._state["team"] = team
            self._save_state()

    def set_project(self, project: Optional[Dict[str, Any]]):
        with self._lock:
            self._state["project"] = project
            # Auto-enable enterprise mode hints based on project meta
            if project and project.get("mode") == "enterprise":
                self._state["enterprise_mode"] = True
            else:
                self._state["enterprise_mode"] = False
            self._save_state()

    def set_cross_team_sharing(self, enabled: bool):
        with self._lock:
            self._state["cross_team_sharing"] = bool(enabled)
            self._save_state()

    def toggle_client_mode(self) -> bool:
        with self._lock:
            self._state["client_mode"] = not self._state["client_mode"]
            self._save_state()
            return self._state["client_mode"]

    def is_client_mode(self) -> bool:
        with self._lock:
            # Only return the explicit client mode flag
            # Project mode is just a hint, not an enforcement
            return bool(self._state["client_mode"])
    
    def is_project_client_mode(self) -> bool:
        """Check if the current project suggests client mode."""
        with self._lock:
            project = self._state.get("project")
            return project and project.get("mode") == "client"

    def derive_required_tags(self) -> Dict[str, Any]:
        """
        Generate auto-tags to apply for the current context (team/project) and
        an array of required tags to enforce for search if cross-team sharing is off.
        """
        with self._lock:
            auto_tags = []
            required_tags = []

            if self._state["team"]:
                team_tag = f"team:{self._state['team']}"
                auto_tags.append(team_tag)
                if not self._state["cross_team_sharing"]:
                    required_tags.append(team_tag)

            if self._state["project"] and self._state["project"].get("code"):
                proj_tag = f"project:{self._state['project']['code']}"
                auto_tags.append(proj_tag)
                if not self._state["cross_team_sharing"]:
                    required_tags.append(proj_tag)

            return {"auto_tags": auto_tags, "required_tags": required_tags}


