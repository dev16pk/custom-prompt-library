"""
Shared instances module to ensure singleton behavior across the application.
"""

from prompt_library import PromptLibrary
from context import ModeManager

# Create singleton instances that will be shared across all modules
library = PromptLibrary()
mode_manager = ModeManager()
