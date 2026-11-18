from __future__ import annotations

import random
import time

from langchain_core.tools import tool
from backend.config import get_logger

"""Service functions exposed for agent/tool integration.

These are intentionally thin wrappers around Jira service functions. They can
later be decorated with @tool if the application moves to tool-calling agents.
"""
from backend.jira_service import create_ticket, get_employee_tickets

__all__ = ["create_ticket", "get_employee_tickets"]
logger = get_logger()