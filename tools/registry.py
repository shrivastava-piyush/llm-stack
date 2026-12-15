"""The tool sets: one place that says which agent gets which tools."""
from __future__ import annotations

from tools.base import Registry
from tools.documents import DOCUMENT_TOOLS
from tools.files import FILE_TOOLS
from tools.host import HOST_TOOLS
from tools.hostfiles import HOSTFILE_TOOLS
from tools.sandbox import PYTHON_TOOL
from tools.system import SYSTEM_TOOLS
from tools.market import MARKET_TOOLS
from tools.web import WEB_TOOLS


LOCAL = [*FILE_TOOLS, *DOCUMENT_TOOLS, PYTHON_TOOL, *SYSTEM_TOOLS, *HOST_TOOLS, *HOSTFILE_TOOLS, *WEB_TOOLS, *MARKET_TOOLS]


def local_tools() -> Registry:
    """Steps Claude hands back: every local tool, no hand-off to Claude (no loops)."""
    return Registry(LOCAL)


def job_tools() -> Registry:
    """Queued jobs (chat and CLI): local tools plus the hand-off to Claude (capped by the usage guard)."""
    from tools.escalate import HAND_TO_CLAUDE  # the escalate module imports senior_mcp, which imports this one
    return Registry([*LOCAL, HAND_TO_CLAUDE])
