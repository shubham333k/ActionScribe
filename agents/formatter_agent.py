"""
agents/formatter_agent.py
──────────────────────────
Validates and normalizes scored action items using Pydantic structured output.

Guarantees every action item conforms to the ActionItem schema before
being dispatched to Notion/Slack.

Uses a Groq-hosted LLM with structured output — no GPU required.

Scoring arithmetic (priority_score = urgency × impact) and the priority label
are computed in code, never trusted from the LLM, so they are always consistent.
"""

import logging
from typing import List, Optional

from pydantic import BaseModel, Field

from agents.llm import get_llm

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic Schemas (these are the data contracts)
# ─────────────────────────────────────────────────────────────────────────────

class ActionItem(BaseModel):
    """Final validated action item — matches Notion + Slack payload schema."""

    task: str = Field(description="Clear, actionable task description")
    owner: str = Field(description="Person responsible for the task, or 'TBD'")
    deadline: str = Field(description="ISO date YYYY-MM-DD or 'TBD'")
    urgency_score: int = Field(ge=1, le=5, description="Urgency rating 1-5")
    impact_score: int = Field(ge=1, le=5, description="Impact rating 1-5")
    priority_score: int = Field(ge=1, le=25, description="urgency_score × impact_score")
    priority_label: str = Field(description="Critical / High / Medium / Low")
    confidence: float = Field(ge=0.0, le=1.0, description="AI extraction confidence 0.0-1.0")
    needs_review: bool = Field(default=False, description="True if manual review is recommended")
    source_excerpt: Optional[str] = Field(
        default=None, description="Original quote from transcript"
    )


class MeetingOutput(BaseModel):
    """Container holding all validated action items for a meeting."""

    actions: List[ActionItem]


# ─────────────────────────────────────────────────────────────────────────────
# Deterministic scoring helpers (same bands as the prioritizer agent)
# ─────────────────────────────────────────────────────────────────────────────

def _priority_label(priority: int) -> str:
    """20-25 Critical, 12-19 High, 6-11 Medium, 1-5 Low."""
    if priority >= 20:
        return "Critical"
    if priority >= 12:
        return "High"
    if priority >= 6:
        return "Medium"
    return "Low"


def _enforce_scoring(item: dict) -> dict:
    """Recompute priority_score and priority_label from urgency × impact."""
    urgency = max(1, min(5, int(item.get("urgency_score") or 3)))
    impact = max(1, min(5, int(item.get("impact_score") or 3)))
    priority = urgency * impact
    item["urgency_score"] = urgency
    item["impact_score"] = impact
    item["priority_score"] = priority
    item["priority_label"] = _priority_label(priority)
    return item


# ─────────────────────────────────────────────────────────────────────────────
# Main Function
# ─────────────────────────────────────────────────────────────────────────────

def run_formatter(prioritized_items: list) -> list:
    """
    Normalize and validate prioritized items against the ActionItem schema.

    Uses a Groq-hosted LLM with structured output (function calling under the hood)
    to guarantee schema compliance, then enforces the scoring arithmetic in code.

    Args:
        prioritized_items: List of dicts from run_prioritizer().

    Returns:
        List of dicts, each validated against ActionItem schema.
        Falls back to best-effort normalization if structured output fails
        or if the LLM drops/adds items.
    """
    if not prioritized_items:
        logger.warning("Formatter received empty list — returning empty.")
        return []

    llm = get_llm()
    structured_llm = llm.with_structured_output(MeetingOutput)

    instruction = (
        "Normalize and validate these action items into the required schema. "
        "Return exactly one output item per input item; do not drop, merge or add items. "
        "Map the 'action' field to 'task'. "
        "Set urgency_score=3 and impact_score=3 if they are missing. "
        f"Items:\n\n{prioritized_items}"
    )

    try:
        result: MeetingOutput = structured_llm.invoke(instruction)
        formatted = [_enforce_scoring(item.model_dump()) for item in result.actions]

        if len(formatted) != len(prioritized_items):
            logger.warning(
                "Formatter returned %d items for %d inputs. Falling back.",
                len(formatted), len(prioritized_items),
            )
            return _manual_normalize(prioritized_items)

        logger.info("Formatter validated %d items.", len(formatted))
        return formatted

    except Exception as e:
        logger.error("Formatter structured output failed: %s. Falling back.", str(e))
        # Fallback: manually normalize without LLM call
        return _manual_normalize(prioritized_items)


def _manual_normalize(items: list) -> list:
    """
    Best-effort normalization without LLM — used as a fallback.
    Maps 'action' → 'task' and fills in defaults for missing fields.
    """
    normalized = []
    for raw in items:
        try:
            scored = _enforce_scoring(dict(raw))

            item = ActionItem(
                task=raw.get("task") or raw.get("action", "Unknown task"),
                owner=raw.get("owner") or "TBD",
                deadline=raw.get("deadline") or "TBD",
                urgency_score=scored["urgency_score"],
                impact_score=scored["impact_score"],
                priority_score=scored["priority_score"],
                priority_label=scored["priority_label"],
                confidence=float(raw.get("confidence", 0.5)),
                needs_review=bool(raw.get("needs_review", False)),
                source_excerpt=raw.get("source_excerpt"),
            )
            normalized.append(item.model_dump())
        except Exception as exc:
            logger.warning("Skipping malformed item during fallback normalization: %s", exc)
    return normalized
