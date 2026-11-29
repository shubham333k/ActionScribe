from unittest.mock import MagicMock, patch

from agents.formatter_agent import ActionItem, MeetingOutput, run_formatter


def _item(**kw):
    base = dict(
        task="Fix checkout bug", owner="Anita", deadline="2026-12-06",
        urgency_score=4, impact_score=5, priority_score=15, priority_label="Low",
        confidence=0.9, needs_review=False, source_excerpt="Anita, fix the checkout bug.",
    )
    base.update(kw)
    return ActionItem(**base)


def _mock_llm(mock_get_llm, result=None, error=None):
    structured = MagicMock()
    if error:
        structured.invoke.side_effect = error
    else:
        structured.invoke.return_value = result
    llm = MagicMock()
    llm.with_structured_output.return_value = structured
    mock_get_llm.return_value = llm


class TestFormatterAgent:

    def test_empty_input_returns_empty(self):
        assert run_formatter([]) == []

    @patch("agents.formatter_agent.get_llm")
    def test_score_and_label_are_recomputed_in_code(self, mock_get_llm):
        """LLM returned a wrong score/label; code must fix both (4 x 5 = 20 -> Critical)."""
        _mock_llm(mock_get_llm, MeetingOutput(actions=[_item()]))
        out = run_formatter([{"action": "Fix checkout bug"}])
        assert len(out) == 1
        assert out[0]["priority_score"] == 20
        assert out[0]["priority_label"] == "Critical"

    @patch("agents.formatter_agent.get_llm")
    def test_falls_back_when_llm_drops_items(self, mock_get_llm):
        _mock_llm(mock_get_llm, MeetingOutput(actions=[_item()]))
        items = [
            {"action": "Task A", "owner": "A", "deadline": "2026-12-01",
             "urgency_score": 2, "impact_score": 3},
            {"action": "Task B", "owner": "B", "deadline": "2026-12-02",
             "urgency_score": 5, "impact_score": 5},
        ]
        out = run_formatter(items)
        assert [i["task"] for i in out] == ["Task A", "Task B"]
        assert [i["priority_score"] for i in out] == [6, 25]
        assert [i["priority_label"] for i in out] == ["Medium", "Critical"]

    @patch("agents.formatter_agent.get_llm")
    def test_falls_back_on_llm_error(self, mock_get_llm):
        _mock_llm(mock_get_llm, error=RuntimeError("boom"))
        out = run_formatter([{"action": "Write docs", "owner": "Karan"}])
        assert len(out) == 1
        assert out[0]["task"] == "Write docs"
        assert out[0]["priority_score"] == 9  # defaults 3 x 3
        assert out[0]["priority_label"] == "Medium"
