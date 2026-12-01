# approvals.py
"""Park a run that needs a human, resume it when the human answers."""
import json
from pathlib import Path

from pydantic_ai import DeferredToolRequests, ModelMessagesTypeAdapter
from pydantic_ai.messages import ModelMessage

PENDING_DIR = Path("pending")


def park(issue_number: int, prompt_version: str,
         requests: DeferredToolRequests,
         messages: list[ModelMessage], pending_dir: Path = PENDING_DIR
         ) -> Path:
    pending_dir.mkdir(exist_ok=True)
    path = pending_dir / f"{issue_number}.json"
    path.write_text(json.dumps({
        "issue_number": issue_number,
        "prompt_version": prompt_version,
        "approvals": [
            {"tool_call_id": c.tool_call_id, "tool_name": c.tool_name,
             "args": c.args_as_dict()}
            for c in requests.approvals
        ],
        "messages": json.loads(
            ModelMessagesTypeAdapter.dump_json(messages)
        ),
    }, indent=2))
    return path


def load(path: Path) -> tuple[dict, list[ModelMessage]]:
    data = json.loads(path.read_text())
    messages = ModelMessagesTypeAdapter.validate_python(data["messages"])
    return data, messages
