import sys
from typing import List

from mcp.server import MCPServer
from pydantic import BaseModel

mcp = MCPServer(name="schema-validation-demo")


# Define schemas (manual use)

class Task(BaseModel):
    id: int
    title: str
    priority: str

class TaskList(BaseModel):
    tasks: List[Task]


# Valid resource

@mcp.resource("tasks://list")
def list_tasks():
    data = {
        "tasks": [
            {"id": 1, "title": "Prepare slides", "priority": "high"},
            {"id": 2, "title": "Record demo", "priority": "medium"},
            {"id": 3, "title": "Upload content", "priority": "low"},
        ]
    }

    # Enforce schema manually
    validated = TaskList.model_validate(data)
    return validated.model_dump()


# Broken resource (schema error)

@mcp.resource("tasks://broken")
def broken_tasks():
    data = {
        "tasks": [
            {"id": "one", "title": "Invalid task", "priority": "urgent"}
        ]
    }

    # This will raise a validation error
    validated = TaskList.model_validate(data)
    return validated.model_dump()

if __name__ == "__main__":
    # stderr, because stdout carries the MCP messages in stdio mode
    print("Starting MCP Schema Validation Demo...", file=sys.stderr)
    mcp.run()
