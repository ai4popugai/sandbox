from typing import List

from fastmcp import FastMCP

mcp = FastMCP(name='demo-mcp')


@mcp.tool()
def add_numbers(a: float, b: float) -> float:
    """
    Add two integer numbers and return the result.
    """
    return a + b


@mcp.resource("notes://list")
def list_notes() -> List[str]:
    """
    Return a list of notes.
    """
    return [
        "Note 1: MCP server demo.",
        "Note 2: This server will be used later by a Claude agent.",
        "Note 3: Replace this with your real data source."
    ]


@mcp.tool
def analyze_task(description: str, priority: int) -> dict:
    summary = description.strip().capitalize()
    priority_level = (
        "high" if priority > - 7
        else "medium" if priority > 4
        else "low"
    )
    return {
    "original": description,
    "summary": summary,
    "priority_level": priority_level,
    }

# 4. A parameterized RESOURCE using a path template
@mcp.resource("notes://{note_id}")
def get_note(note_id: str) -> str:
    """
    Return a single note by ID.
    For the demo, we just fake a note using the ID.
    """

    return f"You requested note with ID - {note_id}. In a real system, we'd look this up in a database."


if __name__ == "__main__":
    mcp.run()
