"""
M3 Agentic AI — Graded Lab: Tool Use and Reflective Agents, as a plain Python script.

Source: DeepLearning.AI "Agentic AI" course, Module 3, graded lab (C1M3_Assignment.ipynb)
https://learn.deeplearning.ai/courses/agentic-ai/lesson/gymk403p/m3-graded-lab

A mini research agent:
  1. Research: the model calls arXiv / Tavily search tools in a loop (OpenAI tool calling,
               executed by hand) until it writes a sourced report.
  2. Reflect:  the model reviews the report (Strengths, Limitations, Suggestions,
               Opportunities) and rewrites it; the reply is JSON.
  3. Publish:  the model converts the revised report to an HTML page -> OUTPUT_HTML.

The lab's exercises are in the "Exercises" section: two small pieces of the tool-calling
loop (Exercise 1) and two prompts (Exercises 2 and 3).

Run:
    python research_agent.py

Everything you would want to change lives in the CONFIG block below.
Needs OPENAI_API_KEY and TAVILY_API_KEY in the environment or in a .env file.
"""

import json
import re
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

import research_tools

# =============================================================================
# CONFIG — the only place to edit
# =============================================================================
RESEARCH_TOPIC = "Radio observations of recurrent novae"
RESEARCH_MODEL = "gpt-4o"
MAX_TOOL_TURNS = 10  # LLM rounds in the research loop
REFLECTION_MODEL = "gpt-4o-mini"
REFLECTION_TEMPERATURE = 0.3
HTML_MODEL = "gpt-4o"
HTML_TEMPERATURE = 0.5
OUTPUT_HTML = "output/report.html"  # relative to this script's folder

RESEARCH_SYSTEM_PROMPT = (
    "You are a research assistant that can search the web and arXiv to write detailed, "
    "accurate, and properly sourced research reports.\n\n"
    "🔍 Use tools when appropriate (e.g., to find scientific papers or web content).\n"
    "📚 Cite sources whenever relevant. Do NOT omit citations for brevity.\n"
    "🌐 When possible, include full URLs (arXiv links, web sources, etc.).\n"
    "✍️ Use an academic tone, organize output into clearly labeled sections, and include "
    "inline citations or footnotes as needed.\n"
    "🚫 Do not include placeholder text such as '(citation needed)' or '(citations omitted)'."
)
REFLECTION_SYSTEM_PROMPT = "You are an academic reviewer and editor."
HTML_SYSTEM_PROMPT = "You convert plaintext reports into full clean HTML documents."


# =============================================================================
# LLM access
# =============================================================================
@lru_cache(maxsize=1)
def llm_client() -> OpenAI:
    load_dotenv()
    return OpenAI()


# =============================================================================
# Exercises
# =============================================================================
def request_next_step(model: str, messages: list, tools: list):
    """
    Exercise 1a: one round of the research loop. Call llm_client().chat.completions.create
    with this model, messages and tools, let the model pick tools itself (tool_choice),
    temperature=1. Return the response.
    Docs: https://platform.openai.com/docs/guides/function-calling#tool-choice
    """
    return llm_client().chat.completions.create(
        model=model,
        messages=messages,
        tools=tools,
        tool_choice="auto",  # the model decides: call a tool, or answer with the final text
        temperature=1,
    )


def tool_result_message(call, tool_name: str, result) -> dict:
    """
    Exercise 1b: the message that hands a tool's result back to the model.
    Keys: role ("tool"), tool_call_id (the id of `call`), name, content (json.dumps of result).
    """
    return {
        "role": "tool",
        "tool_call_id": call.id,  # ties this result to the model's request
        "name": tool_name,
        "content": json.dumps(result),
    }


def build_reflection_prompt(report: str) -> str:
    """
    Exercise 2: ask for ONLY valid JSON: {"reflection": "<text>", "revised_report": "<text>"}.
    The reflection must cover Strengths, Limitations, Suggestions and Opportunities; the
    revised report should apply them and improve clarity and academic tone.
    """
    return f"""
You are reviewing the research report below as an academic reviewer and editor.

REPORT:
\"\"\"
{report}
\"\"\"

Task 1 — Reflection.
Write a structured critique of the report with exactly these four labeled sections:
- Strengths: what the report does well (coverage, sources, structure).
- Limitations: gaps, weak or unsupported claims, missing citations, unclear parts.
- Suggestions: concrete changes that would fix the limitations.
- Opportunities: related directions, data or sources that could extend the report.

Task 2 — Revised report.
Rewrite the report applying your suggestions: improve clarity, structure and academic tone,
organize it into clearly labeled sections, and keep every source and URL from the original.
Do not invent new sources or citations.

Output format:
Return ONLY a valid JSON object, with no markdown, no code fences and no text before or after it:
{{"reflection": "<the four sections as plain text>", "revised_report": "<the full revised report>"}}
Escape newlines and quotes inside the strings so the JSON stays valid.
"""


def build_html_prompt(report: str) -> str:
    """
    Exercise 3: ask to turn the plain-text report into valid, clean HTML with section
    headers, paragraphs and clickable links, keeping the citations; ONLY HTML, no commentary.
    """
    return f"""
Convert the research report below into a complete, clean HTML document.

REPORT:
\"\"\"
{report}
\"\"\"

Requirements:
- Return a full document: <!DOCTYPE html>, <html>, <head> with a <title> and a small <style> block, and <body>.
- Use <h1> for the report title and <h2>/<h3> for its sections; wrap text in <p>, lists in <ul>/<ol>.
- Turn every URL into a clickable link: <a href="URL" target="_blank">URL or source name</a>.
- Keep all content and the original citation style; do not add, remove or invent information.
- Return ONLY the HTML, with no markdown, no code fences and no commentary before or after it.
"""


# =============================================================================
# Pipeline steps (same names as the graded functions)
# =============================================================================
def run_tool_call(call) -> dict:
    """Execute one tool call the model asked for and wrap the result as a "tool" message."""
    tool_name = call.function.name
    args = json.loads(call.function.arguments or "{}")
    print(f"🛠️ {tool_name}({args})")
    try:
        result = research_tools.TOOL_MAPPING[tool_name](**args)
    except Exception as e:  # unknown tool or bad arguments: let the model see the error
        result = {"error": str(e)}
    return tool_result_message(call, tool_name, result)


def generate_research_report_with_tools(prompt: str, model: str = RESEARCH_MODEL, max_turns: int = MAX_TOOL_TURNS) -> str:
    """Step 1: loop model -> tool calls -> results -> model until it answers without tools."""
    messages = [
        {"role": "system", "content": RESEARCH_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    for _ in range(max_turns):
        msg = request_next_step(model, messages, research_tools.TOOL_DEFS).choices[0].message
        messages.append(msg)
        if not msg.tool_calls:
            return msg.content
        messages.extend(run_tool_call(call) for call in msg.tool_calls)

    # The lab's version crashes here (final_text is never set); say what happened instead.
    raise RuntimeError(f"No final report after {max_turns} turns: the model kept calling tools.")


def parse_json_reply(text: str) -> dict:
    """The reply should be pure JSON; models still wrap it in ```json fences sometimes."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip()).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        raise ValueError("The output of the LLM was not valid JSON. Adjust your prompt.") from None


def reflection_and_rewrite(report, model: str = REFLECTION_MODEL, temperature: float = REFLECTION_TEMPERATURE) -> dict:
    """Step 2: report (text or messages) -> {"reflection": ..., "revised_report": ...}."""
    report = research_tools.parse_input(report)
    response = llm_client().chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": REFLECTION_SYSTEM_PROMPT},
            {"role": "user", "content": build_reflection_prompt(report)},
        ],
        temperature=temperature,
    )
    data = parse_json_reply(response.choices[0].message.content)
    return {
        "reflection": str(data.get("reflection", "")).strip(),
        "revised_report": str(data.get("revised_report", "")).strip(),
    }


def convert_report_to_html(report, model: str = HTML_MODEL, temperature: float = HTML_TEMPERATURE) -> str:
    """Step 3: report (text or messages) -> full HTML document."""
    report = research_tools.parse_input(report)
    response = llm_client().chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": HTML_SYSTEM_PROMPT},
            {"role": "user", "content": build_html_prompt(report)},
        ],
        temperature=temperature,
    )
    html = response.choices[0].message.content.strip()
    return re.sub(r"^```(?:html)?\s*|\s*```$", "", html).strip()


# =============================================================================
# Workflow
# =============================================================================
def print_section(title: str, content: str) -> None:
    bar = "=" * 80
    print(f"\n{bar}\n{title}\n{'-' * 80}\n{content}\n{bar}")


def run_pipeline(topic: str, output_html: Path) -> dict:
    """Research with tools -> reflect and rewrite -> HTML file. Returns all artifacts."""
    print_section("❓ Research topic", topic)

    report = generate_research_report_with_tools(topic)
    print_section(f"📚 Step 1 — Research report ({RESEARCH_MODEL})", report)

    reviewed = reflection_and_rewrite(report)
    print_section(f"🧠 Step 2 — Reflection ({REFLECTION_MODEL})", reviewed["reflection"])
    print_section("✍️ Step 2 — Revised report", reviewed["revised_report"])

    html = convert_report_to_html(reviewed["revised_report"])
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(html, encoding="utf-8")
    print_section(f"📰 Step 3 — HTML ({HTML_MODEL})", f"Saved to {output_html}\n\n{html[:600]}\n... [truncated]")

    return {"report": report, **reviewed, "html": html, "html_path": output_html}


def main() -> None:
    run_pipeline(RESEARCH_TOPIC, Path(__file__).resolve().parent / OUTPUT_HTML)


if __name__ == "__main__":
    main()
