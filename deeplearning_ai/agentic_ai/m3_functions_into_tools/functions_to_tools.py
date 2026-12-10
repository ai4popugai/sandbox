"""
M3 Agentic AI — Turning functions into tools (ungraded lab), as a plain Python script.

Source: DeepLearning.AI "Agentic AI" course, Module 3, lab M3_UGL_1
https://learn.deeplearning.ai/courses/agentic-ai/lesson/jcl17b67/ungraded-lab%3A-turning-functions-into-tools

Two ways to give an LLM tools (the functions live in tools.py):
  - automatic: pass Python functions + max_turns; aisuite builds the schemas from the
               docstrings, runs the tool calls locally and loops until the final answer;
  - manual:    pass a hand-written JSON schema; you run the tool call yourself and send
               the result back in a second request.

Run:
    python functions_to_tools.py

Everything you would want to change lives in the CONFIG block below: which demos run,
their prompts and the models. Files the tools write (notes, QR codes) go to OUTPUT_DIR.
Needs OPENAI_API_KEY in the environment or in a .env file. The weather tool calls
ipinfo.io and open-meteo.com.
"""

import json
import os
from functools import lru_cache
from pathlib import Path

import aisuite as ai
from dotenv import load_dotenv

import tools

# =============================================================================
# CONFIG — the only place to edit
# =============================================================================
MANUAL_MODEL = "openai:gpt-4o"  # the lab's model for the hand-written schema demo
AUTO_MODEL = "openai:gpt-6-luna"  # the lab's model for automatic tool calling
OUTPUT_DIR = "output"  # created next to this script; the tools write their files here
LOGO_PATH = "dl_logo.jpg"  # next to this script; embedded in the QR codes

# Which demos to run, in order. Names are the keys of DEMOS below.
RUN_DEMOS = ["manual_time", "auto_time", "weather", "note", "qr", "multi"]

# {logo} is replaced by the absolute path of LOGO_PATH.
DEMOS = {
    "auto_time": {"prompt": "What time is it?", "tools": [tools.get_current_time], "max_turns": 5},
    "weather": {"prompt": "Can you get the weather for my location?", "tools": tools.ALL_TOOLS, "max_turns": 5},
    "note": {
        "prompt": "Can you make a txt note for me called reminders.txt that reminds me to call Daniel tomorrow at 7PM?",
        "tools": tools.ALL_TOOLS,
        "max_turns": 5,
    },
    "qr": {
        "prompt": "Can you make a QR code for me using my company's logo that goes to www.deeplearning.ai? "
                  "The logo is located at `{logo}`. You can call it dl_qr_code.",
        "tools": tools.ALL_TOOLS,
        "max_turns": 5,
    },
    "multi": {
        "prompt": "Can you help me create a qr code that goes to www.deeplearning.com from the image {logo}? "
                  "Also write me a txt note with the current weather please.",
        "tools": tools.ALL_TOOLS,
        "max_turns": 10,
    },
    # Not a tool list: handled by run_manual_tool_demo with tools.GET_CURRENT_TIME_SCHEMA.
    "manual_time": {"prompt": "What time is it?"},
}


# =============================================================================
# LLM access
# =============================================================================
@lru_cache(maxsize=1)
def llm_client() -> ai.Client:
    load_dotenv()
    return ai.Client()


def model_kwargs(model: str) -> dict:
    """GPT-6 models only call tools through this API with reasoning_effort="none" (per the lab)."""
    return {"reasoning_effort": "none"} if "gpt-6" in model else {}


# =============================================================================
# Tool calling
# =============================================================================
def ask_with_tools(prompt: str, tool_functions: list, model: str, max_turns: int):
    """Automatic mode: aisuite turns the functions into tools and executes the calls itself."""
    return llm_client().chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        tools=tool_functions,
        max_turns=max_turns,
        **model_kwargs(model),
    )


def ask_with_manual_tool(prompt: str, model: str) -> str:
    """
    Manual mode: the model only sees the JSON schema. If it asks for get_current_time,
    run it here, append the result to the conversation and ask again for the final answer.
    """
    schemas = [tools.GET_CURRENT_TIME_SCHEMA]
    local_functions = {"get_current_time": tools.get_current_time}
    messages = [{"role": "user", "content": prompt}]

    response = llm_client().chat.completions.create(model=model, messages=messages, tools=schemas)
    print_section("Raw first response (note tool_calls under message)",
                  json.dumps(response.model_dump(), indent=2, default=str))

    message = response.choices[0].message
    if not message.tool_calls:
        return message.content

    messages.append(message)
    for tool_call in message.tool_calls:
        args = json.loads(tool_call.function.arguments or "{}")
        result = local_functions[tool_call.function.name](**args)
        messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": str(result)})

    final = llm_client().chat.completions.create(model=model, messages=messages, tools=schemas)
    return final.choices[0].message.content


# =============================================================================
# Output
# =============================================================================
def print_section(title: str, content: str) -> None:
    bar = "=" * 80
    print(f"\n{bar}\n{title}\n{'-' * 80}\n{content}\n{bar}")


def _pretty_json(text: str) -> str:
    try:
        return json.dumps(json.loads(text), indent=2, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(text)


def print_tool_trace(response) -> None:
    """Terminal version of the lab's display_functions.pretty_print_chat_completion."""
    choice = response.choices[0]
    sequence = []
    for step in getattr(choice, "intermediate_messages", []):
        if getattr(step, "tool_calls", None):
            for call in step.tool_calls:
                sequence.append(call.function.name)
                print(f"🧠 LLM action [{len(sequence)}]: {call.function.name}({_pretty_json(call.function.arguments)})")
        elif isinstance(step, dict) and step.get("role") == "tool":
            print(f"🔧 Tool response: {step.get('name')} -> {_pretty_json(step.get('content'))}")
    print(f"✅ Final message: {choice.message.content}")
    if sequence:
        print(f"🧭 Tool sequence: {' → '.join(sequence)}")


# =============================================================================
# Demos
# =============================================================================
def run_manual_tool_demo(prompt: str, model: str) -> None:
    print_section(f"🛠️ manual_time — hand-written schema ({model})", prompt)
    print_section("Final answer", ask_with_manual_tool(prompt, model))


def run_auto_tool_demo(name: str, prompt: str, tool_functions: list, model: str, max_turns: int) -> None:
    print_section(f"🤖 {name} — automatic tool calling ({model})", prompt)
    print_tool_trace(ask_with_tools(prompt, tool_functions, model, max_turns))


def run_demos(demo_names: list[str], manual_model: str, auto_model: str, logo_path: str) -> None:
    for name in demo_names:
        demo = DEMOS[name]
        prompt = demo["prompt"].format(logo=logo_path)
        if name == "manual_time":
            run_manual_tool_demo(prompt, manual_model)
        else:
            run_auto_tool_demo(name, prompt, demo["tools"], auto_model, demo["max_turns"])
    print_section("📁 Files written by the tools", "\n".join(sorted(os.listdir("."))) or "(none)")


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    logo_path = str(script_dir / LOGO_PATH)
    # The tools write relative paths (reminders.txt, dl_qr_code.png): keep them in OUTPUT_DIR.
    output_dir = script_dir / OUTPUT_DIR
    output_dir.mkdir(exist_ok=True)
    os.chdir(output_dir)

    run_demos(RUN_DEMOS, MANUAL_MODEL, AUTO_MODEL, logo_path)


if __name__ == "__main__":
    main()
