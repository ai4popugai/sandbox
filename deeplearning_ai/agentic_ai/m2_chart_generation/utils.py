"""
Helper module for the M2 "Chart Generation" ungraded lab (DeepLearning.AI, Agentic AI course).

Copied from the lab's utils.py with two changes so it runs locally, outside Jupyter:
  * the Anthropic client no longer points at the course's internal proxy
    (http://jupyter-api-proxy.internal.dlai/...), it uses ANTHROPIC_API_KEY directly;
  * print_html() prints to the terminal instead of rendering HTML through IPython.
"""

# === Standard Library ===
import os
import re
import base64
import mimetypes
import traceback as _traceback
from typing import Any

# === Third-Party ===
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from anthropic import Anthropic

# === Env & Clients ===
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")

# Clients are created lazily so the module imports even if one of the keys is missing.
_openai_client: OpenAI | None = None
_anthropic_client: Anthropic | None = None


def openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI(api_key=openai_api_key) if openai_api_key else OpenAI()
    return _openai_client


def anthropic_client() -> Anthropic:
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = Anthropic(api_key=anthropic_api_key) if anthropic_api_key else Anthropic()
    return _anthropic_client


def get_response(model: str, prompt: str) -> str:
    if "claude" in model.lower() or "anthropic" in model.lower():
        # Anthropic Claude format
        message = anthropic_client().messages.create(
            model=model,
            max_tokens=1000,
            messages=[{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        )
        return message.content[0].text

    # Default to OpenAI format for all other models (gpt-4, o3-mini, o1, etc.)
    response = openai_client().responses.create(
        model=model,
        input=prompt,
    )
    return response.output_text


# === Data Loading ===
def load_and_prepare_data(csv_path: str) -> pd.DataFrame:
    """Load CSV and derive date parts commonly used in charts."""
    df = pd.read_csv(csv_path)
    # Be tolerant if 'date' exists
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["quarter"] = df["date"].dt.quarter
        df["month"] = df["date"].dt.month
        df["year"] = df["date"].dt.year
    return df


# === Helpers ===
def make_schema_text(df: pd.DataFrame) -> str:
    """Return a human-readable schema from a DataFrame."""
    return "\n".join(f"- {c}: {dt}" for c, dt in df.dtypes.items())


def ensure_execute_python_tags(text: str) -> str:
    """Normalize code to be wrapped in <execute_python>...</execute_python>."""
    text = text.strip()
    # Strip ```python fences if present
    text = re.sub(r"^```(?:python)?\s*|\s*```$", "", text).strip()
    if "<execute_python>" not in text:
        text = f"<execute_python>\n{text}\n</execute_python>"
    return text


def encode_image_b64(path: str) -> tuple[str, str]:
    """Return (media_type, base64_str) for an image file path."""
    mime, _ = mimetypes.guess_type(path)
    media_type = mime or "image/png"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return media_type, b64


def print_html(content: Any, title: str | None = None, is_image: bool = False):
    """
    Terminal replacement for the notebook's HTML "card" printer.
    - is_image=True and content is a path: print the path (open the PNG yourself).
    - DataFrame / Series: print as a table.
    - Anything else: print as text.
    """
    bar = "=" * 80
    print(f"\n{bar}")
    if title:
        print(title)
        print("-" * 80)
    if is_image and isinstance(content, str):
        status = "" if os.path.exists(content) else "  (file not found!)"
        print(f"[image] {os.path.abspath(content)}{status}")
    elif isinstance(content, (pd.DataFrame, pd.Series)):
        with pd.option_context("display.max_columns", None, "display.width", 200):
            print(content.to_string())
    else:
        print(content)
    print(bar)


def image_anthropic_call(model_name: str, prompt: str, media_type: str, b64: str) -> str:
    """
    Call Anthropic Claude (messages.create) with text+image and return *all* text blocks concatenated.
    Adds a system message to enforce strict JSON output.
    """
    msg = anthropic_client().messages.create(
        model=model_name,
        max_tokens=2000,
        temperature=0,
        system=(
            "You are a careful assistant. Respond with a single valid JSON object only. "
            "Do not include markdown, code fences, or commentary outside JSON."
        ),
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}},
            ],
        }],
    )

    # Anthropic returns a list of content blocks; collect all text
    parts = []
    for block in (msg.content or []):
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "".join(parts).strip()


def image_openai_call(model_name: str, prompt: str, media_type: str, b64: str) -> str:
    data_url = f"data:{media_type};base64,{b64}"
    resp = openai_client().responses.create(
        model=model_name,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": data_url},
                ],
            }
        ],
    )
    return (resp.output_text or "").strip()


# === Safe execution of LLM-generated code ===
def extract_code(text: str) -> str:
    """Return the code inside <execute_python>...</execute_python> (or the raw text if no tags)."""
    m = re.search(r"<execute_python>([\s\S]*?)</execute_python>", text)
    code = m.group(1) if m else text
    code = re.sub(r"^```(?:python)?\s*|\s*```$", "", code.strip()).strip()
    return code


# Matches a whole line like `df = pd.read_csv('coffee_sales.csv')` (any pandas read_* call).
_DF_RELOAD_RE = re.compile(r"^(\s*)df\s*=\s*[\w.]*read_\w+\(.*\)\s*$", re.MULTILINE)


def neutralize_df_reload(code: str) -> str:
    """
    Models sometimes ignore "df is already loaded" and write `df = pd.read_csv(...)`.
    That replaces the prepared df (with year/quarter/month) by the raw CSV and the
    code then fails with KeyError: 'year'. Turn such lines into a no-op.
    """
    new_code, n = _DF_RELOAD_RE.subn(r"\1pass  # removed: df is already loaded and prepared", code)
    if n:
        print_html(f"Removed {n} line(s) that reloaded df from a file.", title="⚠️ Generated code tried to reload df")
    return new_code


def run_generated_code(code: str, df: pd.DataFrame, model: str = "gpt-4o-mini", max_retries: int = 1) -> str:
    """
    Execute LLM-generated plotting code with a fresh namespace containing `df`.
    If it raises, send the code + traceback back to the model, ask for a corrected
    version and retry (at most `max_retries` times). Returns the code that finally ran.
    Never raises: on repeated failure it prints the error and returns the last code.
    """
    code = extract_code(code)
    for attempt in range(max_retries + 1):
        code = neutralize_df_reload(code)
        try:
            exec(code, {"df": df})
            return code
        except Exception:
            tb = _traceback.format_exc()
            if attempt == max_retries:
                print_html(tb, title="❌ Generated code failed after retries")
                return code
            print_html(tb, title=f"⚠️ Generated code failed (attempt {attempt + 1}); asking the model to fix it")
            fix_prompt = f"""
The following Python/matplotlib code raised an error when executed.
Fix the code so it runs without errors and produces the same chart.

Rules:
- Keep the same intent, title, labels and output path.
- Do NOT use ax.bar_label / plt.bar_label; if value labels are needed use ax.text with f-strings.
- Only use plain format strings like f"{{v:,.0f}}" (no spaces inside format specifiers).
- Use pandas/matplotlib only. Assume df already exists. Do not call plt.show(); call plt.close() at the end.
- Never read files and never reassign df: it already has the year, quarter and month columns.
- Return ONLY the corrected code wrapped in <execute_python></execute_python> tags, no prose.

Error:
{tb}

Code:
{code}
"""
            code = extract_code(get_response(model, fix_prompt))
    return code
