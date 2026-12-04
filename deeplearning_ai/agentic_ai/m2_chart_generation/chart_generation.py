"""
M2 Agentic AI — Chart Generation (ungraded lab), as a plain Python script.

Source: DeepLearning.AI "Agentic AI" course, Module 2, lab M2_UGL_1
https://learn.deeplearning.ai/courses/agentic-ai/lesson/hl2ajxys/ungraded-lab%3A-chart-generation

The *reflection* pattern applied to data visualization:
  1. Generate V1:  an LLM writes matplotlib code for the chart request.
  2. Execute V1:   run that code -> <basename>_v1.png.
  3. Reflect:      a multimodal LLM looks at the PNG + the V1 code, writes feedback
                   and returns improved code.
  4. Execute V2:   run the improved code -> <basename>_v2.png.

Run:
    python chart_generation.py

Everything you would want to change lives in the CONFIG block below.
Needs coffee_sales.csv next to this file and OPENAI_API_KEY (and ANTHROPIC_API_KEY
if you use a Claude model) in the environment or in a .env file.
"""

import json
import os
import re
from pathlib import Path

import utils

# =============================================================================
# CONFIG — the only place to edit
# =============================================================================
DATASET_PATH = "coffee_sales.csv"
USER_INSTRUCTIONS = "Compare price changing for each positions depending on month and year for each position name to be clearly visible and for it to not intersect with the others using the data in coffee_sales.csv."
GENERATION_MODEL = "gpt-4o-mini"  # fast model for the first draft
REFLECTION_MODEL = "gpt-5-mini"  # must accept images; e.g. "claude-sonnet-4-6"
IMAGE_BASENAME = "chart"  # -> chart_v1.png, chart_v2.png

# =============================================================================
# Prompts
# =============================================================================
# Columns of the prepared df (see utils.load_and_prepare_data). Shared by both prompts.
DF_SCHEMA = """\
- date   (datetime64 — already parsed; use df['date'].dt.year, df['date'].dt.month, etc.)
- time   (string, HH:MM — do NOT concatenate or combine with the date column)
- cash_type (string: 'card' or 'cash')
- card (string)
- price (number)
- coffee_name (string)
- quarter (int, 1–4 — already computed, use directly)
- month  (int, 1–12 — already computed, use directly)
- year   (int, e.g. 2024 — already computed, use directly)"""


def build_generation_prompt(instruction: str, out_path: str) -> str:
    return f"""
You are a data visualization expert.

Return your answer *strictly* in this format:

<execute_python>
# valid python code here
</execute_python>

Do not add explanations, only the tags and the code.

The code should create a visualization from a DataFrame 'df' with these columns:
{DF_SCHEMA}

User instruction: {instruction}

Requirements for the code:
1. Assume the DataFrame is already loaded as 'df'. Never read files and never reassign df.
2. Use matplotlib for plotting.
3. Add clear title, axis labels, and legend if needed.
4. Save the figure as '{out_path}' with dpi=300.
5. Do not call plt.show().
6. Close all plots with plt.close().
7. Add all necessary import python statements
8. CRITICAL: 'date' is datetime64 — never use string concatenation on it.
   Filter by year/quarter using the 'year' and 'quarter' integer columns.
9. Do NOT use ax.bar_label / plt.bar_label. If you want value labels, use ax.text with f-strings.
10. Only use plain format strings such as f"{{v:,.0f}}" (no spaces inside the format specifier).
11. Stick to basic, widely supported matplotlib functions (bar, plot, legend, title, xlabel, ylabel, tight_layout, savefig).

Return ONLY the code wrapped in <execute_python> tags.
"""


def build_reflection_prompt(instruction: str, code_v1: str, out_path: str) -> str:
    return f"""
You are a data visualization expert.
Your task: critique the attached chart and the original code against the given instruction,
then return improved matplotlib code.

Original code (for context):
{code_v1}

OUTPUT FORMAT (STRICT):
1) First line: a valid JSON object with ONLY the "feedback" field.
Example: {{"feedback": "The legend is unclear and the axis labels overlap."}}

2) After a newline, output ONLY the refined Python code wrapped in:
<execute_python>
...
</execute_python>

3) Import all necessary libraries in the code. Don't assume any imports from the original code.

HARD CONSTRAINTS:
- Do NOT include Markdown, backticks, or any extra prose outside the two parts above.
- Use pandas/matplotlib only (no seaborn).
- Assume df already exists; do not read from files and do not reassign df.
- Save to '{out_path}' with dpi=300.
- Always call plt.close() at the end (no plt.show()).
- Do NOT use ax.bar_label / plt.bar_label. If you want value labels, use ax.text with f-strings.
- Only use plain format strings such as f"{{v:,.0f}}" (no spaces inside the format specifier).
- Stick to basic, widely supported matplotlib functions.

CRITICAL TYPE RULE: 'date' is already datetime64.
- NEVER do: df['date'] + ' ' + df['time']  ← this will crash
- ALWAYS filter by year/quarter using the integer columns: df[df['year'] == 2024]

Schema (columns available in df):
{DF_SCHEMA}

Instruction:
{instruction}
"""


# =============================================================================
# Pipeline steps
# =============================================================================
def generate_chart_code(instruction: str, model: str, out_path: str) -> str:
    """Step 1: ask the LLM for matplotlib code. Returns the raw reply (code in <execute_python> tags)."""
    return utils.get_response(model, build_generation_prompt(instruction, out_path))


def execute_chart_code(llm_output: str, df, model: str) -> None:
    """Steps 2 and 4: run the code from <execute_python> tags. On error the model gets one try to fix it."""
    utils.run_generated_code(llm_output, df, model=model)


def parse_feedback(content: str) -> str:
    """The reflection reply should start with {"feedback": "..."}; fall back to the first {...} anywhere."""
    lines = content.strip().splitlines()
    first_line = lines[0].strip() if lines else ""
    try:
        return str(json.loads(first_line).get("feedback", "")).strip()
    except Exception:
        pass

    m = re.search(r"\{.*?\}", content, flags=re.DOTALL)
    if not m:
        return "Failed to find JSON feedback in the model's reply."
    try:
        return str(json.loads(m.group(0)).get("feedback", "")).strip()
    except Exception as e:
        return f"Failed to parse JSON feedback: {e}"


def reflect_on_chart(chart_path: str, instruction: str, model: str, code_v1: str, out_path: str) -> tuple[str, str]:
    """
    Step 3: send the V1 chart IMAGE + V1 code to a multimodal model.
    Returns (feedback, refined_code_in_tags). Works with OpenAI and Claude models.
    """
    media_type, b64 = utils.encode_image_b64(chart_path)
    prompt = build_reflection_prompt(instruction, code_v1, out_path)

    if "claude" in model.lower() or "anthropic" in model.lower():
        content = utils.image_anthropic_call(model, prompt, media_type, b64)
    else:
        content = utils.image_openai_call(model, prompt, media_type, b64)

    feedback = parse_feedback(content)
    refined_code = utils.ensure_execute_python_tags(utils.extract_code(content))
    return feedback, refined_code


# =============================================================================
# Workflow
# =============================================================================
def run_workflow(
        dataset_path: str,
        instruction: str,
        generation_model: str,
        reflection_model: str,
        image_basename: str = "chart",
) -> dict:
    """Generate V1 -> run V1 -> reflect on the V1 image -> run V2. Returns all artifacts."""
    df = utils.load_and_prepare_data(dataset_path)
    utils.print_html(df.sample(n=5), title="Random sample of the dataset")

    out_v1 = f"{image_basename}_v1.png"
    out_v2 = f"{image_basename}_v2.png"
    result = {"code_v1": None, "chart_v1": None, "feedback": None, "code_v2": None, "chart_v2": None}

    # 1) Generate V1
    utils.print_html(f"Step 1: generating chart code (V1) with {generation_model}… 📈")
    code_v1 = generate_chart_code(instruction, generation_model, out_v1)
    result["code_v1"] = code_v1
    utils.print_html(code_v1, title="LLM output with first draft code (V1)")

    # 2) Execute V1
    utils.print_html("Step 2: executing chart code (V1)… 💻")
    execute_chart_code(code_v1, df, generation_model)
    if not os.path.exists(out_v1):
        utils.print_html(f"{out_v1} was not created, nothing to reflect on. Stopping.", title="❌ V1 chart missing")
        return result
    result["chart_v1"] = out_v1
    utils.print_html(out_v1, is_image=True, title="Generated chart (V1)")

    # 3) Reflect on V1
    utils.print_html(f"Step 3: reflecting on V1 (image + code) with {reflection_model}… 🔁")
    feedback, code_v2 = reflect_on_chart(out_v1, instruction, reflection_model, code_v1, out_v2)
    result["feedback"], result["code_v2"] = feedback, code_v2
    utils.print_html(feedback, title="Reflection feedback on V1")
    utils.print_html(code_v2, title="LLM output with revised code (V2)")

    # 4) Execute V2
    utils.print_html("Step 4: executing refined chart code (V2)… 🖼️")
    execute_chart_code(code_v2, df, reflection_model)
    if os.path.exists(out_v2):
        result["chart_v2"] = out_v2
        utils.print_html(out_v2, is_image=True, title="Regenerated chart (V2)")
    else:
        utils.print_html(f"{out_v2} was not created.", title="❌ V2 chart missing")

    return result


def main() -> None:
    # Work from this file's folder so the CSV and PNG paths resolve wherever you launch from.
    os.chdir(Path(__file__).resolve().parent)

    run_workflow(
        dataset_path=DATASET_PATH,
        instruction=USER_INSTRUCTIONS,
        generation_model=GENERATION_MODEL,
        reflection_model=REFLECTION_MODEL,
        image_basename=IMAGE_BASENAME,
    )


if __name__ == "__main__":
    main()
