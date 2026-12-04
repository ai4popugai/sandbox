"""
M2 Agentic AI — Improving SQL Generation with Reflection (ungraded lab), as a plain Python script.

Source: DeepLearning.AI "Agentic AI" course, Module 2, lab M2_UGL_2
https://learn.deeplearning.ai/courses/agentic-ai/lesson/zqs9teds/ungraded-lab%3A-improving-sql-generation-with-reflection

The *reflection* pattern applied to text-to-SQL:
  1. Read the schema of the `transactions` table (products.db, SQLite).
  2. Generate V1:  an LLM writes SQL for a natural-language question.
  3. Execute V1:   run it and get a DataFrame.
  4. Reflect:      an LLM reviews V1 and returns feedback + refined SQL (V2).
  5. Execute V2.

Two reflection modes, the point of the lab:
  - "text":   the reviewer sees only the SQL text. It usually says V1 looks fine.
  - "output": the reviewer also sees V1's real result ("external feedback"), so it can
              spot e.g. negative totals: sales are stored with qty_delta < 0.

Run:
    python sql_reflection.py

Everything you would want to change lives in the CONFIG block below.
Needs OPENAI_API_KEY in the environment or in a .env file.
"""

import json
import os
import re
from functools import lru_cache
from pathlib import Path

import aisuite as ai
import pandas as pd
from dotenv import load_dotenv

import utils

# =============================================================================
# CONFIG — the only place to edit
# =============================================================================
DB_PATH = "products.db"           # created on the first run if it doesn't exist
QUESTION = "Which color of product has the highest total sales?"
GENERATION_MODEL = "openai:gpt-4.1"  # aisuite format: "<provider>:<model>"
REFLECTION_MODEL = "openai:gpt-4.1"
REFLECTION_MODE = "output"        # "output" (sees V1's result) or "text" (sees only the SQL)
RECREATE_DB = False               # True: rebuild products.db from scratch on every run


# =============================================================================
# LLM access
# =============================================================================
@lru_cache(maxsize=1)
def llm_client() -> ai.Client:
    load_dotenv()
    return ai.Client()


def ask_llm(model: str, prompt: str, temperature: float) -> str:
    response = llm_client().chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return response.choices[0].message.content.strip()


# =============================================================================
# Prompts
# =============================================================================
def build_generation_prompt(question: str, schema: str) -> str:
    return f"""
You are a SQL assistant. Given the schema and the user's question, write a SQL query for SQLite.

Schema:
{schema}

User question:
{question}

Respond with the SQL only.
"""


def build_reflection_prompt(question: str, sql_query: str, schema: str, sql_output: pd.DataFrame | None) -> str:
    """With sql_output=None the reviewer sees only the SQL text; otherwise also V1's real result."""
    output_block = "" if sql_output is None else f"\nSQL Output:\n{sql_output.to_markdown(index=False)}\n"
    return f"""
You are a SQL reviewer and refiner.

User asked:
{question}

Original SQL:
{sql_query}
{output_block}
Table Schema:
{schema}

Step 1: Briefly evaluate if the SQL output fully answers the user's question.
Step 2: If improvement is needed, provide a refined SQL query for SQLite.
If the original SQL is already correct, return it unchanged.

Return STRICT JSON with two fields:
{{
  "feedback": "<1-3 sentences explaining the gap or confirming correctness>",
  "refined_sql": "<final SQL to run>"
}}
"""


# =============================================================================
# Pipeline steps
# =============================================================================
def generate_sql(question: str, schema: str, model: str) -> str:
    """Step 2: natural-language question -> SQL (V1)."""
    return ask_llm(model, build_generation_prompt(question, schema), temperature=0)


def parse_reflection(content: str, fallback_sql: str) -> tuple[str, str]:
    """
    Read {"feedback": ..., "refined_sql": ...} from the reviewer's reply.
    Models often wrap JSON in ```json fences, so strip them first.
    If there is no usable JSON, the whole reply is the feedback and the SQL stays unchanged.
    """
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip()).strip()
    try:
        obj = json.loads(text)
    except Exception:
        return content.strip(), fallback_sql

    feedback = str(obj.get("feedback", "")).strip()
    refined_sql = str(obj.get("refined_sql", "")).strip() or fallback_sql
    return feedback, refined_sql


def reflect_on_sql(
    question: str,
    sql_query: str,
    schema: str,
    model: str,
    sql_output: pd.DataFrame | None = None,
) -> tuple[str, str]:
    """Step 4: review V1 and return (feedback, refined_sql). Pass sql_output for external feedback."""
    prompt = build_reflection_prompt(question, sql_query, schema, sql_output)
    # As in the lab: deterministic text-only review, temperature 1.0 when the output is shown.
    temperature = 0 if sql_output is None else 1.0
    return parse_reflection(ask_llm(model, prompt, temperature), fallback_sql=sql_query)


# =============================================================================
# Workflow
# =============================================================================
def run_sql_workflow(
    db_path: str,
    question: str,
    generation_model: str,
    reflection_model: str,
    reflection_mode: str = "output",
) -> dict:
    """Schema -> SQL V1 -> run V1 -> reflect -> run V2. Returns all artifacts."""
    if reflection_mode not in ("output", "text"):
        raise ValueError(f"reflection_mode must be 'output' or 'text', got {reflection_mode!r}")

    utils.print_html(question, title="❓ Question")

    # 1) Schema
    schema = utils.get_schema(db_path)
    utils.print_html(schema, title="📘 Step 1 — Database schema")

    # 2) Generate V1
    sql_v1 = generate_sql(question, schema, generation_model)
    utils.print_html(sql_v1, title=f"🧠 Step 2 — SQL V1 ({generation_model})")

    # 3) Execute V1
    df_v1 = utils.execute_sql(sql_v1, db_path)
    utils.print_html(df_v1, title="🧪 Step 3 — Output of V1")

    # 4) Reflect
    feedback, sql_v2 = reflect_on_sql(
        question,
        sql_v1,
        schema,
        reflection_model,
        sql_output=df_v1 if reflection_mode == "output" else None,
    )
    utils.print_html(feedback, title=f"🧭 Step 4 — Feedback on V1 ({reflection_model}, mode: {reflection_mode})")
    utils.print_html(sql_v2, title="🔁 Step 4 — SQL V2")

    # 5) Execute V2
    df_v2 = utils.execute_sql(sql_v2, db_path)
    utils.print_html(df_v2, title="✅ Step 5 — Output of V2 (final answer)")

    return {"schema": schema, "sql_v1": sql_v1, "df_v1": df_v1, "feedback": feedback, "sql_v2": sql_v2, "df_v2": df_v2}


def main() -> None:
    # Work from this file's folder so products.db lands next to the script wherever you launch from.
    os.chdir(Path(__file__).resolve().parent)

    if RECREATE_DB or not os.path.exists(DB_PATH):
        utils.create_transactions_db(DB_PATH)

    run_sql_workflow(
        db_path=DB_PATH,
        question=QUESTION,
        generation_model=GENERATION_MODEL,
        reflection_model=REFLECTION_MODEL,
        reflection_mode=REFLECTION_MODE,
    )


if __name__ == "__main__":
    main()
