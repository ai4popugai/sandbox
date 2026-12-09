"""
M2 Agentic AI — Graded Lab: Reflection in a Research Agent, as a plain Python script.

Source: DeepLearning.AI "Agentic AI" course, Module 2, graded lab (C1M2_Assignment.ipynb)
https://learn.deeplearning.ai/courses/agentic-ai/lesson/hl2ajsys/m2-graded-lab

A three-step reflective writing workflow:
  1. Draft:    an LLM writes an essay on the topic.
  2. Reflect:  an LLM (optionally a different model) critiques the draft.
  3. Revise:   an LLM rewrites the draft using that feedback.

The three prompts are the lab's exercises: fill in the TODOs in the "Prompts" section.
(The graded answer itself is submitted in the course notebook; this file is for running locally.)

Run:
    python reflection_essay.py

Everything you would want to change lives in the CONFIG block below.
Needs OPENAI_API_KEY in the environment or in a .env file.
"""

from functools import lru_cache

import aisuite as ai
from dotenv import load_dotenv

# =============================================================================
# CONFIG — the only place to edit
# =============================================================================
ESSAY_TOPIC = "Should social media platforms be regulated by the government?"
DRAFT_MODEL = "openai:gpt-4o"  # aisuite format: "<provider>:<model>"
REFLECTION_MODEL = "openai:gpt-5-mini"  # optionally a different model, as in the lab
REVISION_MODEL = "openai:gpt-4o"
TEMPERATURE = 1.0


# =============================================================================
# LLM access
# =============================================================================
@lru_cache(maxsize=1)
def llm_client() -> ai.Client:
    load_dotenv()
    return ai.Client()


def ask_llm(model: str, prompt: str, temperature: float = TEMPERATURE) -> str:
    response = llm_client().chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return response.choices[0].message.content


# =============================================================================
# Prompts — the lab's exercises
# =============================================================================
def build_draft_prompt(topic: str) -> str:
    """Exercise 1: ask for a complete essay draft on `topic` (the lab's test wants > 100 chars back)."""
    # TODO: write the prompt (a multi-line f-string), e.g. f"""Write a complete essay on: {topic} ..."""
    topic_prompt = f"""
    You are a government and media expert. You should write an essay on the {topic} topic.
    Consider the current regulations in this field ONLY in Croatia. How exactly could the government control and regulate the media? Also find out the public sentiments regarding the current 
    regulations and also some possible protests in the last year in that area. Be precise and use 
    a style as if it were a rubric in a magazine like Croatian "Narodne novine".
    """
    return topic_prompt
    # raise NotImplementedError("Exercise 1: write the draft prompt in build_draft_prompt()")


def build_reflection_prompt(draft: str) -> str:
    """
    Exercise 2: ask for critical but constructive feedback, in paragraph form, on
    structure, clarity, strength of argument and writing style. No rewrite yet.
    """
    # TODO: write the prompt and include `draft` in it.
    reflection_prompt = f"""
    You are a government and media expert. You should criticise the written essay:
    {draft}
    Check out the factual relevance provided in that topic and whether the topic's theme {ESSAY_TOPIC} 
    was fully covered. And whether the topic is actually readable as if you were a human who 
    bought the magazine and read this article. So you are a 'redactor' in the media.
    """
    return reflection_prompt
    # raise NotImplementedError("Exercise 2: write the reflection prompt in build_reflection_prompt()")


def build_revision_prompt(original_draft: str, reflection: str) -> str:
    """
    Exercise 3: ask for a revised essay that addresses the feedback and improves clarity,
    coherence, argument strength and flow. It should return only the final essay.
    """
    revision_prompt = f"""
    Revise the original draft essay based on the reflection. 
    When rewriting, incorporate all the corrections suggested during the reflection stage.
    
    original draft: {original_draft}
    reflection draft: {reflection}
    """
    return revision_prompt
    # TODO: write the prompt and include both `original_draft` and `reflection`.
    # raise NotImplementedError("Exercise 3: write the revision prompt in build_revision_prompt()")


# =============================================================================
# Pipeline steps (same names and signatures as the graded functions)
# =============================================================================
def generate_draft(topic: str, model: str = DRAFT_MODEL) -> str:
    """Step 1: topic -> essay draft."""
    return ask_llm(model, build_draft_prompt(topic))


def reflect_on_draft(draft: str, model: str = REFLECTION_MODEL) -> str:
    """Step 2: draft -> feedback."""
    return ask_llm(model, build_reflection_prompt(draft))


def revise_draft(original_draft: str, reflection: str, model: str = REVISION_MODEL) -> str:
    """Step 3: draft + feedback -> revised essay."""
    return ask_llm(model, build_revision_prompt(original_draft, reflection))


# =============================================================================
# Workflow
# =============================================================================
def print_section(title: str, content: str) -> None:
    """Terminal replacement for the notebook's HTML show_output() boxes."""
    bar = "=" * 80
    print(f"\n{bar}\n{title}\n{'-' * 80}\n{content}\n{bar}")


def run_workflow(topic: str, draft_model: str, reflection_model: str, revision_model: str) -> dict:
    """Draft -> reflect -> revise. Returns all three texts."""
    print_section("❓ Essay topic", topic)

    draft = generate_draft(topic, model=draft_model)
    print_section(f"📝 Step 1 — Draft ({draft_model})", draft)

    feedback = reflect_on_draft(draft, model=reflection_model)
    print_section(f"🧠 Step 2 — Reflection ({reflection_model})", feedback)

    revised = revise_draft(draft, feedback, model=revision_model)
    print_section(f"✍️ Step 3 — Revision ({revision_model})", revised)

    return {"draft": draft, "feedback": feedback, "revised": revised}


def main() -> None:
    run_workflow(
        topic=ESSAY_TOPIC,
        draft_model=DRAFT_MODEL,
        reflection_model=REFLECTION_MODEL,
        revision_model=REVISION_MODEL,
    )


if __name__ == "__main__":
    main()
