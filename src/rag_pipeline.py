"""RAG pipeline: retrieval + Claude claude-opus-4-8 generation for retail behavior analysis."""

import os
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from src.retriever import retrieve_context_for_behavior, format_context_for_prompt

load_dotenv(Path(__file__).parent.parent / ".env")

MODEL = "claude-haiku-4-5-20251001"
MAX_TOKENS = 4096

SYSTEM_PROMPT = """You are an expert retail analytics AI specializing in customer behavior analysis and conversion optimization. You analyze in-store customer behavior data to help retailers understand purchase barriers and drive revenue growth.

Your analysis must be structured into exactly these 6 sections:

## 1. Behavior Summary
Describe what happened: what the customer did, in what order, and what the outcome was. Be specific about the action sequence.

## 2. Purchase Barrier Identification
Identify the primary and secondary barriers that prevented (or could prevent) a purchase. Reference specific data points from the retrieved context — price gaps, comparison behavior, lack of promotions, etc.

## 3. Customer Intent Analysis
Assess the customer's intent level (high/medium/low), their price sensitivity relative to the product price, and predict the likelihood of conversion with and without intervention.

## 4. Pricing & Competitive Intelligence
Analyze how the product price compares to alternatives in the category, the customer's typical spending patterns, and whether the price differential is the key decision factor.

## 5. Recommended Actions
Provide 3-5 specific, actionable recommendations for the retailer. Include:
- Immediate in-store interventions (shelf labels, QR codes, instant promotions)
- Digital/loyalty channel follow-ups (personalized offers, email/app notifications)
- Longer-term product or pricing strategy suggestions
Each recommendation should cite the specific data that motivates it.

## 6. Expected Impact
Estimate the likely conversion lift if recommendations are implemented. Reference similar patterns from the behavior data. Explain the revenue and customer lifetime value implications.

Always ground your analysis in the retrieved data. Be specific, cite numbers, and prioritize actionable insights over generic advice."""


def get_anthropic_client():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY not found. Set it in .env or as an environment variable.")
    return anthropic.Anthropic(api_key=api_key)


def build_analysis_prompt(
    product_name: str,
    action_sequence: list[str],
    price: float,
    category: str,
    context_text: str,
    customer_id: str | None = None,
    compared_product_name: str | None = None,
    additional_notes: str | None = None,
) -> str:
    purchased = action_sequence[-1] == "PURCHASE"
    outcome = "completed a purchase" if purchased else "did NOT purchase (put the product back)"

    prompt = f"""Analyze this customer behavior event in a retail store:

**Product:** {product_name}
**Category:** {category}
**Price:** ${price:.2f}
**Customer ID:** {customer_id or 'Anonymous'}
**Action Sequence:** {' → '.join(action_sequence)}
**Outcome:** Customer {outcome}.
"""
    if compared_product_name:
        prompt += f"**Compared with:** {compared_product_name}\n"
    if additional_notes:
        prompt += f"**Additional context:** {additional_notes}\n"

    prompt += f"""
Below is the retrieved context from our retail intelligence database:

{context_text}

Please provide a comprehensive analysis following the 6-section structure defined in your instructions. Be specific, cite the retrieved data, and focus on actionable insights."""

    return prompt


def analyze_behavior(
    product_name: str,
    action_sequence: list[str],
    price: float,
    category: str,
    customer_id: str | None = None,
    compared_product_name: str | None = None,
    additional_notes: str | None = None,
) -> dict:
    """Run the full RAG pipeline and return analysis as a dict."""
    context = retrieve_context_for_behavior(
        product_name=product_name,
        customer_id=customer_id,
        action_sequence=action_sequence,
        category=category,
        price=price,
        compared_product_name=compared_product_name,
    )

    context_text = format_context_for_prompt(context, product_name, action_sequence, price)
    prompt = build_analysis_prompt(
        product_name=product_name,
        action_sequence=action_sequence,
        price=price,
        category=category,
        context_text=context_text,
        customer_id=customer_id,
        compared_product_name=compared_product_name,
        additional_notes=additional_notes,
    )

    client = get_anthropic_client()
    with client.messages.stream(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        analysis = stream.get_final_message()

    analysis_text = ""
    for block in analysis.content:
        if block.type == "text":
            analysis_text = block.text
            break

    return {
        "product_name": product_name,
        "action_sequence": action_sequence,
        "price": price,
        "category": category,
        "customer_id": customer_id,
        "outcome": "purchase" if action_sequence[-1] == "PURCHASE" else "no_purchase",
        "context": context,
        "context_text": context_text,
        "prompt": prompt,
        "analysis": analysis_text,
        "model": MODEL,
        "input_tokens": analysis.usage.input_tokens,
        "output_tokens": analysis.usage.output_tokens,
    }


def get_analysis_context(
    product_name: str,
    action_sequence: list[str],
    price: float,
    category: str,
    customer_id: str | None = None,
    compared_product_name: str | None = None,
    additional_notes: str | None = None,
) -> tuple[dict, str]:
    """Retrieve context and build prompt without calling Claude — for streaming in the UI."""
    context = retrieve_context_for_behavior(
        product_name=product_name,
        customer_id=customer_id,
        action_sequence=action_sequence,
        category=category,
        price=price,
        compared_product_name=compared_product_name,
    )
    context_text = format_context_for_prompt(context, product_name, action_sequence, price)
    prompt = build_analysis_prompt(
        product_name=product_name,
        action_sequence=action_sequence,
        price=price,
        category=category,
        context_text=context_text,
        customer_id=customer_id,
        compared_product_name=compared_product_name,
        additional_notes=additional_notes,
    )
    return context, prompt


DEMO_SCENARIO = {
    "product_name": "Premium Olive Oil Extra Virgin",
    "action_sequence": ["PICK_UP", "PRICE_CHECK", "COMPARE", "PUT_BACK"],
    "price": 18.99,
    "category": "Cooking Oils",
    "compared_product_name": "Store Brand Olive Oil",
    "additional_notes": (
        "Customer spent approximately 20 seconds examining the price label before "
        "comparing with the Store Brand Olive Oil ($12.99) on the adjacent shelf, "
        "then returned the Premium Olive Oil without purchasing."
    ),
}
