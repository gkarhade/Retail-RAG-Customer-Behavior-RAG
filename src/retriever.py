"""Retrieval logic: query ChromaDB across multiple document types and build context."""

import json
from pathlib import Path

import pandas as pd

from src.vector_store import query_collection

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"


def _load_quick_lookups():
    products = pd.read_csv(DATA_DIR / "products.csv")
    customers = pd.read_csv(DATA_DIR / "customers.csv")
    inventory = pd.read_csv(DATA_DIR / "inventory.csv")
    promotions = pd.read_csv(DATA_DIR / "promotions.csv")
    transactions = pd.read_csv(DATA_DIR / "transactions.csv")
    return {
        "products": products.set_index("product_id"),
        "customers": customers.set_index("customer_id"),
        "inventory": inventory.set_index("product_id"),
        "promotions": promotions,
        "transactions": transactions,
    }


def retrieve_context_for_behavior(
    product_name: str,
    customer_id: str | None,
    action_sequence: list[str],
    category: str,
    price: float,
    compared_product_name: str | None = None,
) -> dict:
    """
    Retrieve relevant context from the vector store for a given behavior event.
    Returns a structured dict of retrieved context items.
    """
    lookups = _load_quick_lookups()
    context = {}

    seq_str = " → ".join(action_sequence)
    behavior_query = (
        f"customer {seq_str} for {product_name} priced at ${price:.2f} in {category} category"
    )

    product_query = f"{product_name} {category} price ${price:.2f}"
    pricing_query = f"price comparison {category} {product_name} ${price:.2f} cheaper alternative"
    promo_query = f"promotion discount {product_name} {category}"
    barrier_query = f"purchase barrier price check {category} put back shelf"

    context["product_info"] = query_collection(product_query, doc_type="product", n_results=3)
    context["pricing_intel"] = query_collection(pricing_query, doc_type="pricing", n_results=4)
    context["promotions"] = query_collection(promo_query, doc_type="promotion", n_results=3)
    context["behavior_patterns"] = query_collection(behavior_query, doc_type="behavior_pattern", n_results=3)
    context["price_barriers"] = query_collection(barrier_query, doc_type="behavior_pattern", n_results=2)

    if customer_id:
        customer_query = f"customer {customer_id} loyalty price sensitivity spending habits"
        context["customer_profile"] = query_collection(
            customer_query, doc_type="customer", n_results=1,
            where={"customer_id": {"$eq": customer_id}}
        )
        if not context["customer_profile"]:
            context["customer_profile"] = query_collection(customer_query, doc_type="customer", n_results=1)

        segment_query = f"customer segment loyalty spending price sensitivity {category}"
        context["customer_segments"] = query_collection(segment_query, doc_type="customer_segment", n_results=2)

        prior_purchases = lookups["transactions"][
            (lookups["transactions"]["customer_id"] == customer_id) &
            (lookups["transactions"]["category"] == category)
        ]
        if not prior_purchases.empty:
            context["prior_purchases_summary"] = (
                f"Customer {customer_id} has purchased {category} products {len(prior_purchases)} times before. "
                f"Products bought: {', '.join(prior_purchases['product_name'].unique()[:5])}. "
                f"Average unit price paid: ${prior_purchases['unit_price'].mean():.2f}."
            )
        else:
            context["prior_purchases_summary"] = (
                f"Customer {customer_id} has NO prior purchase history in the {category} category."
            )
    else:
        context["customer_segments"] = query_collection(
            f"customer segment price sensitivity {category}", doc_type="customer_segment", n_results=2
        )
        context["prior_purchases_summary"] = "Customer identity unknown — using population averages."

    active_promos = lookups["promotions"][
        lookups["promotions"]["is_active"].astype(str).str.lower() == "true"
    ]
    prod_promos = active_promos[
        active_promos["product_name"].str.lower().str.contains(
            product_name.lower().split()[0], na=False
        )
    ]
    if not prod_promos.empty:
        p = prod_promos.iloc[0]
        context["active_promo_for_product"] = (
            f"ACTIVE PROMOTION on '{p['product_name']}': {p['discount_pct']*100:.0f}% off — "
            f"discounted price ${p['discounted_price']:.2f} via {p['channel']}. Valid until {p['end_date']}."
        )
    else:
        context["active_promo_for_product"] = (
            f"No active promotion currently available for '{product_name}'."
        )

    if compared_product_name:
        comp_query = f"{compared_product_name} {category} price comparison"
        context["compared_product_info"] = query_collection(comp_query, doc_type="product", n_results=1)
    else:
        context["compared_product_info"] = []

    return context


def format_context_for_prompt(context: dict, product_name: str, action_sequence: list[str], price: float) -> str:
    sections = []

    sections.append(f"=== BEHAVIOR EVENT ===")
    sections.append(f"Product: {product_name} | Price: ${price:.2f}")
    sections.append(f"Customer action sequence: {' → '.join(action_sequence)}")

    if context.get("active_promo_for_product"):
        sections.append(f"\n=== PROMOTION STATUS ===")
        sections.append(context["active_promo_for_product"])

    if context.get("prior_purchases_summary"):
        sections.append(f"\n=== PURCHASE HISTORY ===")
        sections.append(context["prior_purchases_summary"])

    if context.get("product_info"):
        sections.append(f"\n=== PRODUCT INFORMATION ===")
        for item in context["product_info"][:2]:
            sections.append(f"[relevance: {item['relevance_score']}] {item['text']}")

    if context.get("pricing_intel"):
        sections.append(f"\n=== PRICING INTELLIGENCE ===")
        for item in context["pricing_intel"][:3]:
            sections.append(f"[relevance: {item['relevance_score']}] {item['text']}")

    if context.get("behavior_patterns"):
        sections.append(f"\n=== BEHAVIOR PATTERNS ===")
        for item in context["behavior_patterns"][:2]:
            sections.append(f"[relevance: {item['relevance_score']}] {item['text']}")

    if context.get("customer_profile"):
        sections.append(f"\n=== CUSTOMER PROFILE ===")
        for item in context["customer_profile"][:1]:
            sections.append(f"[relevance: {item['relevance_score']}] {item['text']}")

    if context.get("customer_segments"):
        sections.append(f"\n=== CUSTOMER SEGMENTS ===")
        for item in context["customer_segments"][:2]:
            sections.append(f"[relevance: {item['relevance_score']}] {item['text']}")

    if context.get("compared_product_info"):
        sections.append(f"\n=== COMPARED PRODUCT ===")
        for item in context["compared_product_info"][:1]:
            sections.append(f"[relevance: {item['relevance_score']}] {item['text']}")

    if context.get("promotions"):
        sections.append(f"\n=== PROMOTIONS CONTEXT ===")
        for item in context["promotions"][:2]:
            sections.append(f"[relevance: {item['relevance_score']}] {item['text']}")

    return "\n".join(sections)
