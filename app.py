"""Retail RAG — Customer Behavior Analysis Streamlit Application."""

import json
import os
import sys
from pathlib import Path

import anthropic
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))
load_dotenv(Path(__file__).parent / ".env")

from src.rag_pipeline import (
    DEMO_SCENARIO,
    MODEL,
    SYSTEM_PROMPT,
    get_analysis_context,
    get_anthropic_client,
)
from src.vector_store import build_index, get_collection_stats

DATA_DIR = Path(__file__).parent / "data"

st.set_page_config(
    page_title="Retail RAG — Customer Behavior Analysis",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.metric-card {
    background: #f8f9fa;
    border-radius: 8px;
    padding: 12px 16px;
    border-left: 4px solid #1f77b4;
    margin: 8px 0;
}
.barrier-tag {
    display: inline-block;
    background: #fee2e2;
    color: #991b1b;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 0.85em;
    margin: 2px;
}
.purchase-tag {
    display: inline-block;
    background: #dcfce7;
    color: #166534;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 0.85em;
    margin: 2px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_data():
    if not (DATA_DIR / "products.csv").exists():
        return None
    dfs = {}
    dfs["products"] = pd.read_csv(DATA_DIR / "products.csv")
    dfs["customers"] = pd.read_csv(DATA_DIR / "customers.csv")
    dfs["inventory"] = pd.read_csv(DATA_DIR / "inventory.csv")
    dfs["promotions"] = pd.read_csv(DATA_DIR / "promotions.csv")
    dfs["behavior_events"] = pd.read_csv(DATA_DIR / "behavior_events.csv")
    dfs["transactions"] = pd.read_csv(DATA_DIR / "transactions.csv")
    dfs["behavior_events"]["action_sequence_list"] = dfs["behavior_events"]["action_sequence"].apply(json.loads)
    dfs["behavior_events"]["purchased_bool"] = (
        dfs["behavior_events"]["resulted_in_purchase"].astype(str).str.lower() == "true"
    )
    dfs["promotions"]["is_active_bool"] = (
        dfs["promotions"]["is_active"].astype(str).str.lower() == "true"
    )
    return dfs


def check_index_ready():
    stats = get_collection_stats()
    return stats["total_documents"] > 0, stats


def run_setup():
    from src.data_generator import generate_all_data
    from src.document_builder import build_all_documents

    progress = st.progress(0, text="Generating synthetic retail dataset...")
    generate_all_data()
    progress.progress(40, text="Building RAG documents...")
    docs, ids, metadatas = build_all_documents()
    progress.progress(70, text="Indexing into ChromaDB (downloading embedding model ~80MB on first run)...")
    build_index(docs, ids, metadatas)
    progress.progress(100, text="Setup complete!")
    st.cache_data.clear()


def stream_analysis(prompt: str):
    """Generator that streams Claude's response text chunks."""
    client = get_anthropic_client()
    with client.messages.stream(
        model=MODEL,
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for text in stream.text_stream:
            yield text


def display_context_expander(context: dict):
    with st.expander("View Retrieved RAG Context", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Product & Pricing Intel**")
            for item in context.get("product_info", [])[:2]:
                st.markdown(
                    f'<div class="metric-card">Score: {item["relevance_score"]}<br>{item["text"]}</div>',
                    unsafe_allow_html=True,
                )
            for item in context.get("pricing_intel", [])[:2]:
                st.markdown(
                    f'<div class="metric-card">Score: {item["relevance_score"]}<br>{item["text"]}</div>',
                    unsafe_allow_html=True,
                )
        with col2:
            st.markdown("**Customer & Behavior Patterns**")
            for item in context.get("customer_profile", [])[:1]:
                st.markdown(
                    f'<div class="metric-card">Score: {item["relevance_score"]}<br>{item["text"]}</div>',
                    unsafe_allow_html=True,
                )
            for item in context.get("behavior_patterns", [])[:2]:
                st.markdown(
                    f'<div class="metric-card">Score: {item["relevance_score"]}<br>{item["text"]}</div>',
                    unsafe_allow_html=True,
                )
        st.markdown("**Promotion Status**")
        st.info(context.get("active_promo_for_product", "No promotion data retrieved."))
        st.markdown("**Prior Purchase History**")
        st.info(context.get("prior_purchases_summary", "No history data."))


def sidebar(dfs, index_ready, stats):
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/shopping-cart.png", width=60)
        st.title("Retail RAG")
        st.caption("Customer Behavior Analysis")
        st.divider()

        if index_ready:
            st.success(f"Index ready: {stats['total_documents']} docs")
        else:
            st.warning("Index not built")

        if dfs:
            st.divider()
            st.markdown("**Dataset Stats**")
            st.metric("Products", len(dfs["products"]))
            st.metric("Customers", len(dfs["customers"]))
            st.metric("Behavior Events", len(dfs["behavior_events"]))
            st.metric("Transactions", len(dfs["transactions"]))
            active_promos = dfs["promotions"]["is_active_bool"].sum()
            st.metric("Active Promotions", int(active_promos))
            purchase_rate = dfs["behavior_events"]["purchased_bool"].mean()
            st.metric("Overall Conversion", f"{purchase_rate*100:.1f}%")

        st.divider()
        model_name = MODEL.replace("claude-", "Claude ").replace("-", " ").title()
        st.caption(f"Model: {model_name}")
        st.caption("Embeddings: all-MiniLM-L6-v2")
        st.caption("Vector DB: ChromaDB")


def tab_demo(dfs):
    st.header("Demo Scenario — Premium Olive Oil")
    st.markdown("""
    **The canonical retail RAG use case:** A customer picks up a premium product, price-checks it,
    compares it with a cheaper alternative, then puts it back without purchasing.
    The RAG system retrieves relevant context and Claude generates actionable recommendations.
    """)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Product**")
        st.info(f"🫒 {DEMO_SCENARIO['product_name']}\n\n**Price:** ${DEMO_SCENARIO['price']:.2f}")
    with col2:
        st.markdown("**Customer Journey**")
        seq = DEMO_SCENARIO["action_sequence"]
        seq_display = " → ".join([f"`{a}`" for a in seq])
        outcome = "❌ No Purchase" if seq[-1] == "PUT_BACK" else "✅ Purchased"
        st.info(f"{seq_display}\n\n**Outcome:** {outcome}")
    with col3:
        st.markdown("**Compared With**")
        st.info(f"🫙 {DEMO_SCENARIO['compared_product_name']}\n\n**Price:** $12.99")

    st.markdown("**Additional Context**")
    st.caption(DEMO_SCENARIO["additional_notes"])

    st.divider()
    if st.button("Run Live RAG Analysis", type="primary", key="demo_btn", use_container_width=True):
        with st.spinner("Retrieving context from ChromaDB..."):
            context, prompt = get_analysis_context(
                product_name=DEMO_SCENARIO["product_name"],
                action_sequence=DEMO_SCENARIO["action_sequence"],
                price=DEMO_SCENARIO["price"],
                category=DEMO_SCENARIO["category"],
                compared_product_name=DEMO_SCENARIO["compared_product_name"],
                additional_notes=DEMO_SCENARIO["additional_notes"],
            )

        st.markdown("### Claude Analysis")
        st.caption(f"Streaming response from {MODEL} with adaptive thinking...")
        analysis = st.write_stream(stream_analysis(prompt))

        st.session_state["demo_context"] = context
        st.session_state["demo_analysis"] = analysis

    if "demo_context" in st.session_state and "demo_btn" not in st.session_state.get("_clicked", {}):
        if "demo_analysis" in st.session_state:
            st.markdown("### Claude Analysis")
            st.markdown(st.session_state["demo_analysis"])
        display_context_expander(st.session_state["demo_context"])
    elif "demo_context" in st.session_state:
        display_context_expander(st.session_state["demo_context"])


def tab_analyze(dfs):
    st.header("Analyze Customer Behavior")
    mode = st.radio(
        "Select analysis mode:",
        ["Select from Dataset", "Custom Scenario"],
        horizontal=True,
    )

    product_name, action_sequence, price, category, customer_id = "", [], 0.0, "", None
    compared_product_name, additional_notes = None, None

    if mode == "Select from Dataset":
        st.markdown("Select a behavior event from the dataset to analyze:")
        events = dfs["behavior_events"].copy()

        filter_col1, filter_col2, filter_col3 = st.columns(3)
        with filter_col1:
            selected_cat = st.selectbox("Filter by category", ["All"] + sorted(events["category"].unique().tolist()))
        with filter_col2:
            outcome_filter = st.selectbox("Filter by outcome", ["All", "No Purchase (barriers)", "Purchase (conversions)"])
        with filter_col3:
            barrier_filter = st.selectbox(
                "Filter by barrier type",
                ["All"] + sorted(events["barrier_type"].dropna().unique().tolist()),
            )

        if selected_cat != "All":
            events = events[events["category"] == selected_cat]
        if outcome_filter == "No Purchase (barriers)":
            events = events[~events["purchased_bool"]]
        elif outcome_filter == "Purchase (conversions)":
            events = events[events["purchased_bool"]]
        if barrier_filter != "All":
            events = events[events["barrier_type"] == barrier_filter]

        display_cols = ["event_id", "product_name", "category", "price", "action_sequence", "barrier_type", "resulted_in_purchase", "customer_id"]
        st.dataframe(
            events[display_cols].head(50).reset_index(drop=True),
            use_container_width=True,
            height=250,
        )

        event_ids = events["event_id"].head(50).tolist()
        if event_ids:
            selected_event_id = st.selectbox("Select event to analyze:", event_ids)
            selected_event = events[events["event_id"] == selected_event_id].iloc[0]

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Product", selected_event["product_name"])
            with col2:
                st.metric("Price", f"${selected_event['price']:.2f}")
            with col3:
                outcome_txt = "✅ Purchase" if selected_event["purchased_bool"] else "❌ No Purchase"
                st.metric("Outcome", outcome_txt)

            product_name = selected_event["product_name"]
            action_sequence = json.loads(selected_event["action_sequence"])
            price = float(selected_event["price"])
            category = selected_event["category"]
            customer_id = selected_event["customer_id"]
            if pd.notna(selected_event.get("compared_product_id")):
                comp_prod = dfs["products"][dfs["products"]["product_id"] == selected_event["compared_product_id"]]
                if not comp_prod.empty:
                    compared_product_name = comp_prod.iloc[0]["name"]
        else:
            st.warning("No events match the selected filters.")
            return

    else:
        col1, col2 = st.columns(2)
        with col1:
            categories = sorted(dfs["products"]["category"].unique().tolist())
            category = st.selectbox("Category", categories)
            cat_products = dfs["products"][dfs["products"]["category"] == category]["name"].tolist()
            product_name = st.selectbox("Product", cat_products)
            if product_name:
                prod_row = dfs["products"][dfs["products"]["name"] == product_name].iloc[0]
                price = st.number_input("Price ($)", value=float(prod_row["price"]), min_value=0.01, step=0.50)
        with col2:
            customer_id_input = st.text_input("Customer ID (optional)", placeholder="e.g. CUST_00042")
            customer_id = customer_id_input.strip() or None
            other_products = dfs["products"][
                (dfs["products"]["category"] == category) &
                (dfs["products"]["name"] != product_name)
            ]["name"].tolist()
            compared_product_name = st.selectbox(
                "Compared product (optional)", ["None"] + other_products
            )
            if compared_product_name == "None":
                compared_product_name = None

        st.markdown("**Action Sequence Builder**")
        available_actions = ["PICK_UP", "PRICE_CHECK", "READ_LABEL", "SCAN_QR", "COMPARE", "PURCHASE", "PUT_BACK"]
        selected_actions = st.multiselect(
            "Select actions in order (must start with PICK_UP, end with PURCHASE or PUT_BACK):",
            available_actions,
            default=["PICK_UP", "PRICE_CHECK", "COMPARE", "PUT_BACK"],
        )
        action_sequence = selected_actions
        additional_notes = st.text_area("Additional context (optional)", height=80)

    if product_name and action_sequence and price > 0:
        if st.button("Analyze This Behavior", type="primary", key="analyze_btn", use_container_width=True):
            if not action_sequence or action_sequence[0] != "PICK_UP":
                st.error("Action sequence must begin with PICK_UP.")
                return
            if action_sequence[-1] not in ["PURCHASE", "PUT_BACK"]:
                st.error("Action sequence must end with PURCHASE or PUT_BACK.")
                return

            with st.spinner("Retrieving context from ChromaDB..."):
                context, prompt = get_analysis_context(
                    product_name=product_name,
                    action_sequence=action_sequence,
                    price=price,
                    category=category,
                    customer_id=customer_id,
                    compared_product_name=compared_product_name,
                    additional_notes=additional_notes or None,
                )

            st.markdown("### Claude Analysis")
            st.caption(f"Streaming response from {MODEL} with adaptive thinking...")
            analysis = st.write_stream(stream_analysis(prompt))
            st.session_state["last_context"] = context
            st.session_state["last_analysis"] = analysis

    if "last_context" in st.session_state:
        display_context_expander(st.session_state["last_context"])


def tab_explorer(dfs):
    st.header("Dataset Explorer")
    exp_tab1, exp_tab2, exp_tab3, exp_tab4, exp_tab5 = st.tabs(
        ["Products", "Behavior Events", "Customers", "Promotions", "Transactions"]
    )

    with exp_tab1:
        col1, col2 = st.columns([2, 1])
        with col1:
            cat_filter = st.multiselect("Filter by category:", dfs["products"]["category"].unique().tolist())
        with col2:
            tier_filter = st.multiselect("Brand tier:", dfs["products"]["brand_tier"].unique().tolist())
        prods = dfs["products"].copy()
        if cat_filter:
            prods = prods[prods["category"].isin(cat_filter)]
        if tier_filter:
            prods = prods[prods["brand_tier"].isin(tier_filter)]
        merged = prods.merge(dfs["inventory"], on="product_id", how="left")
        st.dataframe(
            merged[["product_id", "name", "category", "price", "brand_tier", "is_premium", "is_organic", "avg_rating", "stock_quantity", "inventory_level"]].reset_index(drop=True),
            use_container_width=True,
        )
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Products", len(prods))
        col2.metric("Avg Price", f"${prods['price'].mean():.2f}")
        col3.metric("Premium Count", int(prods["is_premium"].sum()))
        col4.metric("Organic Count", int(prods["is_organic"].sum()))

    with exp_tab2:
        events = dfs["behavior_events"].copy()
        st.markdown("**Conversion Analysis by Category**")
        conv_by_cat = (
            events.groupby("category")
            .agg(
                total=("event_id", "count"),
                purchases=("purchased_bool", "sum"),
            )
            .assign(conversion_rate=lambda x: (x["purchases"] / x["total"] * 100).round(1))
            .sort_values("conversion_rate")
            .reset_index()
        )
        st.dataframe(conv_by_cat, use_container_width=True)
        st.markdown("**All Behavior Events**")
        st.dataframe(
            events[["event_id", "customer_id", "product_name", "category", "price", "action_sequence", "barrier_type", "resulted_in_purchase", "time_spent_seconds", "has_active_promotion"]].head(100),
            use_container_width=True,
            height=300,
        )

    with exp_tab3:
        tier_dist = dfs["customers"]["loyalty_tier"].value_counts().reset_index()
        tier_dist.columns = ["Tier", "Count"]
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Loyalty Tier Distribution**")
            st.dataframe(tier_dist, use_container_width=True)
        with col2:
            st.markdown("**Price Sensitivity by Tier**")
            ps_by_tier = dfs["customers"].groupby("loyalty_tier")["price_sensitivity"].agg(["mean", "min", "max"]).round(2).reset_index()
            st.dataframe(ps_by_tier, use_container_width=True)
        st.markdown("**Customer Table**")
        st.dataframe(
            dfs["customers"][["customer_id", "age", "loyalty_tier", "income_bracket", "price_sensitivity", "avg_basket_size", "avg_spend_per_visit", "visits_per_month"]].head(50),
            use_container_width=True,
            height=300,
        )

    with exp_tab4:
        promos = dfs["promotions"].copy()
        active = promos[promos["is_active_bool"]]
        inactive = promos[~promos["is_active_bool"]]
        col1, col2 = st.columns(2)
        col1.metric("Active Promotions", len(active))
        col2.metric("Inactive / Upcoming", len(inactive))
        st.markdown("**Active Promotions**")
        st.dataframe(
            active[["promo_id", "product_name", "category", "promo_type", "discount_pct", "discounted_price", "target_tier", "channel", "end_date"]].reset_index(drop=True),
            use_container_width=True,
        )
        st.markdown("**All Promotions**")
        st.dataframe(
            promos[["promo_id", "product_name", "category", "promo_type", "discount_pct", "is_active", "start_date", "end_date", "channel"]],
            use_container_width=True,
            height=300,
        )

    with exp_tab5:
        txns = dfs["transactions"]
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Transactions", len(txns))
        col2.metric("Total Revenue", f"${txns['total_amount'].sum():,.0f}")
        col3.metric("Avg Transaction", f"${txns['total_amount'].mean():.2f}")
        col4.metric("Unique Customers", txns["customer_id"].nunique())
        st.markdown("**Revenue by Category**")
        rev_by_cat = txns.groupby("category")["total_amount"].sum().sort_values(ascending=False).reset_index()
        rev_by_cat.columns = ["Category", "Revenue ($)"]
        rev_by_cat["Revenue ($)"] = rev_by_cat["Revenue ($)"].round(2)
        st.dataframe(rev_by_cat, use_container_width=True)


def main():
    st.title("Retail RAG — Customer Behavior Analysis")
    st.caption("AI-powered insights: why customers pick up products and don't buy them")

    index_ready, stats = check_index_ready()
    dfs = load_data()

    sidebar(dfs, index_ready, stats)

    if dfs is None or not index_ready:
        st.warning("Setup required: data and index not found.")
        st.markdown("""
        **First-time setup:** click the button below to:
        1. Generate synthetic retail dataset (products, customers, transactions, behavior events)
        2. Build natural language RAG documents from structured data
        3. Index documents into ChromaDB with sentence-transformer embeddings

        This takes ~2-3 minutes on first run (includes model download).
        """)
        if st.button("Run Setup", type="primary"):
            run_setup()
            st.success("Setup complete! Refresh the page.")
            st.rerun()
        return

    tab1, tab2, tab3 = st.tabs(["Demo Scenario", "Analyze Behavior", "Dataset Explorer"])

    with tab1:
        tab_demo(dfs)

    with tab2:
        tab_analyze(dfs)

    with tab3:
        tab_explorer(dfs)


if __name__ == "__main__":
    main()
