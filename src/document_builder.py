"""Build natural language documents from structured CSV data for RAG indexing."""

import json
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
DOCS_DIR = BASE_DIR / "data" / "documents"


def _load_dataframes():
    return {
        "products": pd.read_csv(DATA_DIR / "products.csv"),
        "customers": pd.read_csv(DATA_DIR / "customers.csv"),
        "inventory": pd.read_csv(DATA_DIR / "inventory.csv"),
        "promotions": pd.read_csv(DATA_DIR / "promotions.csv"),
        "behavior_events": pd.read_csv(DATA_DIR / "behavior_events.csv"),
        "transactions": pd.read_csv(DATA_DIR / "transactions.csv"),
    }


def build_product_documents(products_df, inventory_df):
    docs, ids, metadatas = [], [], []
    merged = products_df.merge(inventory_df, on="product_id", how="left")
    for _, row in merged.iterrows():
        text = (
            f"Product: {row['name']}. "
            f"Category: {row['category']}. "
            f"Price: ${row['price']:.2f}. "
            f"Brand tier: {row['brand_tier']}. "
            f"Premium product: {'yes' if row['is_premium'] else 'no'}. "
            f"Organic: {'yes' if row['is_organic'] else 'no'}. "
            f"Store brand: {'yes' if row['is_store_brand'] else 'no'}. "
            f"Average customer rating: {row['avg_rating']} out of 5 from {row['num_reviews']} reviews. "
            f"Profit margin: {row['margin_pct']*100:.0f}%. "
            f"Current stock: {row['stock_quantity']} units, inventory level is {row['inventory_level']}."
        )
        if pd.notna(row.get("days_until_restock")):
            text += f" Expected restock in {int(row['days_until_restock'])} days."
        docs.append(text)
        ids.append(f"product_{row['product_id']}")
        metadatas.append({
            "doc_type": "product",
            "product_id": row["product_id"],
            "category": row["category"],
            "price": float(row["price"]),
            "brand_tier": row["brand_tier"],
        })
    return docs, ids, metadatas


def build_customer_documents(customers_df, transactions_df):
    docs, ids, metadatas = [], [], []
    for _, row in customers_df.iterrows():
        cid = row["customer_id"]
        pref_cats = json.loads(row["preferred_categories"])
        cust_txns = transactions_df[transactions_df["customer_id"] == cid]
        total_spend = cust_txns["total_amount"].sum() if not cust_txns.empty else 0.0
        num_purchases = len(cust_txns)
        fav_cats = cust_txns["category"].value_counts().head(3).index.tolist() if not cust_txns.empty else pref_cats
        avg_price_bought = cust_txns["unit_price"].mean() if not cust_txns.empty else 0.0

        price_label = (
            "very price-sensitive" if row["price_sensitivity"] > 0.75 else
            "price-sensitive" if row["price_sensitivity"] > 0.5 else
            "moderately price-conscious" if row["price_sensitivity"] > 0.25 else
            "price-insensitive"
        )
        text = (
            f"Customer {cid} is a {row['loyalty_tier']} tier loyalty member aged {row['age']}. "
            f"Income bracket: {row['income_bracket']}. "
            f"Price sensitivity score: {row['price_sensitivity']:.2f} ({price_label}). "
            f"Preferred shopping categories: {', '.join(pref_cats)}. "
            f"Average basket size: ${row['avg_basket_size']:.2f}. "
            f"Average spend per visit: ${row['avg_spend_per_visit']:.2f}. "
            f"Visits the store {row['visits_per_month']} times per month. "
            f"Total historical spend: ${total_spend:.2f} across {num_purchases} transactions. "
            f"Most purchased categories: {', '.join(fav_cats) if fav_cats else 'unknown'}. "
            f"Average price of products purchased: ${avg_price_bought:.2f}. "
            f"Loyalty discount rate: {row['discount']*100:.0f}%. "
            f"Member since: {row['member_since']}."
        )
        docs.append(text)
        ids.append(f"customer_{cid}")
        metadatas.append({
            "doc_type": "customer",
            "customer_id": cid,
            "loyalty_tier": row["loyalty_tier"],
            "price_sensitivity": float(row["price_sensitivity"]),
        })
    return docs, ids, metadatas


def build_behavior_pattern_documents(behavior_events_df, products_df):
    docs, ids, metadatas = [], [], []
    products_map = products_df.set_index("product_id")["name"].to_dict()

    purchase_rate_by_cat = (
        behavior_events_df.groupby("category")
        .apply(lambda g: g["resulted_in_purchase"].sum() / len(g))
        .reset_index()
    )
    purchase_rate_by_cat.columns = ["category", "purchase_rate"]

    for _, row in purchase_rate_by_cat.iterrows():
        cat = row["category"]
        cat_events = behavior_events_df[behavior_events_df["category"] == cat]
        total = len(cat_events)
        purchased = cat_events["resulted_in_purchase"].sum()
        price_check_rate = (cat_events["action_sequence"].str.contains("PRICE_CHECK").sum() / total) if total else 0
        compare_rate = (cat_events["action_sequence"].str.contains("COMPARE").sum() / total) if total else 0
        put_back_rate = (cat_events["action_sequence"].str.contains("PUT_BACK").sum() / total) if total else 0
        avg_time = cat_events["time_spent_seconds"].mean()

        barrier_dist = cat_events[~cat_events["resulted_in_purchase"]]["barrier_type"].value_counts()
        top_barriers = ", ".join([f"{b} ({c} events)" for b, c in barrier_dist.head(3).items()])

        text = (
            f"Customer behavior patterns for category '{cat}': "
            f"Out of {total} observed interactions, {purchased} resulted in purchases "
            f"(conversion rate: {row['purchase_rate']*100:.1f}%). "
            f"Price checking behavior: {price_check_rate*100:.1f}% of customers checked prices before deciding. "
            f"Product comparison rate: {compare_rate*100:.1f}% compared with competing products. "
            f"Put-back rate: {put_back_rate*100:.1f}% of customers returned the product without buying. "
            f"Average time spent with product: {avg_time:.0f} seconds. "
            f"Top purchase barriers: {top_barriers if top_barriers else 'none recorded'}."
        )
        docs.append(text)
        ids.append(f"behavior_cat_{cat.replace(' ', '_')}")
        metadatas.append({
            "doc_type": "behavior_pattern",
            "category": cat,
            "purchase_rate": float(row["purchase_rate"]),
        })

    behavior_events_df["action_sequence_list"] = behavior_events_df["action_sequence"].apply(json.loads)
    for product_id in behavior_events_df["product_id"].unique():
        prod_events = behavior_events_df[behavior_events_df["product_id"] == product_id]
        if len(prod_events) < 2:
            continue
        prod_name = products_map.get(product_id, product_id)
        total = len(prod_events)
        purchased = prod_events["resulted_in_purchase"].sum()
        price_checks = prod_events["action_sequence"].str.contains("PRICE_CHECK").sum()
        avg_time = prod_events["time_spent_seconds"].mean()
        barriers = prod_events[~prod_events["resulted_in_purchase"]]["barrier_type"].value_counts()
        top_b = ", ".join([f"{b}" for b in barriers.head(2).index])
        text = (
            f"Behavior data for '{prod_name}' (ID: {product_id}): "
            f"{total} observed interactions. "
            f"Purchase conversion: {purchased}/{total} ({purchased/total*100:.0f}%). "
            f"Price check frequency: {price_checks/total*100:.0f}% of customers checked the price. "
            f"Average engagement time: {avg_time:.0f} seconds. "
            f"Main barriers to purchase: {top_b if top_b else 'none identified'}."
        )
        docs.append(text)
        ids.append(f"behavior_prod_{product_id}")
        metadatas.append({
            "doc_type": "behavior_pattern",
            "product_id": product_id,
            "category": prod_events.iloc[0]["category"],
            "purchase_rate": float(purchased / total),
        })

    return docs, ids, metadatas


def build_pricing_documents(products_df, transactions_df, behavior_events_df):
    docs, ids, metadatas = [], [], []
    for cat in products_df["category"].unique():
        cat_prods = products_df[products_df["category"] == cat]
        cat_txns = transactions_df[transactions_df["category"] == cat]
        cat_events = behavior_events_df[behavior_events_df["category"] == cat]

        prices = cat_prods["price"].tolist()
        avg_price = sum(prices) / len(prices) if prices else 0
        price_range = f"${min(prices):.2f} to ${max(prices):.2f}" if prices else "N/A"

        if not cat_txns.empty:
            avg_txn_price = cat_txns["unit_price"].mean()
        else:
            avg_txn_price = avg_price

        price_check_events = cat_events[cat_events["action_sequence"].str.contains("PRICE_CHECK")]
        if not price_check_events.empty:
            price_check_purchased = price_check_events["resulted_in_purchase"].mean()
        else:
            price_check_purchased = 0

        price_sensitive_events = cat_events[
            cat_events["barrier_type"].isin(["price_barrier", "competitive_price_barrier"])
        ]
        price_barrier_rate = len(price_sensitive_events) / len(cat_events) if len(cat_events) > 0 else 0

        text = (
            f"Pricing intelligence for category '{cat}': "
            f"Price range: {price_range}. "
            f"Average listed price: ${avg_price:.2f}. "
            f"Average price at which customers actually purchase: ${avg_txn_price:.2f}. "
            f"When customers check prices in this category, {price_check_purchased*100:.0f}% still make a purchase. "
            f"Price-related purchase barriers account for {price_barrier_rate*100:.0f}% of non-purchases in this category. "
            f"Number of products in category: {len(cat_prods)} (premium: {cat_prods['is_premium'].sum()}, "
            f"store brand: {cat_prods['is_store_brand'].sum()})."
        )
        docs.append(text)
        ids.append(f"pricing_{cat.replace(' ', '_')}")
        metadatas.append({
            "doc_type": "pricing",
            "category": cat,
            "avg_price": float(avg_price),
            "price_barrier_rate": float(price_barrier_rate),
        })

    for _, prod in products_df.iterrows():
        same_cat = products_df[
            (products_df["category"] == prod["category"]) &
            (products_df["product_id"] != prod["product_id"])
        ].sort_values("price")
        cheaper = same_cat[same_cat["price"] < prod["price"]]
        cheapest_alt = cheaper.iloc[0] if not cheaper.empty else None

        text = (
            f"Price comparison for '{prod['name']}' (${prod['price']:.2f}, {prod['brand_tier']} tier): "
        )
        if cheapest_alt is not None:
            diff = prod["price"] - cheapest_alt["price"]
            text += (
                f"Cheapest alternative in {prod['category']}: '{cheapest_alt['name']}' at ${cheapest_alt['price']:.2f} "
                f"(saves ${diff:.2f}, {diff/prod['price']*100:.0f}% cheaper). "
            )
        else:
            text += f"This is the lowest-priced option in the {prod['category']} category. "
        text += f"Category average price: ${products_df[products_df['category']==prod['category']]['price'].mean():.2f}."
        docs.append(text)
        ids.append(f"price_compare_{prod['product_id']}")
        metadatas.append({
            "doc_type": "pricing",
            "product_id": prod["product_id"],
            "category": prod["category"],
            "price": float(prod["price"]),
        })

    return docs, ids, metadatas


def build_promotion_documents(promotions_df):
    docs, ids, metadatas = [], [], []
    active = promotions_df[promotions_df["is_active"]]
    inactive = promotions_df[~promotions_df["is_active"]]

    for _, row in active.iterrows():
        target = f"exclusively for {row['target_tier']} members" if pd.notna(row["target_tier"]) else "all customers"
        text = (
            f"ACTIVE PROMOTION: '{row['product_name']}' currently has a {row['discount_pct']*100:.0f}% discount. "
            f"Promotion type: {row['promo_type'].replace('_', ' ')}. "
            f"Discounted price: ${row['discounted_price']:.2f} (original: ${row['discounted_price']/(1-row['discount_pct']):.2f}). "
            f"Available {target} through {row['channel'].replace('_', ' ')} channel. "
            f"Valid until {row['end_date']}."
        )
        docs.append(text)
        ids.append(f"promo_{row['promo_id']}")
        metadatas.append({
            "doc_type": "promotion",
            "promo_id": row["promo_id"],
            "product_id": row["product_id"],
            "category": row["category"],
            "is_active": True,
            "discount_pct": float(row["discount_pct"]),
        })

    cat_promo_counts = active.groupby("category").size().reset_index(name="active_promos")
    for _, row in cat_promo_counts.iterrows():
        text = (
            f"Promotion summary for '{row['category']}' category: "
            f"{row['active_promos']} active promotions currently running. "
            f"Products on promotion: {', '.join(active[active['category']==row['category']]['product_name'].tolist())}."
        )
        docs.append(text)
        ids.append(f"promo_summary_{row['category'].replace(' ', '_')}")
        metadatas.append({
            "doc_type": "promotion",
            "category": row["category"],
            "is_active": True,
        })

    if inactive.empty:
        return docs, ids, metadatas

    inactive_text = (
        f"Upcoming/past promotions: {len(inactive)} promotions are not currently active. "
        f"Categories with recent promotions: {', '.join(inactive['category'].unique()[:5])}."
    )
    docs.append(inactive_text)
    ids.append("promo_inactive_summary")
    metadatas.append({"doc_type": "promotion", "is_active": False})

    return docs, ids, metadatas


def build_customer_segment_documents(customers_df, transactions_df):
    docs, ids, metadatas = [], [], []

    tier_stats = customers_df.groupby("loyalty_tier").agg(
        count=("customer_id", "count"),
        avg_price_sensitivity=("price_sensitivity", "mean"),
        avg_basket=("avg_basket_size", "mean"),
        avg_spend=("avg_spend_per_visit", "mean"),
    ).reset_index()

    for _, row in tier_stats.iterrows():
        tier = row["loyalty_tier"]
        tier_txns = transactions_df[
            transactions_df["customer_id"].isin(
                customers_df[customers_df["loyalty_tier"] == tier]["customer_id"]
            )
        ]
        avg_unit_price = tier_txns["unit_price"].mean() if not tier_txns.empty else 0
        text = (
            f"Customer segment: {tier} loyalty tier. "
            f"Total customers: {row['count']}. "
            f"Average price sensitivity: {row['avg_price_sensitivity']:.2f} "
            f"({'high sensitivity' if row['avg_price_sensitivity'] > 0.6 else 'moderate sensitivity' if row['avg_price_sensitivity'] > 0.35 else 'low sensitivity'}). "
            f"Average basket size: ${row['avg_basket']:.2f}. "
            f"Average spend per visit: ${row['avg_spend']:.2f}. "
            f"Average price of products purchased: ${avg_unit_price:.2f}."
        )
        docs.append(text)
        ids.append(f"segment_{tier.lower()}")
        metadatas.append({
            "doc_type": "customer_segment",
            "loyalty_tier": tier,
            "avg_price_sensitivity": float(row["avg_price_sensitivity"]),
        })

    income_brackets = customers_df["income_bracket"].unique()
    for bracket in income_brackets:
        bracket_custs = customers_df[customers_df["income_bracket"] == bracket]
        bracket_txns = transactions_df[transactions_df["customer_id"].isin(bracket_custs["customer_id"])]
        avg_ps = bracket_custs["price_sensitivity"].mean()
        avg_price_bought = bracket_txns["unit_price"].mean() if not bracket_txns.empty else 0
        safe_bracket = bracket.replace("<", "under").replace(">", "over").replace("$", "").replace("-", "_to_")
        text = (
            f"Income segment '{bracket}': "
            f"{len(bracket_custs)} customers. "
            f"Average price sensitivity: {avg_ps:.2f}. "
            f"Typical purchase price point: ${avg_price_bought:.2f}. "
            f"Most common loyalty tier: {bracket_custs['loyalty_tier'].value_counts().idxmax()}."
        )
        docs.append(text)
        ids.append(f"segment_income_{safe_bracket}")
        metadatas.append({
            "doc_type": "customer_segment",
            "income_bracket": bracket,
            "avg_price_sensitivity": float(avg_ps),
        })

    return docs, ids, metadatas


def build_all_documents():
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    dfs = _load_dataframes()

    all_docs, all_ids, all_metadatas = [], [], []

    print("Building product documents...")
    d, i, m = build_product_documents(dfs["products"], dfs["inventory"])
    all_docs.extend(d); all_ids.extend(i); all_metadatas.extend(m)
    print(f"  -> {len(d)} product documents")

    print("Building customer documents...")
    d, i, m = build_customer_documents(dfs["customers"], dfs["transactions"])
    all_docs.extend(d); all_ids.extend(i); all_metadatas.extend(m)
    print(f"  -> {len(d)} customer documents")

    print("Building behavior pattern documents...")
    d, i, m = build_behavior_pattern_documents(dfs["behavior_events"], dfs["products"])
    all_docs.extend(d); all_ids.extend(i); all_metadatas.extend(m)
    print(f"  -> {len(d)} behavior pattern documents")

    print("Building pricing documents...")
    d, i, m = build_pricing_documents(dfs["products"], dfs["transactions"], dfs["behavior_events"])
    all_docs.extend(d); all_ids.extend(i); all_metadatas.extend(m)
    print(f"  -> {len(d)} pricing documents")

    print("Building promotion documents...")
    d, i, m = build_promotion_documents(dfs["promotions"])
    all_docs.extend(d); all_ids.extend(i); all_metadatas.extend(m)
    print(f"  -> {len(d)} promotion documents")

    print("Building customer segment documents...")
    d, i, m = build_customer_segment_documents(dfs["customers"], dfs["transactions"])
    all_docs.extend(d); all_ids.extend(i); all_metadatas.extend(m)
    print(f"  -> {len(d)} customer segment documents")

    print(f"\nTotal documents built: {len(all_docs)}")
    return all_docs, all_ids, all_metadatas


if __name__ == "__main__":
    docs, ids, metas = build_all_documents()
    print(f"\nSample document:\n{docs[0]}")
