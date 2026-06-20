"""Synthetic retail data generator for Customer Behavior RAG application."""

import random
import json
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from faker import Faker

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"

fake = Faker()
random.seed(42)
np.random.seed(42)

PRODUCT_CATALOG = [
    # (name, category, price, brand_tier, is_premium, is_organic, is_store_brand)
    ("Premium Olive Oil Extra Virgin", "Cooking Oils", 18.99, "premium", True, True, False),
    ("Store Brand Olive Oil", "Cooking Oils", 12.99, "value", False, False, True),
    ("Organic Sunflower Oil", "Cooking Oils", 14.49, "mid", False, True, False),
    ("Extra Virgin Coconut Oil", "Cooking Oils", 16.99, "premium", True, True, False),
    ("Vegetable Oil 64oz", "Cooking Oils", 6.99, "value", False, False, True),
    ("Avocado Oil Spray", "Cooking Oils", 9.99, "mid", False, False, False),
    ("Truffle Infused Olive Oil", "Cooking Oils", 24.99, "luxury", True, False, False),
    ("Sesame Oil Toasted", "Cooking Oils", 7.49, "mid", False, False, False),
    ("Artisan Pasta Spaghetti", "Pasta", 4.99, "premium", True, False, False),
    ("Store Brand Penne", "Pasta", 1.29, "value", False, False, True),
    ("Organic Whole Wheat Fusilli", "Pasta", 3.99, "mid", False, True, False),
    ("Gluten-Free Rice Pasta", "Pasta", 5.49, "premium", True, False, False),
    ("Bronze Die Rigatoni", "Pasta", 6.99, "luxury", True, False, False),
    ("Chickpea Protein Pasta", "Pasta", 4.79, "mid", False, True, False),
    ("Organic Greek Yogurt", "Dairy", 6.99, "premium", True, True, False),
    ("Store Brand Plain Yogurt", "Dairy", 2.49, "value", False, False, True),
    ("Grass-Fed Butter", "Dairy", 8.99, "premium", True, False, False),
    ("Store Brand Butter", "Dairy", 4.99, "value", False, False, True),
    ("Organic Whole Milk", "Dairy", 5.49, "mid", False, True, False),
    ("Aged Cheddar Block", "Dairy", 9.99, "premium", True, False, False),
    ("Almond Milk Unsweetened", "Dairy", 4.29, "mid", False, False, False),
    ("Cream Cheese Full Fat", "Dairy", 3.99, "mid", False, False, False),
    ("Granola Clusters Honey", "Snacks", 7.99, "premium", True, False, False),
    ("Rice Cakes Plain", "Snacks", 3.49, "value", False, False, True),
    ("Organic Trail Mix", "Snacks", 9.99, "premium", True, True, False),
    ("Pita Chips Sea Salt", "Snacks", 4.99, "mid", False, False, False),
    ("Dark Chocolate 85%", "Snacks", 5.99, "premium", True, False, False),
    ("Mixed Nuts Roasted", "Snacks", 11.99, "premium", True, False, False),
    ("Veggie Straws", "Snacks", 4.49, "mid", False, False, False),
    ("Protein Bar Variety Pack", "Snacks", 14.99, "premium", True, False, False),
    ("Shampoo Argan Oil", "Personal Care", 12.99, "premium", True, False, False),
    ("Store Brand Shampoo", "Personal Care", 4.99, "value", False, False, True),
    ("Natural Deodorant", "Personal Care", 9.99, "premium", True, True, False),
    ("Moisturizing Body Wash", "Personal Care", 7.99, "mid", False, False, False),
    ("Organic Face Cream", "Personal Care", 24.99, "luxury", True, True, False),
    ("Whitening Toothpaste", "Personal Care", 5.99, "mid", False, False, False),
    ("Bamboo Toothbrush Set", "Personal Care", 8.99, "premium", True, False, False),
    ("Vitamin C Serum", "Personal Care", 19.99, "premium", True, False, False),
    ("All-Purpose Cleaner", "Household", 5.99, "mid", False, False, False),
    ("Eco Laundry Detergent", "Household", 14.99, "premium", True, True, False),
    ("Store Brand Dish Soap", "Household", 2.99, "value", False, False, True),
    ("Paper Towels 6-Pack", "Household", 8.99, "mid", False, False, True),
    ("Reusable Beeswax Wraps", "Household", 15.99, "premium", True, True, False),
    ("Bamboo Dish Scrubbers", "Household", 6.99, "mid", False, True, False),
    ("Multivitamin Daily", "Health", 19.99, "premium", True, False, False),
    ("Vitamin D3 2000IU", "Health", 12.99, "mid", False, False, False),
    ("Omega-3 Fish Oil", "Health", 24.99, "premium", True, False, False),
    ("Probiotic 50 Billion", "Health", 34.99, "luxury", True, False, False),
    ("Magnesium Glycinate", "Health", 18.99, "premium", True, False, False),
    ("Collagen Peptides", "Health", 29.99, "luxury", True, False, False),
    ("Frozen Organic Berries", "Frozen", 6.99, "mid", False, True, False),
    ("Store Brand Peas", "Frozen", 2.49, "value", False, False, True),
    ("Grass-Fed Beef Burgers", "Frozen", 12.99, "premium", True, False, False),
    ("Organic Edamame", "Frozen", 4.99, "mid", False, True, False),
    ("Wild Caught Salmon Fillets", "Frozen", 16.99, "premium", True, False, False),
    ("Cauliflower Pizza Crust", "Frozen", 8.99, "premium", True, False, False),
    ("Acai Smoothie Packs", "Frozen", 11.99, "premium", True, True, False),
    ("Store Brand Mixed Vegetables", "Frozen", 2.99, "value", False, False, True),
    ("Chicken Tikka Masala", "Frozen", 9.99, "mid", False, False, False),
    ("Plant-Based Burger Patties", "Frozen", 13.99, "premium", True, False, False),
]

LOYALTY_TIERS = {
    "Bronze": {"min_spend": 0, "max_spend": 500, "discount": 0.02, "price_sensitivity": (0.5, 0.9)},
    "Silver": {"min_spend": 500, "max_spend": 2000, "discount": 0.05, "price_sensitivity": (0.3, 0.7)},
    "Gold": {"min_spend": 2000, "max_spend": 5000, "discount": 0.08, "price_sensitivity": (0.2, 0.6)},
    "Platinum": {"min_spend": 5000, "max_spend": 999999, "discount": 0.12, "price_sensitivity": (0.1, 0.4)},
}

INCOME_BRACKETS = ["<$30k", "$30k-$50k", "$50k-$75k", "$75k-$100k", "$100k-$150k", "$150k+"]

PREFERRED_CATEGORIES = list({p[1] for p in PRODUCT_CATALOG})

BEHAVIOR_SEQUENCES = [
    (["PICK_UP", "PRICE_CHECK", "PURCHASE"], "price_satisfied"),
    (["PICK_UP", "READ_LABEL", "PURCHASE"], "quality_satisfied"),
    (["PICK_UP", "SCAN_QR", "PURCHASE"], "info_seeking_conversion"),
    (["PICK_UP", "COMPARE", "PURCHASE"], "competitive_purchase"),
    (["PICK_UP", "PRICE_CHECK", "COMPARE", "PURCHASE"], "informed_purchase"),
    (["PICK_UP", "PRICE_CHECK", "PUT_BACK"], "price_barrier"),
    (["PICK_UP", "READ_LABEL", "PUT_BACK"], "ingredient_barrier"),
    (["PICK_UP", "PRICE_CHECK", "COMPARE", "PUT_BACK"], "competitive_price_barrier"),
    (["PICK_UP", "COMPARE", "PUT_BACK"], "brand_preference_barrier"),
    (["PICK_UP", "SCAN_QR", "PUT_BACK"], "info_barrier"),
]


def generate_products():
    rows = []
    for idx, (name, category, price, tier, is_premium, is_organic, is_store_brand) in enumerate(PRODUCT_CATALOG):
        product_id = f"PROD_{idx+1:04d}"
        rows.append({
            "product_id": product_id,
            "name": name,
            "category": category,
            "price": price,
            "brand_tier": tier,
            "is_premium": is_premium,
            "is_organic": is_organic,
            "is_store_brand": is_store_brand,
            "avg_rating": round(random.uniform(3.5, 5.0), 1),
            "num_reviews": random.randint(12, 850),
            "margin_pct": round(random.uniform(0.15, 0.45), 2),
        })
    return pd.DataFrame(rows)


def generate_customers(n=300):
    rows = []
    for i in range(n):
        customer_id = f"CUST_{i+1:05d}"
        loyalty_tier = random.choices(
            list(LOYALTY_TIERS.keys()),
            weights=[40, 30, 20, 10],
            k=1,
        )[0]
        tier_cfg = LOYALTY_TIERS[loyalty_tier]
        income_bracket = random.choices(
            INCOME_BRACKETS,
            weights=[15, 25, 25, 20, 10, 5],
            k=1,
        )[0]
        price_sensitivity = round(random.uniform(*tier_cfg["price_sensitivity"]), 2)
        num_preferred = random.randint(1, 4)
        preferred_cats = random.sample(PREFERRED_CATEGORIES, num_preferred)
        rows.append({
            "customer_id": customer_id,
            "age": random.randint(22, 72),
            "loyalty_tier": loyalty_tier,
            "income_bracket": income_bracket,
            "price_sensitivity": price_sensitivity,
            "preferred_categories": json.dumps(preferred_cats),
            "avg_basket_size": round(random.uniform(15, 120), 2),
            "avg_spend_per_visit": round(random.uniform(20, 200), 2),
            "visits_per_month": random.randint(1, 12),
            "discount": tier_cfg["discount"],
            "member_since": fake.date_between(start_date="-5y", end_date="-1m").isoformat(),
        })
    return pd.DataFrame(rows)


def generate_inventory(products_df):
    rows = []
    for _, prod in products_df.iterrows():
        stock = random.randint(0, 200)
        rows.append({
            "product_id": prod["product_id"],
            "stock_quantity": stock,
            "inventory_level": (
                "critical" if stock < 5 else
                "low" if stock < 20 else
                "medium" if stock < 80 else
                "high"
            ),
            "days_until_restock": random.randint(1, 14) if stock < 30 else None,
            "last_restocked": fake.date_between(start_date="-30d", end_date="today").isoformat(),
            "avg_daily_sales": round(random.uniform(0.5, 15.0), 1),
        })
    return pd.DataFrame(rows)


def generate_promotions(products_df, n=30):
    rows = []
    product_ids = products_df["product_id"].tolist()
    today = datetime.now().date()
    for i in range(n):
        promo_product = random.choice(product_ids)
        prod_row = products_df[products_df["product_id"] == promo_product].iloc[0]
        discount_pct = round(random.choice([0.10, 0.15, 0.20, 0.25, 0.30]), 2)
        start_offset = random.randint(-10, 5)
        end_offset = random.randint(3, 21)
        start_date = today + timedelta(days=start_offset)
        end_date = today + timedelta(days=end_offset)
        is_active = start_date <= today <= end_date
        rows.append({
            "promo_id": f"PROMO_{i+1:04d}",
            "product_id": promo_product,
            "product_name": prod_row["name"],
            "category": prod_row["category"],
            "promo_type": random.choice(["percentage_off", "buy_one_get_one", "bundle", "loyalty_exclusive"]),
            "discount_pct": discount_pct,
            "discounted_price": round(prod_row["price"] * (1 - discount_pct), 2),
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "is_active": is_active,
            "target_tier": random.choice([None, "Silver", "Gold", "Platinum"]),
            "channel": random.choice(["in_store", "mobile_app", "email", "loyalty_program"]),
        })
    return pd.DataFrame(rows)


def generate_behavior_events(products_df, customers_df, promotions_df, n=800):
    rows = []
    product_ids = products_df["product_id"].tolist()
    customer_ids = customers_df["customer_id"].tolist()
    products_by_category = products_df.groupby("category")["product_id"].apply(list).to_dict()
    active_promos = set(promotions_df[promotions_df["is_active"]]["product_id"].tolist())
    today = datetime.now()

    for i in range(n):
        customer_id = random.choice(customer_ids)
        cust_row = customers_df[customers_df["customer_id"] == customer_id].iloc[0]
        price_sensitivity = cust_row["price_sensitivity"]
        pref_cats = json.loads(cust_row["preferred_categories"])

        pref_prods = []
        for cat in pref_cats:
            pref_prods.extend(products_by_category.get(cat, []))

        if pref_prods:
            product_id = random.choices(
                [random.choice(pref_prods), random.choice(product_ids)],
                weights=[0.7, 0.3],
                k=1,
            )[0]
        else:
            product_id = random.choice(product_ids)

        prod_row = products_df[products_df["product_id"] == product_id].iloc[0]
        is_premium = prod_row["is_premium"]
        price = prod_row["price"]
        category = prod_row["category"]

        if is_premium and price_sensitivity > 0.6:
            weights = [15, 10, 10, 10, 5, 30, 10, 30, 10, 5]
        elif not is_premium and price_sensitivity < 0.5:
            weights = [30, 25, 20, 15, 20, 10, 10, 5, 5, 3]
        else:
            weights = [25, 20, 15, 15, 15, 20, 15, 20, 10, 8]

        sequence, barrier_type = random.choices(BEHAVIOR_SEQUENCES, weights=weights, k=1)[0]
        purchased = sequence[-1] == "PURCHASE"

        same_cat_products = [pid for pid in products_by_category.get(category, []) if pid != product_id]
        compared_product_id = random.choice(same_cat_products) if "COMPARE" in sequence and same_cat_products else None

        event_time = today - timedelta(days=random.randint(0, 90), hours=random.randint(0, 12))
        durations = {}
        for action in sequence:
            if action == "PRICE_CHECK":
                durations[action] = random.randint(5, 60)
            elif action == "READ_LABEL":
                durations[action] = random.randint(10, 90)
            elif action == "COMPARE":
                durations[action] = random.randint(15, 120)
            elif action == "SCAN_QR":
                durations[action] = random.randint(20, 60)
            else:
                durations[action] = random.randint(2, 15)

        has_promo = product_id in active_promos
        rows.append({
            "event_id": f"EVT_{i+1:06d}",
            "customer_id": customer_id,
            "product_id": product_id,
            "product_name": prod_row["name"],
            "category": category,
            "price": price,
            "action_sequence": json.dumps(sequence),
            "barrier_type": barrier_type,
            "resulted_in_purchase": purchased,
            "compared_product_id": compared_product_id,
            "time_spent_seconds": sum(durations.values()),
            "has_active_promotion": has_promo,
            "event_timestamp": event_time.isoformat(),
            "store_section": f"Aisle {random.randint(1, 20)}",
            "day_of_week": event_time.strftime("%A"),
            "hour_of_day": event_time.hour,
        })
    return pd.DataFrame(rows)


def generate_transactions(products_df, customers_df, behavior_events_df, n=2000):
    rows = []
    customer_ids = customers_df["customer_id"].tolist()
    product_ids = products_df["product_id"].tolist()
    today = datetime.now()

    purchase_events = behavior_events_df[behavior_events_df["resulted_in_purchase"]].copy()

    for i in range(n):
        customer_id = random.choice(customer_ids)
        cust_row = customers_df[customers_df["customer_id"] == customer_id].iloc[0]
        cust_events = purchase_events[purchase_events["customer_id"] == customer_id]

        if not cust_events.empty and random.random() < 0.6:
            event = cust_events.sample(1).iloc[0]
            product_id = event["product_id"]
        else:
            product_id = random.choice(product_ids)

        prod_row = products_df[products_df["product_id"] == product_id].iloc[0]
        qty = random.choices([1, 2, 3, 4], weights=[60, 25, 10, 5], k=1)[0]
        unit_price = prod_row["price"]
        discount = cust_row["discount"] if random.random() < 0.4 else 0.0
        total = round(unit_price * qty * (1 - discount), 2)
        txn_date = today - timedelta(days=random.randint(0, 180))
        rows.append({
            "transaction_id": f"TXN_{i+1:07d}",
            "customer_id": customer_id,
            "product_id": product_id,
            "product_name": prod_row["name"],
            "category": prod_row["category"],
            "quantity": qty,
            "unit_price": unit_price,
            "discount_applied": round(discount, 2),
            "total_amount": total,
            "payment_method": random.choice(["credit_card", "debit_card", "cash", "mobile_pay"]),
            "transaction_date": txn_date.isoformat(),
            "loyalty_points_earned": int(total * 10),
        })
    return pd.DataFrame(rows)


def generate_all_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating products...")
    products_df = generate_products()
    products_df.to_csv(DATA_DIR / "products.csv", index=False)
    print(f"  -> {len(products_df)} products saved.")

    print("Generating customers...")
    customers_df = generate_customers(300)
    customers_df.to_csv(DATA_DIR / "customers.csv", index=False)
    print(f"  -> {len(customers_df)} customers saved.")

    print("Generating inventory...")
    inventory_df = generate_inventory(products_df)
    inventory_df.to_csv(DATA_DIR / "inventory.csv", index=False)
    print(f"  -> {len(inventory_df)} inventory records saved.")

    print("Generating promotions...")
    promotions_df = generate_promotions(products_df, 30)
    promotions_df.to_csv(DATA_DIR / "promotions.csv", index=False)
    print(f"  -> {len(promotions_df)} promotions saved.")

    print("Generating behavior events...")
    behavior_df = generate_behavior_events(products_df, customers_df, promotions_df, 800)
    behavior_df.to_csv(DATA_DIR / "behavior_events.csv", index=False)
    print(f"  -> {len(behavior_df)} behavior events saved.")

    print("Generating transactions...")
    transactions_df = generate_transactions(products_df, customers_df, behavior_df, 2000)
    transactions_df.to_csv(DATA_DIR / "transactions.csv", index=False)
    print(f"  -> {len(transactions_df)} transactions saved.")

    print("\nData generation complete!")
    return {
        "products": products_df,
        "customers": customers_df,
        "inventory": inventory_df,
        "promotions": promotions_df,
        "behavior_events": behavior_df,
        "transactions": transactions_df,
    }


if __name__ == "__main__":
    generate_all_data()
