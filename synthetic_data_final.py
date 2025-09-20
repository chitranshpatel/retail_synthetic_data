"""Generate a synthetic retail dataset with promotions and daily sales.

The generator produces brands, products, weekly promotions (Wed→Tue), and daily
transactions for a single store, with realistic promo mechanics and behavioural
effects. Outputs are written to project subfolders used by downstream scripts.
"""
import os, string, random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import retail_utils as ru  # <- helper module in same folder

# -------------------------
# Configuration
# -------------------------
np.random.seed(42); random.seed(42)

STORE_ID   = "S001"
START_DATE = datetime(2024, 6, 1)
END_DATE   = datetime(2024, 11, 30)
DATES      = pd.date_range(START_DATE, END_DATE, freq="D")
BASE_DIR = Path(__file__).parent.resolve()
# Primary output for the weekly‑promo workflow used by the modelling script
OUT_DIR  = BASE_DIR / "retail_sales_forecasting" / "brand_promos"
OUT_DIR.mkdir(parents=True, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

COOLDOWN_DAYS = 14

# Global discount menu (Chips restriction applied later in make_promotions)
DISCOUNTS = {"Half Price":50.0, "40% Off":40.0, "30% Off":30.0, "25% Off":25.0}

# Subcategory specification driving catalogue size and promo cadence.
# Fields: brand count, weekly number of brands on promo, SKU variants per brand,
# and whether the subcategory is eligible for promotions.
SUBCATS_SPEC = {
    "Snacks": {
        "Chips":     {"brands": 10, "promo_brands_per_week": 2, "flavours_per_brand": (6,7), "promo_allowed": True},
        "Biscuits":  {"brands": 12, "promo_brands_per_week": 2, "flavours_per_brand": (6,7), "promo_allowed": True},
        "Nuts":      {"brands": 5,  "promo_brands_per_week": 2, "flavours_per_brand": (4,5), "promo_allowed": True},
    },
    "Confectionery": {
        "Chocolate": {"brands": 10, "promo_brands_per_week": 2, "flavours_per_brand": (6,7), "promo_allowed": True},
        "Lollies":   {"brands": 11, "promo_brands_per_week": 2, "flavours_per_brand": (6,7), "promo_allowed": True},
    },
    "Beverages": {
        "Soft Drinks": {"brands": 4, "promo_brands_per_week": 2, "flavours_per_brand": (6,7), "promo_allowed": True},
        "Juice":       {"brands": 4, "promo_brands_per_week": 2, "flavours_per_brand": (5,6), "promo_allowed": True},
        "Water":       {"brands": 4, "promo_brands_per_week": 0, "flavours_per_brand": (4,5), "promo_allowed": False},
    },
    "Dairy": {
        "Milk":    {"brands": 5, "promo_brands_per_week": 0, "flavours_per_brand": (3,4), "promo_allowed": False},
        "Yoghurt": {"brands": 6, "promo_brands_per_week": 2, "flavours_per_brand": (4,5), "promo_allowed": True},
        "Cheese":  {"brands": 7, "promo_brands_per_week": 2, "flavours_per_brand": (3,4), "promo_allowed": True},
        "Dips":    {"brands": 6, "promo_brands_per_week": 2, "flavours_per_brand": (3,4), "promo_allowed": True},
    },
    "Bakery": {
        "Bread":    {"brands": 6, "promo_brands_per_week": 0, "flavours_per_brand": (3,4), "promo_allowed": False},
        "Pastries": {"brands": 6, "promo_brands_per_week": 0, "flavours_per_brand": (3,4), "promo_allowed": False},
        "Cakes":    {"brands": 6, "promo_brands_per_week": 0, "flavours_per_brand": (3,4), "promo_allowed": False},
    },
    "Toiletries": {
        "Soaps":      {"brands": 4, "promo_brands_per_week": 2, "flavours_per_brand": (3,4), "promo_allowed": True},
        "Toothpaste": {"brands": 5, "promo_brands_per_week": 2, "flavours_per_brand": (3,4), "promo_allowed": True},
        "Deodorant":  {"brands": 6, "promo_brands_per_week": 2, "flavours_per_brand": (3,4), "promo_allowed": True},
        "Body Wash":  {"brands": 7, "promo_brands_per_week": 2, "flavours_per_brand": (3,4), "promo_allowed": True},
        "Hand Wash":  {"brands": 6, "promo_brands_per_week": 2, "flavours_per_brand": (3,4), "promo_allowed": True},
    },
    "Cleaning": {
        "Dishwashing liquid": {"brands": 5, "promo_brands_per_week": 2, "flavours_per_brand": (3,4), "promo_allowed": True},
        "Dishwashing tablet": {"brands": 6, "promo_brands_per_week": 2, "flavours_per_brand": (3,4), "promo_allowed": True},
        "Laundry detergent":  {"brands": 7, "promo_brands_per_week": 2, "flavours_per_brand": (3,4), "promo_allowed": True},
    },
    "Breakfast": {
        "Cereals": {"brands": 10, "promo_brands_per_week": 2, "flavours_per_brand": (5,6), "promo_allowed": True},
        "Oats":    {"brands": 6,  "promo_brands_per_week": 2, "flavours_per_brand": (3,4), "promo_allowed": True},
    },
}

def _brand_name(sub: str, idx: int) -> str:
    """Create a deterministic brand name scoped by subcategory.

    Ensures uniqueness across subs that share a prefix, e.g. "Dishwashing
    liquid" vs "Dishwashing tablet".
    """
    last_initial = sub.split()[-1][0].upper()  # "liquid"->L, "tablet"->T
    return f"{sub[:3].upper()}Brand{idx:02d}{last_initial}"

def make_store():
    """Return a single‑store metadata frame with fixed attributes."""
    return pd.DataFrame({
        "store_id":[STORE_ID],
        "store_name":["Local_Supermart"],
        "region":["Melbourne North"],
        "store_type":["Supermarket"],
        "opening_date":[START_DATE - pd.Timedelta(days=400)],
        "store_area_sqm":[1800.0]
    })

def make_brands_products():
    """Build brands and product catalogue with prices and base demand.

    - Prices are assigned per brand within a category for consistency across
      variants.
    - Base demand varies by category band and drives expected unit sales.
    """
    brands_rows, products_rows, article_counter = [], [], 200000

    # Price & base-demand bands by category (unchanged)
    PRICE_RANGE = {
        "Snacks": (2.0, 6.0), "Confectionery": (1.5, 5.0), "Beverages": (1.5, 8.0),
        "Dairy": (2.0, 8.0), "Bakery": (2.0, 6.0), "Toiletries": (2.5, 12.0),
        "Cleaning": (3.0, 20.0), "Breakfast": (3.0, 10.0)
    }
    BASE_DEMAND_RANGE = {
        "Snacks": (6, 12), "Confectionery": (5, 11), "Beverages": (5, 12),
        "Dairy": (4, 8), "Bakery": (3, 6), "Toiletries": (2, 5),
        "Cleaning": (1, 4), "Breakfast": (3, 7)
    }

    # Cache one price per (brand, category)
    brand_cat_price = {}

    for cat, subdict in SUBCATS_SPEC.items():
        for sub, spec in subdict.items():
            n_brands = spec["brands"]
            fmin, fmax = spec["flavours_per_brand"]

            for b in range(n_brands):
                # CHANGED: ensure brand uniqueness between subs sharing same first 3 letters
                brand = _brand_name(sub, b+1)
                brands_rows.append([brand, cat, sub, bool(spec["promo_allowed"])])

                # One price per (brand, category)
                if (brand, cat) not in brand_cat_price:
                    price_low, price_high = PRICE_RANGE[cat]
                    brand_cat_price[(brand, cat)] = ru.nice_price(
                        np.random.uniform(price_low, price_high)
                    )
                fixed_price = brand_cat_price[(brand, cat)]

                # Variants/flavours
                n_flavours = np.random.randint(fmin, fmax + 1)
                variants = [f"Variant {chr(65+i)}" for i in range(n_flavours)]

                base_low, base_high = BASE_DEMAND_RANGE[cat]
                for flv in variants:
                    article_no = f"{article_counter}"; article_counter += 1
                    base_demand = np.random.randint(base_low, base_high + 1)
                    order_multiple = (
                        np.random.choice([6, 12, 24])
                        if cat not in ["Cleaning", "Beverages"]
                        else np.random.choice([12, 24])
                    )
                    products_rows.append([
                        article_no,
                        f"{brand} {sub} - {flv}",
                        brand,
                        cat,
                        sub,
                        fixed_price,        # <- same price for all variants of this brand+category
                        order_multiple,
                        base_demand
                    ])

    brands = pd.DataFrame(
        brands_rows,
        columns=["brand", "category", "sub_category", "promo_allowed"]
    )
    prod = pd.DataFrame(
        products_rows,
        columns=[
            "article_no", "product_name", "brand", "category", "sub_category",
            "regular_price", "order_multiple", "base_demand"
        ]
    )
    prod["is_high_velocity"] = prod["base_demand"] >= 8
    return brands, prod


def make_promotions(brands: pd.DataFrame, prod: pd.DataFrame):
    """Create a weekly promo plan with business rules and cooldowns.

    - Promos run Wed→Tue for exactly 7 days.
    - Eligibility respects brand×subcategory cooldowns (no back‑to‑back weeks).
    - High‑velocity brands are more likely to be selected.
    - Chips discounts are restricted to 40% or 50%; ≥40% implies endcap.
    - Snacks Chips/Biscuits are placed on a promo bay.
    """
    weds = pd.date_range(START_DATE, END_DATE - pd.Timedelta(days=6), freq="W-WED")
    brand_last_end = {}  # (brand, sub) -> last end date
    rows = []

    for wed in weds:
        for cat, subdict in SUBCATS_SPEC.items():
            for sub, spec in subdict.items():
                if not spec["promo_allowed"]:
                    continue
                k = int(spec.get("promo_brands_per_week", 0))
                if k <= 0:
                    continue

                pool = brands.query("category == @cat and sub_category == @sub")["brand"].tolist()
                if not pool:
                    continue

                # cooldown eligibility (brand+sub)
                eligible = []
                for bname in pool:
                    key = (bname, sub)
                    last_end = brand_last_end.get(key, wed - pd.Timedelta(days=COOLDOWN_DAYS+7))
                    if last_end <= wed - pd.Timedelta(days=COOLDOWN_DAYS):
                        eligible.append(bname)
                if not eligible:
                    continue

                # favour high-velocity brands (sum of base_demand across SKUs)
                brand_velocity = (
                    prod.query("brand in @eligible and sub_category == @sub")
                        .groupby("brand")["base_demand"].sum()
                )
                weights = np.array([brand_velocity.get(b, 1) for b in eligible], dtype=float)
                weights = weights / weights.sum()

                chosen = np.random.choice(eligible, size=min(k, len(eligible)), replace=False, p=weights)

                for brand_name in chosen:
                    start = pd.Timestamp(wed)
                    end   = start + pd.Timedelta(days=6)
                    brand_last_end[(brand_name, sub)] = end

                    # discount menu: Chips only 50%/40%; others use global DISCOUNTS
                    if sub == "Chips":
                        options = {"Half Price":50.0, "40% Off":40.0}
                    else:
                        options = DISCOUNTS
                    offer = np.random.choice(list(options))
                    disc  = options[offer]

                    # all SKUs for this brand+sub are on promo
                    sku_list = prod.query("brand == @brand_name and sub_category == @sub")["article_no"].tolist()

                    # display rules
                    has_endcap   = (disc >= 40.0)
                    on_promo_bay = bool(has_endcap or (cat == "Snacks" and sub in ["Chips","Biscuits"]))

                    for art in sku_list:
                        rows.append([
                            "".join(random.choices(string.ascii_uppercase+string.digits,k=6)),
                            art, STORE_ID, start, end, offer, disc, "Catalog", has_endcap, on_promo_bay,
                            brand_name, cat, sub
                        ])

    promo = pd.DataFrame(rows, columns=[
        "promo_id","article_no","store_id","start_date","end_date",
        "offer_type","discount_pct","promo_channel","has_endcap","on_promo_bay",
        "brand","category","sub_category"
    ])
    return promo

def make_sales(prod: pd.DataFrame, promo: pd.DataFrame):
    """Simulate daily transactions given the promo plan and catalogue.

    Uses Poisson draws with day‑of‑week factors, promo uplifts, a post‑promo
    dip, and a subcategory peer effect. Prices are retail‑friendly and reflect
    the active discount when applicable.
    """
    # Precompute promo lookups, peer map, and post‑promo tracking
    lk = ru.build_promo_lookups(promo)

    sales_rows = []
    for d in DATES:
        dow = d.weekday()
        wstart = ru.week_start_wed(d)
        prev_wstart = (wstart - pd.Timedelta(days=7)).date()
        day_subcats_with_promo = lk["promo_subcat_daily"].get(d.date(), set())

        for _, p in prod.iterrows():
            art, bd, rp, subcat = p["article_no"], p["base_demand"], p["regular_price"], p["sub_category"]
            key = (d.date(), art)
            is_promo = int(key in lk["p_lookup"])

            offer_type = lk["p_offer"].get(key) if is_promo else None
            channel    = lk["p_channel"].get(key, "Catalog")
            endcap     = lk["p_endcap"].get(key, False)
            pbay       = lk["p_pbay"].get(key, False)

            had_promo_last_week = ((prev_wstart, art) in lk["promo_week_set"])
            subcat_has_promo_today = (subcat in day_subcats_with_promo)

            expected = ru.expected_units(
                base_demand=bd,
                dow=dow,
                is_promo=is_promo,
                offer_type=offer_type,
                channel=channel,
                endcap=endcap,
                pbay=pbay,
                had_promo_last_week=had_promo_last_week,
                subcat_has_promo_today=subcat_has_promo_today
            )

            # No inventory cap in this synthetic setup: units_sold = expected
            sold  = expected
            price = rp if not is_promo else ru.nice_price(rp * (1 - (lk["p_disc"].get(key, 0.0)/100.0)))

            sales_rows.append([d, STORE_ID, art, sold, price, is_promo, lk["p_id"].get(key, "")])

    sales = pd.DataFrame(sales_rows, columns=[
        "date","store_id","article_no","units_sold","sale_price","is_promo","promo_id"
    ])
    return sales, lk

# Secondary output folder consolidated for a final export of all entities
BASE_DIR = Path(__file__).parent.resolve()
OUT_DIR  = BASE_DIR / "retail_data_final"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    """Generate all entities, run sanity checks, and write CSV outputs."""
    store = make_store()
    brands, prod = make_brands_products()
    promo = make_promotions(brands, prod)

    # sanity (includes Chips-only 40/50 check)
    ru.assert_sanity(promo, SUBCATS_SPEC, COOLDOWN_DAYS, chips_allowed_discounts={40.0, 50.0})
    print("✅ Sanity checks passed.")

    sales, lk = make_sales(prod, promo)

    # save
    brands.to_csv(OUT_DIR / "brands.csv", index=False)
    prod.to_csv(OUT_DIR / "products.csv", index=False)
    store.to_csv(OUT_DIR / "stores.csv", index=False)
    promo.to_csv(OUT_DIR / "promotions.csv", index=False)
    sales.to_csv(OUT_DIR / "sales_transactions.csv", index=False)

    print("📦 Saved to:", OUT_DIR)
    print("SKUs:", len(prod),
          "| Promos:", promo["promo_id"].nunique(),
          "| Promo-SKU-days:", len(lk["p_lookup"]))

if __name__ == "__main__":
    main()
