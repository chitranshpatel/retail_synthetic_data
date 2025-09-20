"""Utilities shared across synthetic retail data generation and aggregation.

This module centralizes small, well‑scoped helpers and constants used to
construct realistic promo behaviour and to anchor dates to a Wed→Tue promo week.
All functions are deterministic given their inputs (apart from random draws).
"""
import numpy as np
import pandas as pd

# Day‑of‑week multipliers (Mon=0 .. Sun=6) reflecting typical footfall.
DOW_FACTOR = {0:0.85, 1:0.90, 2:1.00, 3:1.15, 4:1.25, 5:1.40, 6:1.15}

# Promo uplifts and display/channel modifiers applied multiplicatively.
OFFER_UPLIFT  = {"Half Price": 2.2, "40% Off": 1.8, "30% Off": 1.5, "25% Off": 1.3}
CHANNEL_BOOST = {"Catalog": 1.10}
ENDCAP_BOOST  = 1.10
PROMOBAY_BOOST= 1.08

# Behavioural effects beyond the explicit promo: post‑promo dip and peer effect.
POST_PROMO_DIP = 0.90   # Non‑promo week immediately after a promo tends to soften.
PEER_DROP      = 0.95   # Non‑promo SKUs dip if their subcategory has any promo that day.

def nice_price(p: float) -> float:
    """Return a retail‑friendly price ending (…49/…99 bias).

    This rounds to a 10‑cent increment and nudges down by 1 cent to land on
    prices that look familiar on shelf.
    """
    return round(np.round(p, 1) - 0.01, 2)

def week_start_wed(ts: pd.Timestamp) -> pd.Timestamp:
    """Anchor a timestamp to the Wednesday that starts its promo week."""
    return ts - pd.to_timedelta((ts.weekday() - 2) % 7, unit="D")

def build_promo_lookups(promo: pd.DataFrame):
    """Materialize daily lookup structures from a weekly promo plan.

    Produces constant‑time lookups for whether a SKU is on promo on a given day,
    plus attributes such as discount, offer type, channel, and displays. Also
    tracks per‑day subcategories that have any active promo to support peer
    effects in demand.
    """
    p_lookup, p_id, p_disc, p_offer, p_channel, p_endcap, p_pbay = set(), {}, {}, {}, {}, {}, {}
    promo_subcat_daily = {}
    promo_week_set = set()

    for _, r in promo.iterrows():
        promo_week_set.add((r["start_date"].date(), r["article_no"]))
        for dd in pd.date_range(r["start_date"], r["end_date"]):
            key = (dd.date(), r["article_no"])
            p_lookup.add(key)
            p_id[key]      = r["promo_id"]
            p_disc[key]    = r["discount_pct"]
            p_offer[key]   = r["offer_type"]
            p_channel[key] = r["promo_channel"]
            p_endcap[key]  = bool(r["has_endcap"])
            p_pbay[key]    = bool(r["on_promo_bay"])
            d = dd.date()
            promo_subcat_daily.setdefault(d, set()).add(r["sub_category"])

    return {
        "p_lookup": p_lookup,
        "p_id": p_id,
        "p_disc": p_disc,
        "p_offer": p_offer,
        "p_channel": p_channel,
        "p_endcap": p_endcap,
        "p_pbay": p_pbay,
        "promo_subcat_daily": promo_subcat_daily,
        "promo_week_set": promo_week_set,
    }

def expected_units(
    base_demand: int,
    dow: int,
    is_promo: int,
    offer_type: str,
    channel: str,
    endcap: bool,
    pbay: bool,
    had_promo_last_week: bool,
    subcat_has_promo_today: bool,
    rng: np.random.RandomState | None = None,
) -> int:
    """Sample units sold for a day under promo and behavioural effects.

    Combines base demand, day‑of‑week, promo uplift (offer/channel/display), a
    post‑promo dip, and a same‑day peer effect at subcategory level. Draws from
    a Poisson distribution with the computed mean. No inventory cap is applied.
    """
    if rng is None:
        rng = np.random

    uplift = 1.0
    if is_promo:
        uplift *= OFFER_UPLIFT.get(offer_type, 1.0)
        uplift *= CHANNEL_BOOST.get(channel, 1.0)
        if endcap: uplift *= ENDCAP_BOOST
        if pbay:   uplift *= PROMOBAY_BOOST

    post = POST_PROMO_DIP if (had_promo_last_week and not is_promo) else 1.0
    peer = PEER_DROP if (not is_promo and subcat_has_promo_today) else 1.0

    mean = base_demand * DOW_FACTOR[dow] * uplift * post * peer
    return int(rng.poisson(mean))

def assert_sanity(
    promo: pd.DataFrame,
    subcats_spec: dict,
    cooldown_days: int,
    chips_allowed_discounts = {40.0, 50.0},
):
    """Validate promo plan against core business rules.

    Checks include:
    - No promos in subcategories flagged as `promo_allowed=False`.
    - All promos run exactly 7 days, starting on Wednesday.
    - Channel is always Catalog.
    - Discounts ≥40% must have an endcap.
    - Chips and Biscuits promos must be on a promo bay.
    - Chips discounts restricted to the provided set (default: {40, 50}).
    """
    # no-promo subs never promoted
    no_promo_subs = {
        sub for _, subdict in subcats_spec.items()
        for sub, spec in subdict.items() if not spec["promo_allowed"]
    }
    if not promo[promo["sub_category"].isin(no_promo_subs)].empty:
        raise AssertionError("Promos found in subcategories flagged as no-promo.")

    # exactly 7-day Wed→Tue promos
    if not ((promo["end_date"] - promo["start_date"]).dt.days == 6).all():
        raise AssertionError("Non 7-day promos found.")
    if not (promo["start_date"].dt.weekday == 2).all():
        raise AssertionError("Promos not starting on Wednesday found.")

    # channel is always Catalog
    if not (promo["promo_channel"] == "Catalog").all():
        raise AssertionError("Found non-Catalog promos.")

    # 40%+ ⇒ endcap
    viol = promo[(promo["discount_pct"] >= 40.0) & (~promo["has_endcap"])]
    if not viol.empty:
        raise AssertionError("40%+ promos without endcap found.")

    # Chips/Biscuits ⇒ promo bay
    viol2 = promo[
        (promo["category"] == "Snacks") &
        (promo["sub_category"].isin(["Chips","Biscuits"])) &
        (~promo["on_promo_bay"])
    ]
    if not viol2.empty:
        raise AssertionError("Chips/Biscuits promos without promo bay found.")

    # Chips discount restriction: only 40% or 50% allowed
    viol3 = promo[
        (promo["sub_category"] == "Chips") &
        (~promo["discount_pct"].isin(chips_allowed_discounts))
    ]
    if not viol3.empty:
        raise AssertionError("Chips promos must be 40% or 50% off only.")
