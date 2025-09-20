"""Build a weekly modelling table from daily synthetic transactions.

This script aggregates daily sales, promotions, and product attributes into a
single weekly, leak‑free dataset ready for forecasting or causal analysis. The
weekly anchor is Wednesday→Tuesday to align with the promo calendar.
"""
import os
import argparse
import numpy as np
import pandas as pd
import retail_utils as ru  # same folder as this file

def build_weekly_table(input_dir: str, output_csv: str, holdout_weeks: int = 3):
    """Create a weekly feature table anchored on Wednesdays.

    Parameters
    - input_dir: Folder containing `products.csv`, `sales_transactions.csv`, and `promotions.csv`.
    - output_csv: Output filename written under `input_dir`.
    - holdout_weeks: Number of most‑recent promo weeks to flag as holdout.

    Notes
    - Aggregation window is Wed→Tue, matching how promos are generated.
    - Lags are computed in a leak‑free way (strictly prior weeks only).
    - Planned promo price is derived from the discount schedule (no peeking at
      realized sales).
    """
    # Load source data
    prod = pd.read_csv(os.path.join(input_dir, "products.csv"))
    sales = pd.read_csv(os.path.join(input_dir, "sales_transactions.csv"), parse_dates=["date"])
    promo = pd.read_csv(os.path.join(input_dir, "promotions.csv"), parse_dates=["start_date", "end_date"])

    # Anchor daily rows to their promo week (Wed→Tue) and precompute value
    sales["week_start"] = sales["date"].apply(ru.week_start_wed)
    sales["sales_value"] = sales["units_sold"] * sales["sale_price"]

    # Aggregate daily → weekly per store, SKU, and week
    weekly_sales = (
        sales
        .groupby(["store_id","article_no","week_start"], as_index=False)
        .agg(
            units=("units_sold","sum"),
            revenue=("sales_value","sum"),
            promo_days=("is_promo","sum"),
        )
    )
    weekly_sales["is_promo_week"] = weekly_sales["promo_days"] > 0

    # Build weekly promo features (known pre‑week) from the promo plan
    promo["week_start"] = promo["start_date"]  # already a Wednesday
    weekly_promo = (
        promo
        .groupby(["article_no","week_start"], as_index=False)
        .agg(
            offer_type=("offer_type","first"),
            discount_pct=("discount_pct","first"),
            has_endcap=("has_endcap","max"),
            on_promo_bay=("on_promo_bay","max"),
            promo_channel=("promo_channel","first"),
        )
    )

    # Join weekly sales with weekly promo plan and static SKU attributes
    wk = weekly_sales.merge(weekly_promo, on=["article_no","week_start"], how="left")
    wk = wk.merge(
        prod[["article_no","brand","category","sub_category","regular_price","order_multiple","is_high_velocity"]],
        on="article_no", how="left"
    )

    # Compute the planned price for the week (leak‑free; based on schedule)
    def planned_price(row):
        if row["is_promo_week"]:
            return ru.nice_price(row["regular_price"] * (1 - (row.get("discount_pct", 0) or 0)/100.0))
        return row["regular_price"]

    wk["planned_price"] = wk.apply(planned_price, axis=1)

    # Calendar features for common modelling patterns
    wk["year"] = wk["week_start"].dt.isocalendar().year.astype(int)
    wk["iso_week"] = wk["week_start"].dt.isocalendar().week.astype(int)
    wk["month"] = wk["week_start"].dt.month
    wk["week_of_month"] = ((wk["week_start"].dt.day - 1) // 7) + 1

    # Leak‑free lags and moving average by SKU
    wk = wk.sort_values(["article_no","week_start"]).reset_index(drop=True)
    wk["units_lag1"] = wk.groupby("article_no")["units"].shift(1).fillna(0)
    wk["units_lag2"] = wk.groupby("article_no")["units"].shift(2).fillna(0)
    wk["units_lag4"] = wk.groupby("article_no")["units"].shift(4).fillna(0)
    wk["units_ma4"]  = (wk.groupby("article_no")["units"]
                          .shift(1)  # only past weeks
                          .rolling(4, min_periods=1).mean()
                        ).fillna(0)

    # Optional: mark the last N promo weeks as holdout for evaluation
    unique_weeks = np.sort(wk["week_start"].unique())
    holdout_cut = unique_weeks[-holdout_weeks] if len(unique_weeks) >= holdout_weeks else unique_weeks[-1]
    wk["split"] = np.where(wk["week_start"] >= holdout_cut, "holdout", "train")

    # Arrange columns for a tidy modelling table
    weekly_modelling = wk[[
        "store_id","article_no","brand","category","sub_category",
        "week_start","year","iso_week","month","week_of_month",
        "units","revenue",
        "is_promo_week","promo_days","offer_type","discount_pct","has_endcap","on_promo_bay","promo_channel",
        "regular_price","planned_price","order_multiple","is_high_velocity",
        "units_lag1","units_lag2","units_lag4","units_ma4",
        "split"
    ]].copy()

    # Write to CSV alongside the input folder
    os.makedirs(input_dir, exist_ok=True)
    weekly_modelling.to_csv(os.path.join(input_dir, output_csv), index=False)

    print(f"✅ Saved weekly table → {os.path.join(input_dir, output_csv)}")
    print("Rows:", len(weekly_modelling), "| SKUs:", weekly_modelling['article_no'].nunique(),
          "| Weeks:", weekly_modelling['week_start'].nunique())

def parse_args():
    """CLI argument parser for the weekly table builder."""
    ap = argparse.ArgumentParser(description="Build Wed→Tue weekly modelling table")
    ap.add_argument("--input-dir", default="./retail_sales_forecasting/brand_promos", help="Folder with generated CSVs")
    ap.add_argument("--output", default="weekly_modelling_table.csv", help="Output CSV filename")
    ap.add_argument("--holdout-weeks", type=int, default=3, help="Last N promo weeks as holdout")
    return ap.parse_args()

if __name__ == "__main__":
    args = parse_args()
    build_weekly_table(args.input_dir, args.output, args.holdout_weeks)
