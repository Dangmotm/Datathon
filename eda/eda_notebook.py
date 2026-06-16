"""
Exploratory Data Analysis notebook for Datathon 2026 Round 1.

Run from the project root after placing CSVs in dataset/:

    python eda/eda_notebook.py

Outputs every figure and number cited in report/main.tex. Each
section heading below maps 1-to-1 to a section of the report so that
every cited number can be traced back to its computation.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200,
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
})

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
FIGS = ROOT / "eda" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

REPORT = {}
SUMMARY_LINES = []


def record(key, latex_cmd, value):
    if isinstance(value, float):
        v_str = f"{value:.4f}"
    else:
        v_str = str(value)
    REPORT[key] = (latex_cmd, v_str)
    SUMMARY_LINES.append(f"{key:32s}  {v_str}")
    print(f"[REPORT] {key:32s}  {v_str}")


# ------------------------------------------------------------------- #
# Load
# ------------------------------------------------------------------- #
print("\n=== Loading tables ===")
sales       = pd.read_csv(DATA / "sales.csv",       parse_dates=["Date"])
products    = pd.read_csv(DATA / "products.csv")
customers   = pd.read_csv(DATA / "customers.csv",   parse_dates=["signup_date"])
promotions  = pd.read_csv(DATA / "promotions.csv",  parse_dates=["start_date", "end_date"])
order_items = pd.read_csv(DATA / "order_items.csv", low_memory=False)
shipments   = pd.read_csv(DATA / "shipments.csv",   parse_dates=["ship_date", "delivery_date"])
returns     = pd.read_csv(DATA / "returns.csv",     parse_dates=["return_date"])
reviews     = pd.read_csv(DATA / "reviews.csv",     parse_dates=["review_date"])
inventory   = pd.read_csv(DATA / "inventory.csv",   parse_dates=["snapshot_date"])
web_traffic = pd.read_csv(DATA / "web_traffic.csv", parse_dates=["date"])
orders = pd.read_csv(DATA / "orders.csv", parse_dates=["order_date"])


record("n_orders",     r"\NOrders",     f"{len(orders):,}".replace(",", "{,}"))
record("n_customers",  r"\NCustomers",  f"{len(customers):,}".replace(",", "{,}"))
record("n_skus",       r"\NSKUs",       f"{len(products):,}".replace(",", "{,}"))
record("n_sales_rows", r"\NRows",       f"{len(sales):,}".replace(",", "{,}"))
record("year_start",   r"\YearStart",   sales["Date"].min().year)
record("year_end",     r"\YearEnd",     sales["Date"].max().year)


# =================================================================== #
# Report Section 2: Two Eras and the Conversion Collapse
# =================================================================== #
print("\n=== Section 2: macro trajectory & conversion collapse ===")
sales["year"]  = sales["Date"].dt.year
sales["month"] = sales["Date"].dt.month
sales["dow"]   = sales["Date"].dt.dayofweek

yearly = (sales.groupby("year")
                .agg(revenue=("Revenue", "sum"),
                     cogs=("COGS", "sum"))
                .assign(gross_margin=lambda d: 1 - d["cogs"] / d["revenue"]))
yearly["yoy_rev_pct"] = yearly["revenue"].pct_change() * 100

# Skip 2012 (partial year) for peak detection
peak_year   = int(yearly.loc[2013:, "revenue"].idxmax())
break_year  = int(yearly.loc[2018:2020, "yoy_rev_pct"].idxmin())
break_yoy   = float(yearly.loc[break_year, "yoy_rev_pct"])
record("peak_year",  r"\PeakRevenueYear", peak_year)
record("break_year", r"\BreakYear",       break_year)
record("break_yoy",  r"\BreakYoY",        f"{break_yoy:.1f}\\%")

# CAGR after break
r0 = yearly.loc[break_year, "revenue"]
r2 = yearly.loc[2022, "revenue"]
post_cagr = ((r2 / r0) ** (1 / (2022 - break_year)) - 1) * 100
record("post_break_cagr", r"\PostBreakCAGR", f"{post_cagr:+.1f}\\%")

# Sessions, signups, conversion by year
web_traffic["year"] = web_traffic["date"].dt.year
sessions_by_year = web_traffic.groupby("year")["sessions"].sum()

customers["year"] = customers["signup_date"].dt.year
signups_by_year = customers.groupby("year").size()

orders["year"] = orders["order_date"].dt.year
orders_by_year = orders.groupby("year").size()

conv = (orders_by_year / sessions_by_year * 100).dropna()
print("\nConversion (orders/sessions) by year (%):")
print(conv.round(3))

conv_2018 = conv.loc[2018]
conv_2019 = conv.loc[2019]
conv_2022 = conv.loc[2022]
record("conv_2018", r"\ConvOne",   f"{conv_2018:.2f}\\%")
record("conv_2019", r"\ConvTwo",   f"{conv_2019:.2f}\\%")
record("conv_2022", r"\ConvFinal", f"{conv_2022:.2f}\\%")

sess_growth = (sessions_by_year.loc[2022] / sessions_by_year.loc[2013] - 1) * 100
sign_growth = (signups_by_year.loc[2022] / signups_by_year.loc[2013] - 1) * 100
record("sessions_growth", r"\SessionsGrowth", f"+{sess_growth:.0f}\\%")
record("signups_growth",  r"\SignupsGrowth",  f"+{sign_growth:.0f}\\%")

# AOV by year
oi = order_items.merge(orders[["order_id", "order_date"]], on="order_id", how="left")
oi["gross"] = oi["quantity"] * oi["unit_price"]
order_value = oi.groupby("order_id")["gross"].sum().rename("order_value")
orders_v = orders.merge(order_value, on="order_id", how="left")
orders_v["year"] = orders_v["order_date"].dt.year
aov_by_year = orders_v.groupby("year")["order_value"].mean()
aov_growth = (aov_by_year.loc[2022] / aov_by_year.loc[2013] - 1) * 100
record("aov_growth", r"\AOVGrowth", f"+{aov_growth:.0f}\\%")

# --- Figure 1 ------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.7))

ax = axes[0]
yrs = yearly.index
ax.bar(yrs, yearly["revenue"] / 1e9, color="#3b6ea5")
ax.axvline(break_year, ls=":", color="#c04a3a", lw=1.2)
ax.text(break_year + 0.05, ax.get_ylim()[1] * 0.85,
        f" structural\n break ({break_year})",
        color="#c04a3a", fontsize=8)
ax.set_title(f"(a) Annual revenue, $-${abs(break_yoy):.0f}\\% YoY at {break_year}")
ax.set_xlabel("Year"); ax.set_ylabel("Revenue (bn VND)")
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
base = 2013
ax.plot(sessions_by_year.index, sessions_by_year.values / sessions_by_year.loc[base],
        "o-", color="#3b6ea5", label="Sessions")
ax.plot(signups_by_year.index, signups_by_year.values / signups_by_year.loc[base],
        "s-", color="#4aa05a", label="Signups")
ax.plot(orders_by_year.index, orders_by_year.values / orders_by_year.loc[base],
        "^-", color="#c04a3a", label="Orders")
ax.axvline(break_year, ls=":", color="grey", lw=1.0)
ax.set_title("(b) Sessions and signups grow; orders break")
ax.set_xlabel("Year"); ax.set_ylabel(f"Index ({base}=1)")
ax.legend(loc="upper left"); ax.grid(alpha=0.3)

ax = axes[2]
ax.plot(conv.index, conv.values, "o-", color="#c04a3a", lw=2)
ax.fill_between(conv.index, 0, conv.values, alpha=0.15, color="#c04a3a")
ax.axvline(break_year, ls=":", color="grey", lw=1.0)
ax.set_title(f"(c) Conversion: {conv.iloc[0]:.2f}\\% $\\to$ {conv.iloc[-1]:.2f}\\%")
ax.set_xlabel("Year"); ax.set_ylabel("Orders / sessions (%)")
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(FIGS / "fig_macro_trajectory.pdf", bbox_inches="tight")
plt.close(fig)
print("  saved fig_macro_trajectory.pdf")


# =================================================================== #
# Report Section 3: Counter-intuitive seasonality
# =================================================================== #
print("\n=== Section 3: seasonality ===")

heatmap = sales.pivot_table(index="month", columns="dow",
                             values="Revenue", aggfunc="mean")
dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Q2 share of annual revenue
q2_shares = []
for y in range(2013, 2023):
    sub = sales[sales["year"] == y]
    if len(sub):
        q2 = sub[sub["month"].isin([4, 5, 6])]["Revenue"].sum()
        annual = sub["Revenue"].sum()
        if annual > 0:
            q2_shares.append(q2 / annual)
q2_share = np.mean(q2_shares) * 100
record("q2_share", r"\QTwoShare", f"{q2_share:.1f}\\%")

# Tet effect
TET = {2013: "2013-02-10", 2014: "2014-01-31", 2015: "2015-02-19",
       2016: "2016-02-08", 2017: "2017-01-28", 2018: "2018-02-16",
       2019: "2019-02-05", 2020: "2020-01-25", 2021: "2021-02-12",
       2022: "2022-02-01"}
TET = {y: pd.Timestamp(v) for y, v in TET.items()}

annual_baseline = sales.groupby("year")["Revenue"].mean()
tet_window = pd.DataFrame({"offset": np.arange(-30, 31)})
for y, t in TET.items():
    win = sales[(sales["Date"] >= t - pd.Timedelta(days=30)) &
                (sales["Date"] <= t + pd.Timedelta(days=30))].copy()
    win["offset"] = (win["Date"] - t).dt.days
    rel = win["Revenue"].values / annual_baseline.loc[y]
    tet_window = tet_window.merge(
        pd.DataFrame({"offset": win["offset"].values, f"r_{y}": rel}),
        on="offset", how="left",
    )
tet_profile = tet_window.set_index("offset").mean(axis=1)

tet7_ratios = []
for y, t in TET.items():
    win = sales[(sales["Date"] >= t - pd.Timedelta(days=7)) &
                (sales["Date"] <= t + pd.Timedelta(days=7))]
    if len(win) and y in annual_baseline.index:
        tet7_ratios.append(win["Revenue"].mean() / annual_baseline.loc[y])
tet_window_ratio = np.mean(tet7_ratios)
record("tet_window_ratio", r"\TetWindowRatio", f"{tet_window_ratio:.2f}\\times")

# DOW pattern
dow_means = sales.groupby("dow")["Revenue"].mean()
midweek = dow_means.loc[[1, 2, 3]].mean()
weekend = dow_means.loc[[5, 6]].mean()
midweek_premium = (midweek / weekend - 1) * 100
record("midweek_premium", r"\MidweekPremium", f"+{midweek_premium:.1f}\\%")

# --- Figure 2 ------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6))

ax = axes[0]
im = ax.imshow(heatmap.values / 1e6, aspect="auto", cmap="YlOrRd")
ax.set_xticks(range(7)); ax.set_xticklabels(dow_labels)
ax.set_yticks(range(12)); ax.set_yticklabels(month_labels)
ax.set_title("(a) Avg daily revenue (M VND), month $\\times$ DOW")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

ax = axes[1]
ax.plot(tet_profile.index, tet_profile.values, color="#c04a3a", lw=1.8)
ax.axhline(1.0, ls="--", color="grey", lw=0.8, label="annual mean")
ax.axvline(0,   ls="--", color="black", lw=0.8, label="Tet day-1")
ax.fill_between(tet_profile.index, 1.0, tet_profile.values,
                where=(tet_profile.values < 1.0), color="#c04a3a", alpha=0.2)
ax.set_xlabel("Days from Tet")
ax.set_ylabel("Revenue / annual mean")
ax.set_title(f"(b) Tet logistics shock: ${tet_window_ratio:.2f}\\times$ baseline")
ax.legend(); ax.grid(alpha=0.3)

ax = axes[2]
bars = ax.bar(dow_labels, dow_means / 1e6,
              color=["#3b6ea5"] * 5 + ["#bbbbbb"] * 2)
ax.set_title("(c) Mid-week peaks, weekend dip")
ax.set_ylabel("Avg revenue (M VND)")
ax.grid(alpha=0.3, axis="y")

fig.tight_layout()
fig.savefig(FIGS / "fig_seasonal.pdf", bbox_inches="tight")
plt.close(fig)
print("  saved fig_seasonal.pdf")


# =================================================================== #
# Report Section 4: Promotions
# =================================================================== #
print("\n=== Section 4: promotions ===")

promo_usage = order_items["promo_id"].notna().mean() * 100
stack_usage = order_items["promo_id_2"].notna().mean() * 100
pct_share   = (promotions["promo_type"] == "percentage").mean() * 100
record("promo_usage", r"\PromoUsage", f"{promo_usage:.1f}\\%")
record("stack_usage", r"\StackUsage", f"{stack_usage:.1f}\\%")
record("pct_share",   r"\PctShare",   f"{pct_share:.0f}\\%")

oi_with_dt = order_items.merge(orders[["order_id", "order_date"]], on="order_id", how="left")
oi_with_dt["line_revenue"] = oi_with_dt["quantity"] * oi_with_dt["unit_price"]
daily_rev_total = oi_with_dt.groupby("order_date")["line_revenue"].sum().rename("rev")

lifts_pct, lifts_fixed = [], []
for _, p in promotions.iterrows():
    s, e = p["start_date"], p["end_date"]
    base = daily_rev_total.loc[(daily_rev_total.index >= s - pd.Timedelta(days=14)) &
                               (daily_rev_total.index <  s)]
    during = daily_rev_total.loc[(daily_rev_total.index >= s) & (daily_rev_total.index <= e)]
    if len(base) > 3 and len(during) > 0 and base.mean() > 0:
        lift = (during.mean() / base.mean()) - 1
        if p["promo_type"] == "percentage":
            lifts_pct.append(lift)
        else:
            lifts_fixed.append(lift)

med_pct_lift   = (np.median(lifts_pct)   * 100) if lifts_pct   else np.nan
med_fixed_lift = (np.median(lifts_fixed) * 100) if lifts_fixed else np.nan
record("med_pct_lift",   r"\MedPctLift",   f"{med_pct_lift:+.1f}\\%")
record("med_fixed_lift", r"\MedFixedLift", f"{med_fixed_lift:+.1f}\\%")

# Margin by promo presence
oi_full = order_items.merge(products[["product_id", "price", "cogs"]], on="product_id", how="left")
oi_full["margin"] = (oi_full["unit_price"] - oi_full["cogs"]) / oi_full["unit_price"]
oi_full["has_promo"] = oi_full["promo_id"].notna().astype(int)
m_by_promo = oi_full.groupby("has_promo")["margin"].mean()
margin_no_promo   = m_by_promo.get(0, np.nan) * 100
margin_with_promo = m_by_promo.get(1, np.nan) * 100
margin_drop_pp    = margin_no_promo - margin_with_promo
record("margin_no_promo",   r"\MarginNoPromo",   f"{margin_no_promo:.1f}\\%")
record("margin_with_promo", r"\MarginWithPromo", f"{margin_with_promo:.1f}\\%")
record("margin_drop_pp",    r"\MarginDropPP",    f"{margin_drop_pp:.1f}")

# Promo effect on cancellation rate
oi_per_order = order_items.groupby("order_id")["promo_id"].apply(
    lambda s: int(s.notna().any())).rename("has_promo").reset_index()
orders_promo = orders.merge(oi_per_order, on="order_id", how="left")
cancel_rate_promo = orders_promo.groupby("has_promo").apply(
    lambda d: (d["order_status"] == "cancelled").mean() * 100)
cancel_no_p = cancel_rate_promo.get(0, np.nan)
cancel_w_p  = cancel_rate_promo.get(1, np.nan)
record("cancel_no_promo",  r"\CancelNoPromo",   f"{cancel_no_p:.1f}\\%")
record("cancel_w_promo",   r"\CancelWithPromo", f"{cancel_w_p:.1f}\\%")

# --- Figure 3 ------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.4))

ax = axes[0]
data = []; labels = []
if lifts_pct:   data.append(np.array(lifts_pct)   * 100); labels.append("percentage")
if lifts_fixed: data.append(np.array(lifts_fixed) * 100); labels.append("fixed")
ax.boxplot(data, labels=labels, showfliers=False)
ax.axhline(0, ls="--", color="grey")
ax.set_title("(a) Per-campaign revenue lift, by type")
ax.set_ylabel("Lift vs 14-day pre-window (%)")
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
bars = ax.bar(["No promo", "Has promo"],
              [margin_no_promo, margin_with_promo],
              color=["#bbbbbb", "#3b6ea5"])
ax.set_title("(b) Unit gross margin with/without promo")
ax.set_ylabel("Avg unit gross margin (%)")
for b, v in zip(bars, [margin_no_promo, margin_with_promo]):
    ax.text(b.get_x() + b.get_width()/2, v + 0.3, f"{v:.1f}\\%", ha="center")
ax.grid(alpha=0.3, axis="y")

ax = axes[2]
bars = ax.bar(["No promo", "Has promo"], [cancel_no_p, cancel_w_p],
              color=["#bbbbbb", "#c04a3a"])
ax.set_title("(c) Cancellation rate by promo presence")
ax.set_ylabel("Cancelled share of orders (%)")
for b, v in zip(bars, [cancel_no_p, cancel_w_p]):
    ax.text(b.get_x() + b.get_width()/2, v + 0.05, f"{v:.1f}\\%", ha="center")
ax.grid(alpha=0.3, axis="y")

fig.tight_layout()
fig.savefig(FIGS / "fig_promo.pdf", bbox_inches="tight")
plt.close(fig)
print("  saved fig_promo.pdf")


# =================================================================== #
# Report Section 5: Operational diagnostics
# =================================================================== #
print("\n=== Section 5: operational diagnostics ===")

# Channel funnel (2022)
sessions_2022 = (web_traffic[web_traffic["year"] == 2022]
                 .groupby("traffic_source")["sessions"].sum())
orders_2022 = orders[orders["year"] == 2022].merge(order_value, on="order_id", how="left")
orders_by_src = orders_2022.groupby("order_source").agg(
    n_orders=("order_id", "count"),
    aov=("order_value", "mean"),
)

first_order = (orders.sort_values("order_date")
                      .groupby("customer_id")["order_date"]
                      .min().rename("first_order"))
second_order = (orders.sort_values("order_date")
                       .groupby("customer_id")["order_date"]
                       .apply(lambda s: s.iloc[1] if len(s) > 1 else pd.NaT)
                       .rename("second_order"))
cust = customers.merge(first_order, on="customer_id", how="left") \
                .merge(second_order, on="customer_id", how="left")
cust["repeat_90d"] = ((cust["second_order"] - cust["first_order"])
                      .dt.days <= 90).astype(int)
repeat_by_chan = cust.dropna(subset=["first_order"]).groupby(
    "acquisition_channel")["repeat_90d"].mean() * 100

channel_table = pd.DataFrame({
    "sessions":   sessions_2022,
    "n_orders":   orders_by_src["n_orders"],
    "aov":        orders_by_src["aov"],
    "repeat_90d": repeat_by_chan,
})
channel_table["conv_pct"] = channel_table["n_orders"] / channel_table["sessions"] * 100
channel_table.to_csv(FIGS / "channels_2022.csv")
print("\nChannel funnel 2022:")
print(channel_table.round(2))

conv_uniformity = channel_table["conv_pct"].std() / channel_table["conv_pct"].mean()
record("conv_uniformity", r"\ConvUniformity", f"{conv_uniformity:.2f}")

# Returns
ret_full = returns.merge(products[["product_id", "category", "segment", "size"]],
                          on="product_id", how="left")
total_returned_qty = ret_full["return_quantity"].sum()
total_sold_qty = order_items["quantity"].sum()
overall_return_rate = total_returned_qty / total_sold_qty * 100
record("overall_return_rate", r"\OverallReturnRate", f"{overall_return_rate:.1f}\\%")

reason_share = (ret_full["return_reason"].value_counts(normalize=True) * 100).round(1)
top_reason       = reason_share.idxmax()
top_reason_share = reason_share.iloc[0]
record("top_return_reason", r"\TopReturnReason", top_reason.replace("_", "\\_"))
record("top_reason_share",  r"\TopReasonShare",  f"{top_reason_share:.0f}\\%")

# Refund as share of revenue
total_refund = returns["refund_amount"].sum()
total_revenue = sales["Revenue"].sum()
refund_share_rev = total_refund / total_revenue * 100
record("refund_share_rev", r"\RefundShareRev", f"{refund_share_rev:.1f}\\%")

# Inventory health
inv_with_prod = inventory.merge(products[["product_id", "price"]], on="product_id", how="left")
stockout_rate  = inv_with_prod["stockout_flag"].mean() * 100
overstock_rate = inv_with_prod["overstock_flag"].mean() * 100
record("stockout_rate",  r"\StockoutRate",  f"{stockout_rate:.1f}\\%")
record("overstock_rate", r"\OverstockRate", f"{overstock_rate:.1f}\\%")

inv_with_prod["units_per_day"] = inv_with_prod["units_sold"] / 30.0
inv_with_prod["lost_revenue"] = (inv_with_prod["stockout_days"]
                                 * inv_with_prod["units_per_day"]
                                 * inv_with_prod["price"])
years_in_inv = inv_with_prod["snapshot_date"].dt.year.nunique()
stockout_loss_bn = inv_with_prod["lost_revenue"].sum() / 1e9 / max(years_in_inv, 1)
record("stockout_loss_bn", r"\StockoutLossEst", f"{stockout_loss_bn:.1f}")

# Review-driven repeat
first_orders = (orders.sort_values("order_date")
                       .groupby("customer_id").head(1)
                       [["customer_id", "order_id", "order_date"]]
                       .rename(columns={"order_date": "first_order"}))
first_reviews = reviews.merge(first_orders, on=["customer_id", "order_id"], how="inner")
first_reviews["rating_bin"] = np.where(first_reviews["rating"] >= 4, "4-5 stars", "1-3 stars")
fr2 = first_reviews.merge(second_order, on="customer_id", how="left")
fr2["repeat_90d"] = ((fr2["second_order"] - fr2["first_order"])
                     .dt.days <= 90).astype(int)
repeat_by_rating = fr2.groupby("rating_bin")["repeat_90d"].mean() * 100
hi = repeat_by_rating.get("4-5 stars", np.nan)
lo = repeat_by_rating.get("1-3 stars", np.nan)
review_repeat_lift = hi / lo if (lo and lo > 0) else np.nan
record("repeat_hi_rating", r"\RepeatHi",   f"{hi:.1f}\\%")
record("repeat_lo_rating", r"\RepeatLo",   f"{lo:.1f}\\%")
record("review_lift",      r"\ReviewLift", f"{review_repeat_lift:.2f}\\times")

# Review solicitation rate
delivered_orders = (orders[orders["order_status"] == "delivered"]
                    [["order_id"]].drop_duplicates())
reviewed_delivered = reviews[["order_id"]].drop_duplicates() \
                            .merge(delivered_orders, on="order_id", how="inner")
review_rate = len(reviewed_delivered) / max(len(delivered_orders), 1) * 100
record("review_rate", r"\ReviewRate", f"{review_rate:.0f}\\%")

# --- Figure 4 ------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6))

ax = axes[0]
ct = channel_table.dropna().sort_values("conv_pct", ascending=False)
sources = ct.index.tolist()
ax2 = ax.twinx()
ax.bar(range(len(sources)),  ct["sessions"].values / 1e6,
       color="#3b6ea5", alpha=0.6, label="Sessions (M)")
ax2.plot(range(len(sources)), ct["conv_pct"].values,
         "o-", color="#c04a3a", label="Conv. (%)")
ax.set_xticks(range(len(sources)))
ax.set_xticklabels(sources, rotation=30, ha="right", fontsize=7)
ax.set_ylabel("Sessions (M)", color="#3b6ea5")
ax2.set_ylabel("Conversion (%)", color="#c04a3a")
ax.set_title("(a) Channel funnel 2022 - uniform conversion")
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
top_reasons = reason_share.head(5)
bars = ax.barh(top_reasons.index[::-1], top_reasons.values[::-1], color="#c04a3a")
for b, v in zip(bars, top_reasons.values[::-1]):
    ax.text(v + 0.5, b.get_y() + b.get_height()/2, f"{v:.0f}\\%",
            va="center", fontsize=8)
ax.set_xlabel("Share of returns (%)")
ax.set_title("(b) Return reasons - wrong\\_size dominates")
ax.grid(alpha=0.3, axis="x")

ax = axes[2]
bins = ["1-3 stars", "4-5 stars"]
vals = [lo, hi]
bars = ax.bar(bins, vals, color=["#bbbbbb", "#3b6ea5"])
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, v + 0.4, f"{v:.1f}\\%", ha="center")
ax.set_title(f"(c) 90d repurchase: {review_repeat_lift:.1f}$\\times$ lift after 4-5 star")
ax.set_ylabel("Repeat rate (%)")
ax.grid(alpha=0.3, axis="y")

fig.tight_layout()
fig.savefig(FIGS / "fig_diagnostics.pdf", bbox_inches="tight")
plt.close(fig)
print("  saved fig_diagnostics.pdf")


# =================================================================== #
# Report Section 6: SHAP plot - read from output/ if it exists
# =================================================================== #
print("\n=== Section 6: SHAP figure ===")
shap_csv = ROOT / "output" / "b1b_shap_revenue.csv"
fig, ax = plt.subplots(figsize=(8.5, 5.2))
if shap_csv.exists():
    shap_df = pd.read_csv(shap_csv).head(20).iloc[::-1]
    def _colour(name):
        if any(k in name for k in ["tet", "newyear", "valentine", "labor", "natl",
                                    "sale_", "christmas", "black_friday", "is_weekend",
                                    "is_month", "is_quarter", "dow", "month", "doy",
                                    "woy", "year", "quarter", "days_to", "days_since"]):
            return "#3b6ea5"
        if name.startswith(("max_promo", "mean_promo", "n_active", "n_stackable")):
            return "#c0a04a"
        if name.endswith("_prof"):
            return "#4aa05a"
        if "lag" in name or "roll365" in name or "trend" in name:
            return "#888888"
        return "#aaaaaa"
    colors = [_colour(n) for n in shap_df["feature"]]
    ax.barh(shap_df["feature"], shap_df["shap_mean_abs"], color=colors)
    ax.set_xlabel("Mean $|$SHAP$|$ on normalised target")
    ax.set_title("Top 20 features, Revenue model")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in
               ["#3b6ea5", "#c0a04a", "#4aa05a", "#888888"]]
    ax.legend(handles, ["calendar / event", "promotion",
                         "operational profile", "long-lag sales"],
              loc="lower right", fontsize=8)
else:
    ax.text(0.5, 0.5,
            "Run main.py first to populate\noutput/b1b_shap_revenue.csv",
            ha="center", va="center", transform=ax.transAxes)
    ax.set_axis_off()
fig.tight_layout()
fig.savefig(FIGS / "fig_shap_revenue.pdf", bbox_inches="tight")
plt.close(fig)
print("  saved fig_shap_revenue.pdf")


# =================================================================== #
# Final dump
# =================================================================== #
print("\n=== Writing values.tex and eda_summary.txt ===")
with open(FIGS / "values.tex", "w") as f:
    f.write("% Auto-generated by eda/eda_notebook.py.\n")
    f.write("% Paste these lines into the preamble of report/main.tex,\n")
    f.write("% replacing the placeholder \\newcommand definitions.\n")
    for key, (cmd, val) in REPORT.items():
        f.write(f"\\renewcommand{{{cmd}}}{{{val}}}\n")

with open(FIGS / "eda_summary.txt", "w") as f:
    f.write("EDA summary - every report-cited number\n")
    f.write("=" * 60 + "\n")
    f.write("\n".join(SUMMARY_LINES) + "\n")

print(f"\nDone. {len(REPORT)} values recorded.")
print(f"  figures -> {FIGS}/")
print(f"  values  -> {FIGS}/values.tex")
print(f"  summary -> {FIGS}/eda_summary.txt")
