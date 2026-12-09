
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports" / "eda"
CHART_DIR = BASE_DIR / "visualizations"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")

print("=" * 70)
print("          OLIST E-COMMERCE BUSINESS INTELLIGENCE")
print("              EXPLORATORY DATA ANALYSIS")
print("=" * 70)


# ============================================================
# LOAD CLEANED DATASETS
# ============================================================

def load_dataset(name):
    path = DATA_DIR / f"{name}_cleaned.csv"

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    return pd.read_csv(path)


customers = load_dataset("olist_customers_dataset")
orders = load_dataset("olist_orders_dataset")
items = load_dataset("olist_order_items_dataset")
payments = load_dataset("olist_order_payments_dataset")
reviews = load_dataset("olist_order_reviews_dataset")
products = load_dataset("olist_products_dataset")
sellers = load_dataset("olist_sellers_dataset")
categories = pd.read_csv(
    DATA_DIR / "product_category_name_translation_cleaned.csv"
)

# Convert dates
orders["order_purchase_timestamp"] = pd.to_datetime(
    orders["order_purchase_timestamp"], errors="coerce"
)

orders["order_delivered_customer_date"] = pd.to_datetime(
    orders["order_delivered_customer_date"], errors="coerce"
)

orders["order_estimated_delivery_date"] = pd.to_datetime(
    orders["order_estimated_delivery_date"], errors="coerce"
)

print("\nAll datasets loaded successfully.")


# ============================================================
# PREPARE ANALYSIS DATA
# ============================================================

# Consider delivered orders for realized sales analysis
delivered_orders = orders[
    orders["order_status"] == "delivered"
].copy()

# Connect order items with delivered orders
sales = items.merge(
    delivered_orders[
        ["order_id", "customer_id", "order_purchase_timestamp"]
    ],
    on="order_id",
    how="inner"
)

# Calculate sales metrics
sales["revenue"] = sales["price"]
sales["total_with_freight"] = sales["price"] + sales["freight_value"]

# Add product category
sales = sales.merge(
    products[["product_id", "product_category_name"]],
    on="product_id",
    how="left"
)

# Translate category names into English
sales = sales.merge(
    categories,
    on="product_category_name",
    how="left"
)

sales["category_english"] = (
    sales["product_category_name_english"]
    .fillna(sales["product_category_name"])
    .fillna("Unknown")
)

print(f"Delivered orders: {len(delivered_orders):,}")
print(f"Sales records: {len(sales):,}")


# ============================================================
# 1. SALES ANALYSIS
# ============================================================

total_revenue = sales["revenue"].sum()
total_freight = sales["freight_value"].sum()
total_orders = sales["order_id"].nunique()
total_customers = sales["customer_id"].nunique()
average_order_value = (
    total_revenue / total_orders if total_orders else 0
)

sales_summary = pd.DataFrame({
    "Metric": [
        "Total Revenue",
        "Total Freight",
        "Revenue Including Freight",
        "Delivered Orders",
        "Unique Customers",
        "Average Order Value"
    ],
    "Value": [
        total_revenue,
        total_freight,
        total_revenue + total_freight,
        total_orders,
        total_customers,
        average_order_value
    ]
})

sales_summary.to_csv(
    REPORT_DIR / "sales_analysis.csv", index=False
)

print("\n1. SALES ANALYSIS")
print(sales_summary.to_string(index=False))


# ============================================================
# 2. MONTHLY SALES TREND
# ============================================================

sales["month"] = (
    sales["order_purchase_timestamp"].dt.to_period("M").astype(str)
)

monthly_sales = (
    sales.groupby("month")
    .agg(
        revenue=("revenue", "sum"),
        orders=("order_id", "nunique"),
        items_sold=("order_item_id", "count")
    )
    .reset_index()
)

monthly_sales.to_csv(
    REPORT_DIR / "monthly_sales.csv", index=False
)

plt.figure(figsize=(12, 6))
sns.lineplot(
    data=monthly_sales,
    x="month",
    y="revenue",
    marker="o"
)
plt.title("Monthly Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(CHART_DIR / "monthly_sales_trend.png", dpi=300)
plt.close()

print("\n2. MONTHLY SALES ANALYSIS")
print(monthly_sales.tail(10).to_string(index=False))


# ============================================================
# 3. PRODUCT CATEGORY ANALYSIS
# ============================================================

category_analysis = (
    sales.groupby("category_english")
    .agg(
        revenue=("revenue", "sum"),
        items_sold=("order_item_id", "count"),
        unique_orders=("order_id", "nunique")
    )
    .reset_index()
    .sort_values("revenue", ascending=False)
)

category_analysis.to_csv(
    REPORT_DIR / "category_analysis.csv", index=False
)

top_categories = category_analysis.head(10)

plt.figure(figsize=(12, 7))
sns.barplot(
    data=top_categories,
    x="revenue",
    y="category_english"
)
plt.title("Top 10 Product Categories by Revenue")
plt.xlabel("Revenue")
plt.ylabel("Product Category")
plt.tight_layout()
plt.savefig(CHART_DIR / "top_categories.png", dpi=300)
plt.close()

print("\n3. TOP 10 PRODUCT CATEGORIES")
print(top_categories.to_string(index=False))


# ============================================================
# 4. CUSTOMER ANALYSIS
# ============================================================

customer_analysis = (
    customers.groupby("customer_state")
    .agg(
        customers=("customer_unique_id", "nunique")
    )
    .reset_index()
    .sort_values("customers", ascending=False)
)

customer_analysis.to_csv(
    REPORT_DIR / "customer_analysis.csv", index=False
)

plt.figure(figsize=(12, 6))
sns.barplot(
    data=customer_analysis.head(10),
    x="customer_state",
    y="customers"
)
plt.title("Top 10 States by Customer Count")
plt.xlabel("State")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(CHART_DIR / "customer_distribution.png", dpi=300)
plt.close()

print("\n4. TOP 10 CUSTOMER STATES")
print(customer_analysis.head(10).to_string(index=False))


# ============================================================
# 5. PAYMENT METHOD ANALYSIS
# ============================================================

payment_analysis = (
    payments.groupby("payment_type")
    .agg(
        transactions=("order_id", "count"),
        payment_value=("payment_value", "sum")
    )
    .reset_index()
    .sort_values("payment_value", ascending=False)
)

payment_analysis.to_csv(
    REPORT_DIR / "payment_analysis.csv", index=False
)

plt.figure(figsize=(9, 6))
sns.barplot(
    data=payment_analysis,
    x="payment_type",
    y="payment_value"
)
plt.title("Revenue by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Payment Value")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(CHART_DIR / "payment_methods.png", dpi=300)
plt.close()

print("\n5. PAYMENT METHOD ANALYSIS")
print(payment_analysis.to_string(index=False))


# ============================================================
# 6. CUSTOMER REVIEW ANALYSIS
# ============================================================

review_analysis = (
    reviews.groupby("review_score")
    .size()
    .reset_index(name="review_count")
    .sort_values("review_score")
)

review_analysis.to_csv(
    REPORT_DIR / "review_analysis.csv", index=False
)

plt.figure(figsize=(9, 6))
sns.barplot(
    data=review_analysis,
    x="review_score",
    y="review_count"
)
plt.title("Customer Review Score Distribution")
plt.xlabel("Review Score")
plt.ylabel("Number of Reviews")
plt.tight_layout()
plt.savefig(CHART_DIR / "review_distribution.png", dpi=300)
plt.close()

average_review = reviews["review_score"].mean()

print("\n6. CUSTOMER REVIEW ANALYSIS")
print(review_analysis.to_string(index=False))
print(f"Average Review Score: {average_review:.2f}/5")


# ============================================================
# 7. DELIVERY PERFORMANCE ANALYSIS
# ============================================================

delivery = delivered_orders.copy()

delivery["delivery_days"] = (
    delivery["order_delivered_customer_date"]
    - delivery["order_purchase_timestamp"]
).dt.total_seconds() / 86400

delivery["estimated_delivery_days"] = (
    delivery["order_estimated_delivery_date"]
    - delivery["order_purchase_timestamp"]
).dt.total_seconds() / 86400

delivery["delivery_delay_days"] = (
    delivery["order_delivered_customer_date"]
    - delivery["order_estimated_delivery_date"]
).dt.total_seconds() / 86400

delivery = delivery.dropna(
    subset=["delivery_days", "delivery_delay_days"]
)

delivery_analysis = pd.DataFrame({
    "Metric": [
        "Average Delivery Days",
        "Fastest Delivery Days",
        "Slowest Delivery Days",
        "Orders Delivered Late",
        "Late Delivery Percentage"
    ],
    "Value": [
        delivery["delivery_days"].mean(),
        delivery["delivery_days"].min(),
        delivery["delivery_days"].max(),
        (delivery["delivery_delay_days"] > 0).sum(),
        (delivery["delivery_delay_days"] > 0).mean() * 100
    ]
})

delivery_analysis.to_csv(
    REPORT_DIR / "delivery_analysis.csv", index=False
)

plt.figure(figsize=(10, 6))
sns.histplot(
    data=delivery,
    x="delivery_days",
    bins=30,
    kde=True
)
plt.title("Distribution of Delivery Time")
plt.xlabel("Delivery Days")
plt.ylabel("Number of Orders")
plt.tight_layout()
plt.savefig(CHART_DIR / "delivery_distribution.png", dpi=300)
plt.close()

print("\n7. DELIVERY PERFORMANCE")
print(delivery_analysis.to_string(index=False))


# ============================================================
# 8. SELLER PERFORMANCE ANALYSIS
# ============================================================

seller_analysis = (
    sales.groupby("seller_id")
    .agg(
        revenue=("revenue", "sum"),
        items_sold=("order_item_id", "count"),
        orders=("order_id", "nunique")
    )
    .reset_index()
    .sort_values("revenue", ascending=False)
)

seller_analysis.to_csv(
    REPORT_DIR / "seller_analysis.csv", index=False
)

print("\n8. TOP 10 SELLERS")
print(seller_analysis.head(10).to_string(index=False))


# ============================================================
# 9. EXPORT OVERALL BUSINESS KPI SUMMARY
# ============================================================

kpi_summary = pd.DataFrame({
    "KPI": [
        "Total Revenue",
        "Total Freight",
        "Delivered Orders",
        "Unique Customers",
        "Average Order Value",
        "Average Review Score",
        "Average Delivery Days",
        "Late Delivery Percentage"
    ],
    "Value": [
        total_revenue,
        total_freight,
        total_orders,
        total_customers,
        average_order_value,
        average_review,
        delivery["delivery_days"].mean(),
        (delivery["delivery_delay_days"] > 0).mean() * 100
    ]
})

kpi_summary.to_csv(
    REPORT_DIR / "business_kpi_summary.csv", index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("             EDA ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 70)

print(f"Total Revenue       : {total_revenue:,.2f}")
print(f"Delivered Orders    : {total_orders:,}")
print(f"Unique Customers    : {total_customers:,}")
print(f"Average Order Value : {average_order_value:,.2f}")
print(f"Average Review      : {average_review:.2f}/5")

print(f"\nReports saved in: {REPORT_DIR}")
print(f"Charts saved in : {CHART_DIR}")

print("\nAll EDA tasks completed.")
