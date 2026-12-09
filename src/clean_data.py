
import pandas as pd
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("       OLIST E-COMMERCE DATA CLEANING & PREPROCESSING")
print("=" * 65)


def clean_standard_dataset(filename):
    """Clean a standard Olist CSV dataset."""

    input_path = RAW_DIR / filename

    if not input_path.exists():
        print(f"File not found: {filename}")
        return

    df = pd.read_csv(input_path)

    original_rows = len(df)

    # Remove exact duplicate rows
    df = df.drop_duplicates()

    # Standardize text columns
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].str.strip()

    # Convert known date columns
    date_columns = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
        "shipping_limit_date",
        "review_creation_date",
        "review_answer_timestamp"
    ]

    for col in date_columns:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # Convert known numeric columns
    numeric_columns = [
        "payment_sequential",
        "payment_installments",
        "payment_value",
        "review_score",
        "price",
        "freight_value",
        "product_name_lenght",
        "product_description_lenght",
        "product_photos_qty",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm"
    ]

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Save cleaned dataset separately
    output_name = filename.replace(".csv", "_cleaned.csv")
    output_path = PROCESSED_DIR / output_name

    df.to_csv(output_path, index=False)

    print(f"\nDataset: {filename}")
    print(f"Original rows : {original_rows:,}")
    print(f"Cleaned rows  : {len(df):,}")
    print(f"Duplicates removed: {original_rows - len(df):,}")
    print(f"Missing values: {df.isnull().sum().sum():,}")
    print(f"Saved: {output_name}")


def clean_geolocation():
    """Process large geolocation data using chunks."""

    filename = "olist_geolocation_dataset.csv"
    input_path = RAW_DIR / filename

    if not input_path.exists():
        print(f"File not found: {filename}")
        return

    output_path = PROCESSED_DIR / "olist_geolocation_cleaned.csv"

    if output_path.exists():
        output_path.unlink()

    chunksize = 100000
    first_chunk = True

    total_rows = 0
    valid_rows = 0

    for chunk in pd.read_csv(input_path, chunksize=chunksize):

        total_rows += len(chunk)

        # Remove duplicate records within each chunk
        chunk = chunk.drop_duplicates()

        # Remove invalid coordinates
        chunk["geolocation_lat"] = pd.to_numeric(
            chunk["geolocation_lat"], errors="coerce"
        )
        chunk["geolocation_lng"] = pd.to_numeric(
            chunk["geolocation_lng"], errors="coerce"
        )

        chunk = chunk.dropna(
            subset=["geolocation_lat", "geolocation_lng"]
        )

        chunk = chunk[
            chunk["geolocation_lat"].between(-90, 90)
            & chunk["geolocation_lng"].between(-180, 180)
        ]

        for col in ["geolocation_city", "geolocation_state"]:
            chunk[col] = chunk[col].str.strip()

        valid_rows += len(chunk)

        chunk.to_csv(
            output_path,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        first_chunk = False

    print("\nDataset: olist_geolocation_dataset.csv")
    print(f"Original rows: {total_rows:,}")
    print(f"Valid rows processed: {valid_rows:,}")
    print(f"Invalid rows removed: {total_rows - valid_rows:,}")
    print(f"Saved: {output_path.name}")


# Standard datasets
datasets = [
    "olist_customers_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv"
]

for dataset in datasets:
    clean_standard_dataset(dataset)

# Large dataset: chunk-based processing
clean_geolocation()

print("\n" + "=" * 65)
print("DATA CLEANING COMPLETED")
print(f"Processed files saved in: {PROCESSED_DIR}")
print("=" * 65)
