"""
Week 3: Exploratory Data Analysis and Visualization - Hospitality Data Science
Generates 1,000 simulated hospitality bookings, computes descriptive statistics,
performs IQR outlier detection, and creates 3 key visualizations.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set random seed for reproducibility
np.random.seed(42)
sns.set_theme(style="whitegrid", palette="muted")


def generate_hospitality_data(n_bookings: int = 1000) -> pd.DataFrame:
    """Simulate 1,000 hospitality booking records with realistic seasonality."""
    dates = pd.date_range(start="2024-01-01", end="2024-12-31", periods=n_bookings)
    booking_dates = np.random.choice(dates, size=n_bookings, replace=True)
    booking_dates = pd.to_datetime(booking_dates).sort_values()

    months = booking_dates.month
    seasonal_factor = np.where(
        np.isin(months, [6, 7, 8, 12]), 1.30,
        np.where(np.isin(months, [3, 4, 5, 9, 10]), 1.05, 0.85)
    )

    lead_time = np.random.exponential(scale=45, size=n_bookings).astype(int)
    lead_time = np.clip(lead_time, 0, 365)

    nights_stayed = np.random.choice([1, 2, 3, 4, 5, 7], size=n_bookings, p=[0.25, 0.30, 0.20, 0.12, 0.08, 0.05])
    guests = np.random.choice([1, 2, 3, 4], size=n_bookings, p=[0.25, 0.50, 0.15, 0.10])
    room_types = np.random.choice(["Standard", "Deluxe", "Suite", "Executive"], size=n_bookings, p=[0.45, 0.30, 0.15, 0.10])
    channels = np.random.choice(["Direct", "OTA", "Corporate", "Travel Agent"], size=n_bookings, p=[0.30, 0.45, 0.15, 0.10])

    room_base = {"Standard": 110, "Deluxe": 160, "Suite": 240, "Executive": 200}
    base_adr = np.array([room_base[r] for r in room_types])

    adr = base_adr * seasonal_factor - 0.08 * lead_time + np.random.normal(0, 18, size=n_bookings)
    adr = np.clip(adr, 50, None)

    outlier_idx = np.random.choice(n_bookings, size=15, replace=False)
    adr[outlier_idx] *= np.random.uniform(1.8, 2.5, size=15)

    total_revenue = np.round(adr * nights_stayed, 2)
    is_canceled = np.random.binomial(1, p=np.clip(0.10 + 0.0008 * lead_time, 0.05, 0.50))

    df = pd.DataFrame({
        "booking_id": [f"BK{1000 + i}" for i in range(n_bookings)],
        "booking_date": booking_dates,
        "month": months,
        "month_name": booking_dates.strftime("%b"),
        "lead_time_days": lead_time,
        "nights_stayed": nights_stayed,
        "guests": guests,
        "room_type": room_types,
        "booking_channel": channels,
        "adr": np.round(adr, 2),
        "total_revenue": total_revenue,
        "is_canceled": is_canceled,
    })
    return df


def print_descriptive_statistics(df: pd.DataFrame) -> None:
    """Print summary and descriptive statistics for numerical and categorical features."""
    print("=" * 60)
    print("DESCRIPTIVE STATISTICS (NUMERICAL FEATURES)")
    print("=" * 60)
    num_cols = ["adr", "lead_time_days", "nights_stayed", "guests", "total_revenue"]
    print(df[num_cols].describe().round(2))
    print("\nCancellation Rate:", f"{df['is_canceled'].mean() * 100:.2f}%")
    print("\nRoom Type Distribution:")
    print(df["room_type"].value_counts())


def detect_outliers_iqr(df: pd.DataFrame, column: str = "adr") -> pd.DataFrame:
    """Detect outliers in a specified column using the IQR method."""
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    print("\n" + "=" * 60)
    print(f"IQR OUTLIER DETECTION FOR '{column.upper()}'")
    print("=" * 60)
    print(f"Q1: {q1:.2f} | Q3: {q3:.2f} | IQR: {iqr:.2f}")
    print(f"Lower Bound: {lower_bound:.2f} | Upper Bound: {upper_bound:.2f}")
    print(f"Total Outliers Detected: {len(outliers)} ({len(outliers) / len(df) * 100:.2f}%)")
    return outliers


def plot_adr_distribution(df: pd.DataFrame) -> None:
    """Visualization 1: ADR Distribution Histogram & Boxplot."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.histplot(df["adr"], bins=35, kde=True, color="steelblue", ax=axes[0])
    axes[0].set_title("ADR Distribution (Histogram & KDE)")
    axes[0].set_xlabel("Average Daily Rate (ADR)")
    axes[0].set_ylabel("Frequency")

    sns.boxplot(x=df["adr"], color="lightcoral", ax=axes[1])
    axes[1].set_title("ADR Boxplot (Outlier Inspection)")
    axes[1].set_xlabel("Average Daily Rate (ADR)")

    plt.tight_layout()
    plt.savefig("viz1_adr_distribution.png", dpi=150)
    plt.show()


def plot_monthly_seasonality(df: pd.DataFrame) -> None:
    """Visualization 2: Monthly Seasonality Time-Series Plot."""
    monthly = df.groupby("month").agg(
        avg_adr=("adr", "mean"),
        booking_count=("booking_id", "count")
    ).reset_index()

    fig, ax1 = plt.subplots(figsize=(12, 5))
    sns.lineplot(data=monthly, x="month", y="avg_adr", marker="o", color="navy", label="Avg ADR ($)", ax=ax1)
    ax1.set_title("Monthly Seasonality: Average ADR & Booking Volume (2024)")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Average Daily Rate ($)", color="navy")
    ax1.set_xticks(range(1, 13))

    ax2 = ax1.twinx()
    sns.lineplot(data=monthly, x="month", y="booking_count", marker="s", linestyle="--", color="darkorange", label="Bookings", ax=ax2)
    ax2.set_ylabel("Number of Bookings", color="darkorange")

    plt.tight_layout()
    plt.savefig("viz2_monthly_seasonality.png", dpi=150)
    plt.show()


def plot_leadtime_and_correlation(df: pd.DataFrame) -> None:
    """Visualization 3: Lead Time vs ADR Scatter Plot + Correlation Heatmap."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    sns.scatterplot(data=df, x="lead_time_days", y="adr", hue="room_type", alpha=0.65, ax=axes[0])
    sns.regplot(data=df, x="lead_time_days", y="adr", scatter=False, color="black", ax=axes[0])
    axes[0].set_title("Lead Time vs. ADR by Room Type")
    axes[0].set_xlabel("Lead Time (Days)")
    axes[0].set_ylabel("Average Daily Rate (ADR)")

    corr_cols = ["adr", "lead_time_days", "nights_stayed", "guests", "total_revenue", "is_canceled"]
    corr_matrix = df[corr_cols].corr()
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[1])
    axes[1].set_title("Feature Correlation Heatmap")

    plt.tight_layout()
    plt.savefig("viz3_leadtime_correlation.png", dpi=150)
    plt.show()


def main() -> None:
    df = generate_hospitality_data(n_bookings=1000)
    print(f"Generated {len(df)} simulated hospitality bookings.\n")
    print_descriptive_statistics(df)
    detect_outliers_iqr(df, column="adr")
    plot_adr_distribution(df)
    plot_monthly_seasonality(df)
    plot_leadtime_and_correlation(df)


if __name__ == "__main__":
    main()
