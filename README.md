# Week 3: Exploratory Data Analysis and Visualization - Hospitality Data Science

## Project Overview
This project performs **Exploratory Data Analysis (EDA)** and **Data Visualization** on a simulated dataset of **1,000 hospitality bookings** for the year 2024. Using Python (`pandas`, `numpy`, `matplotlib`, and `seaborn`), the script (`week3_eda_hospitality.py`) generates realistic hotel booking records, computes descriptive statistics, detects pricing anomalies using the Interquartile Range (IQR) method, and produces three key analytical visualizations.

---

## Dataset Attributes
The simulated dataset (`n = 1,000` bookings) includes the following features:

| Column | Type | Description |
| :--- | :--- | :--- |
| `booking_id` | String | Unique booking identifier (`BK1000` – `BK1999`) |
| `booking_date` | Datetime | Date of the booking across 2024 |
| `month` | Integer | Numeric month of booking (`1` – `12`) |
| `month_name` | String | Abbreviated month name (`Jan` – `Dec`) |
| `lead_time_days` | Integer | Days between booking date and check-in (`0` – `365`) |
| `nights_stayed` | Integer | Length of stay in nights (`1` – `7`) |
| `guests` | Integer | Number of guests per booking (`1` – `4`) |
| `room_type` | Categorical | Room category (`Standard`, `Deluxe`, `Suite`, `Executive`) |
| `booking_channel` | Categorical | Source channel (`Direct`, `OTA`, `Corporate`, `Travel Agent`) |
| `adr` | Float | Average Daily Rate in USD (`$`) |
| `total_revenue` | Float | Total booking revenue (`adr * nights_stayed`) |
| `is_canceled` | Binary | Cancellation indicator (`0` = Not Canceled, `1` = Canceled) |

---

## Key Statistical Findings
- **Descriptive Statistics:** The script summarizes central tendency (mean, median), dispersion (standard deviation, min, max, quartiles) across numerical features (`adr`, `lead_time_days`, `nights_stayed`, `guests`, `total_revenue`), overall cancellation rate, and room type distribution.
- **IQR Outlier Detection:** Using `Q1 - 1.5 * IQR` and `Q3 + 1.5 * IQR` on `adr`, the analysis identifies high-rate luxury/peak-season outliers (~1.5%–3% of bookings) for separate revenue review.
- **Seasonality & Lead Time Trends:** Average Daily Rate peaks during summer (`Jun`–`Aug`) and holiday (`Dec`) months, while longer lead times show a slight negative correlation with ADR and a positive correlation with cancellation probability.

---

## Visualization Descriptions
Running the script generates and displays three figures (saved as PNGs):
1. **`viz1_adr_distribution.png` — ADR Distribution (Histogram & Boxplot):** Side-by-side histogram with KDE curve and horizontal boxplot to inspect skewness, central tendency, and IQR outliers in Average Daily Rate.
2. **`viz2_monthly_seasonality.png` — Monthly Seasonality Time-Series Plot:** Dual-axis line chart tracking monthly Average ADR (`$`) alongside total booking volume across all 12 months.
3. **`viz3_leadtime_correlation.png` — Lead Time vs. ADR Scatter Plot & Correlation Heatmap:** Scatter plot with regression trendline segmented by `room_type`, paired with a full numerical feature correlation heatmap.

---

## How to Run

### 1. Clone the Repository
```bash
git clone https://github.com/anand382-coder/week3-eda-hospitality-visualization.git
cd week3-eda-hospitality-visualization
```

### 2. Install Required Libraries
```bash
pip install pandas numpy matplotlib seaborn
```

### 3. Run the Analysis Script
```bash
python week3_eda_hospitality.py
```

This will print the descriptive statistics and IQR outlier report to the console, display the 3 visualizations, and save them as `.png` files in the working directory.
