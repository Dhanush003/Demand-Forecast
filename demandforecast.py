"""Upload sales data, get a festival-aware demand forecast.

Install: pip install streamlit pandas numpy lightgbm openpyxl
Run:     streamlit run app.py
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
import streamlit as st

# Dates vary a little by state. Edit for your region and add new years.
FESTIVALS = {
    "pongal": "2022-01-14 2023-01-15 2024-01-15 2025-01-14 2026-01-14 2027-01-15",
    "holi": "2022-03-18 2023-03-08 2024-03-25 2025-03-14 2026-03-04 2027-03-22",
    "eid": "2022-05-03 2023-04-22 2024-04-11 2025-03-31 2026-03-21 2027-03-10",
    "ganesh": "2022-08-31 2023-09-19 2024-09-07 2025-08-27 2026-09-14 2027-09-04",
    "dussehra": "2022-10-05 2023-10-24 2024-10-12 2025-10-02 2026-10-20 2027-10-09",
    "diwali": "2022-10-24 2023-11-12 2024-10-31 2025-10-20 2026-11-08 2027-10-29",
    "republic": " ".join(f"{y}-01-26" for y in range(2022, 2028)),
    "independence": " ".join(f"{y}-08-15" for y in range(2022, 2028)),
    "christmas": " ".join(f"{y}-12-25" for y in range(2022, 2028)),
}
NONE = "(none)"


def read_file(file):
    if file.name.lower().endswith(".xlsx"):
        return pd.read_excel(file)
    return pd.read_csv(file)


def parse_dates(col):
    if pd.api.types.is_datetime64_any_dtype(col):
        return col.dt.normalize()
    text = col.astype(str).str.strip()
    iso = text.str.match(r"\d{4}-").mean() > 0.9
    # Non-ISO dates are read the Indian way: day first.
    return pd.to_datetime(text, errors="coerce", dayfirst=not iso,
                          format="mixed").dt.normalize()


def prepare(raw, date_col, sales_col, group_cols):
    df = pd.DataFrame({
        "date": parse_dates(raw[date_col]),
        "sales": pd.to_numeric(raw[sales_col], errors="coerce"),
    })
    if group_cols:
        df["series"] = raw[group_cols].astype(str).agg(" | ".join, axis=1)
    else:
        df["series"] = "All sales"

    bad = df.date.isna() | df.sales.isna()
    df = df[~bad].copy()
    df["sales"] = df.sales.clip(lower=0)
    daily = df.groupby(["series", "date"]).sales.sum()

    # Fill missing days with zero, from each product's first sale onwards.
    end = df.date.max()
    parts = []
    for name, s in daily.groupby(level="series"):
        s = s.droplevel("series")
        s = s.reindex(pd.date_range(s.index.min(), end), fill_value=0)
        parts.append(pd.DataFrame({"series": name, "date": s.index, "sales": s.values}))
    return pd.concat(parts, ignore_index=True), int(bad.sum())


def add_features(df, horizon):
    df = df.sort_values(["series", "date"]).reset_index(drop=True)
    g = df.groupby("series").sales
    # All lags are >= horizon, so the model never sees the future.
    for lag in (horizon, horizon + 7, horizon + 14, 364):
        df[f"lag_{lag}"] = g.shift(lag)
    for w in (7, 28):
        df[f"roll_{w}"] = g.transform(
            lambda s: s.shift(horizon).rolling(w, min_periods=1).mean())
    df["dow"] = df.date.dt.dayofweek
    df["day"] = df.date.dt.day
    df["month"] = df.date.dt.month
    df["dayofyear"] = df.date.dt.dayofyear

    d = df.date.values.astype("datetime64[D]")
    for name, dates in FESTIVALS.items():
        f = np.array(dates.split(), dtype="datetime64[D]")
        diff = (f[None, :] - d[:, None]).astype(int)
        nearest = diff[np.arange(len(d)), np.abs(diff).argmin(axis=1)]
        df[f"to_{name}"] = np.clip(nearest, -30, 30)

    df["series_id"] = df.series.astype("category")
    return df


def fit_predict(train, test):
    features = [c for c in train.columns if c not in ("series", "date", "sales")]
    if train.sales.sum() == 0:
        return np.zeros(len(test))
    model = lgb.LGBMRegressor(
        objective="tweedie", n_estimators=500, learning_rate=0.03,
        min_child_samples=10, colsample_bytree=0.8, random_state=42, verbose=-1)
    model.fit(train[features], train.sales)
    return model.predict(test[features])


@st.cache_data(show_spinner="Training the model...")
def forecast(data, horizon):
    last = data.date.max()
    future = pd.DataFrame({"series": data.series.unique()}).merge(
        pd.DataFrame({"date": pd.date_range(last + pd.Timedelta(days=1), periods=horizon)}),
        how="cross")
    df = add_features(pd.concat([data, future], ignore_index=True), horizon)
    known = df[df.date <= last]

    # Test: hide the latest `horizon` days and see how close the model gets.
    cut = last - pd.Timedelta(days=horizon)
    test = known[known.date > cut]
    pred = fit_predict(known[known.date <= cut], test)
    total = test.sales.sum()
    score = None
    if total > 0:
        score = (np.abs(test.sales - pred).sum() / total * 100,
                 np.abs(test.sales - test[f"lag_{horizon}"].fillna(0)).sum() / total * 100)

    out = df[df.date > last]
    result = out[["date", "series"]].copy()
    result["forecast"] = fit_predict(known, out).round(1)
    return result, score


def main():
    st.set_page_config(page_title="Demand Forecaster", layout="wide")
    st.title("Festival-aware demand forecaster")
    file = st.file_uploader("Upload sales data (CSV or Excel)", type=["csv", "xlsx"])
    sample = "date,product,quantity\n01-01-2025,Rice 5kg,42\n02-01-2025,Rice 5kg,38\n"
    st.download_button("Download a sample format", sample, "sample.csv")
    if file is None:
        st.info("Needs a date column and a sales column. Store or product columns are optional.")
        return

    raw = read_file(file)
    st.dataframe(raw.head())
    cols = list(raw.columns)

    def guess(words):
        return next((i for i, c in enumerate(cols)
                     if any(w in str(c).lower() for w in words)), 0)

    a, b, c = st.columns(3)
    date_col = a.selectbox("Date column", cols, index=guess(["date"]))
    sales_col = b.selectbox("Sales / quantity column", cols,
                            index=guess(["sales", "qty", "quantity", "units", "demand"]))
    options = [x for x in cols if x not in (date_col, sales_col)]
    likely = [x for x in options if any(
        w in str(x).lower() for w in ("product", "item", "sku", "store", "shop"))]
    group_cols = c.multiselect("Forecast separately by (optional)", options, default=likely)
    horizon = st.slider("Days to forecast", 7, 90, 28)

    if date_col == sales_col:
        st.error("Choose different columns for date and sales.")
        return
    data, skipped = prepare(raw, date_col, sales_col, group_cols)
    if skipped:
        st.warning(f"Skipped {skipped} rows with an unreadable date or number.")
    if data.empty:
        st.error("No usable rows. Check the selected columns.")
        return

    first, last = data.date.min(), data.date.max()
    span = (last - first).days + 1
    st.write(f"Data: {first:%d %b %Y} to {last:%d %b %Y}, "
             f"{data.series.nunique()} product series. Check these dates are right.")
    need = max(90, horizon * 3 + 28)
    if span < need:
        st.error(f"This needs at least {need} days of daily data; you have {span}.")
        return
    if span < 730:
        st.warning("With under 2 years of data, festival effects will be unreliable.")
    if last + pd.Timedelta(days=horizon) > pd.Timestamp("2027-12-31"):
        st.warning("The forecast goes past the festival calendar. Add new dates in app.py.")

    if st.button("Forecast", type="primary"):
        st.session_state["run"] = (file.file_id, date_col, sales_col, group_cols, horizon)
    if st.session_state.get("run") != (file.file_id, date_col, sales_col, group_cols, horizon):
        return

    result, score = forecast(data, horizon)
    if score:
        x, y = st.columns(2)
        x.metric("Model error on recent data (WAPE)", f"{score[0]:.1f}%")
        y.metric("Error if you just repeat past sales", f"{score[1]:.1f}%")
        if score[0] >= score[1]:
            st.warning("The model did not beat simply repeating past sales. Treat with caution.")

    name = st.selectbox("Show product", sorted(result.series.unique()))
    past = data[data.series == name].set_index("date").sales.tail(180)
    ahead = result[result.series == name].set_index("date").forecast
    st.line_chart(pd.DataFrame({"actual": past, "forecast": ahead}))
    st.dataframe(result, hide_index=True)
    st.download_button("Download forecast (CSV)", result.to_csv(index=False), "forecast.csv")


if __name__ == "__main__":
    main()