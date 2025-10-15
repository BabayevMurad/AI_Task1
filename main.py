import pandas as pd
import numpy as np
from io import StringIO
from textwrap import dedent

CSV_PATH = "data.csv"

df = pd.read_csv(CSV_PATH)

def safe_numeric(s):
    return pd.to_numeric(s, errors="coerce")

def show(title, obj):
    print("\n" + "="*20 + f" {title} " + "="*20)
    print(obj)

report = []

def add_report(section, text):
    report.append(f"\n{'='*80}\n{section}\n{'='*80}\n{text}")

# ======================= 1) Quick Look =======================
show("1) head(5)", df.head(5))
show("1) tail(5)", df.tail(5))
sample3 = df.sample(3, random_state=42) if len(df) >= 3 else df
show("1) sample(3)", sample3)
add_report("1) Quick Look", "İlk, son və təsadüfi sətirlərə baxışla struktur hiss edildi.")

# ======================= 2) Structure Check =======================
buf = StringIO()
df.info(buf=buf)
info_text = buf.getvalue()
nulls = df.isna().sum()
dtypes = df.dtypes
add_report("2) Structure", f"info():\n{info_text}\n\nNulls per column:\n{nulls}\n\nDtypes:\n{dtypes}")
show("2) Nulls per column", nulls)
show("2) Dtypes", dtypes)

# ======================= 3) Statistical Overview =======================
desc = df.describe(include="all")
show("3) describe()", desc)

def col_stats(name):
    s = safe_numeric(df[name]) if name in df.columns else pd.Series(dtype=float)
    mean = s.mean()
    median = s.median()
    std = s.std()
    return mean, median, std

area_mean, area_median, area_std = col_stats("Area_m2")
price_mean, price_median, price_std = col_stats("Price_AZN")

symmetry = ("Price simmetrikə yaxın görünür."
            if pd.notna(price_median) and abs(price_mean - price_median) < 0.1*price_median
            else "Price asimmetrikdir (mean və median fərqlənir).")
add_report("3) Stats",
           f"Area_m2 -> mean={area_mean:.2f}, median={area_median:.2f}, std={area_std:.2f}\n"
           f"Price_AZN -> mean={price_mean:.2f}, median={price_median:.2f}, std={price_std:.2f}\n"
           f"Yekun: {symmetry}")

# ======================= 4) Type Fix: Price_AZN strings =======================
before_dtype = df["Price_AZN"].dtype if "Price_AZN" in df.columns else None
str_count = df["Price_AZN"].apply(lambda x: isinstance(x, str)).sum() if "Price_AZN" in df.columns else 0
df["Price_AZN"] = safe_numeric(df["Price_AZN"])
after_dtype = df["Price_AZN"].dtype if "Price_AZN" in df.columns else None
add_report("4) Type Fix",
           f"Çevrilmədən əvvəl dtype: {before_dtype}, string sayı: {str_count}\n"
           f"Çevrilmədən sonra dtype: {after_dtype}")

# ======================= 5) Price outliers (rough, top-10) =======================
top10 = df.sort_values("Price_AZN", ascending=False).head(10)
show("5) Top 10 by Price_AZN (desc)", top10)
add_report("5) Rough outliers (sort desc)", "Ən yuxarı 10 qiymət potensial outlier ola bilər.")

# ======================= 6) 'Ən bahalı 3 m²' ideyası =======================
add_report("6) Idea", "ppm = Price_AZN / Area_m2 hesablayıb ən yüksək ppm-lərə baxacağıq (aşağıda #16).")

# ======================= 7) District value_counts =======================
if "District" in df.columns:
    dist_counts = df["District"].value_counts(dropna=False)
    show("7) District value_counts()", dist_counts)
    add_report("7) District balansı", dist_counts.to_string())
else:
    add_report("7) District balansı", "District sütunu tapılmadı.")

# ======================= 8) Rooms distribusiyası =======================
if "Rooms" in df.columns:
    rooms_dist = df["Rooms"].value_counts().sort_index()
    show("8) Rooms distribution", rooms_dist)
    add_report("8) Rooms paylanması", rooms_dist.to_string())
else:
    add_report("8) Rooms paylanması", "Rooms sütunu tapılmadı.")

# ======================= 9) Mean vs Median (Price) =======================
add_report("9) Mean vs Median (Price_AZN)",
           f"mean={price_mean:.2f}, median={price_median:.2f}, fərq={price_mean - price_median:.2f} -> "
           f"{'Outlier təsiri var' if price_mean > price_median else 'Fərq kiçikdir və ya simmetriyaya yaxındır'}.")

# ======================= 10) Mode & Spread =======================
rooms_mode = df["Rooms"].mode(dropna=True).tolist() if "Rooms" in df.columns else []
price_var = df["Price_AZN"].var(skipna=True) if "Price_AZN" in df.columns else np.nan
price_std = df["Price_AZN"].std(skipna=True) if "Price_AZN" in df.columns else np.nan
add_report("10) Mode & Spread",
           f"Rooms mode: {rooms_mode}\nPrice_AZN variance={price_var:.2f}, std={price_std:.2f}")

# ======================= 11) District agg (mean/median/count) =======================
if "District" in df.columns and "Price_AZN" in df.columns:
    dist_agg = df.groupby("District", dropna=False)["Price_AZN"].agg(["mean", "median", "count"]).sort_values("mean", ascending=False)
    show("11) District agg", dist_agg)
    add_report("11) District-level mərkəz ölçüləri", dist_agg.to_string())
else:
    add_report("11) District-level", "Lazımi sütunlar tapılmadı.")

# ======================= 12) Outlier (IQR) =======================
s = df["Price_AZN"].dropna()
Q1, Q3 = np.percentile(s, [25, 75]) if len(s) else (np.nan, np.nan)
IQR = Q3 - Q1 if pd.notna(Q1) and pd.notna(Q3) else np.nan
lower = Q1 - 1.5*IQR if pd.notna(IQR) else np.nan
upper = Q3 + 1.5*IQR if pd.notna(IQR) else np.nan
df["IsOutlier_IQR"] = (df["Price_AZN"] < lower) | (df["Price_AZN"] > upper) if pd.notna(lower) else False
iqr_outliers = df[df["IsOutlier_IQR"]]
show("12) IQR Outliers", iqr_outliers)
add_report("12) IQR",
           f"Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f}, lower={lower:.2f}, upper={upper:.2f}\n"
           f"Outlier sətir sayı: {len(iqr_outliers)}")

# ======================= 13) Outlier (Z-score |z|>3) =======================
m = df["Price_AZN"].mean(skipna=True)
sd = df["Price_AZN"].std(skipna=True)
df["ZScore_Price"] = (df["Price_AZN"] - m) / sd if sd and sd > 0 else np.nan
df["IsOutlier_Z3"] = df["ZScore_Price"].abs() > 3 if sd and sd > 0 else False
z_outliers = df[df["IsOutlier_Z3"]]
show("13) Z-score Outliers", z_outliers)
overlap = set(iqr_outliers.index) & set(z_outliers.index)
add_report("13) Z-score",
           f"mean={m:.2f}, std={sd:.2f}, |z|>3 outliers: {len(z_outliers)}\n"
           f"IQR ilə kəsişmə sayı: {len(overlap)}")

# ======================= 14) Top 10 ən ucuz & ən bahalı =======================
cheapest10 = df.sort_values("Price_AZN").head(10)
expensive10 = df.sort_values("Price_AZN", ascending=False).head(10)
show("14) Cheapest 10", cheapest10)
show("14) Most Expensive 10", expensive10)

# ======================= 15) Room effect (median) =======================
if "Rooms" in df.columns:
    median_by_rooms = df.groupby("Rooms")["Price_AZN"].median().sort_index()
    show("15) Median Price by Rooms", median_by_rooms)
    add_report("15) Room effect", "Median outlier-lərə həssas deyil; otaq sayı üzrə trendi görmək üçün daha uyğundur.")

# ======================= 16) Price per m² (ppm) =======================
df["ppm"] = df["Price_AZN"] / df["Area_m2"]
top_ppm = df.sort_values("ppm", ascending=False).head(10)
show("16) Top 10 by ppm", top_ppm)
add_report("16) ppm", "ppm = Price_AZN / Area_m2 hesablandı və ən yüksək 10 sətr göstərildi.")

# ======================= 17) Region mapping =======================
mapping = {
    "Sabayil": "Prime",
    "Yasamal": "Central",
    "Nizami": "Central",
    "Nasimi": "Central",
    "Nerimanov": "Central",
    "Khatai": "Outer",
    "Binagadi": "Outer",
}
if "District" in df.columns:
    df["region"] = df["District"].map(mapping).fillna("Other")
    region_median = df.groupby("region")["Price_AZN"].median().sort_values(ascending=False)
    show("17) Median by region", region_median)
    add_report("17) Region mapping", region_median.to_string())
else:
    add_report("17) Region mapping", "District yoxdur.")

# ======================= 18) NaN analiz (Price_AZN) =======================
nan_rows = df[df["Price_AZN"].isna()]
show("18) Rows with NaN Price_AZN", nan_rows)
if not nan_rows.empty:
    distr = nan_rows["District"].value_counts(dropna=False).to_dict() if "District" in nan_rows.columns else {}
    rooms_c = nan_rows["Rooms"].value_counts(dropna=False).to_dict() if "Rooms" in nan_rows.columns else {}
    area_desc = nan_rows["Area_m2"].describe().to_dict() if "Area_m2" in nan_rows.columns else {}
    add_report("18) NaN profile",
               f"District: {distr}\nRooms: {rooms_c}\nArea_m2 describe: {area_desc}\n"
               "İmputasiya üçün median məntiqlidir (skew/outlier olduğu üçün).")
else:
    add_report("18) NaN profile", "Price_AZN üçün NaN yoxdur və ya çox azdır.")

# ======================= 19) Clean median (IQR-filtered) =======================
clean_df = df[~df["IsOutlier_IQR"].fillna(False)]
clean_median = clean_df["Price_AZN"].median()
overall_median = df["Price_AZN"].median()
add_report("19) Clean median",
           f"Ümumi median={overall_median:.2f}, IQR ilə təmiz median={clean_median:.2f}")

# ======================= 20) Mini profile report =======================
shape_txt = f"Shape: {df.shape}"
nulls_txt = df.isna().sum().to_string()
numeric_desc = df.select_dtypes(include=[np.number]).describe().to_string()
district_cnt = df["District"].value_counts().to_string() if "District" in df.columns else "N/A"
mean_median_price = f"Price_AZN mean={price_mean:.2f}, median={price_median:.2f}"
mini_comment = dedent("""
5 müşahidə:
- Dataset kiçikdir (preview), siqnallar təxmini ola bilər.
- Mean vs median fərqi outlier təsirini göstərir.
- Prime/Central regionlarında median daha yuxarı meyllidir.
- ppm yüksək olanlar kiçik sahədə baha qiyməti göstərir (   premium lokasiya/təmir).
- Modelləmə üçün median imputasiya və robust metodlar seçilməlidir.
""").strip()

add_report("20) Mini profile",
           f"{shape_txt}\n\nNulls per column:\n{nulls_txt}\n\nNumeric describe:\n{numeric_desc}\n\n"
           f"District counts:\n{district_cnt}\n\n{mean_median_price}\n\n{mini_comment}")

# ======================= Faylları saxla =======================
df.to_csv("houses_enriched_preview.csv", index=False)

with open("houses_analysis_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(report))

    with pd.ExcelWriter("houses_analysis.xlsx", engine="xlsxwriter") as writer:
        df.head(5).to_excel(writer, sheet_name="head", index=False)
    df.tail(5).to_excel(writer, sheet_name="tail", index=False)
    sample3.to_excel(writer, sheet_name="sample", index=False)
    desc.to_excel(writer, sheet_name="describe")
    if "District" in df.columns and "Price_AZN" in df.columns:
        dist_agg.to_excel(writer, sheet_name="district_agg")
    top10.to_excel(writer, sheet_name="top10_expensive", index=False)
    cheapest10.to_excel(writer, sheet_name="top10_cheap", index=False)
    iqr_outliers.to_excel(writer, sheet_name="iqr_outliers", index=False)
    z_outliers.to_excel(writer, sheet_name="z_outliers", index=False)
    top_ppm.to_excel(writer, sheet_name="top_ppm", index=False)
    if "Rooms" in df.columns:
        median_by_rooms.to_frame("median_price").to_excel(writer, sheet_name="median_by_rooms")

print("\n✅ Tamamdır: houses_enriched_preview.csv, houses_analysis_report.txt, houses_analysis.xlsx yaradıldı.")
