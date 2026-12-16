"""
Market Basket Analysis (Apriori vs FP-Growth) - Streamlit app
Dikonversi dari notebook: code-full-bertilu-dmv.ipynb
"""
import hashlib
import importlib.util
import inspect
import io
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib.ticker import FuncFormatter
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook", palette="deep")

st.set_page_config(page_title="Market Basket Analysis", layout="wide")

THOUSAND = FuncFormatter(lambda x, _: f"{x:,.0f}")
URUT_HARI = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
KOLOM_WAJIB = ["BillNo", "Itemname", "Quantity", "Price", "Date"]
NON_PRODUK = (
    r"POSTAGE|DOTCOM POSTAGE|MANUAL|BANK CHARGES|AMAZON ?FEE|CARRIAGE|DISCOUNT|SAMPLES|"
    r"CRUK COMMISSION|ADJUST.*|\?+|PADS TO MATCH ALL CUSHIONS"
)

try:
    APP_DIR = Path(__file__).resolve().parent
except NameError:
    APP_DIR = Path.cwd()


# ----------------------------------------------------------------------------
# Utilitas
# ----------------------------------------------------------------------------
def tampil_fig(fig):
    """Tampilkan figure matplotlib di Streamlit lalu tutup agar memori tidak bocor."""
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def buat_excel(sheets):
    """sheets: dict {nama_sheet: (DataFrame, index_bool)} -> bytes file xlsx."""
    engine = "xlsxwriter" if importlib.util.find_spec("xlsxwriter") else "openpyxl"
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine=engine) as w:
        for nama, (df, idx) in sheets.items():
            df.to_excel(w, sheet_name=nama[:31], index=idx)
    return buf.getvalue()


def tombol_unduh(label, key, builder, file_name, mime):
    """Siapkan file hanya saat diminta (file besar tidak dibuat di setiap rerun)."""
    if st.button(f"Siapkan: {label}", key=f"siap_{key}"):
        with st.spinner("Menyiapkan file..."):
            st.session_state[f"data_{key}"] = builder()
    if f"data_{key}" in st.session_state:
        st.download_button(
            f"Unduh {label}", st.session_state[f"data_{key}"],
            file_name=file_name, mime=mime, key=f"dl_{key}",
        )


XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


# ----------------------------------------------------------------------------
# Tahap 1: membaca data + preprocessing (di-cache, hasil TIDAK boleh diubah)
# ----------------------------------------------------------------------------
def load_raw(file_bytes, filename):
    if filename.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(file_bytes))

    for enc in ("utf-8", "latin-1"):
        try:
            header = file_bytes.split(b"\n", 1)[0].decode(enc)
            sep = ";" if header.count(";") > header.count(",") else ","
            dec = "," if sep == ";" else "."
            return pd.read_csv(io.BytesIO(file_bytes), sep=sep, decimal=dec, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("File tidak dapat dibaca, cek format/encoding.")


def parse_date(s):
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    out = pd.to_datetime(s, format="%d.%m.%Y %H:%M", errors="coerce")
    if out.isna().mean() > 0.5:
        out = pd.to_datetime(s, dayfirst=True, errors="coerce")
    return out


def hitung_outlier(s):
    s = np.log10(s)
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())


@st.cache_resource(show_spinner="Membaca dan membersihkan data...")
def proses_data(file_bytes, filename):
    df_raw = load_raw(file_bytes, filename)
    df_raw.columns = df_raw.columns.str.strip()

    kurang = [c for c in KOLOM_WAJIB if c not in df_raw.columns]
    if kurang:
        return {"error": f"Kolom wajib tidak ditemukan: {', '.join(kurang)}. "
                         f"Kolom pada file: {', '.join(map(str, df_raw.columns))}"}

    out = {"error": None, "shape_raw": df_raw.shape, "head_raw": df_raw.head(10)}
    has_country = "Country" in df_raw.columns

    # --- Konversi tipe data
    df = df_raw.copy()
    if "CustomerID" not in df.columns:
        df["CustomerID"] = np.nan
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    if not pd.api.types.is_numeric_dtype(df["Price"]):
        df["Price"] = df["Price"].astype(str).str.replace(",", ".", regex=False)
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["Date"] = parse_date(df["Date"])

    out["dtypes"] = df.dtypes.astype(str).to_frame("tipe_data")
    out["periode_raw"] = (df["Date"].min(), df["Date"].max())

    # --- Audit data mentah
    audit = pd.DataFrame({
        "tipe_data": df.dtypes.astype(str),
        "jumlah_missing": df.isna().sum(),
        "persen_missing": (df.isna().mean() * 100).round(2),
        "jumlah_unik": df.nunique(),
    })
    bill = df["BillNo"].astype(str).str.strip().str.upper()
    cek_masalah = pd.Series({
        "Baris duplikat persis": int(df.duplicated().sum()),
        "Itemname kosong": int(df["Itemname"].isna().sum()),
        "BillNo pembatalan (diawali 'C')": int(bill.str.startswith("C").sum()),
        "BillNo non-numerik (termasuk 'C')": int((~bill.str.fullmatch(r"\d+")).sum()),
        "Quantity <= 0": int((df["Quantity"] <= 0).sum()),
        "Price <= 0": int((df["Price"] <= 0).sum()),
    }, name="jumlah_baris")
    out["audit"], out["cek_masalah"] = audit, cek_masalah

    # --- Cleaning
    log = []

    def catat(langkah, sebelum, sesudah, alasan):
        log.append({"langkah": langkah, "baris_sebelum": sebelum, "baris_sesudah": sesudah,
                    "baris_dihapus": sebelum - sesudah, "alasan": alasan})

    clean = df.copy()
    n_awal = len(clean)

    clean["BillNo"] = clean["BillNo"].astype(str).str.strip().str.upper()
    clean["Itemname"] = (clean["Itemname"].astype("string").str.strip()
                         .str.replace(r"\s+", " ", regex=True).str.upper())
    if has_country:
        clean["Country"] = clean["Country"].astype("string").str.strip().str.title()
    clean["CustomerID"] = pd.to_numeric(clean["CustomerID"], errors="coerce").astype("Int64")

    sebelum = len(clean)
    clean = clean[clean["Itemname"].fillna("").ne("")]
    clean = clean.dropna(subset=["BillNo", "Quantity", "Price", "Date"])
    catat("Hapus missing Itemname/BillNo/Quantity/Price/Date", sebelum, len(clean),
          "Baris tanpa produk/transaksi tidak bisa membentuk keranjang; CustomerID kosong dipertahankan")

    sebelum = len(clean)
    clean = clean[clean["BillNo"].str.fullmatch(r"\d+")]
    catat("Hapus BillNo pembatalan/non-numerik", sebelum, len(clean),
          "Pembatalan dan penyesuaian akuntansi bukan pembelian riil")

    sebelum = len(clean)
    clean = clean[(clean["Quantity"] > 0) & (clean["Price"] > 0)]
    catat("Hapus Quantity <= 0 atau Price <= 0", sebelum, len(clean),
          "Nilai tidak logis untuk transaksi penjualan")

    mask_non = clean["Itemname"].str.fullmatch(NON_PRODUK)
    item_dibuang = (clean.loc[mask_non, "Itemname"].astype(str).value_counts()
                    .rename_axis("Itemname").reset_index(name="jumlah_baris"))
    sebelum = len(clean)
    clean = clean[~mask_non]
    catat("Hapus item non-produk (postage, fee, dll.)", sebelum, len(clean),
          "Bukan produk yang dapat dibundel")

    sebelum = len(clean)
    clean = clean.drop_duplicates()
    catat("Hapus baris duplikat persis", sebelum, len(clean),
          "Input ganda menggelembungkan frekuensi item")

    clean["Total"] = clean["Quantity"] * clean["Price"]
    sebelum = len(clean)
    agg = {"Quantity": ("Quantity", "sum"), "Price": ("Price", "mean"), "Total": ("Total", "sum"),
           "Date": ("Date", "min"), "CustomerID": ("CustomerID", "first")}
    if has_country:
        agg["Country"] = ("Country", "first")
    clean = clean.groupby(["BillNo", "Itemname"], as_index=False).agg(**agg)
    catat("Konsolidasi item sama dalam satu BillNo", sebelum, len(clean),
          "Satu pasangan (BillNo, Itemname) = satu baris")

    clean["Itemname"] = clean["Itemname"].astype(str)
    clean["Month"] = clean["Date"].dt.to_period("M").astype(str)
    clean["Weekday"] = clean["Date"].dt.day_name()
    clean["Hour"] = clean["Date"].dt.hour

    out["n_awal"] = n_awal
    out["log_cleaning"] = pd.DataFrame(log)
    out["item_dibuang"] = item_dibuang
    out["outlier_info"] = pd.Series({
        "Outlier Quantity (IQR skala log)": hitung_outlier(clean["Quantity"]),
        "Outlier Price (IQR skala log)": hitung_outlier(clean["Price"]),
    }, name="jumlah_baris")

    # --- Statistik deskriptif
    ukuran_keranjang = clean.groupby("BillNo")["Itemname"].nunique()
    frek_item = clean.groupby("Itemname")["BillNo"].nunique().sort_values(ascending=False)

    out["ringkasan"] = pd.Series({
        "Jumlah baris (BillNo x Itemname)": len(clean),
        "Jumlah transaksi (BillNo)": clean["BillNo"].nunique(),
        "Jumlah produk unik": clean["Itemname"].nunique(),
        "Jumlah pelanggan unik (ber-ID)": clean["CustomerID"].nunique(),
        "Jumlah negara": clean["Country"].nunique() if has_country else np.nan,
        "Periode awal": clean["Date"].min(),
        "Periode akhir": clean["Date"].max(),
        "Rata-rata item per transaksi": round(ukuran_keranjang.mean(), 2),
        "Transaksi dengan >= 2 item (%)": round((ukuran_keranjang >= 2).mean() * 100, 2),
        "Total pendapatan": round(clean["Total"].sum(), 2),
    }, name="nilai")

    num = clean[["Quantity", "Price", "Total"]]
    stat_num = num.describe(percentiles=[.25, .5, .75, .95, .99]).T
    stat_num["skewness"] = num.skew()
    out["stat_num"] = stat_num
    kol_kat = ["Itemname"] + (["Country"] if has_country else [])
    out["stat_kat"] = clean[kol_kat].astype(str).describe().T
    out["stat_keranjang"] = ukuran_keranjang.describe(
        percentiles=[.25, .5, .75, .95, .99]).to_frame("ukuran_keranjang")
    out["ukuran_keranjang"] = ukuran_keranjang
    out["frek_item"] = frek_item

    # --- Agregat untuk EDA
    bills = clean.drop_duplicates("BillNo")[
        ["BillNo", "Date", "Month", "Hour", "Weekday"] + (["Country"] if has_country else [])]
    out["bulanan"] = clean.groupby("Month").agg(
        transaksi=("BillNo", "nunique"), pendapatan=("Total", "sum"))
    out["pivot_hari_jam"] = (bills.pivot_table(index="Weekday", columns="Hour", values="BillNo",
                                               aggfunc="count").reindex(URUT_HARI).fillna(0))
    out["negara"] = bills["Country"].value_counts() if has_country else None
    out["harga_produk"] = clean.groupby("Itemname")["Price"].median()
    out["quantity"] = clean["Quantity"].to_numpy()

    top_items = frek_item.head(15).index
    sub = clean[clean["Itemname"].isin(top_items)]
    keranjang = pd.crosstab(sub["BillNo"], sub["Itemname"]).clip(upper=1)
    co_val = keranjang.T.dot(keranjang).to_numpy().copy()
    np.fill_diagonal(co_val, 0)
    label = [s[:28] for s in keranjang.columns]
    out["koocurrence"] = pd.DataFrame(co_val, index=label, columns=label)

    out["clean"] = clean
    out["data_mba"] = (clean[["BillNo", "Itemname"]].dropna()
                       .drop_duplicates(subset=["BillNo", "Itemname"]).astype(str)
                       .reset_index(drop=True))
    return out


# ----------------------------------------------------------------------------
# Tahap 2: Market Basket Analysis
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Membentuk matriks transaksi...")
def buat_basket(_data_mba, data_key):
    transactions = (_data_mba.groupby("BillNo")["Itemname"]
                    .apply(lambda x: sorted(set(x))).tolist())
    te = TransactionEncoder()
    arr = te.fit(transactions).transform(transactions, sparse=True)
    basket = pd.DataFrame.sparse.from_spmatrix(arr, columns=te.columns_)
    basket = basket.astype(pd.SparseDtype(bool, False))
    return len(transactions), basket


def hitung_rules(frequent, n_trans):
    kw = dict(metric="confidence", min_threshold=0.0)
    if "num_itemsets" in inspect.signature(association_rules).parameters:
        kw["num_itemsets"] = n_trans  # dibutuhkan mlxtend versi baru
    return association_rules(frequent, **kw)


@st.cache_data(show_spinner=False)
def jalankan_mining(_data_mba, data_key, algo, support_values, confidence_values,
                    min_lift, max_len):
    n_trans, basket = buat_basket(_data_mba, data_key)
    itemset, waktu, tuning, rules_dict = {}, {}, [], {}

    for support in support_values:
        start = time.time()
        if algo == "Apriori":
            frequent = apriori(basket, min_support=support, use_colnames=True,
                               max_len=max_len, low_memory=True)
        else:
            frequent = fpgrowth(basket, min_support=support, use_colnames=True, max_len=max_len)
        waktu[support] = time.time() - start
        itemset[support] = frequent

        n_itemset = len(frequent)
        n_itemset_2 = frequent["itemsets"].apply(len).eq(2).sum() if n_itemset else 0

        if n_itemset_2 == 0:
            for conf in confidence_values:
                tuning.append({"Support": support, "Confidence": conf,
                               "Jumlah_Frequent_Itemsets": n_itemset, "Jumlah_Itemset_2": 0,
                               "Jumlah_Rules": 0, "Rata_Rata_Lift": np.nan,
                               "Waktu_Detik": waktu[support]})
            continue

        rules_all = hitung_rules(frequent, n_trans)
        for conf in confidence_values:
            rules = rules_all[(rules_all["confidence"] >= conf)
                              & (rules_all["lift"] > min_lift)].copy()
            rules_dict[(support, conf)] = rules
            tuning.append({
                "Support": support, "Confidence": conf,
                "Jumlah_Frequent_Itemsets": n_itemset, "Jumlah_Itemset_2": n_itemset_2,
                "Jumlah_Rules": len(rules),
                "Rata_Rata_Support_Rules": rules["support"].mean() if len(rules) else np.nan,
                "Rata_Rata_Confidence": rules["confidence"].mean() if len(rules) else np.nan,
                "Rata_Rata_Lift": rules["lift"].mean() if len(rules) else np.nan,
                "Waktu_Detik": waktu[support],
            })

    return {"tuning": pd.DataFrame(tuning), "itemset": itemset, "waktu": waktu,
            "rules": rules_dict, "n_trans": n_trans, "n_item": basket.shape[1]}


def gabung_item(x):
    return ", ".join(sorted(list(x)))


def finalisasi(res):
    """Pilih parameter terbaik dan susun tabel akhir (logika sama seperti notebook)."""
    evaluasi = res["tuning"].copy()
    evaluasi["Kombinasi"] = ("S=" + evaluasi["Support"].astype(str)
                             + ", C=" + evaluasi["Confidence"].astype(str))
    valid = evaluasi[evaluasi["Jumlah_Rules"] > 0].copy()

    hasil = {"evaluasi": evaluasi, "valid": len(valid) > 0, "support": None, "confidence": None,
             "frequent": pd.DataFrame(), "frequent_tampil": pd.DataFrame(),
             "rules": pd.DataFrame(), "rules_tampil": pd.DataFrame(), "waktu": np.nan}
    if not hasil["valid"]:
        return hasil

    terbaik = valid.sort_values(["Rata_Rata_Lift", "Rata_Rata_Confidence", "Jumlah_Rules"],
                                ascending=[False, False, False]).iloc[0]
    sup, conf = terbaik["Support"], terbaik["Confidence"]

    frequent = res["itemset"][sup]
    rules = (res["rules"][(sup, conf)].copy()
             .sort_values(["lift", "confidence", "support"], ascending=False))
    rules_tampil = rules.copy()
    rules_tampil["antecedents"] = rules_tampil["antecedents"].apply(gabung_item)
    rules_tampil["consequents"] = rules_tampil["consequents"].apply(gabung_item)
    frequent_tampil = frequent.copy()
    frequent_tampil["itemsets"] = frequent_tampil["itemsets"].apply(gabung_item)

    hasil.update(support=sup, confidence=conf, frequent=frequent, frequent_tampil=frequent_tampil,
                 rules=rules, rules_tampil=rules_tampil, waktu=res["waktu"].get(sup, np.nan))
    return hasil


def baris_perbandingan(nama, f):
    r = f["rules"]
    ada = len(r) > 0
    return {
        "Algoritma": nama,
        "Jumlah_Frequent_Itemsets": len(f["frequent"]),
        "Jumlah_Rules": len(r),
        "Waktu_Detik": f["waktu"],
        "Rata_Rata_Support": r["support"].mean() if ada else np.nan,
        "Rata_Rata_Confidence": r["confidence"].mean() if ada else np.nan,
        "Rata_Rata_Lift": r["lift"].mean() if ada else np.nan,
    }


# ----------------------------------------------------------------------------
# Sidebar: sumber data + parameter
# ----------------------------------------------------------------------------
st.title("Market Basket Analysis: Apriori vs FP-Growth")
st.caption("Preprocessing, EDA, penambangan aturan asosiasi, dan perbandingan dua algoritma.")

with st.sidebar:
    st.header("1. Dataset")
    upload = st.file_uploader("Unggah dataset (CSV / XLSX)", type=["csv", "xlsx", "xls"])
    st.caption("Kolom wajib: BillNo, Itemname, Quantity, Price, Date. "
               "Opsional: CustomerID, Country.")

if upload is not None:
    file_bytes, file_name = upload.getvalue(), upload.name
else:
    lokal = next(iter(sorted(APP_DIR.glob("Assignment-1_Data.*"))), None)
    if lokal is None:
        st.info("Unggah dataset Market Basket (mis. `Assignment-1_Data.csv`) lewat sidebar, "
                "atau letakkan file tersebut di folder yang sama dengan `app.py`.")
        st.stop()
    file_bytes, file_name = lokal.read_bytes(), lokal.name
    st.sidebar.success(f"Memakai file di repo: {file_name}")

data_key = f"{file_name}-{len(file_bytes)}-{hashlib.md5(file_bytes).hexdigest()}"
D = proses_data(file_bytes, file_name)
if D["error"]:
    st.error(D["error"])
    st.stop()

with st.sidebar:
    st.header("2. Parameter MBA")
    support_values = st.multiselect(
        "Minimum support (pilih satu atau lebih)",
        [0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05], default=[0.005, 0.01])
    confidence_values = st.multiselect(
        "Minimum confidence (pilih satu atau lebih)",
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], default=[0.30, 0.50])
    min_lift = st.number_input("Minimum lift (lift harus lebih besar dari)", 0.0, 20.0, 1.0, 0.1)
    max_len = st.number_input("Panjang maksimum itemset", 2, 4, 2, 1)
    st.caption("Support yang makin kecil membuat proses makin lama dan memakan memori.")
    jalankan = st.button("Jalankan analisis", type="primary", width="stretch")

if jalankan:
    if not support_values or not confidence_values:
        st.sidebar.error("Pilih minimal satu nilai support dan satu nilai confidence.")
    else:
        st.session_state["params"] = (
            tuple(sorted(support_values)), tuple(sorted(confidence_values)),
            float(min_lift), int(max_len))

# ----------------------------------------------------------------------------
# Tab
# ----------------------------------------------------------------------------
tab_pre, tab_eda, tab_apr, tab_fp, tab_cmp = st.tabs(
    ["Data & Preprocessing", "EDA", "Apriori", "FP-Growth", "Perbandingan & Unduh"])

# ---- Tab 1: Data & preprocessing -------------------------------------------
with tab_pre:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baris data mentah", f"{D['n_awal']:,}")
    c2.metric("Baris data bersih", f"{len(D['clean']):,}")
    c3.metric("Jumlah transaksi", f"{D['data_mba']['BillNo'].nunique():,}")
    c4.metric("Produk unik", f"{D['data_mba']['Itemname'].nunique():,}")

    st.subheader("Data mentah")
    st.write(f"Ukuran data mentah: {D['shape_raw'][0]:,} baris x {D['shape_raw'][1]} kolom. "
             f"Periode: {D['periode_raw'][0]} s.d. {D['periode_raw'][1]}")
    st.dataframe(D["head_raw"], width="stretch")

    st.subheader("Audit data mentah")
    st.dataframe(D["audit"], width="stretch")
    st.dataframe(D["cek_masalah"].to_frame(), width="stretch")

    miss = D["audit"].loc[D["audit"]["jumlah_missing"] > 0, "persen_missing"].sort_values()
    if len(miss):
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.barh(miss.index, miss.values, color="tomato")
        for i, v in enumerate(miss.values):
            ax.text(v, i, f" {v:.2f}%", va="center")
        ax.set_xlabel("Persentase missing (%)")
        ax.set_title("Missing value per kolom (sebelum cleaning)")
        tampil_fig(fig)

    st.subheader("Log preprocessing")
    st.dataframe(D["log_cleaning"], width="stretch")
    st.write("Item non-produk yang dibuang (cek manual apakah sudah tepat):")
    st.dataframe(D["item_dibuang"].head(15), width="stretch")
    st.write("Outlier (hanya dideteksi, tidak dihapus):")
    st.dataframe(D["outlier_info"].to_frame(), width="stretch")

    st.subheader("Statistik deskriptif")
    st.dataframe(D["ringkasan"].astype(str).to_frame(), width="stretch")
    st.dataframe(D["stat_num"].round(2), width="stretch")
    st.dataframe(D["stat_kat"], width="stretch")
    st.dataframe(D["stat_keranjang"].round(2), width="stretch")

    st.subheader("Data bersih")
    st.dataframe(D["clean"].head(100), width="stretch")

    def _csv_bersih():
        out = D["clean"].copy()
        out["CustomerID"] = out["CustomerID"].astype("float64")
        return out.to_csv(index=False).encode("utf-8")

    def _xlsx_preproc():
        return buat_excel({
            "ringkasan_dataset": (D["ringkasan"].astype(str).to_frame(), True),
            "log_preprocessing": (D["log_cleaning"], False),
            "audit_data_mentah": (D["audit"], True),
            "masalah_data_mentah": (D["cek_masalah"].to_frame(), True),
            "item_non_produk_dibuang": (D["item_dibuang"], False),
            "outlier": (D["outlier_info"].to_frame(), True),
            "statistik_numerik": (D["stat_num"], True),
            "statistik_kategorik": (D["stat_kat"], True),
            "statistik_keranjang": (D["stat_keranjang"], True),
            "top50_produk": (D["frek_item"].head(50).rename("jumlah_transaksi").to_frame(), True),
        })

    d1, d2 = st.columns(2)
    with d1:
        tombol_unduh("dataset_bersih.csv", "csv_bersih", _csv_bersih,
                     "dataset_bersih.csv", "text/csv")
    with d2:
        tombol_unduh("hasil_preprocessing_dan_statistik.xlsx", "xlsx_pre", _xlsx_preproc,
                     "hasil_preprocessing_dan_statistik.xlsx", XLSX_MIME)

# ---- Tab 2: EDA --------------------------------------------------------------
with tab_eda:
    palette = sns.color_palette("deep")
    frek_item, ukuran = D["frek_item"], D["ukuran_keranjang"]

    st.subheader("Top 15 produk berdasarkan frekuensi transaksi")
    top15 = frek_item.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top15.index, top15.values, color=palette[0])
    ax.set_xlabel("Jumlah transaksi yang memuat produk")
    ax.xaxis.set_major_formatter(THOUSAND)
    tampil_fig(fig)

    st.subheader("Distribusi ukuran keranjang belanja")
    batas = max(int(ukuran.quantile(.99)), 1)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.histplot(ukuran.clip(upper=batas), discrete=True, ax=ax, color=palette[1])
    ax.axvline(ukuran.median(), color="black", ls="--", label=f"Median = {ukuran.median():.0f}")
    ax.set_xlabel(f"Jumlah produk unik per transaksi (>= {batas} digabung)")
    ax.set_ylabel("Jumlah transaksi")
    ax.legend()
    tampil_fig(fig)

    st.subheader("Tren bulanan transaksi dan pendapatan")
    bulanan = D["bulanan"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(bulanan.index, bulanan["transaksi"], marker="o")
    axes[0].set_ylabel("Jumlah transaksi")
    axes[1].plot(bulanan.index, bulanan["pendapatan"], marker="o", color="seagreen")
    axes[1].set_ylabel("Pendapatan")
    axes[1].yaxis.set_major_formatter(THOUSAND)
    plt.setp(axes[1].get_xticklabels(), rotation=45, ha="right")
    tampil_fig(fig)

    st.subheader("Intensitas transaksi menurut hari dan jam")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    sns.heatmap(D["pivot_hari_jam"], cmap="YlGnBu", ax=ax, cbar_kws={"label": "Jumlah transaksi"})
    ax.set_xlabel("Jam")
    ax.set_ylabel("")
    tampil_fig(fig)

    if D["negara"] is not None:
        st.subheader("Top 10 negara berdasarkan jumlah transaksi")
        negara = D["negara"]
        top_n = negara.head(10).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(top_n.index, top_n.values, color=palette[2])
        for i, v in enumerate(top_n.values):
            ax.text(v, i, f" {v / negara.sum() * 100:.1f}%", va="center")
        ax.set_xlabel("Jumlah transaksi")
        ax.xaxis.set_major_formatter(THOUSAND)
        tampil_fig(fig)

    st.subheader("Sebaran harga produk dan Quantity")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(np.log10(D["harga_produk"]), bins=40, ax=axes[0], color=palette[3])
    axes[0].set_xlabel("log10(Harga median per produk)")
    axes[0].set_title("Sebaran harga produk")
    sns.boxplot(x=D["quantity"], ax=axes[1], color=palette[4])
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Quantity per baris (skala log)")
    axes[1].set_title("Sebaran Quantity dan outlier")
    tampil_fig(fig)

    st.subheader("Kurva Pareto frekuensi produk")
    share = frek_item.cumsum() / frek_item.sum()
    x_pct = np.arange(1, len(share) + 1) / len(share) * 100
    n80 = int((share < 0.8).sum() + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x_pct, share.values * 100)
    ax.axhline(80, color="grey", ls="--")
    ax.axvline(n80 / len(share) * 100, color="crimson", ls="--",
               label=f"{n80 / len(share) * 100:.1f}% produk ({n80:,}) = 80% kemunculan item")
    ax.set_xlabel("Persentase produk (urut dari paling sering)")
    ax.set_ylabel("Kumulatif kemunculan item (%)")
    ax.legend(loc="lower right")
    tampil_fig(fig)

    st.subheader("Ko-okurensi 15 produk terlaris")
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(D["koocurrence"], cmap="YlOrRd", annot=True, fmt="d", annot_kws={"size": 7},
                ax=ax, cbar_kws={"label": "Jumlah transaksi bersama"})
    tampil_fig(fig)


# ---- Tab 3 & 4: algoritma ------------------------------------------------------
def ambil_hasil(algo):
    sup, conf, lift, mlen = st.session_state["params"]
    with st.spinner(f"Menjalankan {algo}..."):
        res = jalankan_mining(D["data_mba"], data_key, algo, sup, conf, lift, mlen)
    return res, finalisasi(res)


def tab_algoritma(algo):
    if "params" not in st.session_state:
        st.info("Atur parameter di sidebar, lalu klik **Jalankan analisis**.")
        return
    sup, conf, lift, mlen = st.session_state["params"]
    st.caption(f"Parameter aktif: support={list(sup)}, confidence={list(conf)}, "
               f"lift > {lift}, max_len={mlen}")
    res, f = ambil_hasil(algo)

    st.write(f"Matriks transaksi: {res['n_trans']:,} transaksi x {res['n_item']:,} produk")
    st.subheader(f"Hasil tuning {algo}")
    st.dataframe(f["evaluasi"].drop(columns="Kombinasi").round(4), width="stretch")

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=f["evaluasi"], x="Kombinasi", y="Jumlah_Rules", ax=ax)
    ax.set_title(f"Jumlah Association Rules pada Algoritma {algo}")
    ax.set_xlabel("Kombinasi Parameter")
    ax.set_ylabel("Jumlah Rules")
    plt.setp(ax.get_xticklabels(), rotation=20)
    tampil_fig(fig)

    if not f["valid"]:
        st.warning(f"Tidak ditemukan rules {algo}. Coba turunkan minimum support atau confidence.")
        return

    st.success(f"Parameter terpilih: minimum support = {f['support']}, "
               f"minimum confidence = {f['confidence']}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Frequent itemsets", f"{len(f['frequent']):,}")
    c2.metric("Jumlah rules", f"{len(f['rules']):,}")
    c3.metric("Waktu komputasi (detik)", f"{f['waktu']:.2f}")

    st.subheader("Association rules (urut lift, confidence, support)")
    n_tampil = st.slider("Jumlah rules yang ditampilkan", 5, 100, 20, key=f"n_{algo}")
    st.dataframe(f["rules_tampil"].head(n_tampil), width="stretch")

    with st.expander("Frequent itemsets"):
        st.dataframe(f["frequent_tampil"].sort_values("support", ascending=False).head(200),
                     width="stretch")


with tab_apr:
    tab_algoritma("Apriori")

with tab_fp:
    tab_algoritma("FP-Growth")

# ---- Tab 5: perbandingan & unduh ------------------------------------------------
with tab_cmp:
    if "params" not in st.session_state:
        st.info("Atur parameter di sidebar, lalu klik **Jalankan analisis**.")
    else:
        res_a, fa = ambil_hasil("Apriori")
        res_f, ff = ambil_hasil("FP-Growth")

        perbandingan = pd.DataFrame([baris_perbandingan("Apriori", fa),
                                     baris_perbandingan("FP-Growth", ff)])
        st.subheader("Perbandingan algoritma")
        st.dataframe(perbandingan.round(4), width="stretch")

        g1, g2 = st.columns(2)
        with g1:
            fig, ax = plt.subplots(figsize=(7, 5))
            sns.barplot(data=perbandingan, x="Algoritma", y="Waktu_Detik", ax=ax)
            ax.set_title("Perbandingan Waktu Komputasi")
            ax.set_ylabel("Waktu Komputasi (detik)")
            tampil_fig(fig)
        with g2:
            fig, ax = plt.subplots(figsize=(7, 5))
            sns.barplot(data=perbandingan, x="Algoritma", y="Jumlah_Rules", ax=ax)
            ax.set_title("Perbandingan Jumlah Association Rules")
            ax.set_ylabel("Jumlah Rules")
            tampil_fig(fig)

        st.subheader("Unduh hasil analisis")
        sertakan = st.checkbox(
            "Sertakan sheet Feature_Selection (data transaksi, file jadi besar dan lambat dibuat)",
            value=False)

        def _xlsx_mba():
            sheets = {}
            if sertakan:
                sheets["Feature_Selection"] = (D["data_mba"], False)
            sheets.update({
                "Tuning_Apriori": (res_a["tuning"], False),
                "Evaluasi_Apriori": (fa["evaluasi"], False),
                "Itemset_Apriori": (fa["frequent_tampil"], False),
                "Rules_Apriori": (fa["rules_tampil"], False),
                "Tuning_FPGrowth": (res_f["tuning"], False),
                "Evaluasi_FPGrowth": (ff["evaluasi"], False),
                "Itemset_FPGrowth": (ff["frequent_tampil"], False),
                "Rules_FPGrowth": (ff["rules_tampil"], False),
                "Perbandingan": (perbandingan, False),
            })
            return buat_excel(sheets)

        tombol_unduh("hasil_market_basket_analysis.xlsx", "xlsx_mba", _xlsx_mba,
                     "hasil_market_basket_analysis.xlsx", XLSX_MIME)
        st.caption("Setelah mengubah parameter atau checkbox, klik tombol Siapkan lagi "
                   "agar file diperbarui.")
