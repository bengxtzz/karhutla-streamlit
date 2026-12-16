import re
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import scipy.sparse as sp
import streamlit as st

st.set_page_config(page_title="Prediksi Sentimen Karhutla", layout="wide")

PROV_COORDS = {
    "Aceh": (4.6951, 96.7494, r"\baceh\b"),
    "Sumatera Utara": (2.1154, 99.5451, r"\bsumatera utara\b|\bsumut\b|\bmedan\b"),
    "Sumatera Barat": (-0.7399, 100.8000, r"\bsumatera barat\b|\bsumbar\b|\bpadang\b"),
    "Riau": (0.2933, 101.7068, r"\briau\b|\bpekanbaru\b|\bdumai\b|\bbengkalis\b|\bpelalawan\b|\brokan\b|\bindragiri\b|\bsiak\b|\bkuantan\b"),
    "Kepulauan Riau": (3.9457, 108.1429, r"\bkepulauan riau\b|\bkepri\b|\bbatam\b|\btanjungpinang\b|\bkarimun\b|\bnatuna\b"),
    "Jambi": (-1.6101, 103.6131, r"\bjambi\b|\bmuaro jambi\b|\btanjung jabung\b|\bbungo\b|\btebo\b|\bmerangin\b|\bsarolangun\b"),
    "Sumatera Selatan": (-3.3194, 103.9144, r"\bsumatera selatan\b|\bsumsel\b|\bpalembang\b|\bogan\b|\bmusi\b|\bpali\b|\bprabumulih\b|\blahat\b"),
    "Bengkulu": (-3.7928, 102.2608, r"\bbengkulu\b"),
    "Lampung": (-4.5586, 105.4068, r"\blampung\b|\bbandar lampung\b"),
    "Kep. Bangka Belitung": (-2.7411, 106.4406, r"\bbangka\b|\bbelitung\b"),
    "DKI Jakarta": (-6.2088, 106.8456, r"\bjakarta\b|\bdki\b"),
    "Jawa Barat": (-6.9175, 107.6191, r"\bjawa barat\b|\bjabar\b|\bbandung\b|\bbekasi\b|\bbogor\b|\bdepok\b|\bcirebon\b"),
    "Banten": (-6.4058, 106.0640, r"\bbanten\b|\btangerang\b|\bserang\b|\bcilegon\b"),
    "Jawa Tengah": (-7.1510, 110.1403, r"\bjawa tengah\b|\bjateng\b|\bsemarang\b|\bsolo\b|\bsurakarta\b|\bcilacap\b"),
    "DI Yogyakarta": (-7.7956, 110.3695, r"\byogyakarta\b|\bjogja\b|\bd\.i\. yogyakarta\b"),
    "Jawa Timur": (-7.5361, 112.2384, r"\bjawa timur\b|\bjatim\b|\bsurabaya\b|\bmalang\b|\bsidoarjo\b|\bjember\b|\bbanyuwangi\b"),
    "Bali": (-8.4095, 115.1889, r"\bbali\b|\bdenpasar\b"),
    "Nusa Tenggara Barat": (-8.6529, 117.3616, r"\bnusa tenggara barat\b|\bntb\b|\blombok\b|\bsumbawa\b|\bbima\b"),
    "Nusa Tenggara Timur": (-8.6574, 121.0794, r"\bnusa tenggara timur\b|\bntt\b|\bkupang\b|\bflores\b|\bsumba\b|\btimor\b"),
    "Kalimantan Barat": (-0.2787, 111.4753, r"\bkalimantan barat\b|\bkalbar\b|\bpontianak\b|\bkubu raya\b|\bketapang\b|\bsanggau\b|\bsintang\b|\bmempawah\b"),
    "Kalimantan Tengah": (-1.6815, 113.3824, r"\bkalimantan tengah\b|\bkalteng\b|\bpalangka raya\b|\bkotawaringin\b|\bkatingan\b|\bpulang pisau\b|\bkapuas\b"),
    "Kalimantan Selatan": (-3.0926, 115.2838, r"\bkalimantan selatan\b|\bkalsel\b|\bbanjarmasin\b|\bbanjarbaru\b|\bbanjar\b|\btanah laut\b|\btanah bumbu\b"),
    "Kalimantan Timur": (0.5387, 116.4194, r"\bkalimantan timur\b|\bkaltim\b|\bsamarinda\b|\bbalikpapan\b|\bkutai\b|\bpenajam\b"),
    "Kalimantan Utara": (3.0731, 116.0414, r"\bkalimantan utara\b|\bkaltara\b|\btarakan\b|\bbulungan\b|\bnunukan\b"),
    "Sulawesi Utara": (1.4748, 124.8421, r"\bsulawesi utara\b|\bsulut\b|\bmanado\b"),
    "Gorontalo": (0.5435, 123.0568, r"\bgorontalo\b"),
    "Sulawesi Tengah": (-1.4300, 121.4456, r"\bsulawesi tengah\b|\bsulteng\b|\bpalu\b"),
    "Sulawesi Barat": (-2.8441, 119.2321, r"\bsulawesi barat\b|\bsulbar\b|\bmamuju\b"),
    "Sulawesi Selatan": (-5.1477, 119.4327, r"\bsulawesi selatan\b|\bsulsel\b|\bmakassar\b"),
    "Sulawesi Tenggara": (-4.1449, 122.1746, r"\bsulawesi tenggara\b|\bsultra\b|\bkendari\b"),
    "Maluku": (-3.2385, 130.1453, r"\bmaluku\b|\bambon\b"),
    "Maluku Utara": (1.5709, 127.8088, r"\bmaluku utara\b|\bmalut\b|\bternate\b|\btidore\b"),
    "Papua": (-4.2699, 138.0804, r"\bpapua\b|\bjayapura\b|\bmerauke\b|\bsorong\b|\bmanokwari\b|\bnabire\b"),
}

@st.cache_resource
def get_bundle():
    return joblib.load("model_karhutla.joblib")

@st.cache_data
def get_df():
    d = pd.read_csv("karhutla_clean_fast.csv")
    d["Title"] = d["Title"].fillna("").astype(str)
    d["Location"] = d["Location"].fillna("").astype(str)
    d["News Tone Title"] = d["News Tone Title"].fillna("").astype(str)
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce")
    d["YearMonth"] = d["Date"].dt.to_period("M").astype(str)
    return d

@st.cache_data
def build_map_df(d):
    loc_low = d["Location"].str.lower()
    rows = []
    for prov, (lat, lon, pat) in PROV_COORDS.items():
        sub = d[loc_low.str.contains(pat, regex=True, na=False)]
        if len(sub) > 0:
            dom = str(sub["News Tone Title"].mode().iloc[0])
            top_loc = ", ".join(sub["Location"].value_counts().head(2).index.tolist())
            contoh = str(sub["Title"].iloc[0])[:80]
            rows.append({
                "Provinsi": prov,
                "lat": lat,
                "lon": lon,
                "Jumlah": len(sub),
                "Sentimen Dominan": dom,
                "Lokasi Terdampak": top_loc,
                "Contoh Judul": contoh,
            })
    return pd.DataFrame(rows)

# BARU: Tier Media ditentukan otomatis dari nama media (tier yang paling sering muncul di dataset)
@st.cache_data
def build_media_tier(d):
    tmp = d.assign(_m=d["Media"].astype(str).str.strip().str.lower())
    return tmp.groupby("_m")["Tier Media"].agg(lambda x: x.mode().iloc[0]).to_dict()

bundle = get_bundle()
model_clf = bundle["model"]  # Random Forest (hasil oversampling)
class_names = bundle["label_encoder"].inverse_transform(model_clf.classes_)
media_freq = bundle["media_freq"]
media_freq_lower = {str(k).strip().lower(): v for k, v in media_freq.items()}
df = get_df()
map_df = build_map_df(df)
media_tier = build_media_tier(df)  # BARU

KEYWORDS = {
    "kw_karhutla": r"karhutla|kebakaran hutan|kebakaran lahan",
    "kw_banjir": r"banjir|longsor|hidrometeorologi",
    "kw_hutan": r"hutan|deforestasi|gambut|reboisasi",
    "kw_sawit": r"sawit|perkebunan|kebun",
    "kw_polisi": r"polisi|polda|polres|polsek|polri",
    "kw_pemerintah": r"pemerintah|pemprov|pemkab|pemkot|gubernur|bupati",
    "kw_mitigasi": r"mitigasi|pencegahan|antisipasi|siaga|tanggap darurat",
    "kw_lingkungan": r"lingkungan|ekologi|ekosistem|iklim",
    "kw_bencana": r"bencana|musibah|korban|darurat",
    "kw_sanksi": r"sanksi|hukum|pidana|tersangka|kasasi|vonis",
}
PULAU = {
    "loc_kalimantan": r"kalimantan",
    "loc_sumatera": r"sumatera|sumatra",
    "loc_jawa": r"jawa|jakarta|bandung|surabaya|semarang|yogyakarta",
    "loc_sulawesi": r"sulawesi",
    "loc_papua": r"papua|jayapura|merauke",
    "loc_bali_nusa": r"bali|nusa tenggara|lombok|ntb|ntt",
    "loc_maluku": r"maluku|ambon|ternate",
    "loc_luar_negeri": r"malaysia|singapura|china|brazil|india|netherlands|france|japan|korea|australia|united states|thailand|philippines",
}

def siapkan_fitur(title, year, time_str, media, tier, loc):
    """Membuat vektor fitur yang SAMA dengan saat training Random Forest."""
    t = str(title)
    hr = pd.to_datetime(str(time_str), format="%H:%M:%S", errors="coerce")
    h = 12 if pd.isna(hr) else int(hr.hour)
    m = 0 if pd.isna(hr) else int(hr.minute)
    kat = "pagi" if 5 <= h < 11 else ("siang" if 11 <= h < 15 else ("sore" if 15 <= h < 18 else "malam"))

    media_key = str(media).strip()
    row = {
        "title_len_char": len(t),
        "title_len_word": len(t.split()),
        "title_n_exclaim": t.count("!"),
        "title_n_question": t.count("?"),
        "title_n_comma": t.count(","),
        "title_has_digit": int(bool(re.search(r"\d", t))),
        "title_upper_ratio": sum(1 for c in t if c.isupper()) / max(len(t), 1),
        "hour": h,
        "minute": m,
        "loc_n_mentions": len([x for x in str(loc).split(",") if x.strip()]),
        "tier_num": {"Media Tier 1": 1, "Media Tier 2": 2, "Media Tier 3": 3}.get(tier, 3),
        "media_freq": media_freq.get(media_key, media_freq_lower.get(media_key.lower(), 0.0)),
        "year": int(year),
    }
    for k, pat in KEYWORDS.items():
        row[k] = int(bool(re.search(pat, t, re.I)))
    loc_l = str(loc).lower()
    for k, pat in PULAU.items():
        row[k] = int(bool(re.search(pat, loc_l)))
    for k in ["time_pagi", "time_siang", "time_sore", "time_malam"]:
        row[k] = int(k == f"time_{kat}")

    base = pd.DataFrame([row]).reindex(columns=bundle["feature_columns"], fill_value=0)
    tfidf_vec = bundle["tfidf"].transform([t])
    return sp.hstack([sp.csr_matrix(base.values.astype(float)), tfidf_vec]).tocsr()

st.title("Analisis & Prediksi Sentimen Judul Berita Karhutla")

# Kompatibilitas plotly: versi baru memakai px.scatter_map, versi lama px.scatter_mapbox
if hasattr(px, "scatter_map"):
    _scatter_map, _map_style_kw = px.scatter_map, "map_style"
else:
    _scatter_map, _map_style_kw = px.scatter_mapbox, "mapbox_style"

# Peta Seluruh Indonesia (Arahkan kursor ke titik lokasi karhutla)
st.subheader("Peta Sebaran Lokasi Karhutla Seluruh Indonesia")
fig_map = _scatter_map(
    map_df,
    lat="lat",
    lon="lon",
    size="Jumlah",
    color="Sentimen Dominan",
    hover_name="Provinsi",
    hover_data={
        "Jumlah": True,
        "Sentimen Dominan": True,
        "Lokasi Terdampak": True,
        "Contoh Judul": True,
        "lat": False,
        "lon": False,
    },
    color_discrete_map={"positive": "#2ca25f", "neutral": "#756bb1", "negative": "#de2d26"},
    zoom=3.8,
    center={"lat": -2.5, "lon": 118.0},
    **{_map_style_kw: "open-street-map"},
    height=430,
)
fig_map.update_layout(margin={"r": 0, "t": 10, "l": 0, "b": 0})
st.plotly_chart(fig_map, use_container_width=True)

c1, c2 = st.columns(2)
with c1:
    st.subheader("Tren Sentimen Judul per Bulan")
    m_df = df.groupby(["YearMonth", "News Tone Title"], as_index=False).size().sort_values("YearMonth")
    st.plotly_chart(px.line(m_df, x="YearMonth", y="size", color="News Tone Title", markers=True), use_container_width=True)

with c2:
    st.subheader("Lokasi yang Sering Diberitakan")
    top_loc = df["Location"].value_counts().head(7).reset_index()
    top_loc.columns = ["Location", "Jumlah"]
    st.plotly_chart(px.bar(top_loc, x="Location", y="Jumlah"), use_container_width=True)

i1, i2 = st.columns(2)
with i1:
    st.subheader("Input Atribut Berita")
    with st.form("form_pred"):
        title_in = st.text_input("Title", "Polda Kalbar Tingkatkan Patroli Cegah Karhutla")
        # Frame_Category dan Tier Media dihapus dari form
        year_in = st.number_input("Year", min_value=2020, max_value=2030, value=2026)
        loc_in = st.text_input("Location", "kalimantan barat")
        c_jam, c_med = st.columns(2)
        time_in = c_jam.text_input("Time (HH:MM:SS)", "12:00:00")
        media_in = c_med.text_input("Media", "pontianak post")
        b1, b2 = st.columns(2)
        submit = b1.form_submit_button("Prediksi News Tone Title")
        reset = b2.form_submit_button("Reset")

with i2:
    st.subheader("Output: News Tone Title (Hasil Prediksi)")
    if submit and not reset:
        # BARU: tier diambil otomatis dari nama media; default Tier 3 bila media tidak ada di dataset
        tier_in = media_tier.get(str(media_in).strip().lower(), "Media Tier 3")
        X_in = siapkan_fitur(title_in, year_in, time_in, media_in, tier_in, loc_in)
        proba = model_clf.predict_proba(X_in)[0]
        kelas = class_names
        idx = int(np.argmax(proba))

        st.metric("Prediksi Sentimen Judul", str(kelas[idx]).upper(), f"Confidence: {proba[idx]*100:.2f}%")
        for cls_name, p in zip(kelas, proba):
            st.write(f"**{str(cls_name).capitalize()}**: {p*100:.2f}%")
            st.progress(float(p))

        jml_loc = int(df["Location"].str.lower().str.contains(str(loc_in).strip().lower(), na=False).sum())
        st.write(f"**Artikel dengan lokasi ({loc_in}):** `{jml_loc:,}`")
