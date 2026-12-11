import os
import joblib
import pandas as pd
import streamlit as st

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Keterlambatan Paket E-Commerce",
    page_icon="📦",
    layout="wide"
)

# Load model Pipeline (.joblib) hasil Tugas Besar Part 2
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_pengiriman_ecommerce.joblib")

@st.cache_resource
def load_model(path):
    return joblib.load(path)

# Header aplikasi
st.title("📦 Prediksi Keterlambatan Pengiriman Paket E-Commerce")
st.markdown(
    "Aplikasi deteksi dini risiko keterlambatan pengiriman paket logistik menggunakan "
    "**Random Forest Classifier (Tuned)** berbasis framework CRISP-DM."
)
st.divider()

# Cek keberadaan file model
if not os.path.exists(MODEL_PATH):
    st.error(
        f"File model tidak ditemukan di: `{MODEL_PATH}`. "
        "Pastikan file `model_pengiriman_ecommerce.joblib` berada satu folder dengan `app.py`."
    )
    st.stop()

model = load_model(MODEL_PATH)

# Sidebar informasi proyek
with st.sidebar:
    st.header("Informasi Proyek")
    st.write("**Nama:** Dika Kurniawan")
    st.write("**NPM:** 202343501429")
    st.write("**Kelas:** R7R")
    st.write("**Mata Kuliah:** Machine Learning")
    st.divider()
    st.subheader("Spesifikasi Model")
    st.write("- **Algoritma:** Random Forest (Tuned)")
    st.write("- **Dataset:** E-Commerce Shipping Data (Kaggle)")
    st.write("- **Status Model:** Goodfit (Gap Train-Test 2,99%)")
    st.write("- **ROC-AUC (Test):** 0,7472")

# Form input data paket
st.subheader("Input Data Pengiriman Paket")

with st.form("form_prediksi_paket"):
    col1, col2 = st.columns(2)

    with col1:
        warehouse_block = st.selectbox(
            "Blok Gudang Asal (Warehouse Block)",
            options=["A", "B", "C", "D", "F"],
            help="Pilih blok gudang tempat paket berasal."
        )
        mode_of_shipment = st.selectbox(
            "Moda Pengiriman (Mode of Shipment)",
            options=["Ship", "Flight", "Road"],
            help="Jalur transportasi pengiriman paket."
        )
        product_importance = st.selectbox(
            "Tingkat Prioritas Produk (Product Importance)",
            options=["low", "medium", "high"],
            help="Kategori prioritas penanganan produk."
        )
        gender = st.selectbox(
            "Jenis Kelamin Pelanggan (Gender)",
            options=["F", "M"]
        )
        customer_rating = st.slider(
            "Rating Pelanggan (1 sampai 5)",
            min_value=1, max_value=5, value=3
        )

    with col2:
        cost_of_product = st.number_input(
            "Harga Produk dalam USD (Cost of the Product)",
            min_value=1, max_value=1000, value=180, step=1
        )
        discount_offered = st.slider(
            "Besaran Diskon (%) (Discount Offered)",
            min_value=0, max_value=70, value=15,
            help="Fitur paling berpengaruh terhadap risiko keterlambatan."
        )
        weight_in_gms = st.number_input(
            "Berat Paket dalam Gram (Weight in gms)",
            min_value=100, max_value=10000, value=2500, step=50,
            help="Fitur dominan kedua yang memengaruhi kecepatan pengiriman."
        )
        customer_care_calls = st.number_input(
            "Jumlah Panggilan ke CS (Customer Care Calls)",
            min_value=0, max_value=15, value=4, step=1
        )
        prior_purchases = st.number_input(
            "Jumlah Pembelian Sebelumnya (Prior Purchases)",
            min_value=0, max_value=30, value=3, step=1
        )

    submit_btn = st.form_submit_button("Prediksi Risiko Pengiriman", use_container_width=True, type="primary")

# Proses prediksi
if submit_btn:
    input_df = pd.DataFrame([{
        "Warehouse_block": warehouse_block,
        "Mode_of_Shipment": mode_of_shipment,
        "Customer_care_calls": int(customer_care_calls),
        "Customer_rating": int(customer_rating),
        "Cost_of_the_Product": int(cost_of_product),
        "Prior_purchases": int(prior_purchases),
        "Product_importance": product_importance,
        "Gender": gender,
        "Discount_offered": int(discount_offered),
        "Weight_in_gms": int(weight_in_gms),
    }])

    prediksi = int(model.predict(input_df)[0])
    probabilitas = model.predict_proba(input_df)[0]
    prob_tepat_waktu = float(probabilitas[0]) * 100
    prob_terlambat = float(probabilitas[1]) * 100

    st.divider()
    st.subheader("Hasil Prediksi Risiko")

    res_col1, res_col2, res_col3 = st.columns(3)
    with res_col1:
        if prediksi == 1:
            st.error("Status: BERISIKO TERLAMBAT (1)")
        else:
            st.success("Status: DIPREDIKSI TEPAT WAKTU (0)")
    with res_col2:
        st.metric("Probabilitas Terlambat", f"{prob_terlambat:.2f}%")
    with res_col3:
        st.metric("Probabilitas Tepat Waktu", f"{prob_tepat_waktu:.2f}%")

    st.progress(min(max(int(round(prob_terlambat)), 0), 100))

    if prediksi == 1:
        st.warning(
            "**Rekomendasi Tindakan Preventif Gudang:** Paket ini terdeteksi berisiko "
            "mengalami keterlambatan. Prioritaskan proses pengemasan, periksa antrean "
            "pesanan diskon tinggi, atau pertimbangkan pengalihan ke moda pengiriman yang lebih cepat."
        )
    else:
        st.info(
            "**Rekomendasi Operasional:** Paket diprediksi tiba tepat waktu sesuai estimasi. "
            "Lanjutkan proses pengiriman melalui jalur standar operasional gudang."
        )

    with st.expander("Lihat Ringkasan Data Input"):
        st.dataframe(input_df, use_container_width=True)