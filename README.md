# Prediksi Keterlambatan Pengiriman Paket E-Commerce

Aplikasi web berbasis Python Streamlit untuk mendeteksi risiko keterlambatan pengiriman paket logistik e-commerce menggunakan model Machine Learning Random Forest Classifier (Tuned) dengan pendekatan CRISP-DM.

## Identitas Mahasiswa

- **Nama:** Dika Kurniawan
- **NPM:** 202343501429
- **Kelas:** R7R
- **Mata Kuliah:** Machine Learning (Tugas Besar Part 3)

## Struktur Proyek

- `app.py`: Source code utama antarmuka pengguna (UI) Streamlit dan integrasi pemanggilan model.
- `model_pengiriman_ecommerce.joblib`: File model Pipeline (StandardScaler, OneHotEncoder, dan Random Forest Classifier Tuned) hasil pelatihan di Google Colab pada Part 2.
- `requirements.txt`: Daftar dependensi library Python untuk menjalankan aplikasi.

## Ringkasan Model

- **Dataset:** E-Commerce Shipping Data dari Kaggle (10.999 baris, 12 kolom).
- **Algoritma Final:** Random Forest Classifier (Tuned dengan GridSearchCV Stratified 5-Fold).
- **Status Model:** Goodfit (Train Accuracy 0,7017, Test Accuracy 0,6718, Gap 0,0299).
- **ROC-AUC (Test Set):** 0,7472.

## Cara Menjalankan Secara Lokal

1. Instal seluruh dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
