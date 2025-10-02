import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title = "Classification Jeruk",
    page_icon = "🍊"
)

model = joblib.load("best_model.joblib")

st.title("🍊 Klasifikasi Kualitas Jeruk")
st.markdown("Aplikasi machine learning untuk klasifikasi kualitas jeruk")

# Numerik
diameter = st.slider("Diameter Jeruk", 4.0, 10.0, 7.5, 0.1)
berat = st.slider("Berat Jeruk", 100, 300, 200, 1)
tebal_kulit = st.slider("Tebal Kulit Jeruk", 0.2, 1.5, 0.5, 0.01)
kadar_gula = st.slider("Kadar Gula Jeruk", 5.0, 15.0, 11.0, 0.1)

# Kategorikal
asal_daerah = st.pills("Asal Daerah Jeruk", ["Jawa Tengah", "Jawa Barat", "Kalimantan"], default="Jawa Tengah")
warna = st.pills("Warna Jeruk",["hijau", "kuning", "oranye"], default="hijau")
musim_panen = st.pills("Musim Panen Jeruk", ["hujan", "kemarau"], default="hujan")

if st.button("Prediksi Kualitas", type="primary"):
    data_baru = pd.DataFrame([[diameter, berat, tebal_kulit, kadar_gula, asal_daerah, warna, musim_panen]],
                            columns=["diameter","berat","tebal_kulit","kadar_gula","asal_daerah","warna","musim_panen"])
    prediksi = model.predict(data_baru)[0]
    presentase = max(model.predict_proba(data_baru)[0])
    if prediksi == "Bagus":
        st.success(f"Model memprediksi **{prediksi}** dengan tingkat keyakinan **{presentase*100:.2f}%**")
    elif prediksi == "Sedang":
        st.warning(f"Model memprediksi **{prediksi}** dengan tingkat keyakinan **{presentase*100:.2f}%**")
    else :
        st.error(f"Model memprediksi **{prediksi}** dengan tingkat keyakinan **{presentase*100:.2f}%**")
    
    st.markdown("**Hasil Prediksi :**")
    a,b = st.columns(2)
    a.metric("Prediksi", str(prediksi), delta=None, border=True)
    b.metric("Prediksi", f"{presentase*100:.2f}%", delta=None, border=True)

    proba_df = pd.DataFrame(
        model.predict_proba(data_baru),
        columns=model.classes_
    )
    st.markdown("**Probalitas Kualitas Kurma**")
    st.bar_chart(proba_df.T)

    st.balloons()

st.divider()
st.caption("Dibuat dengan 🍊 **oleh Fahmi Dwi Santoso**")