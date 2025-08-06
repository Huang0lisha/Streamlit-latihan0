import streamlit as st
import sounddevice as sd
import numpy as np
import whisper
import librosa
import matplotlib.pyplot as plt
from helper_xai import analyze_tone, semantic_feedback, xai_explain

st.set_page_config(layout="wide", page_title="Latihan Mandarin AI + XAI")

# Title and introduction
st.title("🗣️ Latihan Percakapan Mandarin Berbasis Explainable AI")
st.markdown("Latihan berbicara + analisis nada & semantik + penjelasan AI (XAI)")

# Sidebar - User metadata
st.sidebar.header("👤 Profil Pengguna")
hsk_level = st.sidebar.selectbox("Pilih Level HSK", ["Pemula", "HSK1", "HSK2", "HSK3", "HSK4"])
nama_pengguna = st.sidebar.text_input("Nama Pengguna")
durasi = st.sidebar.slider("Durasi Rekaman (detik)", 2, 10, 4)


# Step 1: Rekam suara
st.header("🎙️ Rekam Suara")
if st.button("Mulai Rekaman"):
    st.info("Merekam...")
    fs = 16000
    audio = sd.rec(int(durasi * fs), samplerate=fs, channels=1, dtype='float32')
    sd.wait()

    # Konversi ke int16
    audio_int16 = (audio * 32767).astype(np.int16)

    # Simpan sebagai WAV dalam buffer memory
    import soundfile as sf
    import io
    buffer = io.BytesIO()
    sf.write(buffer, audio_int16, samplerate=fs, format='WAV')
    buffer.seek(0)

    # Tampilkan audio
    st.audio(buffer.read(), format='audio/wav')
    st.success("Rekaman selesai!")


    # Step 2: Transkripsi
    st.header("📝 Hasil Transkripsi")
    model = whisper.load_model("base")
    whisper_output = model.transcribe(audio.astype(np.float32).flatten())
    teks_hasil = whisper_output["text"]
    st.text_area("Teks Transkrip:", value=teks_hasil, height=100)

    # Step 3: Evaluasi Nada (Tone)
    st.header("📊 Evaluasi Nada (Tone 1-4 Mandarin)")
    fig = analyze_tone(audio, fs)
    st.pyplot(fig)

    # Step 4: Evaluasi Semantik
    st.header("🧠 Evaluasi Struktur Kalimat & Semantik")
    hasil_semantik = semantic_feedback(teks_hasil, level=hsk_level)
    st.write(hasil_semantik)

    # Step 5: Penjelasan Model (XAI)
    st.header("🔍 Penjelasan Keputusan Model (Explainable AI)")
    fig_xai = xai_explain(teks_hasil)
    st.pyplot(fig_xai)

    # Simpan hasil
    st.download_button("⬇️ Unduh Laporan", "Fitur menyusul (CSV, PDF, dll)", file_name="hasil_latihan.csv")
