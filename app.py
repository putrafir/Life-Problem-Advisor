import streamlit as st
import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATASET_PATH = "cases_dataset.csv"

# ======================
# LOAD DATA
# ======================
df = pd.read_csv(DATASET_PATH)

if "recommended_case" not in st.session_state:
    st.session_state.recommended_case = None

if "recommended_score" not in st.session_state:
    st.session_state.recommended_score = None

# ======================
# CBR Retrieval Function
# ======================
def retrieve_solution(user_category, user_stress, user_context):
    # Vectorize context text
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(df["context"])
    user_vec = vectorizer.transform([user_context])

    # Text similarity (context)
    text_sim = cosine_similarity(user_vec, tfidf_matrix)[0]

    scores = []

    for i, row in df.iterrows():
        # 1. Text similarity
        context_score = text_sim[i]

        # 2. Category similarity (exact match = +0.3)
        category_score = 0.3 if row["category"] == user_category else 0

        # 3. Stress level closeness (difference → score)
        stress_diff = abs(row["stress_level"] - user_stress)
        stress_score = max(0, 1 - (stress_diff / 10)) * 0.3  # weight 0.3

        # Total final score
        total_score = (context_score * 0.6) + category_score + stress_score

        scores.append((total_score, i))

    # Ambil skor tertinggi
    best_score, best_idx = max(scores, key=lambda x: x[0])

    return df.iloc[best_idx], best_score


# ======================
# STREAMLIT UI
# ======================
st.title("🧠 CBR Problem Solver – Berdasarkan Dataset Kamu")

tab1, tab2 = st.tabs(["🔍 Cari Solusi", "➕ Tambah Kasus Baru"])

# ======================
# TAB 1 – CARI SOLUSI
# ======================
with tab1:
    st.subheader("Cari Solusi Berdasarkan Masalahmu")

    user_category = st.selectbox("Kategori Masalah", df["category"].unique())
    user_stress = st.slider("Seberapa berat stres kamu? (1–10)", 1, 10, 5)
    user_context = st.text_area("Ceritakan konteks masalahmu:")

    if st.button("Temukan Solusi"):
        if user_context.strip() == "":
            st.warning("Isi konteks masalah dulu ya.")
        else:
            best_case, score = retrieve_solution(
                user_category, float(user_stress), user_context
            )

            # Simpan ke session_state
            st.session_state.recommended_case = best_case
            st.session_state.recommended_score = score
            st.session_state.edited_solution = best_case["solution"]

    # ===============================
    # TAMPILKAN HASIL JIKA ADA
    # ===============================
    if st.session_state.recommended_case is not None:
        best_case = st.session_state.recommended_case
        score = st.session_state.recommended_score

        st.success("Solusi terbaik yang ditemukan:")
        
        # ✨ SOLUSI BISA DIEDIT
        edited_solution = st.text_area(
            "✏️ Edit solusi sebelum disimpan (opsional):",
            value=st.session_state.edited_solution,
            height=120
        )

        st.session_state.edited_solution = edited_solution

        st.write("---")
        st.write("🎯 *Kasus referensi dari dataset:*")
        st.write(f"- **Kategori:** {best_case['category']}")
        st.write(f"- **Tingkat stres:** {best_case['stress_level']}")
        st.write(f"- **Context mirip:** {best_case['context']}")
        st.write(f"- **Success rate solusi:** {best_case['success_rate']}%")
        st.write(f"- **Skor kemiripan:** {round(score, 3)}")

        st.write("---")

        # ===============================
        # TOMBOL SIMPAN KASUS BARU
        # ===============================
        if st.button("💾 Simpan Kasus Ini ke Dataset"):
            new_case = pd.DataFrame({
                "category": [user_category],
                "stress_level": [float(user_stress)],
                "context": [user_context],
                "solution": [st.session_state.edited_solution],
                "success_rate": [best_case["success_rate"]]
            })

            df = pd.concat([df, new_case], ignore_index=True)
            df.to_csv(DATASET_PATH, index=False)

            st.success("✅ Kasus baru berhasil disimpan ke dataset!")   


# ======================
# TAB 2 – TAMBAH KASUS BARU
# ======================
with tab2:
    st.subheader("Tambahkan Kasus Baru")

    new_category = st.selectbox("Kategori", df["category"].unique())
    new_stress = st.number_input("Tingkat Stres (1–10)", 1, 10, 5)
    new_context = st.text_area("Context (cerita masalah)")
    new_solution = st.text_area("Solusi")
    new_success = st.number_input("Success Rate (%)", 1, 100, 70)

    if st.button("Simpan Kasus"):
        if new_context.strip() == "" or new_solution.strip() == "":
            st.warning("Context dan solusi wajib diisi.")
        else:
            new_row = pd.DataFrame({
                "category": [new_category],
                "stress_level": [float(new_stress)],
                "context": [new_context],
                "solution": [new_solution],
                "success_rate": [float(new_success)]
            })

            df = pd.concat([df, new_row], ignore_index=True)
            df.to_csv(DATASET_PATH, index=False)

            st.success("Kasus baru berhasil ditambahkan!")