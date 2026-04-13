import streamlit as st
import numpy as np
import cv2
from PIL import Image
import os

# Configuration de la page
st.set_page_config(
    page_title="HistoPath AI — Détection Cancer",
    page_icon="🔬",
    layout="wide"
)

# Importer config
import config


@st.cache_resource
def load_model():
    """Charge le modèle sauvegardé (mis en cache)."""
    from tensorflow.keras.models import load_model as keras_load

    model_path = config.BEST_MODEL_PATH
    if not os.path.exists(model_path):
        st.error(f"❌ Modèle introuvable : {model_path}")
        st.info("Exécutez d'abord : `python src/train.py`")
        st.stop()

    return keras_load(model_path)


def preprocess_image(image):
    """Prétraite une image PIL pour le modèle."""
    img_array = np.array(image)

    # Convertir en RGB si nécessaire
    if len(img_array.shape) == 2:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    elif img_array.shape[2] == 4:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)

    # Redimensionner
    img_resized = cv2.resize(img_array,
                              (config.IMAGE_SIZE, config.IMAGE_SIZE),
                              interpolation=cv2.INTER_AREA)

    # Normaliser [0, 1]
    img_normalized = img_resized.astype(np.float32) / 255.0

    # Ajouter la dimension batch
    return np.expand_dims(img_normalized, axis=0)


def main():
    # ---- Header ----
    st.markdown("""
    <div style='text-align: center; padding: 1rem 0;'>
        <h1 style='font-size: 2.5rem;'>🔬 HistoPath AI</h1>
        <p style='font-size: 1.1rem; color: #888;'>
            Détection de cancer par analyse histopathologique
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ---- Sidebar ----
    with st.sidebar:
        st.header("⚙️ Paramètres")
        st.markdown(f"""
        - **Taille image** : {config.IMAGE_SIZE}×{config.IMAGE_SIZE}
        - **Modèle** : `best_model.keras`
        - **Seuil** : 0.50
        """)

        threshold = st.slider("Seuil de décision", 0.0, 1.0, 0.5, 0.05)

        st.divider()
        st.markdown("### 📊 Statistiques du modèle")
        if os.path.exists(config.BEST_MODEL_PATH):
            st.success("✅ Modèle chargé")
        else:
            st.error("❌ Modèle non trouvé")

    # ---- Upload ----
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📤 Upload d'image")
        uploaded_file = st.file_uploader(
            "Glissez-déposez une image histopathologique",
            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
            help="Formats acceptés : JPG, PNG, BMP, TIFF"
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Image uploadée", use_container_width=True)
            st.caption(f"Dimensions : {image.size[0]}×{image.size[1]} px")

    with col2:
        st.subheader("🎯 Prédiction")

        if uploaded_file is not None:
            model = load_model()

            with st.spinner("Analyse en cours..."):
                # Prétraitement
                processed = preprocess_image(image)

                # Prédiction
                prediction = model.predict(processed, verbose=0)[0][0]

                # Interprétation
                is_cancer = prediction > threshold
                confidence = prediction if is_cancer else (1 - prediction)
                label = "🔴 CANCER DÉTECTÉ" if is_cancer else "🟢 NORMAL"
                color = "#e74c3c" if is_cancer else "#2ecc71"

            # Affichage du résultat
            st.markdown(f"""
            <div style='
                text-align: center;
                padding: 2rem;
                border-radius: 1rem;
                background: {color}15;
                border: 2px solid {color};
                margin: 1rem 0;
            '>
                <h2 style='color: {color}; margin: 0;'>{label}</h2>
                <p style='font-size: 2.5rem; font-weight: bold; color: {color}; margin: 0.5rem 0;'>
                    {confidence:.1%}
                </p>
                <p style='color: #888;'>Score de confiance</p>
            </div>
            """, unsafe_allow_html=True)

            # Jauge de confiance
            st.progress(float(confidence))

            # Détails
            with st.expander("📋 Détails techniques"):
                st.json({
                    "score_brut": float(prediction),
                    "seuil": threshold,
                    "classe_prédite": "cancer" if is_cancer else "normal",
                    "confiance": f"{confidence:.4f}",
                    "taille_entrée": f"{config.IMAGE_SIZE}x{config.IMAGE_SIZE}x3"
                })
        else:
            st.info("👈 Uploadez une image pour obtenir une prédiction.")

    # ---- Footer ----
    st.divider()
    st.markdown("""
    <div style='text-align: center; color: #666; font-size: 0.85rem;'>
        <p>⚠️ Cet outil est à usage éducatif uniquement.
        Il ne remplace pas un diagnostic médical professionnel.</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()