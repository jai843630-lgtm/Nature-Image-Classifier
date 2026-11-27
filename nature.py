import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = Path("nature_classifier.keras")
CLASS_NAMES_PATH = Path("class_names.json")
IMAGE_SIZE = (64, 64)

st.set_page_config(page_title="Nature Image Classifier", page_icon="🌿", layout="centered")
st.title("🌿 Nature Image Classifier")
st.write("Train the CNN on a folder-based image dataset, then upload an image to classify it.")

# Keep the model and class names available between Streamlit reruns.
if "model" not in st.session_state:
    st.session_state.model = None
if "class_names" not in st.session_state:
    st.session_state.class_names = None


def build_model(number_of_classes: int) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(64, 64, 3)),
        tf.keras.layers.Rescaling(1.0 / 255),
        tf.keras.layers.Conv2D(16, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(number_of_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


with st.sidebar:
    st.header("Model training")
    train_dir = st.text_input("Training dataset folder", value="./Train")
    epochs = st.number_input("Epochs", min_value=1, max_value=500, value=100, step=1)
    batch_size = st.number_input("Batch size", min_value=1, max_value=64, value=2, step=1)
    train_clicked = st.button("Train model", type="primary", use_container_width=True)

    st.divider()
    st.caption("Expected dataset structure:")
    st.code(
        "Train/\\n"
        "  Forest/\\n"
        "    image1.jpg\\n"
        "  Mountain/\\n"
        "    image2.jpg\\n"
        "  ...",
        language="text",
    )

if train_clicked:
    dataset_path = Path(train_dir).expanduser()
    if not dataset_path.is_dir():
        st.error(f"Dataset folder not found: {dataset_path.resolve()}")
    else:
        try:
            with st.spinner("Loading images and training the CNN..."):
                train_data = tf.keras.utils.image_dataset_from_directory(
                    str(dataset_path),
                    image_size=IMAGE_SIZE,
                    batch_size=int(batch_size),
                    label_mode="int",
                    shuffle=True,
                )
                class_names = train_data.class_names
                model = build_model(len(class_names))
                history = model.fit(train_data, epochs=int(epochs), verbose=1)
                model.save(MODEL_PATH)
                CLASS_NAMES_PATH.write_text(
                    json.dumps(class_names, indent=2), encoding="utf-8"
                )
                st.session_state.model = model
                st.session_state.class_names = class_names

            st.success("Training complete. Model saved as nature_classifier.keras.")
            final_accuracy = history.history.get("accuracy", [None])[-1]
            if final_accuracy is not None:
                st.metric("Final training accuracy", f"{final_accuracy:.2%}")
            st.write("Classes:", ", ".join(class_names))
        except Exception as exc:
            st.exception(exc)

# Load a previously trained model when the app starts or reruns.
if st.session_state.model is None and MODEL_PATH.exists():
    try:
        st.session_state.model = tf.keras.models.load_model(MODEL_PATH)
        if CLASS_NAMES_PATH.exists():
            st.session_state.class_names = json.loads(
                CLASS_NAMES_PATH.read_text(encoding="utf-8")
            )
    except Exception as exc:
        st.warning(f"Could not load the saved model: {exc}")

st.divider()
st.header("Make a prediction")
uploaded_file = st.file_uploader(
    "Upload a nature image",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    if st.session_state.model is None or st.session_state.class_names is None:
        st.info("Train a model first, or place both nature_classifier.keras and class_names.json beside app.py.")
    elif st.button("Classify image", type="primary"):
        with st.spinner("Classifying..."):
            resized = image.resize(IMAGE_SIZE)
            image_array = tf.keras.utils.img_to_array(resized)
            batch = tf.expand_dims(image_array, axis=0)
            probabilities = st.session_state.model.predict(batch, verbose=0)[0]
            predicted_index = int(np.argmax(probabilities))
            predicted_class = st.session_state.class_names[predicted_index]

        st.success(f"Prediction: **{predicted_class}**")
        st.write(f"Confidence: **{probabilities[predicted_index]:.2%}**")
        st.subheader("Class probabilities")
        for class_name, probability in sorted(
            zip(st.session_state.class_names, probabilities),
            key=lambda item: item[1],
            reverse=True,
        ):
            st.write(f"{class_name}: {probability:.2%}")
            st.progress(float(probability))
