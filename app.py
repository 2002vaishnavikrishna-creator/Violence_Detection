import streamlit as st
import torch
import torch.nn as nn
import cv2
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
import tensorflow as tf
import tempfile

# ✅ Streamlit Page Config with dark theme
st.set_page_config(
    page_title="Violence Detection System",
    layout="wide",
    page_icon="🚀"
)

# Enhanced dark theme with highlighted elements
st.markdown(
    """
    <style>
        /* Base dark theme */
        .stApp {
            background-color: #0E1117;
        }

        /* Enhanced text highlighting */
        .title { 
            font-size: 3.5rem; 
            color: #00FFD1; 
            text-align: center; 
            text-shadow: 0 0 15px #00FFD1, 0 0 30px #00FFD1;
            margin-bottom: 1rem;
            font-weight: 800;
        }
        .subtitle { 
            font-size: 1.4rem; 
            color: #A0C4FF; 
            text-align: center;
            margin-bottom: 2rem;
            text-shadow: 0 0 10px #A0C4FF;
            font-weight: 600;
        }

        /* Highlighted upload box */
        .stFileUploader>div>div {
            border: 2px solid #00FFD1 !important;
            border-radius: 10px !important;
            background-color: rgba(0, 255, 209, 0.1) !important;
            padding: 20px !important;
            box-shadow: 0 0 15px rgba(0, 255, 209, 0.5);
        }
        .stFileUploader>div>div>div>div {
            color: white !important;
            font-size: 1.2rem !important;
            font-weight: 500 !important;
        }
        .stFileUploader>div>div>div>small {
            color: #A0C4FF !important;
            font-size: 1rem !important;
        }

        /* Enhanced buttons */
        .stButton>button {
            background-color: #00FFD1; 
            color: black !important; 
            font-size: 1.5rem;
            padding: 12px 35px; 
            border: none; 
            border-radius: 10px;
            cursor: pointer; 
            transition: all 0.3s; 
            text-shadow: 0 0 5px black;
            margin: 0 auto;
            display: block;
            font-weight: 700;
            box-shadow: 0 0 15px rgba(0, 255, 209, 0.7);
        }
        .stButton>button:hover { 
            background-color: #008F7A; 
            transform: scale(1.1); 
            box-shadow: 0 0 25px rgba(0, 255, 209, 0.9);
        }

        /* Enhanced section headers */
        .stMarkdown h2 {
            color: #00FFD1;
            text-shadow: 0 0 10px #00FFD1;
            font-weight: 700;
            border-bottom: 2px solid #00FFD1;
            padding-bottom: 5px;
            display: inline-block;
        }

        /* Enhanced alerts */
        .stAlert {
            background-color: rgba(14, 17, 23, 0.9) !important;
            border-left: 4px solid #00FFD1 !important;
            box-shadow: 0 0 15px rgba(0, 255, 209, 0.3);
        }

        /* Spinner color */
        .stSpinner>div>div {
            border-top-color: #00FFD1 !important;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# ✅ Load Pretrained ResNet50
resnet_model = ResNet50(weights="imagenet", include_top=False, pooling="avg")

# ✅ Load Trained LSTM Model
MODEL_PATH = r"C:\\Users\\hp\\Desktop\\VIOLENCE\\violence_detection_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)


# ✅ Function to Extract Frames (updated to return original frames)
def extract_frames(video_path, num_frames=20):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = []
    original_frames = []  # Store original frames

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            original_frames.append(frame.copy())  # Store original frame
            frame = cv2.resize(frame, (150, 150))
            frames.append(frame)
    cap.release()

    return np.array(frames), frame_indices.tolist() if frames else ([], []), original_frames


# ✅ Function to Classify Video (updated to return original frames)
def classify_video(video_path):
    frames, _, original_frames = extract_frames(video_path, num_frames=20)
    if frames.size == 0:
        st.error("⚠️ Unable to extract frames. Ensure the video is valid.")
        return "Unknown", 0.0, [], []

    frames = preprocess_input(frames)
    features = resnet_model.predict(frames)
    features = np.expand_dims(features, axis=0)

    prediction = model.predict(features)
    confidence = float(prediction[0][0])
    result = "Violence" if confidence > 0.5 else "Normal"
    return result, confidence, frames, original_frames


# ✅ Home Page
def home_page():
    st.markdown("<div class='title'>🚀 VIOLENCE DETECTION SYSTEM</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>AI-POWERED VIDEO ANALYSIS FOR VIOLENCE DETECTION</div>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("START ANALYSIS", key="start_button"):
            st.session_state.page = "upload"
            st.rerun()


# ✅ Upload Page
def upload_page():
    st.markdown("<div class='title'>🔍 VIDEO ANALYSIS</div>", unsafe_allow_html=True)

    if st.button("← BACK TO HOME"):
        st.session_state.page = "home"
        st.rerun()

    # Enhanced file uploader with custom text
    st.markdown(
        """
        <div style="text-align: center; margin-bottom: 1rem; font-size: 1.2rem; color: #A0C4FF;">
            UPLOAD YOUR VIDEO FILE FOR ANALYSIS
        </div>
        """,
        unsafe_allow_html=True
    )
    uploaded_file = st.file_uploader(
        "Drag and drop video here or click to browse",
        type=["avi", "mp4", "mov"],
        label_visibility="collapsed"
    )

    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False) as temp_file:
            temp_file.write(uploaded_file.read())
            temp_file_path = temp_file.name

        with st.spinner("🔍 ANALYZING VIDEO CONTENT..."):
            result, confidence, frames, original_frames = classify_video(temp_file_path)

        # Enhanced result display
        st.subheader("ANALYSIS RESULT")
        result_container = st.container()
        if result == "Violence":
            result_container.error(f"""
            🚨 **VIOLENCE DETECTED**  
            **Confidence:** {confidence:.2%}
            """)
        else:
            result_container.success(f"""
            ✅ **NORMAL CONTENT**  
            **Confidence:** {confidence:.2%}
            """)

        # ✅ Confidence Gauge with enhanced styling
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence * 100,
            title={'text': "VIOLENCE CONFIDENCE %", 'font': {'size': 20}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#00FFD1"},
                'bar': {'color': "red" if confidence > 0.5 else "green"},
                'steps': [
                    {'range': [0, 50], 'color': "lightgreen"},
                    {'range': [50, 100], 'color': "red"}
                ],
                'threshold': {
                    'line': {'color': "white", 'width': 4},
                    'thickness': 0.75,
                    'value': confidence * 100
                }
            }
        ))
        fig.update_layout(
            font={'color': "white", 'family': "Arial"},
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, use_container_width=True)

        # ✅ Original Video Frames Display
        if len(original_frames) > 0:
            st.subheader("ORIGINAL VIDEO FRAMES USED FOR ANALYSIS")
            # Calculate how many rows we need (5 frames per row)
            num_frames = len(original_frames)
            rows = (num_frames + 4) // 5  # Round up division

            # Create a figure with the appropriate number of rows
            fig, axes = plt.subplots(rows, 5, figsize=(15, 3 * rows))
            fig.patch.set_facecolor('#0E1117')

            if rows == 1:
                axes = [axes]  # Ensure axes is always 2D

            for idx, ax in enumerate(np.array(axes).flat):
                if idx < num_frames:
                    ax.imshow(cv2.cvtColor(original_frames[idx], cv2.COLOR_BGR2RGB))
                    ax.axis("off")
                    ax.set_facecolor('#0E1117')
                else:
                    ax.axis("off")  # Hide empty subplots

            plt.tight_layout()
            st.pyplot(fig)


# ✅ Main Function
def main():
    if "page" not in st.session_state:
        st.session_state.page = "home"

    if st.session_state.page == "upload":
        upload_page()
    else:
        home_page()


# ✅ Run App
if __name__ == "__main__":
    main()