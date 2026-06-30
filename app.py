import subprocess
import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import tempfile
import os
import json
import librosa
import requests
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from collections import deque
import time
import subprocess

# Page configuration
st.set_page_config(
    page_title="Voice for the Voiceless",
    page_icon="🆘",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS for professional styling with improved contrast and visibility
st.markdown("""
<style>

/* App Background */
.stApp {
    background-color: #f4f7fb;
}

/* Main Container */
.block-container {
    max-width: 1150px;
    padding-top: 2rem;
}

/* Title */
h1 {
    color: #0f172a;
    font-size: 2.4rem;
    font-weight: 700;
    border-bottom: 3px solid #2563eb;
    padding-bottom: 10px;
    margin-bottom: 0.5rem;
}

/* Subtitle */
.subtitle-text {
    color: #475569;
    font-size: 1.05rem;
    margin-bottom: 2rem;
}

/* Primary Info Card */
.info-box {
    background: linear-gradient(to right, #eaf2ff, #f8fbff);
    border-left: 6px solid #2563eb;
    padding: 22px;
    border-radius: 12px;
    color: #1e3a8a;
    box-shadow: 0 4px 10px rgba(0,0,0,0.04);
}

/* Section Cards */
.section-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 6px 14px rgba(0,0,0,0.05);
    transition: 0.2s ease;
}

.section-card:hover {
    transform: translateY(-3px);
}

/* Success */
.success-box {
    background-color: #ecfdf5;
    border-left: 6px solid #16a34a;
    padding: 18px;
    border-radius: 10px;
    color: #065f46;
}

/* Alert */
.alert-box {
    background-color: #fef2f2;
    border-left: 6px solid #dc2626;
    padding: 18px;
    border-radius: 10px;
    color: #7f1d1d;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: white;
    border-right: 1px solid #e2e8f0;
}

/* Sidebar Section Headers */
[data-testid="stSidebar"] h3 {
    color: #1e3a8a;
}

/* Buttons */
.stButton>button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    font-weight: 600;
    padding: 0.6rem 1.3rem;
    border: none;
}

.stButton>button:hover {
    background-color: #1e40af;
}

/* Metrics */
[data-testid="stMetric"] {
    background-color: white;
    padding: 14px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}

/* Footer */
.footer-text {
    text-align: center;
    color: #64748b;
    font-size: 0.9rem;
    margin-top: 35px;
}

</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'detection_history' not in st.session_state:
    st.session_state.detection_history = deque(maxlen=100)
if 'alert_count' not in st.session_state:
    st.session_state.alert_count = 0
if 'models_loaded' not in st.session_state:
    st.session_state.models_loaded = False
if 'last_alert_time' not in st.session_state:
    st.session_state.last_alert_time = None

class DistressDetectionSystem:
    def __init__(self):
        self.facial_model = None
        self.pose_model = None
        self.audio_interpreter = None
        self.audio_input_details = None
        self.audio_output_details = None
        self.audio_labels = []
        self.distress_threshold = 0.6
        self.consecutive_distress_frames = 0
        self.alert_threshold = 5
        
    def load_models(self, facial_model_path, pose_model_path, audio_model_path, audio_labels_path):
        """Load all trained models"""
        try:
            # Load facial expression model
            self.facial_model = keras.models.load_model(facial_model_path, compile=False)
            st.success("✓ Facial Expression Model loaded successfully")
            
            # Load pose detection model
            self.pose_model = keras.models.load_model(pose_model_path, compile=False)
            st.success("✓ Pose Detection Model loaded successfully")
            
            # Load audio model (TFLite)
            self.audio_interpreter = tf.lite.Interpreter(model_path=audio_model_path)
            self.audio_interpreter.allocate_tensors()
            self.audio_input_details = self.audio_interpreter.get_input_details()
            self.audio_output_details = self.audio_interpreter.get_output_details()
            st.success("✓ Audio Detection Model loaded successfully")
            
            # Display audio model details for debugging
            st.info(f"Audio Input Shape: {self.audio_input_details[0]['shape']}")
            st.info(f"Audio Output Shape: {self.audio_output_details[0]['shape']}")
            
            # Load audio labels
            with open(audio_labels_path, 'r') as f:
                self.audio_labels = [line.strip() for line in f.readlines()]
            
            return True
        except Exception as e:
            st.error(f"Error loading models: {str(e)}")
            import traceback
            st.error(traceback.format_exc())
            return False
    
    def preprocess_face(self, frame):
        """Preprocess frame for facial expression detection"""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) > 0:
                x, y, w, h = faces[0]
                face_roi = frame[y:y+h, x:x+w]
                face_resized = cv2.resize(face_roi, (224, 224))
                face_normalized = face_resized / 255.0
                face_batch = np.expand_dims(face_normalized, axis=0)
                return face_batch, (x, y, w, h)
            return None, None
        except Exception as e:
            return None, None
    
    def preprocess_pose(self, frame):
        """Preprocess frame for pose detection"""
        try:
            pose_resized = cv2.resize(frame, (224, 224))
            pose_normalized = pose_resized / 255.0
            pose_batch = np.expand_dims(pose_normalized, axis=0)
            return pose_batch
        except Exception as e:
            return None
    
    def detect_facial_expression(self, frame):
        """Detect facial expression"""
        face_data, face_coords = self.preprocess_face(frame)
        
        if face_data is not None:
            prediction = self.facial_model.predict(face_data, verbose=0)
            distress_prob = prediction[0][0] if prediction.shape[1] == 1 else prediction[0][1]
            return distress_prob, face_coords
        return 0.0, None
    
    def detect_pose(self, frame):
        """Detect pose indicating distress"""
        pose_data = self.preprocess_pose(frame)
        
        if pose_data is not None:
            prediction = self.pose_model.predict(pose_data, verbose=0)
            distress_prob = prediction[0][0] if prediction.shape[1] == 1 else prediction[0][1]
            return distress_prob
        return 0.0
    
    def detect_audio(self, segment):
        """Detect audio distress (assuming raw waveform input at 16000 sr, adjust if needed)"""
        # Normalize segment
        max_abs = np.max(np.abs(segment))
        if max_abs > 0:
            segment = segment / max_abs
        
        # Assume input shape [1, samples], adjust based on st.info output
        input_data = np.expand_dims(segment, axis=0).astype(np.float32)
        
        # If model expects [1, samples, 1], uncomment:
        # input_data = np.expand_dims(input_data, axis=-1)
        
        self.audio_interpreter.set_tensor(self.audio_input_details[0]['index'], input_data)
        self.audio_interpreter.invoke()
        output = self.audio_interpreter.get_tensor(self.audio_output_details[0]['index'])
        
        # Assume multi-class, find max prob for distress-related labels
        distress_keywords = ['cry', 'scream', 'distress', 'pain']  # Adjust based on your labels
        distress_indices = [i for i, label in enumerate(self.audio_labels) if any(kw in label.lower() for kw in distress_keywords)]
        
        if distress_indices:
            distress_prob = np.max(output[0][distress_indices])
        else:
            # Fallback to max prob or binary
            distress_prob = np.max(output[0]) if len(output[0]) > 1 else output[0][0]
        
        return distress_prob
    
    def combine_predictions(self, facial_prob, pose_prob, audio_prob):
        """Combine predictions from all models with weighted average"""
        weights = {
            'facial': 0.4,
            'pose': 0.3,
            'audio': 0.3
        }
        
        combined_score = (
            weights['facial'] * facial_prob +
            weights['pose'] * pose_prob +
            weights['audio'] * audio_prob
        )
        
        return combined_score
    
    def send_telegram_alert(self, bot_token, chat_id, distress_level):
        """Send Telegram alert with spam prevention and extra debugging"""
        try:
            COOLDOWN_SECONDS = 60  # 1 minute cooldown
            now = datetime.now()

            # Cooldown check
            if st.session_state.last_alert_time:
                elapsed = (now - st.session_state.last_alert_time).total_seconds()
                if elapsed < COOLDOWN_SECONDS:
                    st.warning(f"⏳ Alert cooldown: {int(COOLDOWN_SECONDS - elapsed)}s remaining")
                    return False

            url = f"https://api.telegram.org/bot{bot_token}/sendMessage"

            message = (
                "🚨 *CHILD DISTRESS ALERT* 🚨\n\n"
                f"📊 Distress Level: *{distress_level:.1%}*\n"
                f"🕒 Time: {now.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                "⚠️ *Immediate attention required!*"
            )

            payload = {
                "chat_id": str(chat_id).strip(),
                "text": message,
                "parse_mode": "Markdown"
            }

            #st.info(f"Attempting to send alert to chat_id: {chat_id} with token prefix: {bot_token[:10]}...")

            response = requests.post(url, data=payload, timeout=10)

            #st.info(f"Telegram response status: {response.status_code}")
            #st.info(f"Telegram response: {response.text}")

            if response.status_code == 200:
                st.session_state.last_alert_time = now
                st.session_state.alert_count += 1
                return True
            else:
                error_msg = response.json().get('description', 'Unknown error')
                st.error(f"❌ Telegram API Error: {error_msg}")
                st.error(f"Status Code: {response.status_code}")
                return False

        except Exception as e:
            st.error(f"❌ Telegram Alert Error: {str(e)}")
            import traceback
            st.error(traceback.format_exc())
            return False

def process_video(detector, video_path, bot_token, chat_id, progress_bar, status_text):
    """Process video and detect distress (safe audio + fixed scope)"""

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    # Safety check for fps
    if fps == 0:
        fps = 30

    # ----------------------------
    # Audio Configuration
    # ----------------------------
    segment_duration = 2.0  # seconds
    audio_probs = []

    

    audio_path = video_path.replace(".mp4", "_audio.wav")

    try:
        # Extract mono 16kHz audio
        subprocess.run([
        "ffmpeg",
        "-y",
        "-i", video_path,
        "-vn",
        "-ac", "1",
        "-ar", "22050",
        audio_path
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Load audio
        audio_array, sr = librosa.load(audio_path, sr=22050)

        samples_per_segment = int(sr * segment_duration)

        for i in range(0, len(audio_array), samples_per_segment):
            segment = audio_array[i:i + samples_per_segment]
            if len(segment) > 0:
                audio_prob = detector.detect_audio(segment)
            else:
                audio_prob = 0.0
                audio_probs.append(audio_prob)

    except Exception as e:
        st.warning("Video Analysis Result is coming soon!")
        audio_probs = []

    # ----------------------------
    # Frame Processing
    # ----------------------------
    frame_count = 0
    distress_detected = False
    results = []

    

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        progress = frame_count / total_frames
        progress_bar.progress(progress)
        status_text.text(f"Processing frame {frame_count}/{total_frames}")

        # Facial Detection
        facial_prob, face_coords = detector.detect_facial_expression(frame)

        # Pose Detection
        pose_prob = detector.detect_pose(frame)

        # Audio Probability
        current_time = frame_count / fps
        segment_index = int(current_time / segment_duration)

        audio_prob = (
            audio_probs[segment_index]
            if segment_index < len(audio_probs)
            else 0.0
        )

        # Combine
        combined_score = detector.combine_predictions(
            facial_prob,
            pose_prob,
            audio_prob
        )

        is_distress = combined_score > detector.distress_threshold

        if is_distress:
            detector.consecutive_distress_frames += 1
        else:
            detector.consecutive_distress_frames = 0

        
        
        # Telegram Alert
        if (
            detector.consecutive_distress_frames >= detector.alert_threshold
            and not distress_detected
            and bot_token
            and chat_id
        ):
            success = detector.send_telegram_alert(
                bot_token,
                chat_id,
                combined_score
            )
            if success:
                st.success("✅ TELEGRAM ALERT SENT TO CAREGIVER!")
                distress_detected = True

        # Store results
        results.append({
            'frame': frame_count,
            'timestamp': frame_count / fps,
            'facial_prob': facial_prob,
            'pose_prob': pose_prob,
            'audio_prob': audio_prob,
            'combined_score': combined_score,
            'is_distress': is_distress
        })

        st.session_state.detection_history.append({
            'timestamp': datetime.now(),
            'score': combined_score,
            'status': 'Distress' if is_distress else 'Neutral'
        })

    cap.release()
    return results, distress_detected



def create_timeline_chart(results):
    """Create timeline visualization of detection results"""
    if not results:
        return None
    
    timestamps = [r['timestamp'] for r in results]
    combined_scores = [r['combined_score'] for r in results]
    facial_scores = [r['facial_prob'] for r in results]
    pose_scores = [r['pose_prob'] for r in results]
    audio_scores = [r['audio_prob'] for r in results]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=timestamps,
        y=combined_scores,
        mode='lines',
        name='Combined Score',
        line=dict(color='#3b82f6', width=3),
        fill='tozeroy',
        fillcolor='rgba(59, 130, 246, 0.1)'
    ))
    
    fig.add_trace(go.Scatter(
        x=timestamps,
        y=facial_scores,
        mode='lines',
        name='Facial Expression',
        line=dict(color='#1d4ed8', width=3)

    ))
    
    fig.add_trace(go.Scatter(
        x=timestamps,
        y=pose_scores,
        mode='lines',
        name='Pose Analysis',
        line=dict(color='#1d4ed8', width=3)
    ))
    
    fig.add_trace(go.Scatter(
        x=timestamps,
        y=audio_scores,
        mode='lines',
        name='Audio Detection',
        line=dict(color='#1d4ed8', width=3)
    ))
    
    fig.add_hline(y=0.6, line_dash="dash", line_color="red", 
                  annotation_text="Distress Threshold")
    
    fig.update_layout(
        title=dict(text="Distress Probability Over Time", x=0.01, xanchor='left'),
        xaxis_title="Time (seconds)",
        yaxis_title="Probability",
        yaxis_range=[0, 1],
        hovermode='x unified',
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(family="Segoe UI, sans-serif"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    return fig


def main():
    # Header
    st.markdown("""
    <div class='info-box'>
    <h3>Voice for the Voiceless</h3>
    <p>
    AI-powered system that monitors facial expressions, body posture, and audio signals 
    to detect distress in non-verbal children.
    </p>
    </div>
    """, unsafe_allow_html=True)

    
    # Sidebar
    with st.sidebar:
        st.markdown("### ⚙️ System Configuration")
        st.markdown("---")
        
        st.markdown("#### 📁 Model Files")
        facial_model_file = st.file_uploader("Facial Expression Model (.h5)", type=['h5'], key="facial")
        pose_model_file = st.file_uploader("Pose Detection Model (.h5)", type=['h5'], key="pose")
        audio_model_file = st.file_uploader("Audio Model (.tflite)", type=['tflite'], key="audio")
        audio_labels_file = st.file_uploader("Audio Labels (.txt)", type=['txt'], key="labels")
        
        st.markdown("---")
        st.markdown("#### 📲 Telegram Alert Configuration")
        
        with st.expander("ℹ️ How to get Bot Token & Chat ID"):
            st.markdown("""
            **Get Bot Token:**
            1. Open Telegram
            2. Search for @BotFather
            3. Send `/newbot` and follow instructions
            4. Copy the bot token
            
            **Get Chat ID:**
            1. Search for @userinfobot
            2. Start the bot
            3. Copy your chat ID (it should be a number, possibly starting with - if group)
            """)
        
        bot_token = st.text_input(
            "Telegram Bot Token",
            type="password",
            help="Get from @BotFather",
            placeholder="123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11"
        )
        
        chat_id = st.text_input(
            "Telegram Chat ID",
            help="Get from @userinfobot",
            placeholder="123456789"
        )
        
        # Test alert button
        if st.button("🔔 Test Telegram Alert", use_container_width=True):
            if bot_token and chat_id:
                if 'detector' not in st.session_state:
                    st.session_state.detector = DistressDetectionSystem()
                
                with st.spinner("Sending test alert..."):
                    success = st.session_state.detector.send_telegram_alert(
                        bot_token=bot_token,
                        chat_id=chat_id,
                        distress_level=0.99
                    )
                    if success:
                        st.success("✅ Test alert sent! Check Telegram 📱")
                    else:
                        st.error("❌ Failed to send alert. Check your credentials and ensure chat_id is correct (numeric).")
            else:
                st.error("⚠️ Please enter both Bot Token and Chat ID")
        
        st.markdown("---")
        st.markdown("#### 🎯 Detection Settings")
        
        distress_threshold = st.slider(
            "Distress Threshold", 
            0.0, 1.0, 0.6, 0.05,
            help="Minimum confidence to classify as distress"
        )
        
        alert_frames = st.slider(
            "Alert Frame Threshold", 
            1, 10, 5,
            help="Consecutive distress frames before alert"
        )
        
        st.markdown("---")
        
        # Load models button
        if st.button("🔄 Load Models", use_container_width=True):
            if all([facial_model_file, pose_model_file, audio_model_file, audio_labels_file]):
                with st.spinner("Loading models..."):
                    with tempfile.TemporaryDirectory() as tmpdir:
                        facial_path = os.path.join(tmpdir, "facial_model.h5")
                        pose_path = os.path.join(tmpdir, "pose_model.h5")
                        audio_path = os.path.join(tmpdir, "audio_model.tflite")
                        labels_path = os.path.join(tmpdir, "labels.txt")
                        
                        with open(facial_path, 'wb') as f:
                            f.write(facial_model_file.read())
                        with open(pose_path, 'wb') as f:
                            f.write(pose_model_file.read())
                        with open(audio_path, 'wb') as f:
                            f.write(audio_model_file.read())
                        with open(labels_path, 'wb') as f:
                            f.write(audio_labels_file.read())
                        
                        detector = DistressDetectionSystem()
                        detector.distress_threshold = distress_threshold
                        detector.alert_threshold = alert_frames
                        
                        if detector.load_models(facial_path, pose_path, audio_path, labels_path):
                            st.session_state.detector = detector
                            st.session_state.models_loaded = True
                            st.balloons()
            else:
                st.error("⚠️ Please upload all required model files")
        
        st.markdown("---")
        st.markdown("#### 📊 System Statistics")
        st.metric("Total Alerts Sent", st.session_state.alert_count)
        st.metric("Detection History", len(st.session_state.detection_history))
    
    # Main content
    if not st.session_state.models_loaded:
        st.markdown("""
            <div class='info-box'>
                <h3>👋 Welcome to Voice for the Voiceless</h3>
                <p>This system uses advanced AI models to detect distress in non-verbal children with cerebral palsy.</p>
                <p><strong>Getting Started:</strong></p>
                <ol>
                    <li>Upload your trained models in the sidebar (Facial, Pose, and Audio models)</li>
                    <li>Configure Telegram bot for mobile alerts</li>
                    <li>Adjust detection settings as needed</li>
                    <li>Click "Load Models" to initialize the system</li>
                    <li>Upload a video to begin analysis</li>
                </ol>
            </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            <div class='section-card'>
            <h3>🧠 AI Monitoring Modules</h3>
            <ul>
                <li><strong>Facial Expression Analysis</strong></li>
                <li><strong>Pose Behavior Analysis</strong></li>
                <li><strong>Audio Distress Detection</strong></li>
            </ul>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class='section-card'>
            <h3>🚨 Alert System</h3>
            <ul>
                <li><strong>Real-time caregiver notifications</strong></li>
                <li><strong>Multi-frame confirmation</strong></li>
                <li><strong>Adjustable clinical threshold</strong></li>
            </ul>
            </div>
            """, unsafe_allow_html=True)
    else:
        
        st.markdown("### 📹 Video Analysis")
        video_file = st.file_uploader("Upload Video for Analysis", type=['mp4', 'avi', 'mov', 'mkv'])
        
        if video_file is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                tmp_file.write(video_file.read())
                video_path = tmp_file.name
            
            
            
            if st.button("🚀 Start Analysis", use_container_width=True):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                
                with st.spinner("Analyzing video..."):
                    results, distress_detected = process_video(
                        st.session_state.detector,
                        video_path,
                        bot_token,
                        chat_id,
                        progress_bar,
                        status_text
                        
                        
                    )
                
                status_text.text("✅ Analysis Complete!")
                
                st.markdown("---")
                st.markdown("### 📊 Analysis Results")
                
                if distress_detected:
                    st.markdown("""
                        <div class='alert-box'>
                            <h3>🚨 DISTRESS DETECTED</h3>
                            <p>The system has detected sustained distress signals. Alert has been sent to caregiver.</p>
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                        <div class='success-box'>
                            <h3>✅ No Significant Distress</h3>
                            <p>The child appears to be in a neutral or comfortable state throughout the video.</p>
                        </div>
                    """, unsafe_allow_html=True)
                
                col1, col2, col3, col4 = st.columns(4)
                
                total_frames = len(results)
                distress_frames = sum(1 for r in results if r['is_distress'])
                avg_score = np.mean([r['combined_score'] for r in results])
                max_score = max([r['combined_score'] for r in results])
                
                col1.metric("Total Frames", total_frames)
                col2.metric("Distress Frames", distress_frames, 
                           f"{(distress_frames/total_frames*100):.1f}%")
                col3.metric("Average Score", f"{avg_score:.2%}")
                col4.metric("Peak Score", f"{max_score:.2%}")
                
                st.markdown("### 📈 Detection Timeline")
                timeline_fig = create_timeline_chart(results)
                if timeline_fig:
                    st.plotly_chart(timeline_fig, use_container_width=True)
                
                with st.expander("📋 View Detailed Frame Analysis"):
                    import pandas as pd
                    df = pd.DataFrame(results)
                    df['timestamp'] = df['timestamp'].apply(lambda x: f"{x:.2f}s")
                    df['facial_prob'] = df['facial_prob'].apply(lambda x: f"{x:.2%}")
                    df['pose_prob'] = df['pose_prob'].apply(lambda x: f"{x:.2%}")
                    df['audio_prob'] = df['audio_prob'].apply(lambda x: f"{x:.2%}")
                    df['combined_score'] = df['combined_score'].apply(lambda x: f"{x:.2%}")
                    df['status'] = df['is_distress'].apply(lambda x: '🚨 Distress' if x else '✅ Neutral')
                    
                    st.dataframe(df[['frame', 'timestamp', 'facial_prob', 'pose_prob', 'audio_prob', 
                                    'combined_score', 'status']], use_container_width=True)
                
                
                
                
                os.unlink(video_path)
    
    st.markdown("---")
    st.markdown("""
        <div class='footer-text'>
        Voice for the Voiceless | Clinical AI Monitoring System <br>
        Designed for caregiver support & early distress detection
        </div>
        """, unsafe_allow_html=True)



if __name__ == "__main__":
    main()
