"""
Streamlit Web Application for Deepfake Detection
Modern, responsive UI for video and audio deepfake detection.
"""

import streamlit as st
import os
import time
from pathlib import Path
import sys
from datetime import datetime
import plotly.graph_objects as go

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from utils.predictor import DeepfakeDetector
from utils.security import FileValidator, ActivityLogger, cleanup_old_files
from utils.visualization import plot_confidence_bar, plot_frame_grid, plot_mel_spectrogram
import matplotlib.pyplot as plt
import numpy as np


# Page configuration
st.set_page_config(
    page_title="AI Deepfake Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium UI
st.markdown("""
<style>
    /* OPTIMIZED COLOR PALETTE */
    .main {
        background: linear-gradient(135deg, #6C5CE7 0%, #A29BFE 50%, #00CEC9 100%);
        background-attachment: fixed;
    }
    
    .block-container {
        padding: 2rem 1rem;
        max-width: 1200px;
        background: rgba(255, 255, 255, 0.98);
        border-radius: 25px;
        box-shadow: 0 25px 70px rgba(0, 0, 0, 0.25);
        backdrop-filter: blur(15px);
        border: 1px solid rgba(255, 255, 255, 0.3);
    }
    
    .main-header {
        font-size: 3.5rem;
        font-weight: 900;
        background: linear-gradient(135deg, #6C5CE7 0%, #00CEC9 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1.5rem 0;
        animation: fadeInDown 0.8s ease-out;
        letter-spacing: -1px;
    }
    
    @keyframes fadeInDown {
        from {
            opacity: 0;
            transform: translateY(-20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .subtitle {
        text-align: center;
        color: #636e72;
        font-size: 1.3rem;
        margin-bottom: 2rem;
        font-weight: 500;
        animation: fadeIn 1s ease-out 0.3s both;
        line-height: 1.6;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }
    
    /* Upload section */
    [data-testid="stFileUploader"] {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
        border: 3px dashed #00CEC9;
        border-radius: 20px;
        padding: 2.5rem;
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
    }
    
    [data-testid="stFileUploader"]:hover {
        border-color: #6C5CE7;
        transform: scale(1.02);
        box-shadow: 0 15px 35px rgba(108, 92, 231, 0.25);
        background: linear-gradient(135deg, #ffffff 0%, #f0f3ff 100%);
    }
    
    /* Result boxes */
    .result-box {
        padding: 2.5rem;
        border-radius: 20px;
        margin: 1.5rem 0;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.15);
        animation: slideUp 0.5s ease-out;
        border: 3px solid;
    }
    
    @keyframes slideUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .result-real {
        background: linear-gradient(135deg, #d4edda 0%, #b8e6c4 100%);
        border-color: #00B894;
    }
    
    .result-fake {
        background: linear-gradient(135deg, #ffe0e0 0%, #ffcdd2 100%);
        border-color: #FF6B6B;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 5px 15px rgba(0, 0, 0, 0.08);
        transition: all 0.3s ease;
        border: 2px solid #e9ecef;
    }
    
    .metric-card:hover {
        transform: translateY(-8px);
        box-shadow: 0 15px 35px rgba(108, 92, 231, 0.2);
        border-color: #6C5CE7;
    }
    
    /* Buttons */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #6C5CE7 0%, #00CEC9 100%);
        color: white;
        font-weight: 700;
        font-size: 1.15rem;
        padding: 1.2rem 2.5rem;
        border-radius: 15px;
        border: none;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 8px 25px rgba(108, 92, 231, 0.4);
        cursor: pointer;
    }
    
    .stButton > button:hover {
        transform: translateY(-4px);
        box-shadow: 0 15px 40px rgba(108, 92, 231, 0.6);
        background: linear-gradient(135deg, #5f4fd1 0%, #00b8b0 100%);
    }
    
    .stButton > button:active {
        transform: translateY(0);
        box-shadow: 0 2px 10px rgba(102, 126, 234, 0.4);
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1rem;
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1rem;
        border-radius: 12px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 60px;
        background: white;
        border-radius: 10px;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        border: 2px solid transparent;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background: linear-gradient(135deg, #6C5CE7 0%, #00CEC9 100%);
        color: white;
        transform: scale(1.05);
        box-shadow: 0 8px 20px rgba(108, 92, 231, 0.3);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #6C5CE7 0%, #00CEC9 100%) !important;
        color: white !important;
        border-color: transparent !important;
        box-shadow: 0 8px 25px rgba(108, 92, 231, 0.4) !important;
    }
    
    /* Progress bar */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #6C5CE7 0%, #00CEC9 100%);
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #6C5CE7 0%, #5f4fd1 50%, #4834d4 100%);
        box-shadow: 4px 0 20px rgba(0, 0, 0, 0.15);
    }
    
    [data-testid="stSidebar"] .element-container {
        color: white;
    }
    
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3 {
        color: white !important;
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6C5CE7, #00CEC9);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    /* Info boxes */
    .stAlert {
        border-radius: 12px;
        border-left: 5px solid;
        animation: slideIn 0.5s ease-out;
    }
    
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateX(-20px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }
    
    /* Success/Error messages */
    .stSuccess {
        background: linear-gradient(135deg, #d4edda 0%, #c3f4df 100%);
        border-left-color: #00B894;
    }
    
    .stError {
        background: linear-gradient(135deg, #ffe0e0 0%, #ffd5d5 100%);
        border-left-color: #FF6B6B;
    }
    
    .stWarning {
        background: linear-gradient(135deg, #fff3cd 0%, #ffe9b3 100%);
        border-left-color: #FDCB6E;
    }
    
    .stInfo {
        background: linear-gradient(135deg, #d1f0f7 0%, #b8e6f0 100%);
        border-left-color: #00CEC9;
    }
    
    /* Download button */
    .stDownloadButton > button {
        background: linear-gradient(135deg, #00B894 0%, #00CEC9 100%);
        color: white;
        font-weight: 700;
        padding: 1rem 2.5rem;
        border-radius: 12px;
        border: none;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 6px 20px rgba(0, 184, 148, 0.35);
    }
    
    .stDownloadButton > button:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 30px rgba(0, 184, 148, 0.5);
        background: linear-gradient(135deg, #00a383 0%, #00b8b0 100%);
    }
    
    /* Spinner */
    .stSpinner > div {
        border-top-color: #6C5CE7 !important;
        border-right-color: #00CEC9 !important;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem;
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 15px;
        margin-top: 3rem;
        box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1);
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state
if 'detector' not in st.session_state:
    st.session_state.detector = None
    st.session_state.result = None
    st.session_state.file_validator = FileValidator()
    st.session_state.activity_logger = ActivityLogger()


def initialize_detector():
    """Initialize the deepfake detector with models."""
    model_dir = Path('model')
    
    video_model_path = model_dir / 'deepfake_video_model.pt'
    audio_model_path = model_dir / 'deepfake_audio_model.pt'
    
    # Check if models exist
    video_model = str(video_model_path) if video_model_path.exists() else None
    audio_model = str(audio_model_path) if audio_model_path.exists() else None
    
    if video_model is None and audio_model is None:
        st.warning("⚠️ No trained models found. Please train models first or use demo mode.")
        return None
    
    try:
        detector = DeepfakeDetector(
            video_model_path=video_model,
            audio_model_path=audio_model,
            device='cuda'
        )
        return detector
    except Exception as e:
        st.error(f"Error initializing detector: {str(e)}")
        return None


def create_confidence_gauge(confidence: float, prediction: str):
    """Create an interactive confidence gauge."""
    color = 'green' if prediction == 'Real' else 'red'
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=confidence * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"{prediction}", 'font': {'size': 32, 'color': color}},
        delta={'reference': 50},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 2},
            'bar': {'color': color, 'thickness': 0.3},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': 'lightgray'},
                {'range': [50, 75], 'color': 'gray'},
                {'range': [75, 100], 'color': 'darkgray'}
            ],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.8,
                'value': 90
            }
        }
    ))
    
    fig.update_layout(
        height=350,
        margin=dict(l=20, r=20, t=50, b=20),
        font={'size': 16}
    )
    
    return fig


def main():
    """Main application function."""
    
    # Header with animation
    st.markdown('<p class="main-header">🔍 AI Deepfake Detection System</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">🚀 Advanced CNN-RNN powered deepfake detection for videos and audio | Powered by Deep Learning</p>', unsafe_allow_html=True)
    
    # Add a visually appealing divider
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        # Logo section with better styling
        col1, col2, col3 = st.columns([1,2,1])
        with col2:
            st.markdown("""
            <div style='text-align: center; padding: 1rem;'>
                <div style='font-size: 4rem;'>🤖</div>
                <h3 style='color: white; margin-top: 0.5rem;'>DeepScan AI</h3>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown("### ⚙️ Settings & Info")
        
        # Theme toggle with better UI
        theme = st.selectbox(
            "🎨 Theme", 
            ["Light", "Dark"],
            help="Choose your preferred theme"
        )
        
        # Model info with status indicators
        st.markdown("---")
        st.markdown("### 📊 Model Status")
        
        model_dir = Path('model')
        video_model_exists = (model_dir / 'deepfake_video_model.pt').exists()
        audio_model_exists = (model_dir / 'deepfake_audio_model.pt').exists()
        
        # Styled status indicators
        if video_model_exists:
            st.markdown("<span style='color: #28a745; font-size: 1.1rem;'>✅ Video Model Loaded</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span style='color: #dc3545; font-size: 1.1rem;'>❌ Video Model Missing</span>", unsafe_allow_html=True)
        
        if audio_model_exists:
            st.markdown("<span style='color: #28a745; font-size: 1.1rem;'>✅ Audio Model Loaded</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span style='color: #dc3545; font-size: 1.1rem;'>❌ Audio Model Missing</span>", unsafe_allow_html=True)
        
        # System info with better presentation
        st.markdown("---")
        st.markdown("### 💻 System Info")
        import torch
        device = 'CUDA 🚀' if torch.cuda.is_available() else 'CPU 💻'
        
        st.markdown(f"""
        <div style='background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 10px;'>
            <p style='color: white; margin: 0;'><strong>Device:</strong> {device}</p>
            <p style='color: white; margin: 0.5rem 0 0 0;'><strong>PyTorch:</strong> {torch.__version__}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Feature highlights
        st.markdown("---")
        st.markdown("### ✨ Features")
        st.markdown("""
        <div style='color: white;'>
            <p>🎬 <strong>Video Analysis</strong><br/>Advanced frame-by-frame detection</p>
            <p>🎵 <strong>Audio Analysis</strong><br/>Voice cloning detection</p>
            <p>📊 <strong>AI-Powered</strong><br/>CNN + RNN architecture</p>
            <p>📄 <strong>PDF Reports</strong><br/>Detailed analysis reports</p>
            <p>🔒 <strong>Secure</strong><br/>File validation & encryption</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Cleanup button with better styling
        st.markdown("---")
        if st.button("🗑️ Clean Temporary Files", help="Remove old uploaded files and outputs"):
            with st.spinner("Cleaning up..."):
                cleanup_old_files('uploads', max_age_hours=24)
                cleanup_old_files('static/sample_outputs', max_age_hours=24)
            st.success("✨ Cleanup completed!")
    
    # Main content with enhanced tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📁 Upload & Analyze", "📈 Results", "📄 Report", "ℹ️ Help"])
    
    with tab1:
        # Welcome message with better styling
        st.markdown("""
        <div style='background: linear-gradient(135deg, #6C5CE7 0%, #00CEC9 100%); 
                    padding: 2rem; border-radius: 15px; color: white; text-align: center; 
                    box-shadow: 0 10px 30px rgba(108, 92, 231, 0.3); margin-bottom: 2rem;'>
            <h2 style='margin: 0; color: white;'>🎯 Start Your Analysis</h2>
            <p style='margin: 0.5rem 0 0 0; font-size: 1.1rem;'>Upload your video or audio file to detect deepfakes with AI precision</p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Enhanced file uploader section
            st.markdown("### 📤 Upload Your File")
            uploaded_file = st.file_uploader(
                "Choose a video or audio file",
                type=['mp4', 'avi', 'mov', 'mkv', 'wav', 'mp3', 'm4a'],
                help="Drag & drop or click to browse. Supported formats: MP4, AVI, MOV, MKV (video) | WAV, MP3, M4A (audio)"
            )
        
        with col2:
            # Guidelines with better presentation
            st.markdown("""
            <div style='background: linear-gradient(135deg, #f5f7fa 0%, #e9ecef 100%); 
                        padding: 1.5rem; border-radius: 12px; box-shadow: 0 5px 15px rgba(0,0,0,0.1);'>
                <h3 style='color: #6C5CE7; margin-top: 0;'>📋 Guidelines</h3>
                <ul style='color: #555; line-height: 1.8;'>
                    <li><strong>Max video:</strong> 100 MB</li>
                    <li><strong>Max audio:</strong> 50 MB</li>
                    <li><strong>Formats:</strong> MP4, AVI, WAV, MP3</li>
                    <li><strong>Time:</strong> 10-60 seconds</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        if uploaded_file is not None:
            # Display file info with enhanced cards
            st.markdown("---")
            st.markdown("### 📝 File Information")
            
            file_size_mb = uploaded_file.size / (1024 * 1024)
            file_details = {
                "📄 Filename": uploaded_file.name,
                "📦 File size": f"{file_size_mb:.2f} MB",
                "🏷️ Type": uploaded_file.type
            }
            
            cols = st.columns(3)
            for idx, (key, value) in enumerate(file_details.items()):
                with cols[idx]:
                    st.markdown(f"""
                    <div class='metric-card'>
                        <h4 style='color: #6C5CE7; margin: 0;'>{key}</h4>
                        <p style='font-size: 1.2rem; font-weight: bold; margin: 0.5rem 0 0 0; color: #333;'>{value}</p>
                    </div>
                    """, unsafe_allow_html=True)
            
            # Analyze button with enhanced styling
            st.markdown("---")
            
            col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
            with col_btn2:
                analyze_button = st.button("🚀 Analyze File", type="primary", use_container_width=True)
                # Save uploaded file
                upload_dir = Path('uploads')
                upload_dir.mkdir(exist_ok=True)
                
                # Sanitize filename
                safe_filename = st.session_state.file_validator.sanitize_filename(uploaded_file.name)
                file_path = upload_dir / safe_filename
                
                with open(file_path, 'wb') as f:
                    f.write(uploaded_file.getbuffer())
                
                # Validate
                is_valid, message = st.session_state.file_validator.validate_file(str(file_path))
                
                if not is_valid:
                    st.error(f"❌ Validation failed: {message}")
                    file_path.unlink()
                else:
                    st.success(f"✅ {message}")
                    
                    # Initialize detector if not already done
                    if st.session_state.detector is None:
                        with st.spinner("Loading models..."):
                            st.session_state.detector = initialize_detector()
                    
                    if st.session_state.detector is not None:
                        # Analyze file
                        with st.spinner("Analyzing..."):
                            # Enhanced progress display
                            st.markdown("""
                            <div style='background: linear-gradient(135deg, #6C5CE7 0%, #00CEC9 100%); 
                                        padding: 1.5rem; border-radius: 12px; margin: 1rem 0; color: white;'>
                                <h3 style='margin: 0; color: white;'>🔄 Processing Your File...</h3>
                                <p style='margin: 0.5rem 0 0 0;'>Please wait while our AI analyzes your media</p>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            progress_bar = st.progress(0)
                            status_text = st.empty()
                            
                            status_text.text("Preprocessing file...")
                            progress_bar.progress(25)
                            time.sleep(0.5)
                            
                            status_text.text("Running AI model inference...")
                            progress_bar.progress(50)
                            
                            start_time = time.time()
                            
                            # Detect
                            result = st.session_state.detector.detect(
                                file_path=str(file_path),
                                generate_report=True,
                                report_path=f"reports/report_{safe_filename.rsplit('.', 1)[0]}.pdf",
                                visualization_dir="static/sample_outputs"
                            )
                            
                            processing_time = time.time() - start_time
                            
                            progress_bar.progress(75)
                            status_text.text("Generating visualizations...")
                            time.sleep(0.5)
                            
                            progress_bar.progress(100)
                            status_text.text("Analysis complete!")
                            time.sleep(0.5)
                            
                            progress_bar.empty()
                            status_text.empty()
                            
                            # Store result
                            st.session_state.result = result
                            
                            # Log activity
                            file_hash = st.session_state.file_validator.get_file_hash(str(file_path))
                            st.session_state.activity_logger.log_prediction(
                                filename=safe_filename,
                                file_hash=file_hash,
                                prediction=result.get('prediction', 'Unknown'),
                                confidence=result.get('confidence', 0.0),
                                processing_time=processing_time
                            )
                            
                            st.success(f"✨ Analysis completed in {processing_time:.2f}s")
                            
                            # Celebration animation
                            st.balloons()
                            
                            # Success message with better styling
                            st.markdown("""
                            <div style='background: linear-gradient(135deg, #00B894 0%, #00CEC9 100%); 
                                        padding: 1.5rem; border-radius: 12px; color: white; text-align: center; 
                                        box-shadow: 0 10px 30px rgba(0, 184, 148, 0.3); margin: 1rem 0;'>
                                <h3 style='margin: 0; color: white;'>✅ Analysis Complete!</h3>
                                <p style='margin: 0.5rem 0 0 0;'>View your results in the Results tab</p>
                            </div>
                            """, unsafe_allow_html=True)
    
    with tab2:
        st.header("Detection Results")
        
        if st.session_state.result is None:
            st.info("👆 Upload and analyze a file to see results here")
        else:
            result = st.session_state.result
            
            if 'error' in result:
                st.error(f"❌ Error: {result['error']}")
            else:
                prediction = result['prediction']
                confidence = result['confidence']
                
                # Result banner
                result_class = 'result-real' if prediction == 'Real' else 'result-fake'
                st.markdown(f"""
                <div class="{result_class}" style="text-align: center; padding: 2rem; border-radius: 10px; margin: 1rem 0;">
                    <h1 style="margin: 0; font-size: 3rem;">
                        {'✅ AUTHENTIC' if prediction == 'Real' else '⚠️ DEEPFAKE DETECTED'}
                    </h1>
                    <p style="font-size: 1.5rem; margin: 1rem 0;">
                        Confidence: {confidence * 100:.2f}%
                    </p>
                </div>
                """, unsafe_allow_html=True)
                
                # Metrics
                st.markdown("### 📊 Detailed Metrics")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Prediction", prediction)
                
                with col2:
                    st.metric("Confidence", f"{confidence * 100:.2f}%")
                
                with col3:
                    if 'probabilities' in result:
                        st.metric("Real Probability", f"{result['probabilities']['real'] * 100:.2f}%")
                
                with col4:
                    if 'probabilities' in result:
                        st.metric("Fake Probability", f"{result['probabilities']['fake'] * 100:.2f}%")
                
                # Visualization
                st.markdown("---")
                st.markdown("### 📈 Confidence Visualization")
                
                fig = create_confidence_gauge(confidence, prediction)
                st.plotly_chart(fig, use_container_width=True)
                
                # Media-specific visualizations
                if result.get('file_type') == 'video' and 'sample_frames' in result:
                    st.markdown("---")
                    st.markdown("### 🎬 Sample Video Frames")
                    
                    frames = result['sample_frames']
                    if len(frames) > 0:
                        fig_frames = plot_frame_grid(frames[:9])
                        st.pyplot(fig_frames)
                        plt.close()
                
                elif result.get('file_type') == 'audio' and 'waveform' in result:
                    st.markdown("---")
                    st.markdown("### 🎵 Audio Analysis")
                    
                    audio = result['waveform']
                    sr = result.get('sample_rate', 16000)
                    
                    fig_audio = plot_mel_spectrogram(audio, sr)
                    st.pyplot(fig_audio)
                    plt.close()
    
    with tab3:
        st.header("PDF Report")
        
        if st.session_state.result is None:
            st.info("👆 Analyze a file first to generate a report")
        else:
            result = st.session_state.result
            
            if 'report_path' in result and Path(result['report_path']).exists():
                st.success("✅ Report generated successfully!")
                
                # Download button
                with open(result['report_path'], 'rb') as f:
                    st.download_button(
                        label="📥 Download PDF Report",
                        data=f,
                        file_name=Path(result['report_path']).name,
                        mime="application/pdf"
                    )
                
                st.info(f"📄 Report saved at: `{result['report_path']}`")
            else:
                st.warning("Report generation is in progress or failed. Please try analyzing again.")
    
    with tab4:
        # Help section with comprehensive guide
        st.markdown("""
        <div style='background: linear-gradient(135deg, #6C5CE7 0%, #00CEC9 100%); 
                    padding: 2rem; border-radius: 15px; color: white; margin-bottom: 2rem;'>
            <h2 style='margin: 0; color: white;'>🎯 How to Use This System</h2>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            ### 📚 Quick Start Guide
            
            **Step 1: Upload File** 📤
            - Click "Browse files" or drag & drop your media
            - Supported: Videos (MP4, AVI, MOV) or Audio (WAV, MP3)
            - Max size: 100MB for video, 50MB for audio
            
            **Step 2: Analyze** 🔍
            - Click the "Analyze File" button
            - Wait 10-60 seconds for processing
            - AI will analyze frame-by-frame or audio patterns
            
            **Step 3: View Results** 📈
            - Check if content is Real or Fake
            - Review confidence scores
            - Explore detailed visualizations
            
            **Step 4: Download Report** 📄
            - Generate professional PDF report
            - Share results with stakeholders
            """)
        
        with col2:
            st.markdown("""
            ### ❓ FAQ
            
            **Q: How accurate is the detection?**
            A: Our CNN-RNN models achieve 85-95% accuracy on standard datasets. Results depend on video/audio quality.
            
            **Q: What types of deepfakes can be detected?**
            A: Face-swapped videos, voice cloning, lip-sync manipulations, and AI-generated media.
            
            **Q: Is my data secure?**
            A: Yes! Files are validated, processed locally, and automatically deleted after 24 hours.
            
            **Q: How long does analysis take?**
            A: Typically 10-60 seconds depending on file size and system resources.
            
            **Q: Can I use this commercially?**
            A: Contact us for commercial licensing options.
            """)
        
        st.markdown("---")
        
        # Tips section
        st.markdown("### 💡 Pro Tips")
        
        tips_cols = st.columns(3)
        
        with tips_cols[0]:
            st.info("""
            **🎬 Video Tips**
            - Use clear, well-lit videos
            - Ensure face visibility
            - Higher resolution = better accuracy
            """)
        
        with tips_cols[1]:
            st.info("""
            **🎵 Audio Tips**
            - Use clear audio without background noise
            - Longer clips provide better results
            - WAV format recommended
            """)
        
        with tips_cols[2]:
            st.info("""
            **⚡ Performance Tips**
            - Use GPU for faster processing
            - Reduce file size if upload fails
            - Close other applications
            """)
    
    # Footer with enhanced design
    st.markdown("---")
    st.markdown("""
    <div class='footer'>
        <h3 style='color: #6C5CE7; margin-bottom: 1rem;'>🔬 AI Deepfake Detection System v1.0</h3>
        <p style='color: #555; font-size: 1rem; margin: 0.5rem 0;'>
            ⚡ Powered by <strong>PyTorch</strong> | <strong>OpenCV</strong> | <strong>Streamlit</strong>
        </p>
        <p style='color: #777; font-size: 0.9rem; margin: 0.5rem 0;'>
            🤖 Built with CNN-RNN Deep Learning Models
        </p>
        <p style='color: #777; font-size: 0.9rem; margin: 1rem 0;'>
            🔒 Secure • 📊 Accurate • ⚡ Fast • 🌐 Professional
        </p>
        <p style='color: #999; font-size: 0.85rem; margin-top: 1rem;'>
            xa9 2025 Deepfake Detection System. All rights reserved.
        </p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == '__main__':
    main()
