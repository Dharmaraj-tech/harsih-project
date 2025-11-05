"""
Audio Preprocessing Module
Handles audio feature extraction for deepfake audio detection.
"""

import librosa
import numpy as np
import soundfile as sf
from pathlib import Path
from typing import Tuple, Optional, List
import torch
from loguru import logger
from pydub import AudioSegment


class AudioPreprocessor:
    """Handles audio preprocessing for deepfake detection."""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        n_mfcc: int = 40,
        n_fft: int = 2048,
        hop_length: int = 512,
        max_duration: int = 30
    ):
        """
        Initialize audio preprocessor.
        
        Args:
            sample_rate: Target sample rate for audio
            n_mfcc: Number of MFCC coefficients to extract
            n_fft: FFT window size
            hop_length: Number of samples between successive frames
            max_duration: Maximum audio duration in seconds
        """
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.max_duration = max_duration
        self.max_samples = sample_rate * max_duration
        
        logger.info(f"AudioPreprocessor initialized with SR={sample_rate}, MFCC={n_mfcc}")
    
    def load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """
        Load audio file and resample if necessary.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Tuple of (audio_data, sample_rate)
        """
        try:
            # Try loading with librosa
            audio, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
            logger.info(f"Loaded audio: {len(audio)} samples at {sr} Hz")
            return audio, sr
            
        except Exception as e:
            logger.warning(f"Librosa failed, trying pydub: {str(e)}")
            
            try:
                # Fallback to pydub for other formats
                audio_segment = AudioSegment.from_file(audio_path)
                audio_segment = audio_segment.set_frame_rate(self.sample_rate).set_channels(1)
                
                # Convert to numpy array
                samples = np.array(audio_segment.get_array_of_samples())
                audio = samples.astype(np.float32) / (2**15)  # Normalize to [-1, 1]
                
                return audio, self.sample_rate
                
            except Exception as e2:
                logger.error(f"Failed to load audio: {str(e2)}")
                raise
    
    def extract_from_video(self, video_path: str, output_path: Optional[str] = None) -> str:
        """
        Extract audio from video file.
        
        Args:
            video_path: Path to video file
            output_path: Optional path to save extracted audio
            
        Returns:
            Path to extracted audio file
        """
        try:
            from moviepy.editor import VideoFileClip
            
            video = VideoFileClip(video_path)
            
            if output_path is None:
                output_path = str(Path(video_path).with_suffix('.wav'))
            
            video.audio.write_audiofile(output_path, fps=self.sample_rate, logger=None)
            video.close()
            
            logger.info(f"Extracted audio to: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Failed to extract audio from video: {str(e)}")
            raise
    
    def extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract MFCC features from audio.
        
        Args:
            audio: Audio waveform
            
        Returns:
            MFCC features of shape (n_mfcc, time_steps)
        """
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        
        # Delta and delta-delta features for temporal information
        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
        
        # Stack all features
        features = np.vstack([mfcc, mfcc_delta, mfcc_delta2])
        
        return features
    
    def extract_spectral_features(self, audio: np.ndarray) -> dict:
        """
        Extract various spectral features from audio.
        
        Args:
            audio: Audio waveform
            
        Returns:
            Dictionary of spectral features
        """
        features = {}
        
        # Spectral centroid
        features['spectral_centroid'] = librosa.feature.spectral_centroid(
            y=audio, sr=self.sample_rate, hop_length=self.hop_length
        )
        
        # Spectral rolloff
        features['spectral_rolloff'] = librosa.feature.spectral_rolloff(
            y=audio, sr=self.sample_rate, hop_length=self.hop_length
        )
        
        # Zero crossing rate
        features['zero_crossing_rate'] = librosa.feature.zero_crossing_rate(
            audio, hop_length=self.hop_length
        )
        
        # Chroma features
        features['chroma'] = librosa.feature.chroma_stft(
            y=audio, sr=self.sample_rate, hop_length=self.hop_length
        )
        
        # Mel spectrogram
        features['mel_spectrogram'] = librosa.feature.melspectrogram(
            y=audio, sr=self.sample_rate, n_fft=self.n_fft, hop_length=self.hop_length
        )
        
        return features
    
    def pad_or_truncate(self, features: np.ndarray, target_length: int = 300) -> np.ndarray:
        """
        Pad or truncate features to target length.
        
        Args:
            features: Feature array of shape (n_features, time_steps)
            target_length: Target time dimension
            
        Returns:
            Padded/truncated features
        """
        current_length = features.shape[1]
        
        if current_length > target_length:
            # Truncate
            return features[:, :target_length]
        elif current_length < target_length:
            # Pad with zeros
            pad_width = target_length - current_length
            return np.pad(features, ((0, 0), (0, pad_width)), mode='constant')
        else:
            return features
    
    def preprocess_for_model(self, features: np.ndarray) -> torch.Tensor:
        """
        Preprocess features for model input.
        
        Args:
            features: Feature array
            
        Returns:
            Tensor ready for model input
        """
        # Normalize features
        mean = np.mean(features, axis=1, keepdims=True)
        std = np.std(features, axis=1, keepdims=True) + 1e-8
        features_normalized = (features - mean) / std
        
        # Convert to tensor and add batch dimension
        tensor = torch.from_numpy(features_normalized).float()
        tensor = tensor.unsqueeze(0)  # Add batch dimension
        
        return tensor
    
    def process_audio(self, audio_path: str, target_length: int = 300) -> Tuple[torch.Tensor, dict]:
        """
        Complete audio processing pipeline.
        
        Args:
            audio_path: Path to audio file
            target_length: Target sequence length
            
        Returns:
            Tuple of (preprocessed_tensor, metadata)
        """
        logger.info(f"Processing audio: {audio_path}")
        
        # Load audio
        audio, sr = self.load_audio(audio_path)
        
        # Truncate if too long
        if len(audio) > self.max_samples:
            audio = audio[:self.max_samples]
            logger.info(f"Truncated audio to {self.max_duration}s")
        
        # Extract MFCC features
        mfcc_features = self.extract_mfcc(audio)
        
        # Pad or truncate
        mfcc_features = self.pad_or_truncate(mfcc_features, target_length)
        
        # Preprocess for model
        tensor = self.preprocess_for_model(mfcc_features)
        
        # Metadata
        metadata = {
            'duration': len(audio) / sr,
            'sample_rate': sr,
            'num_samples': len(audio),
            'feature_shape': mfcc_features.shape
        }
        
        logger.info(f"Audio processing complete. Tensor shape: {tensor.shape}")
        
        return tensor, metadata
    
    def extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract mel spectrogram for visualization.
        
        Args:
            audio: Audio waveform
            
        Returns:
            Mel spectrogram in dB scale
        """
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=128
        )
        
        # Convert to dB scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        return mel_spec_db


def get_audio_info(audio_path: str) -> dict:
    """
    Extract metadata from audio file.
    
    Args:
        audio_path: Path to audio file
        
    Returns:
        Dictionary containing audio metadata
    """
    try:
        audio, sr = librosa.load(audio_path, sr=None)
        
        info = {
            'duration': len(audio) / sr,
            'sample_rate': sr,
            'num_samples': len(audio),
            'channels': 1  # Assuming mono
        }
        
        return info
        
    except Exception as e:
        logger.error(f"Failed to get audio info: {str(e)}")
        return {}


def segment_audio(audio: np.ndarray, sr: int, segment_length: float = 3.0) -> List[np.ndarray]:
    """
    Segment audio into fixed-length chunks.
    
    Args:
        audio: Audio waveform
        sr: Sample rate
        segment_length: Length of each segment in seconds
        
    Returns:
        List of audio segments
    """
    segment_samples = int(segment_length * sr)
    segments = []
    
    for i in range(0, len(audio), segment_samples):
        segment = audio[i:i + segment_samples]
        
        # Pad last segment if needed
        if len(segment) < segment_samples:
            segment = np.pad(segment, (0, segment_samples - len(segment)), mode='constant')
        
        segments.append(segment)
    
    return segments
