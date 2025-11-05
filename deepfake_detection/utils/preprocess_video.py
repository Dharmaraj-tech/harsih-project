"""
Video Preprocessing Module
Handles video frame extraction, face detection, and preprocessing for deepfake detection.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
import torch
from facenet_pytorch import MTCNN
from loguru import logger


class VideoPreprocessor:
    """Handles video preprocessing for deepfake detection."""
    
    def __init__(self, face_detector: str = 'mtcnn', img_size: int = 224, max_frames: int = 100):
        """
        Initialize video preprocessor.
        
        Args:
            face_detector: Type of face detector ('mtcnn' or 'dlib')
            img_size: Target image size for model input
            max_frames: Maximum number of frames to extract
        """
        self.img_size = img_size
        self.max_frames = max_frames
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize face detector
        if face_detector == 'mtcnn':
            self.face_detector = MTCNN(
                image_size=img_size,
                margin=20,
                min_face_size=20,
                device=self.device,
                select_largest=True,
                post_process=False
            )
        else:
            raise ValueError(f"Unsupported face detector: {face_detector}")
        
        logger.info(f"VideoPreprocessor initialized with {face_detector} on {self.device}")
    
    def extract_frames(self, video_path: str, frame_interval: int = 1) -> List[np.ndarray]:
        """
        Extract frames from video file.
        
        Args:
            video_path: Path to video file
            frame_interval: Extract every nth frame
            
        Returns:
            List of extracted frames as numpy arrays
        """
        frames = []
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            logger.error(f"Failed to open video: {video_path}")
            return frames
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        logger.info(f"Video info: {total_frames} frames, {fps:.2f} FPS")
        
        frame_count = 0
        extracted_count = 0
        
        while cap.isOpened() and extracted_count < self.max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_interval == 0:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
                extracted_count += 1
            
            frame_count += 1
        
        cap.release()
        logger.info(f"Extracted {len(frames)} frames from video")
        
        return frames
    
    def detect_faces(self, frames: List[np.ndarray]) -> Tuple[List[np.ndarray], List[dict]]:
        """
        Detect and crop faces from frames.
        
        Args:
            frames: List of video frames
            
        Returns:
            Tuple of (cropped_faces, detection_metadata)
        """
        faces = []
        metadata = []
        
        for idx, frame in enumerate(frames):
            try:
                # Detect face
                boxes, probs = self.face_detector.detect(frame)
                
                if boxes is not None and len(boxes) > 0:
                    # Get the largest face (assuming single person videos)
                    box = boxes[0].astype(int)
                    prob = probs[0]
                    
                    # Crop face with margin
                    x1, y1, x2, y2 = box
                    face_crop = frame[y1:y2, x1:x2]
                    
                    # Resize to target size
                    face_resized = cv2.resize(face_crop, (self.img_size, self.img_size))
                    
                    faces.append(face_resized)
                    metadata.append({
                        'frame_idx': idx,
                        'bbox': box.tolist(),
                        'confidence': float(prob)
                    })
                else:
                    logger.warning(f"No face detected in frame {idx}")
                    
            except Exception as e:
                logger.error(f"Error processing frame {idx}: {str(e)}")
                continue
        
        logger.info(f"Detected faces in {len(faces)}/{len(frames)} frames")
        
        return faces, metadata
    
    def preprocess_for_model(self, faces: List[np.ndarray]) -> torch.Tensor:
        """
        Preprocess face crops for model input.
        
        Args:
            faces: List of face crops
            
        Returns:
            Tensor of shape (batch_size, channels, height, width)
        """
        if len(faces) == 0:
            return torch.empty(0, 3, self.img_size, self.img_size)
        
        # Normalize to [0, 1]
        faces_normalized = [face.astype(np.float32) / 255.0 for face in faces]
        
        # Convert to tensor and transpose to (C, H, W)
        faces_tensor = torch.stack([
            torch.from_numpy(face).permute(2, 0, 1) for face in faces_normalized
        ])
        
        # Normalize using ImageNet statistics
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        faces_tensor = (faces_tensor - mean) / std
        
        return faces_tensor
    
    def process_video(self, video_path: str, frame_interval: int = 3) -> Tuple[torch.Tensor, List[dict], List[np.ndarray]]:
        """
        Complete video processing pipeline.
        
        Args:
            video_path: Path to video file
            frame_interval: Extract every nth frame
            
        Returns:
            Tuple of (preprocessed_tensor, metadata, raw_frames)
        """
        logger.info(f"Processing video: {video_path}")
        
        # Extract frames
        frames = self.extract_frames(video_path, frame_interval)
        
        if len(frames) == 0:
            logger.error("No frames extracted")
            return torch.empty(0), [], []
        
        # Detect faces
        faces, metadata = self.detect_faces(frames)
        
        if len(faces) == 0:
            logger.error("No faces detected")
            return torch.empty(0), [], frames
        
        # Preprocess for model
        tensor = self.preprocess_for_model(faces)
        
        logger.info(f"Video processing complete. Tensor shape: {tensor.shape}")
        
        return tensor, metadata, frames
    
    def extract_single_frame_preview(self, video_path: str) -> Optional[np.ndarray]:
        """
        Extract a single frame for preview purposes.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Single frame as numpy array or None
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            return None
        
        # Get middle frame
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)
        
        ret, frame = cap.read()
        cap.release()
        
        if ret:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        return None


def get_video_info(video_path: str) -> dict:
    """
    Extract metadata from video file.
    
    Args:
        video_path: Path to video file
        
    Returns:
        Dictionary containing video metadata
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        return {}
    
    info = {
        'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS)
    }
    
    cap.release()
    
    return info
