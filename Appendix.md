# Appendix: Source Code Listing

This appendix lists the complete source code for the **Real-time User Attentiveness Detection System** (video-based attention tracker).

## Table of Contents

- `demo.py`
- `gui.py`
- `main.py`
- `RealTimeAttentionTracker.spec`
- `requirements-optional.txt`
- `requirements.txt`
- `setup.py`
- `setup_all.py`
- `src/__init__.py`
- `src/core/__init__.py`
- `src/core/attentiveness_scoring.py`
- `src/core/behavioral_cues.py`
- `src/core/face_detection.py`
- `src/core/gaze_estimation.py`
- `src/core/multimodal_fusion.py`
- `src/core/pose_estimation.py`
- `src/core/robust_attentiveness.py`
- `src/core/video_capture.py`
- `src/gui/__init__.py`
- `src/gui/camera_widget.py`
- `src/gui/main_window.py`
- `src/gui/permission_handler.py`
- `src/utils/__init__.py`
- `src/utils/config.py`
- `src/utils/logger.py`
- `src/utils/mediapipe_solutions.py`
- `src/utils/privacy.py`

---

## `demo.py`

```python
#!/usr/bin/env python3
"""
Enhanced demo of the attentiveness detection system.
Shows real-time face detection, gaze estimation, pose estimation, and behavioral analysis
with more realistic attention thresholds for natural human movement.
"""

import cv2
import numpy as np
import time
from src.core.face_detection import FaceDetector
from src.core.gaze_estimation import GazeEstimator
from src.core.pose_estimation import PoseEstimator
from src.core.behavioral_cues import BehavioralCuesDetector
from src.core.multimodal_fusion import MultimodalFusion
from src.core.attentiveness_scoring import AttentivenessScorer

def main():
    """Run the enhanced attentiveness detection demo."""
    print("Starting Enhanced Attentiveness Detection Demo...")
    print("Press 'q' to quit, 's' to save screenshot, 'r' to reset session")
    
    # Initialize all components
    face_detector = FaceDetector(backend="mediapipe")
    gaze_estimator = GazeEstimator(backend="mediapipe")
    pose_estimator = PoseEstimator(backend="mediapipe")
    behavioral_detector = BehavioralCuesDetector()
    fusion = MultimodalFusion(fusion_strategy="weighted_sum")
    scorer = AttentivenessScorer()
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Process frame
            processed_frame = frame.copy()
            
            # Detect faces
            faces = face_detector.detect_faces(frame)
            
            if faces:
                # Get the largest face
                largest_face = face_detector.get_largest_face(faces)
                if largest_face:
                    bbox = largest_face['bbox']
                    
                    # Estimate gaze
                    gaze_result = gaze_estimator.estimate_gaze(frame, bbox)
                    
                    # Estimate pose
                    pose_result = pose_estimator.estimate_pose(frame, bbox)
                    
                    # Detect behavioral cues
                    behavioral_result = behavioral_detector.detect_cues(frame, {
                        'landmarks': largest_face.get('landmarks', [])
                    })
                    
                    # Fuse features
                    fusion_result = fusion.fuse_features(gaze_result, pose_result, behavioral_result)
                    
                    # Calculate final attention score
                    scoring_result = scorer.calculate_attention_score(gaze_result, pose_result, behavioral_result)
                    
                    # Draw visualizations
                    processed_frame = face_detector.draw_faces(processed_frame, faces)
                    processed_frame = gaze_estimator.draw_gaze_visualization(processed_frame, gaze_result)
                    processed_frame = pose_estimator.draw_pose_visualization(processed_frame, pose_result)
                    
                    # Draw comprehensive attention metrics
                    draw_comprehensive_metrics(processed_frame, gaze_result, pose_result, 
                                           behavioral_result, fusion_result, scoring_result)
                    
                    # Print console info
                    if frame_count % 30 == 0:  # Every 30 frames (1 second at 30 FPS)
                        print_comprehensive_info(gaze_result, pose_result, behavioral_result, 
                                              fusion_result, scoring_result)
            else:
                # No faces detected
                cv2.putText(processed_frame, "No face detected", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Draw FPS
            fps = frame_count / (time.time() - start_time) if time.time() > start_time else 0
            cv2.putText(processed_frame, f"FPS: {fps:.1f}", (10, processed_frame.shape[0] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show frame
            cv2.imshow("Enhanced Attentiveness Detection Demo", processed_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save screenshot
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"attentiveness_demo_{timestamp}.jpg"
                cv2.imwrite(filename, processed_frame)
                print(f"Screenshot saved: {filename}")
            elif key == ord('r'):
                # Reset session
                scorer.reset_session()
                print("Session reset")
            
            frame_count += 1
    
    except KeyboardInterrupt:
        print("\nDemo interrupted by user")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
        # Save session data
        session_file = scorer.save_session_data()
        if session_file:
            print(f"Session data saved: {session_file}")
        
        print("Demo ended")

def draw_comprehensive_metrics(frame, gaze_result, pose_result, behavioral_result, fusion_result, scoring_result):
    """Draw comprehensive attention metrics on the frame."""
    y_offset = 150
    
    # Attention score (main metric)
    attention_score = scoring_result.get('attention_score', 0.0)
    attention_level = scoring_result.get('attention_level', "Very Low")
    attention_color = get_attention_color(attention_score)
    
    cv2.putText(frame, f"Attention: {attention_level} ({attention_score:.2f})", 
               (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, attention_color, 2)
    
    # Individual component scores
    gaze_score = scoring_result.get('gaze_score', 0.0)
    pose_score = scoring_result.get('pose_score', 0.0)
    behavioral_score = scoring_result.get('behavioral_score', 0.0)
    
    cv2.putText(frame, f"Gaze: {gaze_score:.2f}", (10, y_offset + 25), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, f"Pose: {pose_score:.2f}", (10, y_offset + 45), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, f"Behavior: {behavioral_score:.2f}", (10, y_offset + 65), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Behavioral indicators
    blink_rate = behavioral_result.get('blink_rate', 0.0)
    yawn_rate = behavioral_result.get('yawn_rate', 0.0)
    fatigue_score = behavioral_result.get('fatigue_score', 0.0)
    
    cv2.putText(frame, f"Blink Rate: {blink_rate:.1f}/min", (10, y_offset + 90), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(frame, f"Yawn Rate: {yawn_rate:.1f}/hour", (10, y_offset + 110), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(frame, f"Fatigue: {fatigue_score:.2f}", (10, y_offset + 130), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    # Confidence indicators
    gaze_conf = gaze_result.get('confidence', 0.0)
    pose_conf = pose_result.get('confidence', 0.0)
    overall_conf = scoring_result.get('confidence', 0.0)
    
    cv2.putText(frame, f"Confidence: {overall_conf:.2f}", (10, y_offset + 155), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    # Draw attention bar
    draw_attention_bar(frame, attention_score, y_offset + 180)

def get_attention_color(attention_score):
    """Get color based on attention score."""
    if attention_score >= 0.6:
        return (0, 255, 0)  # Green for high attention
    elif attention_score >= 0.35:
        return (0, 255, 255)  # Yellow for medium attention
    elif attention_score >= 0.15:
        return (0, 165, 255)  # Orange for low attention
    else:
        return (0, 0, 255)  # Red for very low attention

def draw_attention_bar(frame, attention_score, y_offset):
    """Draw attention score bar."""
    bar_width = 200
    bar_height = 15
    bar_x = 10
    bar_y = y_offset
    
    # Background bar
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (100, 100, 100), -1)
    
    # Attention bar
    attention_width = int(bar_width * attention_score)
    bar_color = get_attention_color(attention_score)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + attention_width, bar_y + bar_height), bar_color, -1)
    
    # Border
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (255, 255, 255), 1)

def print_comprehensive_info(gaze_result, pose_result, behavioral_result, fusion_result, scoring_result):
    """Print comprehensive attention information to console."""
    attention_level = scoring_result.get('attention_level', "Very Low")
    attention_score = scoring_result.get('attention_score', 0.0)
    gaze_score = scoring_result.get('gaze_score', 0.0)
    pose_score = scoring_result.get('pose_score', 0.0)
    behavioral_score = scoring_result.get('behavioral_score', 0.0)
    
    blink_rate = behavioral_result.get('blink_rate', 0.0)
    yawn_rate = behavioral_result.get('yawn_rate', 0.0)
    fatigue_score = behavioral_result.get('fatigue_score', 0.0)
    
    print(f"Attention: {attention_level} ({attention_score:.2f}) | "
          f"Gaze: {gaze_score:.2f} | Pose: {pose_score:.2f} | "
          f"Behavior: {behavioral_score:.2f} | "
          f"Blink: {blink_rate:.1f}/min | Yawn: {yawn_rate:.1f}/hour | "
          f"Fatigue: {fatigue_score:.2f}")

def calculate_attention_level(gaze_result, pose_result, behavioral_result):
    """Calculate overall attention level with realistic thresholds."""
    gaze_conf = gaze_result.get('confidence', 0.0)
    pose_conf = pose_result.get('confidence', 0.0)
    
    # Check if person is looking at screen (more lenient)
    gaze_direction = gaze_result.get('gaze_direction', (0.0, 0.0))
    gaze_magnitude = np.sqrt(gaze_direction[0]**2 + gaze_direction[1]**2)
    
    # Check if head is relatively still (more lenient)
    pose_angles = [abs(pose_result.get('pitch', 0)), abs(pose_result.get('yaw', 0)), abs(pose_result.get('roll', 0))]
    max_angle = max(pose_angles)
    
    # More realistic thresholds for natural human movement
    if gaze_conf > 0.5 and pose_conf > 0.5 and gaze_magnitude < 0.4 and max_angle < 20:
        return "High"
    elif gaze_conf > 0.3 and pose_conf > 0.3 and gaze_magnitude < 0.6 and max_angle < 30:
        return "Medium"
    else:
        return "Low"

if __name__ == "__main__":
    main() 
```

## `gui.py`

```python
#!/usr/bin/env python3
"""
GUI launcher for the attentiveness detection system.
Uses the modern professional GUI.
"""

import sys
import os
import warnings
import logging

# Suppress all warnings at startup
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')
logging.getLogger().setLevel(logging.ERROR)

from src.gui.main_window import run_gui

def main():
    """Main function."""
    run_gui()

if __name__ == "__main__":
    main()
```

## `main.py`

```python
#!/usr/bin/env python3
"""
Main entry point for the attentiveness detection system.
Provides command-line interface for real-time monitoring.
"""

import os
import warnings
import logging
import math

# Suppress warnings unless verbose mode
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')

import cv2
import numpy as np
import time
import argparse
import sys
from typing import Optional

from src.core.face_detection import FaceDetector
from src.core.gaze_estimation import GazeEstimator
from src.core.pose_estimation import PoseEstimator
from src.core.behavioral_cues import BehavioralCuesDetector
from src.core.multimodal_fusion import MultimodalFusion
from src.core.attentiveness_scoring import AttentivenessScorer

def draw_multiple_faces_alert(frame: np.ndarray) -> np.ndarray:
    """Draw a beautiful, highly visible alert when multiple faces are detected."""
    import time
    h, w = frame.shape[:2]
    
    # Create an overlay for transparency
    overlay = frame.copy()
    
    # Add a pulsating effect using the current time
    pulse = (math.sin(time.time() * 6) + 1) / 2 # ranges from 0 to 1
    
    # Red background with pulsating opacity
    alpha = 0.6 + (0.25 * pulse)
    
    box_w = 480
    box_h = 120
    x = (w - box_w) // 2
    y = (h - box_h) // 2
    
    # Draw dark red rectangle
    cv2.rectangle(overlay, (x, y), (x + box_w, y + box_h), (0, 0, 150), -1)
    
    # Add border pulsating
    border_color = (0, 50 + int(205 * pulse), 255) # BGR
    cv2.rectangle(overlay, (x, y), (x + box_w, y + box_h), border_color, 4)
    
    # Blend overlay with original frame
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    
    # Add alert text
    alert_text = "MORE THAN TWO FACES DETECTED!"
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.7
    font_thickness = 2
    (text_w, text_h), _ = cv2.getTextSize(alert_text, font, font_scale, font_thickness)
    
    text_x = x + (box_w - text_w) // 2
    text_y = y + (box_h // 2) - 5
    
    # Text shadow
    cv2.putText(frame, alert_text, (text_x + 2, text_y + 2), font, font_scale, (0, 0, 0), font_thickness)
    cv2.putText(frame, alert_text, (text_x, text_y), font, font_scale, (255, 255, 255), font_thickness)
    
    # Subtext
    subtext = "SECURITY ALERT - NO SCOPE OF ERROR"
    subfont_scale = 0.5
    (sub_w, sub_h), _ = cv2.getTextSize(subtext, cv2.FONT_HERSHEY_SIMPLEX, subfont_scale, 1)
    sub_x = x + (box_w - sub_w) // 2
    sub_y = text_y + 35
    
    cv2.putText(frame, subtext, (sub_x + 1, sub_y + 1), cv2.FONT_HERSHEY_SIMPLEX, subfont_scale, (0, 0, 0), 1)
    cv2.putText(frame, subtext, (sub_x, sub_y), cv2.FONT_HERSHEY_SIMPLEX, subfont_scale, (150, 150, 255), 1)
    
    return frame

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Real-time User Attentiveness Detection System")
    
    parser.add_argument("--camera", "-c", type=int, default=0,
                       help="Camera device index (default: 0)")
    parser.add_argument("--width", "-w", type=int, default=1280,
                       help="Frame width (default: 1280)")
    parser.add_argument("--height", type=int, default=720,
                       help="Frame height (default: 720)")
    parser.add_argument("--fps", "-f", type=int, default=30,
                       help="Target FPS (default: 30)")
    parser.add_argument("--backend", "-b", type=str, default="mediapipe",
                       choices=["mediapipe", "opencv"],
                       help="Face detection backend (default: mediapipe)")
    parser.add_argument("--fusion", type=str, default="weighted_sum",
                       choices=["weighted_sum", "attention", "ensemble"],
                       help="Fusion strategy (default: weighted_sum)")
    parser.add_argument("--output", "-o", type=str, default="",
                       help="Output video file path (optional)")
    parser.add_argument("--session-id", type=str, default="",
                       help="Session ID for tracking (optional)")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose output")
    parser.add_argument("--no-display", action="store_true",
                       help="Disable video display (headless mode)")
    parser.add_argument("--gui", "-g", action="store_true",
                       help="Launch GUI interface instead of CLI")
    
    return parser.parse_args()

def initialize_components(backend: str, fusion_strategy: str, session_id: Optional[str] = None):
    """Initialize all system components."""
    print("Initializing attentiveness detection system...")
    
    try:
        # Initialize core components
        face_detector = FaceDetector(backend=backend)
        gaze_estimator = GazeEstimator(backend=backend)
        pose_estimator = PoseEstimator(backend=backend)
        behavioral_detector = BehavioralCuesDetector()
        fusion = MultimodalFusion(fusion_strategy=fusion_strategy)
        scorer = AttentivenessScorer(session_id=session_id)

        print("[OK] All components initialized successfully")
        return face_detector, gaze_estimator, pose_estimator, behavioral_detector, fusion, scorer

    except Exception as e:
        # Return explicit tuple of Nones so the caller can detect failure without raising here
        print(f"[ERROR] Error initializing components: {e}")
        return None, None, None, None, None, None

def initialize_camera(camera_index: int, width: int, height: int, fps: int):
    """Initialize camera capture (reverted to original simple behavior)."""
    print(f"Initializing camera (device: {camera_index})...")
    import platform

    # On Windows prefer DirectShow backend which is often more reliable
    if platform.system() == "Windows":
        try:
            cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        except Exception:
            cap = cv2.VideoCapture(camera_index)
    else:
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print(f"[ERROR] Could not open camera {camera_index}")
        return None

    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    # Verify settings
    actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"[OK] Camera initialized: {actual_width:.0f}x{actual_height:.0f} @ {actual_fps:.1f} FPS")
    return cap

def process_frame(frame: np.ndarray, components: tuple) -> tuple:
    """Process a single frame through all components."""
    face_detector, gaze_estimator, pose_estimator, behavioral_detector, fusion, scorer = components
    
    # Detect faces
    faces = face_detector.detect_faces(frame)
    
    if not faces:
        return frame, faces, None, None, None, None, None
    
    # Log face detection (only occasionally to avoid spam)
    import random
    if random.random() < 0.01:  # 1% of frames
        print(f"[INFO] Detected {len(faces)} face(s)")
    
    # Get the largest face
    largest_face = face_detector.get_largest_face(faces)
    if not largest_face:
        return frame, faces, None, None, None, None, None
    
    bbox = largest_face['bbox']
    
    # Estimate gaze
    gaze_result = gaze_estimator.estimate_gaze(frame, bbox)
    
    # Estimate pose
    pose_result = pose_estimator.estimate_pose(frame, bbox)
    
    # Detect behavioral cues
    behavioral_result = behavioral_detector.detect_cues(frame, {
        'landmarks': largest_face.get('landmarks', [])
    })
    
    # Fuse features
    fusion_result = fusion.fuse_features(gaze_result, pose_result, behavioral_result)
    
    # Calculate final attention score
    scoring_result = scorer.calculate_attention_score(gaze_result, pose_result, behavioral_result)
    
    return frame, faces, gaze_result, pose_result, behavioral_result, fusion_result, scoring_result

def draw_results(frame: np.ndarray, face_detector, faces: list, gaze_estimator, gaze_result: dict, 
                pose_estimator, pose_result: dict, scoring_result: dict, fps: float = 0.0) -> np.ndarray:
    """Draw detection results on frame with organized, non-overlapping layout."""
    output_frame = frame.copy()
    h, w = frame.shape[:2]
    
    # Draw face detections
    if faces and face_detector:
        output_frame = face_detector.draw_faces(output_frame, faces)
    
    # Draw gaze visualization (only arrows, no text)
    if gaze_result and gaze_estimator:
        output_frame = gaze_estimator.draw_gaze_visualization(output_frame, gaze_result)
    
    # Draw pose axes only (no text overlay from pose estimator to avoid overlap)
    if pose_result and pose_estimator:
        # Draw only the pose axes, not the text
        image_points = pose_result.get('image_points', [])
        if len(image_points) >= 6:
            nose_point = tuple(map(int, image_points[0]))
            axis_length = 50
            confidence = pose_result.get('confidence', 0.0)
            
            # X-axis (red), Y-axis (green), Z-axis (blue)
            cv2.arrowedLine(output_frame, nose_point, 
                           (nose_point[0] + axis_length, nose_point[1]), (0, 0, 255), 2)
            cv2.arrowedLine(output_frame, nose_point, 
                           (nose_point[0], nose_point[1] - axis_length), (0, 255, 0), 2)
            cv2.arrowedLine(output_frame, nose_point, 
                           (nose_point[0], nose_point[1] + axis_length), (255, 0, 0), 2)
    
    # Draw cinematic/HUD global overlays
    import time
    
    # 1. Center framing brackets
    cx, cy = w // 2, h // 2
    bracket_len = 40
    thickness = 1
    color = (255, 255, 255)
    # Top-Left center bracket
    cv2.line(output_frame, (cx - 150, cy - 100), (cx - 150 + bracket_len, cy - 100), color, thickness, cv2.LINE_AA)
    cv2.line(output_frame, (cx - 150, cy - 100), (cx - 150, cy - 100 + bracket_len), color, thickness, cv2.LINE_AA)
    # Top-Right center bracket
    cv2.line(output_frame, (cx + 150, cy - 100), (cx + 150 - bracket_len, cy - 100), color, thickness, cv2.LINE_AA)
    cv2.line(output_frame, (cx + 150, cy - 100), (cx + 150, cy - 100 + bracket_len), color, thickness, cv2.LINE_AA)
    # Bottom-Left center bracket
    cv2.line(output_frame, (cx - 150, cy + 100), (cx - 150 + bracket_len, cy + 100), color, thickness, cv2.LINE_AA)
    cv2.line(output_frame, (cx - 150, cy + 100), (cx - 150, cy + 100 - bracket_len), color, thickness, cv2.LINE_AA)
    # Bottom-Right center bracket
    cv2.line(output_frame, (cx + 150, cy + 100), (cx + 150 - bracket_len, cy + 100), color, thickness, cv2.LINE_AA)
    cv2.line(output_frame, (cx + 150, cy + 100), (cx + 150, cy + 100 - bracket_len), color, thickness, cv2.LINE_AA)
    
    # 2. Recording indicator
    if int(time.time() * 2) % 2 == 0:
        cv2.circle(output_frame, (w - 40, 40), 6, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(output_frame, "REC", (w - 85, 45), cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    
    # 3. Posture/Attention Warning
    if scoring_result and 'issues' in scoring_result and scoring_result['issues']:
        if int(time.time() * 4) % 2 == 0:  # Fast blink
            # Massive warning text
            warn_text = "WARNING: " + " | ".join(scoring_result['issues']).upper()
            font = cv2.FONT_HERSHEY_DUPLEX
            scale = 1.0
            (tw, th), _ = cv2.getTextSize(warn_text, font, scale, 2)
            cv2.putText(output_frame, warn_text, ((w - tw) // 2, h // 2 + 150), font, scale, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.putText(output_frame, warn_text, ((w - tw) // 2, h // 2 + 150), font, scale, (0, 0, 255), 2, cv2.LINE_AA)
            
            # Crosshair turns red
            alert_color = (0, 0, 255)
            cv2.line(output_frame, (cx - 150, cy - 100), (cx - 150 + bracket_len, cy - 100), alert_color, 3, cv2.LINE_AA)
            cv2.line(output_frame, (cx - 150, cy - 100), (cx - 150, cy - 100 + bracket_len), alert_color, 3, cv2.LINE_AA)
            cv2.line(output_frame, (cx + 150, cy - 100), (cx + 150 - bracket_len, cy - 100), alert_color, 3, cv2.LINE_AA)
            cv2.line(output_frame, (cx + 150, cy - 100), (cx + 150, cy - 100 + bracket_len), alert_color, 3, cv2.LINE_AA)
            cv2.line(output_frame, (cx - 150, cy + 100), (cx - 150 + bracket_len, cy + 100), alert_color, 3, cv2.LINE_AA)
            cv2.line(output_frame, (cx - 150, cy + 100), (cx - 150, cy + 100 - bracket_len), alert_color, 3, cv2.LINE_AA)
            cv2.line(output_frame, (cx + 150, cy + 100), (cx + 150 - bracket_len, cy + 100), alert_color, 3, cv2.LINE_AA)
            cv2.line(output_frame, (cx + 150, cy + 100), (cx + 150, cy + 100 - bracket_len), alert_color, 3, cv2.LINE_AA)
    
    # Draw organized information panels (non-overlapping)
    draw_comprehensive_overlay(output_frame, scoring_result, pose_result, gaze_result, fps, w, h, faces)
    
    # Draw multiple faces alert if needed
    if faces is not None and len(faces) > 2:
        output_frame = draw_multiple_faces_alert(output_frame)
    
    return output_frame

def draw_comprehensive_overlay(frame: np.ndarray, scoring_result: dict, pose_result: dict, 
                               gaze_result: dict, fps: float, width: int, height: int, faces: list = None):
    """Draw all information in organized, non-overlapping HUD panels."""
    
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.5
    font_thickness = 1
    
    def draw_hud_panel(x, y, w, h, title, theme_color=(255, 150, 0)):
        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (15, 15, 20), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        
        # HUD corner accents
        length = 15
        thickness = 2
        # Top-left
        cv2.line(frame, (x, y), (x + length, y), theme_color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x, y), (x, y + length), theme_color, thickness, cv2.LINE_AA)
        # Top-right
        cv2.line(frame, (x + w, y), (x + w - length, y), theme_color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x + w, y), (x + w, y + length), theme_color, thickness, cv2.LINE_AA)
        # Bottom-left
        cv2.line(frame, (x, y + h), (x + length, y + h), theme_color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x, y + h), (x, y + h - length), theme_color, thickness, cv2.LINE_AA)
        # Bottom-right
        cv2.line(frame, (x + w, y + h), (x + w - length, y + h), theme_color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x + w, y + h), (x + w, y + h - length), theme_color, thickness, cv2.LINE_AA)
        
        # Title background header
        cv2.rectangle(frame, (x, y), (x + w, y + 25), (30, 30, 40), -1)
        cv2.putText(frame, title, (x + 10, y + 18), cv2.FONT_HERSHEY_DUPLEX, 0.5, theme_color, 1, cv2.LINE_AA)
        cv2.line(frame, (x, y + 25), (x + w, y + 25), theme_color, 1, cv2.LINE_AA)

    # === TOP-LEFT: Attention Score Panel ===
    att_x, att_y, att_w, att_h = 15, 15, 280, 140
    draw_hud_panel(att_x, att_y, att_w, att_h, "ATTENTION STATUS", (255, 255, 0)) # Cyan
    
    if scoring_result:
        attention_level = scoring_result.get('attention_level', "Very Low")
        attention_score = scoring_result.get('attention_score', 0.0)
        confidence = scoring_result.get('confidence', 0.0)
        
        color = (0, 255, 0) if attention_level == "High" else (0, 255, 255) if attention_level == "Medium" else (0, 165, 255) if attention_level == "Low" else (0, 0, 255)
        
        cv2.putText(frame, f"LEVEL: {attention_level.upper()}", (att_x + 10, att_y + 55), font, font_scale, color, 1, cv2.LINE_AA)
        cv2.putText(frame, f"SCORE: {attention_score:.2f}", (att_x + 10, att_y + 80), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"CONFIDENCE: {confidence:.2f}", (att_x + 10, att_y + 105), font, font_scale, (200, 200, 200), 1, cv2.LINE_AA)
        
        # Futuristic Progress bar
        bar_x, bar_y, bar_w, bar_h = att_x + 10, att_y + 120, 260, 8
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
        fill_w = int(bar_w * attention_score)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), color, -1)
        
        # Grid marks on progress bar
        for i in range(1, 10):
            gx = bar_x + int(bar_w * (i/10))
            cv2.line(frame, (gx, bar_y), (gx, bar_y + bar_h), (30, 30, 30), 1)
    else:
        cv2.putText(frame, "WAITING FOR DATA...", (att_x + 10, att_y + 60), font, font_scale, (150, 150, 150), 1, cv2.LINE_AA)
    
    # === TOP-RIGHT: Head Pose Panel ===
    pose_w, pose_h = 265, 140
    pose_x, pose_y = width - pose_w - 15, 15
    draw_hud_panel(pose_x, pose_y, pose_w, pose_h, "HEAD POSE", (255, 100, 255)) # Magenta
    
    if pose_result:
        pitch, yaw, roll = pose_result.get('pitch', 0.0), pose_result.get('yaw', 0.0), pose_result.get('roll', 0.0)
        
        def angle_color(a): return (0, 255, 0) if abs(a) < 15 else (0, 255, 255) if abs(a) < 30 else (0, 0, 255)
        
        y_offset = pose_y + 55
        for label, val in [("PITCH", pitch), ("YAW", yaw), ("ROLL", roll)]:
            cv2.putText(frame, f"{label}: {val:+.1f}", (pose_x + 10, y_offset), font, font_scale, angle_color(val), 1, cv2.LINE_AA)
            y_offset += 25
            
        cv2.putText(frame, f"CONF: {pose_result.get('confidence', 0.0):.2f}", (pose_x + 10, y_offset), font, font_scale, (200, 200, 200), 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "NO POSE DATA", (pose_x + 10, pose_y + 60), font, font_scale, (150, 150, 150), 1, cv2.LINE_AA)

    # === BOTTOM-LEFT: Gaze & Behavior Panel ===
    gaze_w, gaze_h = 280, 125
    gaze_x, gaze_y = 15, height - gaze_h - 15
    draw_hud_panel(gaze_x, gaze_y, gaze_w, gaze_h, "GAZE & BEHAVIOR", (0, 255, 0)) # Green
    
    y_pos = gaze_y + 55
    has_gaze = False
    if gaze_result and gaze_result.get('confidence', 0.0) > 0:
        has_gaze = True
        gaze_dir = gaze_result.get('gaze_direction', (0.0, 0.0))
        off_axis = gaze_result.get('gaze_off_axis', np.sqrt(gaze_dir[0]**2 + gaze_dir[1]**2) * 30.0)
        
        g_color = (0, 255, 0) if off_axis < 10 else (0, 255, 255) if off_axis < 20 else (0, 0, 255)
        cv2.putText(frame, f"OFF-AXIS: {off_axis:.1f}", (gaze_x + 10, y_pos), font, font_scale, g_color, 1, cv2.LINE_AA)
        y_pos += 22
        cv2.putText(frame, f"CONF: {gaze_result.get('confidence', 0.0):.2f}", (gaze_x + 10, y_pos), font, font_scale, (200, 200, 200), 1, cv2.LINE_AA)
        y_pos += 22

    if scoring_result:
        g_score = scoring_result.get('gaze_score', 0.0)
        b_score = scoring_result.get('behavioral_score', 0.0)
        if g_score > 0:
            has_gaze = True
            c = (0, 255, 0) if g_score > 0.7 else (0, 255, 255) if g_score > 0.4 else (0, 0, 255)
            cv2.putText(frame, f"GAZE SCORE: {g_score:.2f}", (gaze_x + 10, y_pos), font, font_scale, c, 1, cv2.LINE_AA)
            y_pos += 22
        if b_score > 0:
            has_gaze = True
            c = (0, 255, 0) if b_score > 0.7 else (0, 255, 255) if b_score > 0.4 else (0, 0, 255)
            cv2.putText(frame, f"BEHAVIOR: {b_score:.2f}", (gaze_x + 10, y_pos), font, font_scale, c, 1, cv2.LINE_AA)
            
    if not has_gaze:
        cv2.putText(frame, "NO GAZE DATA", (gaze_x + 10, gaze_y + 60), font, font_scale, (150, 150, 150), 1, cv2.LINE_AA)

    # === BOTTOM-RIGHT: System Info Panel ===
    info_w, info_h = 265, 85
    info_x, info_y = width - info_w - 15, height - info_h - 15
    draw_hud_panel(info_x, info_y, info_w, info_h, "SYSTEM INFO", (255, 255, 255))
    
    fps_color = (0, 255, 0) if fps > 20 else (0, 255, 255) if fps > 10 else (0, 0, 255)
    cv2.putText(frame, f"FPS: {fps:.1f}", (info_x + 10, info_y + 55), font, font_scale, fps_color, 1, cv2.LINE_AA)
    
    has_face = faces is not None and len(faces) > 0
    f_status = "DETECTED" if has_face else "NOT DETECTED"
    f_color = (0, 255, 0) if has_face else (0, 0, 255)
    cv2.putText(frame, f"FACE: {f_status}", (info_x + 10, info_y + 75), font, font_scale, f_color, 1, cv2.LINE_AA)

def print_status(scoring_result: dict, frame_count: int, fps: float, verbose: bool = False):
    """Print status information."""
    if not scoring_result:
        return
    
    attention_level = scoring_result.get('attention_level', "Very Low")
    attention_score = scoring_result.get('attention_score', 0.0)
    
    if verbose:
        gaze_score = scoring_result.get('gaze_score', 0.0)
        pose_score = scoring_result.get('pose_score', 0.0)
        behavioral_score = scoring_result.get('behavioral_score', 0.0)
        confidence = scoring_result.get('confidence', 0.0)
        
        print(f"Frame {frame_count:4d} | FPS: {fps:5.1f} | "
              f"Attention: {attention_level} ({attention_score:.2f}) | "
              f"Gaze: {gaze_score:.2f} | Pose: {pose_score:.2f} | "
              f"Behavior: {behavioral_score:.2f} | Conf: {confidence:.2f}")
    else:
        if frame_count % 30 == 0:  # Print every 30 frames (1 second at 30 FPS)
            print(f"Attention: {attention_level} ({attention_score:.2f}) | FPS: {fps:.1f}")

def show_startup_splash_screen(cap):
    """Show a beautiful futuristic startup screen waiting for user to press SPACE."""
    import time
    import sys
    import math
    import random
    import numpy as np
    
    ret, frame = cap.read()
    if not ret:
        return
        
    h, w = 720, 1280  # Force high-definition 720p canvas for splash screen quality
    
    # Create pure sleek dark slate background base
    base_bg = np.zeros((h, w, 3), dtype=np.uint8)
    base_bg[:] = (12, 15, 20)  # Deeper slate
    
    # Generate some background data particles
    particles = []
    for _ in range(60):
        particles.append([random.randint(0, w), random.randint(0, h), random.uniform(0.5, 2.5), random.randint(1, 2)])
        
    margin = 25
    accent_color = (255, 190, 0)  # Bright Electric Blue (BGR)
    sub_color = (150, 100, 0)     # Darker Blue
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    sys_font = cv2.FONT_HERSHEY_PLAIN
    
    print("\nWaiting for user to press SPACE bar to initialize...")
    start_time = time.time()
    
    while True:
        display_frame = base_bg.copy()
        t = time.time() - start_time
        
        # --- 1. Background Particles (Simulating data flow) ---
        for p in particles:
            p[1] -= p[2]  # move up
            if p[1] < 0:
                p[1] = h
                p[0] = random.randint(0, w)
            cv2.circle(display_frame, (int(p[0]), int(p[1])), p[3], sub_color, -1, cv2.LINE_AA)
            
        # --- 2. Sweeping Scan Line ---
        scan_y = int((t * 250) % h)
        cv2.line(display_frame, (0, scan_y), (w, scan_y), accent_color, 1, cv2.LINE_AA)
        
        # Draw a faint fade-out above the scanline
        fade_h = 40
        if scan_y - fade_h > 0:
            overlay = display_frame.copy()
            cv2.rectangle(overlay, (0, scan_y - fade_h), (w, scan_y), sub_color, -1)
            cv2.addWeighted(overlay, 0.15, display_frame, 0.85, 0, display_frame)

        # --- 3. Sleek Borders and Corner Accents ---
        cv2.rectangle(display_frame, (margin, margin), (w - margin, h - margin), (40, 45, 55), 1, cv2.LINE_AA)
        
        cl = 40
        thick = 2
        # Top-Left
        cv2.line(display_frame, (margin, margin), (margin + cl, margin), accent_color, thick, cv2.LINE_AA)
        cv2.line(display_frame, (margin, margin), (margin, margin + cl), accent_color, thick, cv2.LINE_AA)
        # Top-Right
        cv2.line(display_frame, (w - margin, margin), (w - margin - cl, margin), accent_color, thick, cv2.LINE_AA)
        cv2.line(display_frame, (w - margin, margin), (w - margin, margin + cl), accent_color, thick, cv2.LINE_AA)
        # Bottom-Left
        cv2.line(display_frame, (margin, h - margin), (margin + cl, h - margin), accent_color, thick, cv2.LINE_AA)
        cv2.line(display_frame, (margin, h - margin), (margin, h - margin - cl), accent_color, thick, cv2.LINE_AA)
        # Bottom-Right
        cv2.line(display_frame, (w - margin, h - margin), (w - margin - cl, h - margin), accent_color, thick, cv2.LINE_AA)
        cv2.line(display_frame, (w - margin, h - margin), (w - margin, h - margin - cl), accent_color, thick, cv2.LINE_AA)
        
        # --- 4. Dynamic Telemetry Data in Corners ---
        mem_hex = hex(int(t * 1000) % 65535).upper()
        cv2.putText(display_frame, f"SYS.VER: 2.0.4.512", (margin + 15, margin + 25), sys_font, 0.8, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(display_frame, f"MEM: {mem_hex}", (w - margin - 110, margin + 25), sys_font, 0.8, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(display_frame, f"NET: STABLE", (margin + 15, h - margin - 15), sys_font, 0.8, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(display_frame, f"T: {t:.3f}s", (w - margin - 110, h - margin - 15), sys_font, 0.8, (150, 150, 150), 1, cv2.LINE_AA)

        # --- 5. Main Typography ---
        title1 = "REAL-TIME"
        title2 = "ATTENTION TRACKER"
        t1_scale, t2_scale = 1.2, 1.4
        (t1w, t1h), _ = cv2.getTextSize(title1, font, t1_scale, 2)
        (t2w, t2h), _ = cv2.getTextSize(title2, font, t2_scale, 2)
        
        cx, cy = w // 2, h // 2 - 50
        
        # Drop shadow effect
        cv2.putText(display_frame, title1, (cx - t1w // 2 + 2, cy - 20 + 2), font, t1_scale, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(display_frame, title2, (cx - t2w // 2 + 2, cy + 30 + 2), font, t2_scale, (0, 0, 0), 2, cv2.LINE_AA)
        
        # Actual Text
        cv2.putText(display_frame, title1, (cx - t1w // 2, cy - 20), font, t1_scale, accent_color, 2, cv2.LINE_AA)
        cv2.putText(display_frame, title2, (cx - t2w // 2, cy + 30), font, t2_scale, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Version text
        cv2.putText(display_frame, "NEURAL VISION ENGINE v2.0", (cx - t2w // 2, cy + 60), sys_font, 1.0, (180, 180, 180), 1, cv2.LINE_AA)
        
        # --- 6. Advanced Sweeping Arc Spinner ---
        spinner_y = cy + 140
        radius = 35
        angle1 = int((t * 220) % 360)
        angle2 = int((t * -160) % 360)
        angle3 = int((t * 100) % 360)
        
        # Inner Ring
        cv2.ellipse(display_frame, (cx, spinner_y), (radius-8, radius-8), angle1, 0, 180, accent_color, 2, cv2.LINE_AA)
        # Middle Ring
        cv2.ellipse(display_frame, (cx, spinner_y), (radius, radius), angle2, 0, 270, (150, 150, 150), 1, cv2.LINE_AA)
        # Outer dashed ring (simulated by multiple small ellipses)
        for i in range(0, 360, 45):
            cv2.ellipse(display_frame, (cx, spinner_y), (radius+8, radius+8), angle3 + i, 0, 20, sub_color, 1, cv2.LINE_AA)
        
        # Center dot
        cv2.circle(display_frame, (cx, spinner_y), 3, accent_color, -1, cv2.LINE_AA)

        # --- 7. Pulsing Prompt ---
        prompt = "[ INITIATE TRACKING ]"
        prompt_scale = 0.6
        (pw, ph), _ = cv2.getTextSize(prompt, font, prompt_scale, 1)
        
        alpha = (math.sin(t * 4) + 1) / 2
        p_color = int(80 + (175 * alpha))
        cv2.putText(display_frame, prompt, (cx - pw // 2, h - margin - 40), font, prompt_scale, (p_color, p_color, p_color), 2, cv2.LINE_AA)
            
        cv2.imshow("AI Attentiveness Detection System", display_frame)
        key = cv2.waitKey(30) & 0xFF
        if key == 32:  # Space bar
            break
        elif key == 27 or key == ord('q'): # ESC or q
            sys.exit(0)

def main():
    """Main function."""
    args = parse_arguments()
    
    # Enable verbose logging if requested
    if args.verbose:
        logging.getLogger().setLevel(logging.INFO)
    else:
        logging.getLogger().setLevel(logging.ERROR)
    
    # Launch GUI if requested
    if args.gui:
        try:
            from src.gui.main_window import run_gui
            run_gui()
            return
        except Exception as e:
            print(f"Error launching GUI: {e}")
            print("Falling back to CLI mode...")
    
    print("=" * 60)
    print("Real-time User Attentiveness Detection System")
    print("=" * 60)
    print(f"Camera: {args.camera}")
    print(f"Resolution: {args.width}x{args.height}")
    print(f"Target FPS: {args.fps}")
    print(f"Backend: {args.backend}")
    print(f"Fusion Strategy: {args.fusion}")
    print(f"Session ID: {args.session_id or 'auto-generated'}")
    print("=" * 60)
    
    # Initialize components
    components = initialize_components(args.backend, args.fusion, args.session_id)
    if None in components:
        print("Failed to initialize components. Exiting.")
        sys.exit(1)
    
    # Initialize camera
    cap = initialize_camera(args.camera, args.width, args.height, args.fps)
    if cap is None:
        print("Failed to initialize camera. Exiting.")
        sys.exit(1)
        
    # Show Splash Screen if not headless
    if not args.no_display:
        cv2.namedWindow("AI Attentiveness Detection System", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        show_startup_splash_screen(cap)
        
    # Initialize video writer if output specified
    video_writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(args.output, fourcc, args.fps, (args.width, args.height))
        if not video_writer.isOpened():
            print(f"[WARNING] Could not open video writer for {args.output}. Continuing without recording.")
            video_writer = None
        else:
            print(f"Recording to: {args.output}")
    
    # Processing loop
    frame_count = 0
    start_time = time.time()
    
    print("\n" + "=" * 60)
    print("Starting monitoring...")
    print("=" * 60)
    print("Controls:")
    print("  - Press 'q' to quit")
    print("  - Press 's' to save screenshot")
    print("=" * 60)
    print()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Process frame
            processed_frame, faces, gaze_result, pose_result, behavioral_result, fusion_result, scoring_result = \
                process_frame(frame, components)
            
            # Calculate FPS
            frame_count += 1
            elapsed_time = time.time() - start_time
            fps = frame_count / elapsed_time if elapsed_time > 0 else 0
            
            # Draw results (pass fps for display)
            face_detector, gaze_estimator, pose_estimator, behavioral_detector, fusion, scorer = components
            if any([faces, gaze_result, pose_result, scoring_result]):
                processed_frame = draw_results(processed_frame, 
                                           face_detector, faces,
                                           gaze_estimator, gaze_result, 
                                           pose_estimator, pose_result, 
                                           scoring_result, fps)
            
            # Print status
            print_status(scoring_result, frame_count, fps, args.verbose)
            
            # Write to video file
            if video_writer:
                video_writer.write(processed_frame)
            
            # Display frame
            if not args.no_display:
                cv2.imshow("AI Attentiveness Detection System", processed_frame)

                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    filename = f"attentiveness_screenshot_{timestamp}.jpg"
                    cv2.imwrite(filename, processed_frame)
                    print(f"Screenshot saved: {filename}")
            else:
                # Headless mode: avoid busy-looping, throttle to target FPS
                if args.fps and args.fps > 0:
                    time.sleep(max(0, 1.0 / args.fps))
    
    except KeyboardInterrupt:
        print("\nMonitoring interrupted by user")
    finally:
        # Cleanup
        cap.release()
        if video_writer:
            video_writer.release()
        cv2.destroyAllWindows()
        
        # Save session data
        try:
            scorer = components[5] if components and len(components) > 5 else None
            if scorer:
                session_file = None
                try:
                    session_file = scorer.save_session_data()
                except Exception as e:
                    print(f"Warning: failed to save session data: {e}")

                if session_file:
                    print(f"Session data saved: {session_file}")

                try:
                    session_summary = scorer.get_session_summary()
                    print("\n" + "=" * 60)
                    print("SESSION SUMMARY")
                    print("=" * 60)
                    print(f"Session ID: {session_summary.get('session_id', 'N/A')}")
                    print(f"Duration: {session_summary.get('session_duration', 0.0):.1f} seconds")
                    print(f"Total Frames: {session_summary.get('total_frames', 0)}")
                    print(f"Average Attention Score: {session_summary.get('avg_attention_score', 0.0):.2f}")
                    print(f"Focus Percentage: {session_summary.get('focus_percentage', 0.0):.1f}%")
                    print(f"Attention Distribution:")
                    distribution = session_summary.get('attention_distribution', {})
                    total_frames = session_summary.get('total_frames', 0)
                    for level, count in distribution.items():
                        percentage = (count / total_frames * 100) if total_frames > 0 else 0
                        print(f"  {level.title()}: {count} frames ({percentage:.1f}%)")
                    print("=" * 60)
                except Exception as e:
                    print(f"Warning: failed to generate session summary: {e}")
        except Exception:
            # Defensive: don't let cleanup raise
            pass
        
        print("Monitoring ended")

if __name__ == "__main__":
    main() 
```

## `RealTimeAttentionTracker.spec`

```text
# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_data_files

datas = []
datas += collect_data_files('mediapipe')


a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='RealTimeAttentionTracker',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='RealTimeAttentionTracker',
)
```

## `requirements-optional.txt`

```text
# Optional dependencies (not required for MediaPipe + OpenCV + Flask flows)
#
# dlib — on Windows, pip must BUILD from source unless a matching wheel exists.
# Install "Visual Studio Build Tools" with the "Desktop development with C++" workload,
# OR use a pre-built wheel from a trusted source for your Python version, then:
#   pip install dlib
#
dlib>=19.24.0

# deepface — only if you use backend="deepface". Pulls TensorFlow; with TF 2.16+ you may need:
#   pip install tf-keras
deepface>=0.0.79
```

## `requirements.txt`

```text
# Core Computer Vision and Deep Learning
# dlib / deepface are optional (fallback backends). See requirements-optional.txt
opencv-python>=4.8.0
# Legacy mp.solutions API; 0.10.31+ removed it — do not upgrade past 0.10.21 without code migration
mediapipe>=0.10.30,<0.11.0
# Match mediapipe wheels; avoid protobuf 6+ unless you use TensorFlow (conflicts with mediapipe metadata)
protobuf>=4.25.3,<5

# Deep Learning Framework
torch>=2.0.0
torchvision>=0.15.0
torchaudio>=2.0.0

# GUI Framework
PySide6>=6.6.0

# Video Processing and GPU Acceleration
ffmpeg-python>=0.2.0

# Numerical Computing
numpy>=1.24.0
scipy>=1.11.0

# Machine Learning Utilities
scikit-learn>=1.3.0

# Additional Utilities
pillow>=10.0.0
matplotlib>=3.7.0
seaborn>=0.12.0

# Development and Testing
pytest>=7.4.0
black>=23.9.0
flake8>=6.1.0

# Web Server 
flask>=2.3.0
flask-cors>=4.0.0
```

## `setup.py`

```python
#!/usr/bin/env python3
"""
Setup script for the Real-time User Attentiveness Detection System.
"""

import os
import sys
import subprocess
from setuptools import setup, find_packages
from setuptools.command.install import install
from setuptools.command.develop import develop


def read_requirements(filename):
    """Read requirements from file."""
    with open(filename, 'r') as f:
        return [line.strip() for line in f if line.strip() and not line.startswith('#')]


def check_system_requirements():
    """Check if system meets requirements."""
    print("Checking system requirements...")
    
    # Check Python version
    if sys.version_info < (3, 9):
        print("ERROR: Python 3.9 or higher is required")
        return False
    
    print(f"✓ Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    
    # Check for CUDA (optional)
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            print("⚠ CUDA not available - will use CPU")
    except ImportError:
        print("⚠ PyTorch not installed - will install during setup")
    
    # Check for OpenCV
    try:
        import cv2
        print(f"✓ OpenCV {cv2.__version__}")
    except ImportError:
        print("⚠ OpenCV not installed - will install during setup")
    
    return True


def install_requirements():
    """Install required packages."""
    print("Installing required packages...")
    
    try:
        # Install requirements
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"ERROR: Failed to install requirements: {e}")
        return False


def create_directories():
    """Create necessary directories."""
    print("Creating directories...")
    
    directories = [
        "data",
        "data/models",
        "data/configs",
        "logs",
        "screenshots"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created directory: {directory}")


def download_models():
    """Download required models (placeholder for future implementation)."""
    print("Checking for required models...")
    
    # This would download pre-trained models in a real implementation
    # For now, just create placeholder files
    model_files = [
        "data/models/shape_predictor_68_face_landmarks.dat",
        "data/models/face_recognition_model.dat"
    ]
    
    for model_file in model_files:
        if not os.path.exists(model_file):
            # Create placeholder file
            os.makedirs(os.path.dirname(model_file), exist_ok=True)
            with open(model_file, 'w') as f:
                f.write("# Placeholder model file\n")
            print(f"⚠ Created placeholder: {model_file}")
        else:
            print(f"✓ Model exists: {model_file}")


class CustomInstall(install):
    """Custom install command."""
    
    def run(self):
        """Run custom installation."""
        if not check_system_requirements():
            sys.exit(1)
        
        # Run standard install
        install.run(self)
        
        # Post-installation tasks
        create_directories()
        download_models()
        
        print("\n" + "="*60)
        print("Installation completed successfully!")
        print("="*60)
        print("\nTo run the application:")
        print("  python main.py          # Command line interface")
        print("  python gui.py           # GUI interface")
        print("\nTo run tests:")
        print("  python tests/test_basic_functionality.py")
        print("\nFor more information, see README.md")


class CustomDevelop(develop):
    """Custom develop command."""
    
    def run(self):
        """Run custom development installation."""
        if not check_system_requirements():
            sys.exit(1)
        
        # Run standard develop
        develop.run(self)
        
        # Post-installation tasks
        create_directories()
        download_models()
        
        print("\n" + "="*60)
        print("Development installation completed successfully!")
        print("="*60)


# Read README for long description
def read_readme():
    """Read README file."""
    try:
        with open("README.md", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "Real-time User Attentiveness Detection System"


setup(
    name="attentiveness-detection",
    version="1.0.0",
    author="Attentiveness Detection Team",
    author_email="contact@attentiveness-detection.com",
    description="Real-time user attentiveness detection using deep learning and computer vision",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/attentiveness-detection/attentiveness-detection",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Education",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Processing",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.9",
    install_requires=read_requirements("requirements.txt"),
    extras_require={
        "dev": [
            "pytest>=7.4.2",
            "black>=23.9.1",
            "flake8>=6.1.0",
        ],
        "gui": [
            "PySide6>=6.6.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "attentiveness-detection=main:main",
            "attentiveness-gui=gui:run_gui",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.md", "*.txt", "*.json"],
    },
    cmdclass={
        "install": CustomInstall,
        "develop": CustomDevelop,
    },
    keywords=[
        "attentiveness",
        "attention",
        "computer-vision",
        "deep-learning",
        "eye-tracking",
        "face-detection",
        "gaze-estimation",
        "pose-estimation",
        "behavioral-analysis",
        "real-time",
        "monitoring",
        "education",
        "research",
    ],
    project_urls={
        "Bug Reports": "https://github.com/attentiveness-detection/attentiveness-detection/issues",
        "Source": "https://github.com/attentiveness-detection/attentiveness-detection",
        "Documentation": "https://github.com/attentiveness-detection/attentiveness-detection/blob/main/README.md",
    },
)


if __name__ == "__main__":
    # If running directly, perform installation
    if len(sys.argv) == 1:
        print("Installing Attentiveness Detection System...")
        
        if not check_system_requirements():
            sys.exit(1)
        
        if not install_requirements():
            sys.exit(1)
        
        create_directories()
        download_models()
        
        print("\n" + "="*60)
        print("Installation completed successfully!")
        print("="*60)
        print("\nTo run the application:")
        print("  python main.py          # Command line interface")
        print("  python gui.py           # GUI interface")
        print("\nTo run tests:")
        print("  python tests/test_basic_functionality.py")
        print("\nFor more information, see README.md")
    else:
        # Run setup normally
        setup() 
```

## `setup_all.py`

```python
#!/usr/bin/env python3
"""
Comprehensive Setup Script
Downloads all dependencies and models required for the project.
"""

import os
import sys
import subprocess
import urllib.request
import urllib.error
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

# Model URLs
DLIB_SHAPE_PREDICTOR_URL = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"


def check_python_version():
    """Check if Python version is compatible."""
    logger.info("Checking Python version...")
    if sys.version_info < (3, 9):
        logger.error("ERROR: Python 3.9 or higher is required")
        logger.error(f"Current version: {sys.version}")
        return False
    logger.info(f"✓ Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    return True


def create_directories():
    """Create necessary directories."""
    logger.info("\nCreating directories...")
    directories = [
        "data",
        "data/models",
        "data/configs",
        "data/anonymized",
        "logs",
        "screenshots"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"✓ Created/verified: {directory}")


def install_requirements():
    """Install all Python dependencies."""
    logger.info("\n" + "="*60)
    logger.info("Installing Python dependencies...")
    logger.info("="*60)
    
    try:
        # Upgrade pip first
        logger.info("\nUpgrading pip...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"], 
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        logger.info("✓ pip upgraded")
        
        # Install requirements one by one for better error handling
        logger.info("\nInstalling requirements from requirements.txt...")
        with open("requirements.txt", "r") as f:
            requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]
        
        failed_packages = []
        for req in requirements:
            try:
                logger.info(f"Installing {req}...")
                subprocess.check_call([sys.executable, "-m", "pip", "install", req], 
                                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                logger.info(f"✓ {req}")
            except subprocess.CalledProcessError as e:
                logger.warning(f"⚠ Failed to install {req}: {e}")
                failed_packages.append(req)
        
        if failed_packages:
            logger.warning(f"\n⚠ Some packages failed to install: {', '.join(failed_packages)}")
            logger.warning("  These may be optional or may require different installation methods.")
            logger.warning("  The system may still work with the successfully installed packages.")
        
        logger.info("\n✓ Requirements installation completed")
        return True
    except FileNotFoundError:
        logger.error("✗ ERROR: requirements.txt not found")
        return False
    except Exception as e:
        logger.error(f"✗ ERROR: Unexpected error during installation: {e}")
        return False


def download_dlib_model():
    """Download dlib shape predictor model."""
    logger.info("\n" + "="*60)
    logger.info("Downloading dlib models...")
    logger.info("="*60)
    
    model_dir = Path("data/models")
    model_file = model_dir / "shape_predictor_68_face_landmarks.dat"
    compressed_file = model_dir / "shape_predictor_68_face_landmarks.dat.bz2"
    
    # Check if already downloaded
    if model_file.exists():
        logger.info(f"✓ Dlib model already exists: {model_file}")
        return True
    
    try:
        logger.info(f"Downloading dlib shape predictor from: {DLIB_SHAPE_PREDICTOR_URL}")
        logger.info("This may take a few minutes (file size ~100MB)...")
        
        # Download compressed file
        urllib.request.urlretrieve(DLIB_SHAPE_PREDICTOR_URL, compressed_file)
        logger.info("✓ Downloaded compressed model file")
        
        # Check if bz2 module is available for decompression
        try:
            import bz2
            logger.info("Decompressing model file...")
            with bz2.open(compressed_file, 'rb') as f_in:
                with open(model_file, 'wb') as f_out:
                    f_out.write(f_in.read())
            logger.info("✓ Model decompressed successfully")
            
            # Remove compressed file
            compressed_file.unlink()
            logger.info(f"✓ Dlib model saved to: {model_file}")
            return True
        except ImportError:
            logger.warning("⚠ bz2 module not available. Please manually decompress:")
            logger.warning(f"  {compressed_file}")
            logger.warning("  You can use: bzip2 -d shape_predictor_68_face_landmarks.dat.bz2")
            return False
            
    except urllib.error.URLError as e:
        logger.warning(f"⚠ Could not download dlib model: {e}")
        logger.warning("  Note: dlib is optional. The system works with MediaPipe and OpenCV.")
        return False
    except Exception as e:
        logger.warning(f"⚠ Error downloading dlib model: {e}")
        logger.warning("  Note: dlib is optional. The system works with MediaPipe and OpenCV.")
        return False


def initialize_models():
    """Initialize models to trigger automatic downloads (MediaPipe, DeepFace)."""
    logger.info("\n" + "="*60)
    logger.info("Initializing models (triggering automatic downloads)...")
    logger.info("="*60)
    
    try:
        # Initialize MediaPipe (downloads models automatically)
        logger.info("\nInitializing MediaPipe...")
        import mediapipe as mp
        mp_face_detection = mp.solutions.face_detection
        mp_face_mesh = mp.solutions.face_mesh
        
        # Create instances to trigger model download
        face_detection = mp_face_detection.FaceDetection(model_selection=1)
        face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)
        logger.info("✓ MediaPipe models initialized (models downloaded automatically)")
        
    except Exception as e:
        logger.warning(f"⚠ Error initializing MediaPipe: {e}")
    
    try:
        # Initialize DeepFace (downloads models automatically on first use)
        logger.info("\nInitializing DeepFace...")
        from deepface import DeepFace
        logger.info("✓ DeepFace imported (models will download on first use)")
        logger.info("  Note: DeepFace models are large and download on first actual use")
        
    except ImportError:
        logger.warning("⚠ DeepFace not available (optional dependency)")
    except Exception as e:
        logger.warning(f"⚠ Error initializing DeepFace: {e}")
    
    try:
        # Check OpenCV
        logger.info("\nChecking OpenCV...")
        import cv2
        # Check if Haar cascades are available
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        if os.path.exists(cascade_path):
            logger.info("✓ OpenCV Haar cascades available")
        else:
            logger.warning("⚠ OpenCV Haar cascades not found")
            
    except Exception as e:
        logger.warning(f"⚠ Error checking OpenCV: {e}")


def verify_installation():
    """Verify that all critical components are installed."""
    logger.info("\n" + "="*60)
    logger.info("Verifying installation...")
    logger.info("="*60)
    
    critical_modules = [
        ("cv2", "OpenCV"),
        ("numpy", "NumPy"),
        ("mediapipe", "MediaPipe"),
        ("torch", "PyTorch"),
        ("PIL", "Pillow"),
        ("sklearn", "scikit-learn"),
    ]
    
    optional_modules = [
        ("dlib", "Dlib"),
        ("deepface", "DeepFace"),
        ("PySide6", "PySide6"),
    ]
    
    all_ok = True
    
    logger.info("\nCritical modules:")
    for module_name, display_name in critical_modules:
        try:
            __import__(module_name)
            logger.info(f"✓ {display_name}")
        except ImportError:
            logger.error(f"✗ {display_name} - NOT INSTALLED")
            all_ok = False
    
    logger.info("\nOptional modules:")
    for module_name, display_name in optional_modules:
        try:
            __import__(module_name)
            logger.info(f"✓ {display_name}")
        except ImportError:
            logger.warning(f"⚠ {display_name} - Not installed (optional)")
    
    return all_ok


def main():
    """Main setup function."""
    logger.info("\n" + "="*60)
    logger.info("Comprehensive Setup for Attentiveness Detection System")
    logger.info("="*60)
    logger.info("\nThis script will:")
    logger.info("  1. Install all Python dependencies")
    logger.info("  2. Create necessary directories")
    logger.info("  3. Download required model files")
    logger.info("  4. Initialize models (trigger automatic downloads)")
    logger.info("  5. Verify installation")
    logger.info("\n" + "="*60 + "\n")
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Install requirements
    if not install_requirements():
        logger.error("\n✗ Installation failed. Please check the errors above.")
        sys.exit(1)
    
    # Download dlib model (optional)
    download_dlib_model()
    
    # Initialize models (triggers automatic downloads)
    initialize_models()
    
    # Verify installation
    if not verify_installation():
        logger.error("\n✗ Some critical modules are missing. Please check the errors above.")
        sys.exit(1)
    
    logger.info("\n" + "="*60)
    logger.info("✓ Setup completed successfully!")
    logger.info("="*60)
    logger.info("\nNext steps:")
    logger.info("  • Run tests: python test_system.py")
    logger.info("  • Run demo: python demo.py")
    logger.info("  • Run GUI: python gui.py")
    logger.info("  • Run CLI: python main.py")
    logger.info("\nNote: DeepFace models will download automatically on first use.")
    logger.info("      This may take several minutes depending on your internet connection.")
    logger.info("\n")


if __name__ == "__main__":
    main()

```

## `src/__init__.py`

```python
"""
Real-time User Attentiveness Detection System

A comprehensive desktop application for real-time user attentiveness detection
using deep learning and computer vision techniques.
"""

__version__ = "1.0.0"
__author__ = "Attentiveness Detection Team"
__description__ = "Real-time user attentiveness detection using deep learning and computer vision" 
```

## `src/core/__init__.py`

```python
"""
Core modules for the attentiveness detection system.
""" 
```

## `src/core/attentiveness_scoring.py`

```python
"""
Attentiveness Scoring Module

This module calculates the final attentiveness score and manages session-level metrics
for comprehensive attention assessment.
"""

import numpy as np
import time
from typing import Dict, Any, List, Optional
import json
import os
from datetime import datetime

from ..utils.logger import get_logger

logger = get_logger(__name__)


class AttentivenessScorer:
    """Calculates and manages attentiveness scores and session metrics."""
    
    def __init__(self, session_id: Optional[str] = None):
        """
        Initialize attentiveness scorer.
        
        Args:
            session_id: Unique session identifier
        """
        self.session_id = session_id or f"session_{int(time.time())}"
        
        # Session metrics
        self.session_start_time = time.time()
        self.total_frames = 0
        self.attention_scores = []
        self.attention_levels = []
        self.session_events = []
        
        # Performance tracking
        self.scoring_times = []
        
        # Temporal smoothing for attention scores (prevents sudden jumps)
        self.attention_history = []
        self.smoothing_window = 30  # Number of frames for smoothing
        self.smoothing_alpha = 0.1  # Exponential smoothing factor (0-1, lower = more smoothing)
        
        # Attention thresholds (stricter for better accuracy)
        self.attention_thresholds = {
            'high': 0.70,      # High attention requires good pose + gaze
            'medium': 0.50,    # Medium requires at least moderate attention
            'low': 0.30        # Low threshold for minimal attention
        }
        
        # Session statistics
        self.session_stats = {
            'avg_attention_score': 0.0,
            'attention_distribution': {'high': 0, 'medium': 0, 'low': 0, 'very_low': 0},
            'total_duration': 0.0,
            'focus_percentage': 0.0
        }
        
        logger.info(f"Attentiveness scorer initialized for session: {self.session_id}")
    
    def calculate_attention_score(self, gaze_result: Dict[str, Any], 
                                pose_result: Dict[str, Any], 
                                behavioral_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculate comprehensive attention score from multiple modalities.
        
        Args:
            gaze_result: Gaze estimation results
            pose_result: Pose estimation results
            behavioral_result: Behavioral cues results
            
        Returns:
            Dictionary containing attention score and metrics
        """
        start_time = time.time()
        
        try:
            # Extract individual scores
            gaze_score = self._calculate_gaze_score(gaze_result)
            pose_score = self._calculate_pose_score(pose_result)
            behavioral_score = self._calculate_behavioral_score(behavioral_result)
            
            # Calculate weighted attention score (pose is critical indicator)
            # Increased pose weight since head angle is a strong attention signal
            attention_score = (
                0.35 * gaze_score +
                0.45 * pose_score +  # Increased from 0.3 to 0.45
                0.2 * behavioral_score  # Reduced from 0.3 to 0.2
            )
            
            # REMOVED: Hard caps that create barriers and cause extreme jumps
            # The weighted sum naturally handles all cases - no artificial restrictions
            
            # Ensure score is in [0, 1] range
            attention_score = max(0.0, min(1.0, attention_score))
            
            # Apply temporal smoothing to prevent sudden jumps
            attention_score = self._apply_temporal_smoothing(attention_score)
            
            # Determine attention level
            attention_level = self._determine_attention_level(attention_score)
            
            # Calculate confidence
            confidence = self._calculate_overall_confidence(gaze_result, pose_result, behavioral_result)
            
            # Update session metrics
            self._update_session_metrics(attention_score, attention_level)
            
            # Calculate processing time
            processing_time = time.time() - start_time
            self.scoring_times.append(processing_time)
            if len(self.scoring_times) > 100:
                self.scoring_times.pop(0)
            
            result = {
                'attention_score': attention_score,
                'attention_level': attention_level,
                'confidence': confidence,
                'gaze_score': gaze_score,
                'pose_score': pose_score,
                'behavioral_score': behavioral_score,
                'session_duration': time.time() - self.session_start_time,
                'processing_time_ms': processing_time * 1000
            }
            result['issues'] = self.detect_attention_issues(result, pose_result)
            return result
            
        except Exception as e:
            logger.error(f"Error calculating attention score: {e}")
            return self._get_empty_scoring_result()
    
    def _calculate_gaze_score(self, gaze_result: Dict[str, Any]) -> float:
        """Calculate gaze-based attention score with strict penalization for looking away."""
        gaze_direction = gaze_result.get('gaze_direction', (0.0, 0.0))
        gaze_confidence = gaze_result.get('confidence', 0.0)
        is_blinking = gaze_result.get('is_blinking', False)
        
        # Calculate gaze magnitude (distance from center, normalized to 0-1)
        gaze_magnitude = np.sqrt(gaze_direction[0]**2 + gaze_direction[1]**2)
        
        # Strict quadratic decay: if magnitude hits 0.6, score becomes ~0.
        gaze_score = 1.0 - (gaze_magnitude / 0.6)**2
        gaze_score = max(0.0, min(1.0, gaze_score))
        
        # Apply confidence weighting
        gaze_score *= gaze_confidence
        
        # Minimal penalty for blinking (natural behavior)
        if is_blinking:
            gaze_score *= 0.95
        
        return gaze_score
    
    def _calculate_pose_score(self, pose_result: Dict[str, Any]) -> float:
        """Calculate pose-based attention score with strict posture thresholds."""
        pitch = abs(pose_result.get('pitch', 0.0))
        yaw = abs(pose_result.get('yaw', 0.0))
        roll = abs(pose_result.get('roll', 0.0))
        pose_confidence = pose_result.get('confidence', 0.0)
        is_moving = pose_result.get('is_moving', False)
        
        # Calculate pose stability - use maximum angle deviation
        # Explicitly double the penalty for pitch since looking down is the #1 sign of phone usage
        adjusted_pitch = pitch * 2.0
        max_angle = max(adjusted_pitch, yaw, roll)
        
        # Strict posture check:
        # 0-15 degrees is great, drops sharply after 20, effectively 0 at >40 degrees.
        pose_score = 1.0 - (max_angle / 40.0)**2
        pose_score = max(0.0, min(1.0, pose_score))
        
        # Apply confidence weighting
        pose_score *= pose_confidence
        
        # Minimal penalty for movement (natural behavior)
        if is_moving:
            pose_score *= 0.97
        
        return pose_score
    
    def _calculate_behavioral_score(self, behavioral_result: Dict[str, Any]) -> float:
        """Calculate behavioral-based attention score."""
        blink_rate = behavioral_result.get('blink_rate', 0.0)
        yawn_rate = behavioral_result.get('yawn_rate', 0.0)
        fatigue_score = behavioral_result.get('fatigue_score', 0.0)
        movement_level = behavioral_result.get('movement_level', 0.0)
        
        # Calculate behavioral score (inverse of fatigue)
        behavioral_score = 1.0 - fatigue_score
        
        # More lenient movement penalty
        if movement_level > 0.5:  # Increased threshold
            behavioral_score *= 0.85
        
        # Normalize blink rate (more lenient)
        if blink_rate > 30:  # Increased threshold
            behavioral_score *= 0.9
        
        # Normalize yawn rate (more lenient)
        if yawn_rate > 8:  # Increased threshold
            behavioral_score *= 0.8
        
        return behavioral_score
    
    def _apply_temporal_smoothing(self, attention_score: float) -> float:
        """
        Apply temporal smoothing to prevent sudden jumps in attention scores.
        Uses exponential moving average for responsive yet stable smoothing.
        """
        # Add current score to history
        self.attention_history.append(attention_score)
        
        # Maintain smoothing window size
        if len(self.attention_history) > self.smoothing_window:
            self.attention_history.pop(0)
        
        # If we don't have enough history, return current score
        if len(self.attention_history) < 2:
            return attention_score
        
        # Apply exponential moving average for smooth transitions
        # Lower alpha = more smoothing (less responsive to sudden changes)
        smoothed_score = self.attention_history[0]
        
        for score in self.attention_history[1:]:
            smoothed_score = self.smoothing_alpha * score + (1 - self.smoothing_alpha) * smoothed_score
        
        return smoothed_score
    
    def _determine_attention_level(self, attention_score: float) -> str:
        """Determine attention level based on score (more lenient thresholds)."""
        if attention_score >= self.attention_thresholds['high']:
            return "High"
        elif attention_score >= self.attention_thresholds['medium']:
            return "Medium"
        elif attention_score >= self.attention_thresholds['low']:
            return "Low"
        else:
            return "Very Low"
    
    def _calculate_overall_confidence(self, gaze_result: Dict[str, Any], 
                                    pose_result: Dict[str, Any], 
                                    behavioral_result: Dict[str, Any]) -> float:
        """Calculate overall confidence in the attention assessment."""
        gaze_conf = gaze_result.get('confidence', 0.0)
        pose_conf = pose_result.get('confidence', 0.0)
        
        # Behavioral confidence is implicit
        behavioral_conf = 0.6  # Default confidence
        
        # Weighted average
        total_confidence = (
            0.4 * gaze_conf +
            0.3 * pose_conf +
            0.3 * behavioral_conf
        )
        
        return min(total_confidence, 1.0)
    
    def _update_session_metrics(self, attention_score: float, attention_level: str) -> None:
        """Update session-level metrics."""
        self.total_frames += 1
        self.attention_scores.append(attention_score)
        self.attention_levels.append(attention_level)
        
        # Update attention distribution
        if attention_level == "High":
            self.session_stats['attention_distribution']['high'] += 1
        elif attention_level == "Medium":
            self.session_stats['attention_distribution']['medium'] += 1
        elif attention_level == "Low":
            self.session_stats['attention_distribution']['low'] += 1
        else:
            self.session_stats['attention_distribution']['very_low'] += 1
        
        # Update average attention score
        if self.attention_scores:
            self.session_stats['avg_attention_score'] = np.mean(self.attention_scores)
        
        # Update session duration
        self.session_stats['total_duration'] = time.time() - self.session_start_time
        
        # Calculate focus percentage (time spent with medium or high attention)
        focus_frames = (self.session_stats['attention_distribution']['high'] + 
                       self.session_stats['attention_distribution']['medium'])
        if self.total_frames > 0:
            self.session_stats['focus_percentage'] = (focus_frames / self.total_frames) * 100.0
    
    def get_session_summary(self) -> Dict[str, Any]:
        """Get comprehensive session summary."""
        return {
            'session_id': self.session_id,
            'session_duration': self.session_stats['total_duration'],
            'total_frames': self.total_frames,
            'avg_attention_score': self.session_stats['avg_attention_score'],
            'focus_percentage': self.session_stats['focus_percentage'],
            'attention_distribution': self.session_stats['attention_distribution'],
            'avg_processing_time_ms': np.mean(self.scoring_times) * 1000 if self.scoring_times else 0.0
        }
    
    def get_attention_trend(self, window_size: int = 30) -> str:
        """Get attention trend over recent frames."""
        if len(self.attention_scores) < window_size:
            return "Insufficient Data"
        
        recent_scores = self.attention_scores[-window_size:]
        trend = np.polyfit(range(len(recent_scores)), recent_scores, 1)[0]
        
        if trend > 0.01:
            return "Improving"
        elif trend < -0.01:
            return "Declining"
        else:
            return "Stable"
    
    def detect_attention_issues(self, scoring_result: Dict[str, Any], pose_result: Dict[str, Any] = None) -> List[str]:
        """Detect potential attention issues."""
        issues = []
        
        attention_score = scoring_result.get('attention_score', 0.0)
        gaze_score = scoring_result.get('gaze_score', 0.0)
        pose_score = scoring_result.get('pose_score', 0.0)
        behavioral_score = scoring_result.get('behavioral_score', 0.0)
        
        # Check for phone/device usage
        if pose_result:
            pitch = pose_result.get('pitch', 0.0)
            if pitch < -12 or pitch > 15:  # Looking down (or sharply up)
                issues.append("DEVICE USAGE / LOOKING DOWN")
        
        # Check for low attention score
        if attention_score < 0.3:  # More lenient threshold
            issues.append("Low attention level")
        
        # Check for gaze issues
        if gaze_score < 0.2:  # More lenient threshold
            issues.append("Poor gaze focus")
        
        # Check for pose issues (only if we didn't already flag device usage)
        if pose_score < 0.2 and not any("DEVICE USAGE" in i for i in issues):
            issues.append("Head turned away")
        
        # Check for behavioral issues
        if behavioral_score < 0.3:  # More lenient threshold
            issues.append("Fatigue indicators")
        
        return issues
    
    def save_session_data(self, filepath: Optional[str] = None) -> str:
        """Save session data to a well-structured JSON file."""
        # Ensure output directory exists
        default_dir = "summary_report"
        os.makedirs(default_dir, exist_ok=True)

        if filepath is None:
            session_num = 1
            for existing_file in os.listdir(default_dir):
                if existing_file.startswith("Session ") and existing_file.endswith(".json"):
                    try:
                        parts = existing_file.split(" ")
                        if len(parts) > 1:
                            num_part = parts[1].split("_")[0]
                            num = int(num_part)
                            if num >= session_num:
                                session_num = num + 1
                    except ValueError:
                        pass
                        
            timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
            filename = f"Session {session_num}_{timestamp}.json"
            filepath = os.path.join(default_dir, filename)

        # Capture final end time once for consistency
        session_end_time = time.time()

        # Build metadata with both epoch and human-readable timestamps
        metadata = {
            "session_id": self.session_id,
            "started_at": {
                "epoch": self.session_start_time,
                "iso": datetime.fromtimestamp(self.session_start_time).isoformat(),
            },
            "ended_at": {
                "epoch": session_end_time,
                "iso": datetime.fromtimestamp(session_end_time).isoformat(),
            },
        }

        # High-level summary remains compatible with existing structure
        summary = self.get_session_summary()

        # Frame-wise data as structured objects instead of parallel arrays
        frames: List[Dict[str, Any]] = []
        for idx, score in enumerate(self.attention_scores):
            level = self.attention_levels[idx] if idx < len(self.attention_levels) else None
            frames.append(
                {
                    "index": idx,
                    "attention_score": float(score),
                    "attention_level": level,
                }
            )

        performance_metrics = {
            "avg_processing_time_ms": float(np.mean(self.scoring_times) * 1000) if self.scoring_times else 0.0,
            "total_scoring_operations": len(self.scoring_times),
        }

        session_data = {
            "metadata": metadata,
            "summary": summary,
            "frames": frames,
            "performance": performance_metrics,
        }

        try:
            with open(filepath, "w") as f:
                json.dump(session_data, f, indent=2)
            logger.info(f"Session data saved to: {filepath}")
            return filepath
        except Exception as e:
            logger.error(f"Error saving session data: {e}")
            return ""
    
    def _get_empty_scoring_result(self) -> Dict[str, Any]:
        """Return empty scoring result."""
        return {
            'attention_score': 0.0,
            'attention_level': "Very Low",
            'confidence': 0.0,
            'gaze_score': 0.0,
            'pose_score': 0.0,
            'behavioral_score': 0.0,
            'session_duration': 0.0,
            'processing_time_ms': 0.0
        }
    
    def get_attention_summary(self, scoring_result: Dict[str, Any]) -> str:
        """Get human-readable attention summary."""
        attention_level = scoring_result.get('attention_level', "Very Low")
        attention_score = scoring_result.get('attention_score', 0.0)
        confidence = scoring_result.get('confidence', 0.0)
        
        if confidence < 0.3:
            return f"{attention_level} Attention (Low Confidence)"
        else:
            return f"{attention_level} Attention ({attention_score:.2f})"
    
    def reset_session(self, new_session_id: Optional[str] = None) -> None:
        """Reset session metrics for a new session."""
        if new_session_id:
            self.session_id = new_session_id
        else:
            self.session_id = f"session_{int(time.time())}"
        
        self.session_start_time = time.time()
        self.total_frames = 0
        self.attention_scores.clear()
        self.attention_levels.clear()
        self.session_events.clear()
        self.scoring_times.clear()
        self.attention_history.clear()  # Reset smoothing history
        
        # Reset session statistics
        self.session_stats = {
            'avg_attention_score': 0.0,
            'attention_distribution': {'high': 0, 'medium': 0, 'low': 0, 'very_low': 0},
            'total_duration': 0.0,
            'focus_percentage': 0.0
        }
        
        logger.info(f"Session reset: {self.session_id}")
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get scoring performance metrics."""
        avg_processing_time = np.mean(self.scoring_times) if self.scoring_times else 0.0
        
        return {
            'avg_processing_time_ms': avg_processing_time * 1000,
            'total_scoring_operations': len(self.scoring_times),
            'session_duration': time.time() - self.session_start_time,
            'attention_thresholds': self.attention_thresholds
        } 
```

## `src/core/behavioral_cues.py`

```python
"""
Behavioral Cues Detection Module

This module detects behavioral cues such as blinking, yawning, and other
indicators that can be used to assess attentiveness and fatigue.
"""

import cv2
import numpy as np
from typing import Dict, Any, List, Optional
import time

from ..utils.logger import get_logger

logger = get_logger(__name__)


class BehavioralCuesDetector:
    """Detects behavioral cues like blinking, yawning, and movement patterns."""
    
    def __init__(self):
        """Initialize the behavioral cues detector."""
        # Eye aspect ratio thresholds (adjusted for MediaPipe)
        self.ear_threshold = 0.21  # Adjusted for MediaPipe landmarks
        self.ear_history = []
        self.max_ear_history = 30
        
        # Mouth aspect ratio thresholds
        self.mar_threshold = 0.5  # Adjusted for MediaPipe
        self.mar_history = []
        self.max_mar_history = 30
        
        # Blink detection
        self.blink_counter = 0
        self.last_blink_time = time.time()
        self.blink_rate_history = []
        
        # Yawn detection
        self.yawn_counter = 0
        self.last_yawn_time = time.time()
        self.yawn_rate_history = []
        
        # Movement detection
        self.movement_threshold = 0.05  # Reduced for more sensitive detection
        self.movement_history = []
        self.max_movement_history = 10
        
        # Fatigue detection
        self.fatigue_threshold = 0.6
        self.fatigue_history = []
        self.max_fatigue_history = 60
        
        logger.info("Behavioral cues detector initialized")
    
    def detect_cues(self, frame: np.ndarray, face_landmarks: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Detect behavioral cues from the frame and face landmarks.
        
        Args:
            frame: Input frame
            face_landmarks: Face landmarks from MediaPipe or other detector
            
        Returns:
            Dictionary containing detected behavioral cues
        """
        # If no face landmarks provided, try to detect faces first
        if face_landmarks is None:
            # Create a simple test result for when no face is detected
            return self._get_empty_cues_result()
        
        # Extract eye and mouth landmarks from MediaPipe format
        eye_landmarks = self._extract_eye_landmarks_mediapipe(face_landmarks)
        mouth_landmarks = self._extract_mouth_landmarks_mediapipe(face_landmarks)
        
        if not eye_landmarks or not mouth_landmarks:
            return self._get_empty_cues_result()
        
        # Calculate aspect ratios
        left_ear = self._calculate_eye_aspect_ratio_mediapipe(eye_landmarks['left'])
        right_ear = self._calculate_eye_aspect_ratio_mediapipe(eye_landmarks['right'])
        avg_ear = (left_ear + right_ear) / 2.0
        
        mar = self._calculate_mouth_aspect_ratio_mediapipe(mouth_landmarks)
        
        # Update histories
        self._update_ear_history(avg_ear)
        self._update_mar_history(mar)
        
        # Detect blinks
        is_blinking = self._detect_blink(avg_ear)
        blink_rate = self._calculate_blink_rate()
        
        # Detect yawns
        is_yawning = self._detect_yawn(mar)
        yawn_rate = self._calculate_yawn_rate()
        
        # Detect movement
        movement_level = self._detect_movement_mediapipe(face_landmarks)
        
        # Calculate fatigue score
        fatigue_score = self._calculate_fatigue_score(blink_rate, yawn_rate, movement_level)
        
        # Detect fatigue level
        fatigue_level = self._detect_fatigue_level(fatigue_score)
        
        return {
            'left_ear': left_ear,
            'right_ear': right_ear,
            'avg_ear': avg_ear,
            'mar': mar,
            'is_blinking': is_blinking,
            'blink_rate': blink_rate,
            'is_yawning': is_yawning,
            'yawn_rate': yawn_rate,
            'movement_level': movement_level,
            'fatigue_score': fatigue_score,
            'fatigue_level': fatigue_level,
            'eye_landmarks': eye_landmarks,
            'mouth_landmarks': mouth_landmarks,
            'confidence': self._calculate_confidence(avg_ear, mar, movement_level)
        }
    
    def _extract_eye_landmarks_mediapipe(self, face_landmarks: Dict[str, Any]) -> Optional[Dict[str, List[tuple]]]:
        """Extract eye landmarks from MediaPipe face mesh."""
        try:
            landmarks = face_landmarks.get('landmarks', [])
            if len(landmarks) < 468:  # MediaPipe face mesh has 468 landmarks
                return None
            
            # MediaPipe eye landmark indices
            left_eye_indices = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
            right_eye_indices = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
            
            left_eye = [landmarks[i] for i in left_eye_indices if i < len(landmarks)]
            right_eye = [landmarks[i] for i in right_eye_indices if i < len(landmarks)]
            
            if len(left_eye) < 8 or len(right_eye) < 8:
                return None
            
            return {
                'left': left_eye,
                'right': right_eye
            }
            
        except Exception as e:
            logger.error(f"Error extracting eye landmarks: {e}")
            return None
    
    def _extract_mouth_landmarks_mediapipe(self, face_landmarks: Dict[str, Any]) -> Optional[List[tuple]]:
        """Extract mouth landmarks from MediaPipe face mesh."""
        try:
            landmarks = face_landmarks.get('landmarks', [])
            if len(landmarks) < 468:
                return None
            
            # MediaPipe mouth landmark indices
            mouth_indices = [61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
            
            mouth_landmarks = [landmarks[i] for i in mouth_indices if i < len(landmarks)]
            
            if len(mouth_landmarks) < 8:
                return None
            
            return mouth_landmarks
            
        except Exception as e:
            logger.error(f"Error extracting mouth landmarks: {e}")
            return None
    
    def _calculate_eye_aspect_ratio_mediapipe(self, eye_landmarks: List[tuple]) -> float:
        """Calculate eye aspect ratio for MediaPipe landmarks."""
        try:
            if len(eye_landmarks) < 6:
                return 0.0
            
            # Use 6 key points for EAR calculation
            # Vertical distances
            A = np.linalg.norm(np.array(eye_landmarks[1]) - np.array(eye_landmarks[5]))
            B = np.linalg.norm(np.array(eye_landmarks[2]) - np.array(eye_landmarks[4]))
            
            # Horizontal distance
            C = np.linalg.norm(np.array(eye_landmarks[0]) - np.array(eye_landmarks[3]))
            
            # Eye aspect ratio
            ear = (A + B) / (2.0 * C)
            
            return ear
            
        except Exception as e:
            logger.error(f"Error calculating EAR: {e}")
            return 0.0
    
    def _calculate_mouth_aspect_ratio_mediapipe(self, mouth_landmarks: List[tuple]) -> float:
        """Calculate mouth aspect ratio for MediaPipe landmarks."""
        try:
            if len(mouth_landmarks) < 6:
                return 0.0
            
            # Use key mouth points for MAR calculation
            # Vertical distance
            A = np.linalg.norm(np.array(mouth_landmarks[2]) - np.array(mouth_landmarks[6]))
            
            # Horizontal distance
            B = np.linalg.norm(np.array(mouth_landmarks[0]) - np.array(mouth_landmarks[4]))
            
            # Mouth aspect ratio
            mar = A / B if B > 0 else 0.0
            
            return mar
            
        except Exception as e:
            logger.error(f"Error calculating MAR: {e}")
            return 0.0
    
    def _update_ear_history(self, ear: float) -> None:
        """Update eye aspect ratio history."""
        self.ear_history.append(ear)
        if len(self.ear_history) > self.max_ear_history:
            self.ear_history.pop(0)
    
    def _update_mar_history(self, mar: float) -> None:
        """Update mouth aspect ratio history."""
        self.mar_history.append(mar)
        if len(self.mar_history) > self.max_mar_history:
            self.mar_history.pop(0)
    
    def _detect_blink(self, ear: float) -> bool:
        """Detect if the person is blinking."""
        is_blinking = ear < self.ear_threshold
        
        if is_blinking and len(self.ear_history) > 1:
            # Check if this is a new blink (ear was high, now low)
            if self.ear_history[-2] >= self.ear_threshold:
                self.blink_counter += 1
                self.last_blink_time = time.time()
        
        return is_blinking
    
    def _detect_yawn(self, mar: float) -> bool:
        """Detect if the person is yawning."""
        is_yawning = mar > self.mar_threshold
        
        if is_yawning and len(self.mar_history) > 1:
            # Check if this is a new yawn (mar was low, now high)
            if self.mar_history[-2] <= self.mar_threshold:
                self.yawn_counter += 1
                self.last_yawn_time = time.time()
        
        return is_yawning
    
    def _calculate_blink_rate(self) -> float:
        """Calculate blink rate (blinks per minute)."""
        current_time = time.time()
        time_window = 60.0  # 1 minute window
        
        # Count blinks in the last minute
        recent_blinks = 0
        for i in range(len(self.ear_history) - 1):
            if (self.ear_history[i] >= self.ear_threshold and 
                self.ear_history[i + 1] < self.ear_threshold):
                recent_blinks += 1
        
        # Estimate blink rate
        if len(self.ear_history) > 0:
            time_span = len(self.ear_history) / 30.0  # Assuming 30 FPS
            blink_rate = (recent_blinks / time_span) * 60.0
        else:
            blink_rate = 0.0
        
        return min(blink_rate, 60.0)  # Cap at 60 blinks per minute
    
    def _calculate_yawn_rate(self) -> float:
        """Calculate yawn rate (yawns per hour)."""
        current_time = time.time()
        time_window = 3600.0  # 1 hour window
        
        # Count yawns in the last hour
        recent_yawns = 0
        for i in range(len(self.mar_history) - 1):
            if (self.mar_history[i] <= self.mar_threshold and 
                self.mar_history[i + 1] > self.mar_threshold):
                recent_yawns += 1
        
        # Estimate yawn rate
        if len(self.mar_history) > 0:
            time_span = len(self.mar_history) / 30.0  # Assuming 30 FPS
            yawn_rate = (recent_yawns / time_span) * 3600.0
        else:
            yawn_rate = 0.0
        
        return min(yawn_rate, 10.0)  # Cap at 10 yawns per hour
    
    def _detect_movement_mediapipe(self, face_landmarks: Dict[str, Any]) -> float:
        """Detect movement level using MediaPipe landmarks."""
        try:
            landmarks = face_landmarks.get('landmarks', [])
            if len(landmarks) < 10:
                return 0.0
            
            # Use key facial landmarks for movement detection
            key_indices = [1, 10, 33, 263, 61, 291]  # Nose, chin, eyes, mouth
            current_positions = []
            
            for idx in key_indices:
                if idx < len(landmarks):
                    current_positions.append(landmarks[idx])
            
            if len(current_positions) < 3:
                return 0.0
            
            # Calculate movement magnitude
            if len(self.movement_history) > 0:
                last_positions = self.movement_history[-1]
                if len(last_positions) == len(current_positions):
                    movement = 0.0
                    for i in range(len(current_positions)):
                        if i < len(last_positions):
                            diff = np.linalg.norm(
                                np.array(current_positions[i]) - np.array(last_positions[i])
                            )
                            movement += diff
                    
                    movement /= len(current_positions)
                    movement = min(movement, 1.0)  # Normalize
                else:
                    movement = 0.0
            else:
                movement = 0.0
            
            # Update movement history
            self.movement_history.append(current_positions)
            if len(self.movement_history) > self.max_movement_history:
                self.movement_history.pop(0)
            
            return movement
            
        except Exception as e:
            logger.error(f"Error detecting movement: {e}")
            return 0.0
    
    def _calculate_fatigue_score(self, blink_rate: float, yawn_rate: float, movement_level: float) -> float:
        """Calculate fatigue score (0.0 = alert, 1.0 = very fatigued)."""
        # Normalize inputs
        normalized_blink_rate = min(blink_rate / 20.0, 1.0)  # Normal blink rate ~15-20/min
        normalized_yawn_rate = min(yawn_rate / 5.0, 1.0)     # Normal yawn rate ~0-5/hour
        normalized_movement = movement_level
        
        # Weighted combination
        fatigue_score = (
            0.4 * normalized_blink_rate +
            0.4 * normalized_yawn_rate +
            0.2 * normalized_movement
        )
        
        return min(fatigue_score, 1.0)
    
    def _detect_fatigue_level(self, fatigue_score: float) -> str:
        """Detect fatigue level based on fatigue score."""
        if fatigue_score > 0.7:
            return "High Fatigue"
        elif fatigue_score > 0.4:
            return "Moderate Fatigue"
        elif fatigue_score > 0.2:
            return "Low Fatigue"
        else:
            return "Alert"
    
    def _calculate_confidence(self, ear: float, mar: float, movement: float) -> float:
        """Calculate confidence in behavioral cues detection."""
        # Higher confidence when landmarks are well-defined
        confidence = 0.5  # Base confidence
        
        # Adjust based on landmark quality
        if ear > 0.1:  # Good eye landmarks
            confidence += 0.2
        if mar > 0.1:  # Good mouth landmarks
            confidence += 0.2
        if movement < 0.5:  # Stable face
            confidence += 0.1
        
        return min(confidence, 1.0)
    
    def _get_empty_cues_result(self) -> Dict[str, Any]:
        """Return empty behavioral cues result."""
        return {
            'left_ear': 0.0,
            'right_ear': 0.0,
            'avg_ear': 0.0,
            'mar': 0.0,
            'is_blinking': False,
            'blink_rate': 0.0,
            'is_yawning': False,
            'yawn_rate': 0.0,
            'movement_level': 0.0,
            'fatigue_score': 0.0,
            'fatigue_level': 'No Face Detected',
            'eye_landmarks': None,
            'mouth_landmarks': None,
            'confidence': 0.0
        }
    
    def get_behavioral_summary(self, cues_result: Dict[str, Any]) -> str:
        """Get human-readable behavioral summary."""
        blink_rate = cues_result.get('blink_rate', 0.0)
        yawn_rate = cues_result.get('yawn_rate', 0.0)
        fatigue_score = cues_result.get('fatigue_score', 0.0)
        fatigue_level = cues_result.get('fatigue_level', 'Unknown')
        
        if fatigue_level == 'High Fatigue':
            return "High Fatigue - Frequent blinking and yawning detected"
        elif fatigue_level == 'Moderate Fatigue':
            return "Moderate Fatigue - Some signs of tiredness"
        elif fatigue_level == 'Low Fatigue':
            return "Low Fatigue - Slight signs of tiredness"
        elif blink_rate > 25:
            return "Frequent Blinking - May indicate tiredness"
        elif yawn_rate > 3:
            return "Frequent Yawning - May indicate fatigue"
        else:
            return "Normal Behavior - Alert and attentive" 
```

## `src/core/face_detection.py`

```python
"""
Face Detection Module

This module provides multi-backend face detection capabilities using:
- MediaPipe (primary, recommended)
- DeepFace (fallback)
- OpenCV (fallback)

The module includes face tracking and visualization utilities.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import logging
import warnings
import os

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')

from ..utils.mediapipe_solutions import mp_solutions, SOLUTIONS_AVAILABLE as MP_AVAILABLE

# DeepFace is imported lazily (see _get_deepface) so importing this module does not
# pull TensorFlow / tf-keras / RetinaFace unless the deepface backend is used.

try:
    import dlib
    DLIB_AVAILABLE = True
except ImportError:
    DLIB_AVAILABLE = False
    # Suppress warning
    pass

from ..utils.logger import get_logger

logger = get_logger(__name__)

_deepface_tried = False
_deepface_cls = None  # type: ignore


def _get_deepface():
    """Load DeepFace only when needed (avoids heavy TF stack at import time)."""
    global _deepface_tried, _deepface_cls
    if _deepface_tried:
        return _deepface_cls
    _deepface_tried = True
    try:
        from deepface import DeepFace as _DF

        _deepface_cls = _DF
        return _deepface_cls
    except Exception as e:
        logger.warning(f"DeepFace not available: {e}")
        _deepface_cls = None
        return None


class FaceDetector:
    """Multi-backend face detector with tracking capabilities."""
    
    def __init__(self, backend: str = "mediapipe", confidence_threshold: float = 0.5):
        """
        Initialize face detector.
        
        Args:
            backend: Detection backend ("mediapipe", "deepface", "opencv", "dlib")
            confidence_threshold: Minimum confidence for face detection
        """
        self.backend = backend
        self.confidence_threshold = confidence_threshold
        self.tracked_faces = {}  # face_id -> {bbox, confidence, frame_count}
        self.next_face_id = 0
        
        # Initialize MediaPipe
        if MP_AVAILABLE and mp_solutions is not None and backend == "mediapipe":
            self.mp_face_detection = mp_solutions.face_detection
            self.mp_drawing = mp_solutions.drawing_utils
            self.face_detection = self.mp_face_detection.FaceDetection(
                model_selection=1,  # 0 for short-range, 1 for full-range
                min_detection_confidence=confidence_threshold
            )
        else:
            self.mp_face_detection = None
            self.mp_drawing = None
            self.face_detection = None
        
        # Initialize OpenCV cascade classifier
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        logger.info(f"Face detector initialized with backend: {backend}")
    
    def detect_faces(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect faces in the frame using the specified backend.
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            List of face detections with bounding boxes and confidence scores
        """
        if self.backend == "mediapipe":
            return self._detect_mediapipe(frame)
        elif self.backend == "deepface":
            df = _get_deepface()
            if df is not None:
                return self._detect_deepface(frame, df)
            logger.warning("DeepFace backend requested but not available; using MediaPipe")
            return self._detect_mediapipe(frame)
        elif self.backend == "opencv":
            return self._detect_opencv(frame)
        elif self.backend == "dlib" and DLIB_AVAILABLE:
            return self._detect_dlib(frame)
        else:
            # Fallback to MediaPipe
            logger.warning(f"Backend {self.backend} not available, using MediaPipe")
            return self._detect_mediapipe(frame)
    
    def _detect_mediapipe(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Detect faces using MediaPipe."""
        # Check if MediaPipe is initialized
        if self.face_detection is None:
            logger.warning("MediaPipe not initialized, falling back to OpenCV")
            return self._detect_opencv(frame)
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_detection.process(rgb_frame)
        
        faces = []
        if results.detections:
            h, w = frame.shape[:2]
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                confidence = detection.score[0]
                
                if confidence >= self.confidence_threshold:
                    x = int(bbox.xmin * w)
                    y = int(bbox.ymin * h)
                    width = int(bbox.width * w)
                    height = int(bbox.height * h)
                    
                    faces.append({
                        'bbox': (x, y, width, height),
                        'confidence': confidence,
                        'landmarks': self._extract_mediapipe_landmarks(detection, w, h)
                    })
        
        return faces
    
    def _detect_deepface(self, frame: np.ndarray, DeepFace) -> List[Dict[str, Any]]:
        """Detect faces using DeepFace."""
        try:
            results = DeepFace.extract_faces(
                frame, 
                detector_backend='opencv',
                enforce_detection=False
            )
            
            faces = []
            for result in results:
                bbox = result['facial_area']
                faces.append({
                    'bbox': (bbox['x'], bbox['y'], bbox['w'], bbox['h']),
                    'confidence': 0.8,  # DeepFace doesn't provide confidence
                    'landmarks': None
                })
            
            return faces
        except Exception as e:
            logger.error(f"DeepFace detection failed: {e}")
            return []
    
    def _detect_opencv(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Detect faces using OpenCV Haar cascades."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(30, 30)
        )
        
        detected_faces = []
        for (x, y, w, h) in faces:
            detected_faces.append({
                'bbox': (x, y, w, h),
                'confidence': 0.7,  # OpenCV doesn't provide confidence
                'landmarks': None
            })
        
        return detected_faces
    
    def _detect_dlib(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Detect faces using Dlib (if available)."""
        if not DLIB_AVAILABLE:
            return []
        
        try:
            # This would require a dlib face detector
            # For now, return empty list
            return []
        except Exception as e:
            logger.error(f"Dlib detection failed: {e}")
            return []
    
    def _extract_mediapipe_landmarks(self, detection, w: int, h: int) -> Dict[str, Tuple[int, int]]:
        """Extract facial landmarks from MediaPipe detection."""
        landmarks = {}
        if hasattr(detection.location_data, 'relative_keypoints'):
            keypoints = detection.location_data.relative_keypoints
            landmark_names = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear']
            
            for i, (name, keypoint) in enumerate(zip(landmark_names, keypoints)):
                x = int(keypoint.x * w)
                y = int(keypoint.y * h)
                landmarks[name] = (x, y)
        
        return landmarks
    
    def track_faces(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect and track faces across frames.
        
        Args:
            frame: Input frame
            
        Returns:
            List of tracked faces with IDs
        """
        current_faces = self.detect_faces(frame)
        tracked_faces = []
        
        # Simple tracking by detection (can be improved with Kalman filters)
        for face in current_faces:
            bbox = face['bbox']
            
            # Find closest tracked face
            best_match = None
            best_iou = 0.5  # Minimum IoU threshold
            
            for face_id, tracked_face in self.tracked_faces.items():
                tracked_bbox = tracked_face['bbox']
                iou = self._calculate_iou(bbox, tracked_bbox)
                
                if iou > best_iou:
                    best_iou = iou
                    best_match = face_id
            
            if best_match is not None:
                # Update existing track
                self.tracked_faces[best_match].update({
                    'bbox': bbox,
                    'confidence': face['confidence'],
                    'frame_count': self.tracked_faces[best_match]['frame_count'] + 1
                })
                face['track_id'] = best_match
            else:
                # Create new track
                face['track_id'] = self.next_face_id
                self.tracked_faces[self.next_face_id] = {
                    'bbox': bbox,
                    'confidence': face['confidence'],
                    'frame_count': 1
                }
                self.next_face_id += 1
            
            tracked_faces.append(face)
        
        # Remove stale tracks
        stale_ids = []
        for face_id, tracked_face in self.tracked_faces.items():
            if tracked_face['frame_count'] > 30:  # Remove after 30 frames without detection
                stale_ids.append(face_id)
        
        for face_id in stale_ids:
            del self.tracked_faces[face_id]
        
        return tracked_faces
    
    def _calculate_iou(self, bbox1: Tuple[int, int, int, int], 
                      bbox2: Tuple[int, int, int, int]) -> float:
        """Calculate Intersection over Union between two bounding boxes."""
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2
        
        # Calculate intersection
        x_left = max(x1, x2)
        y_top = max(y1, y2)
        x_right = min(x1 + w1, x2 + w2)
        y_bottom = min(y1 + h1, y2 + h2)
        
        if x_right < x_left or y_bottom < y_top:
            return 0.0
        
        intersection = (x_right - x_left) * (y_bottom - y_top)
        
        # Calculate union
        area1 = w1 * h1
        area2 = w2 * h2
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def draw_faces(self, frame: np.ndarray, faces: List[Dict[str, Any]]) -> np.ndarray:
        """
        Draw face bounding boxes and landmarks on the frame.
        
        Args:
            frame: Input frame
            faces: List of detected faces
            
        Returns:
            Frame with visualizations
        """
        result_frame = frame.copy()
        
        for face in faces:
            bbox = face['bbox']
            confidence = face.get('confidence', 0.0)
            track_id = face.get('track_id', None)
            
            x, y, w, h = bbox
            
            # Cyber/HUD Theme
            color = (255, 255, 0) if confidence > 0.8 else (0, 165, 255)  # Cyan (BGR) for good, Orange for low
            
            # Draw glowing corner brackets
            length = int(w * 0.2)
            thickness = 2
            
            # Top-left corner
            cv2.line(result_frame, (x, y), (x + length, y), color, thickness, cv2.LINE_AA)
            cv2.line(result_frame, (x, y), (x, y + length), color, thickness, cv2.LINE_AA)
            # Top-right corner
            cv2.line(result_frame, (x + w, y), (x + w - length, y), color, thickness, cv2.LINE_AA)
            cv2.line(result_frame, (x + w, y), (x + w, y + length), color, thickness, cv2.LINE_AA)
            # Bottom-left corner
            cv2.line(result_frame, (x, y + h), (x + length, y + h), color, thickness, cv2.LINE_AA)
            cv2.line(result_frame, (x, y + h), (x, y + h - length), color, thickness, cv2.LINE_AA)
            # Bottom-right corner
            cv2.line(result_frame, (x + w, y + h), (x + w - length, y + h), color, thickness, cv2.LINE_AA)
            cv2.line(result_frame, (x + w, y + h), (x + w, y + h - length), color, thickness, cv2.LINE_AA)
            
            # Add subtle crosshair
            cx, cy = x + w // 2, y + h // 2
            cv2.line(result_frame, (cx - 10, cy), (cx + 10, cy), (0, 200, 0), 1, cv2.LINE_AA)
            cv2.line(result_frame, (cx, cy - 10), (cx, cy + 10), (0, 200, 0), 1, cv2.LINE_AA)
            
            # Draw ID & confidence label with a semi-transparent background
            label = f"SUBJECT {track_id}" if track_id is not None else "SUBJECT"
            label += f" [{confidence:.2f}]"
            
            font = cv2.FONT_HERSHEY_DUPLEX
            font_scale = 0.5
            (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, 1)
            
            # Background rectangle for text
            overlay = result_frame.copy()
            cv2.rectangle(overlay, (x, y - text_h - 12), (x + text_w + 10, y - 2), (20, 20, 25), -1)
            cv2.addWeighted(overlay, 0.7, result_frame, 0.3, 0, result_frame)
            
            # Draw text
            cv2.putText(result_frame, label, (x + 5, y - 7), font, font_scale, color, 1, cv2.LINE_AA)
            
            # Draw landmarks as futuristic dots
            landmarks = face.get('landmarks', {})
            for landmark_name, (lx, ly) in landmarks.items():
                cv2.circle(result_frame, (lx, ly), 2, (255, 255, 255), -1)
                cv2.circle(result_frame, (lx, ly), 4, color, 1, cv2.LINE_AA)
        
        return result_frame
    
    def get_face_count(self, faces: List[Dict[str, Any]]) -> int:
        """Get the number of detected faces."""
        return len(faces)
    
    def get_largest_face(self, faces: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Get the largest face by bounding box area."""
        if not faces:
            return None
        
        largest_face = max(faces, key=lambda f: f['bbox'][2] * f['bbox'][3])
        return largest_face 
```

## `src/core/gaze_estimation.py`

```python
"""
Gaze Estimation Module

This module estimates eye gaze direction using facial landmarks.
It supports multiple backends including MediaPipe and optional Dlib.
"""

import cv2
import numpy as np
from typing import Tuple, Optional, Dict, Any, List
import logging
import warnings
import os

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')

from ..utils.mediapipe_solutions import mp_solutions, SOLUTIONS_AVAILABLE as MP_AVAILABLE

# Optional imports
try:
    import dlib
    DLIB_AVAILABLE = True
except ImportError:
    DLIB_AVAILABLE = False
    # Suppress warning
    pass

from ..utils.logger import get_logger

logger = get_logger(__name__)


class GazeEstimator:
    """Estimates eye gaze direction using facial landmarks."""
    
    def __init__(self, backend: str = "mediapipe"):
        """
        Initialize gaze estimator.
        
        Args:
            backend: Estimation backend ("mediapipe", "dlib")
        """
        self.backend = backend
        self.gaze_history = []  # Store recent gaze estimates for smoothing
        
        # Initialize MediaPipe face mesh
        if MP_AVAILABLE and mp_solutions is not None and backend == "mediapipe":
            self.mp_face_mesh = mp_solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
        else:
            self.mp_face_mesh = None
            self.face_mesh = None
        
        # Eye aspect ratio thresholds
        self.ear_threshold = 0.2
        self.ear_history = []
        
        logger.info(f"Gaze estimator initialized with backend: {backend}")
    
    def estimate_gaze(self, frame: np.ndarray, face_bbox: Optional[Tuple[int, int, int, int]] = None) -> Dict[str, Any]:
        """
        Estimate gaze direction for the detected face.
        
        Args:
            frame: Input frame
            face_bbox: Face bounding box (x, y, w, h)
            
        Returns:
            Dictionary containing gaze direction, confidence, and eye metrics
        """
        if self.backend == "mediapipe":
            return self._estimate_gaze_mediapipe(frame, face_bbox)
        elif self.backend == "dlib" and DLIB_AVAILABLE:
            return self._estimate_gaze_dlib(frame, face_bbox)
        else:
            # Fallback to MediaPipe
            logger.warning(f"Backend {self.backend} not available, using MediaPipe")
            return self._estimate_gaze_mediapipe(frame, face_bbox)
    
    def _estimate_gaze_mediapipe(self, frame: np.ndarray, face_bbox: Optional[Tuple[int, int, int, int]] = None) -> Dict[str, Any]:
        """Estimate gaze using MediaPipe face mesh."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return self._get_empty_gaze_result()
        
        # Use the first detected face
        landmarks = results.multi_face_landmarks[0]
        h, w = frame.shape[:2]
        
        # Extract eye landmarks
        left_eye_landmarks = self._extract_eye_landmarks(landmarks, 'left', w, h)
        right_eye_landmarks = self._extract_eye_landmarks(landmarks, 'right', w, h)
        
        if not left_eye_landmarks or not right_eye_landmarks:
            return self._get_empty_gaze_result()
        
        # Calculate eye aspect ratios
        left_ear = self._calculate_eye_aspect_ratio(left_eye_landmarks)
        right_ear = self._calculate_eye_aspect_ratio(right_eye_landmarks)
        avg_ear = (left_ear + right_ear) / 2.0
        
        # Update EAR history
        self.ear_history.append(avg_ear)
        if len(self.ear_history) > 10:
            self.ear_history.pop(0)
        
        # Detect blinking
        is_blinking = avg_ear < self.ear_threshold
        
        # Estimate gaze direction (simplified)
        gaze_direction = self._estimate_gaze_direction(left_eye_landmarks, right_eye_landmarks, w, h)
        
        # Calculate confidence based on eye visibility and stability
        confidence = self._calculate_gaze_confidence(left_eye_landmarks, right_eye_landmarks, avg_ear)
        
        # Smooth gaze direction using history
        self.gaze_history.append(gaze_direction)
        if len(self.gaze_history) > 5:
            self.gaze_history.pop(0)
        
        smoothed_gaze = self._smooth_gaze_direction()
        
        return {
            'gaze_direction': smoothed_gaze,
            'confidence': confidence,
            'left_ear': left_ear,
            'right_ear': right_ear,
            'avg_ear': avg_ear,
            'is_blinking': is_blinking,
            'left_eye_landmarks': left_eye_landmarks,
            'right_eye_landmarks': right_eye_landmarks,
            'backend': 'mediapipe'
        }
    
    def _estimate_gaze_dlib(self, frame: np.ndarray, face_bbox: Optional[Tuple[int, int, int, int]] = None) -> Dict[str, Any]:
        """Estimate gaze using Dlib (if available)."""
        if not DLIB_AVAILABLE:
            return self._get_empty_gaze_result()
        
        try:
            # This would require dlib facial landmarks
            # For now, return empty result
            return self._get_empty_gaze_result()
        except Exception as e:
            logger.error(f"Dlib gaze estimation failed: {e}")
            return self._get_empty_gaze_result()
    
    def _extract_eye_landmarks(self, landmarks, eye_side: str, w: int, h: int) -> List[Tuple[int, int]]:
        """Extract eye landmarks from MediaPipe face mesh."""
        if eye_side == 'left':
            # Left eye landmarks (MediaPipe face mesh indices)
            eye_indices = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        else:  # right eye
            eye_indices = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        
        eye_landmarks = []
        for idx in eye_indices:
            landmark = landmarks.landmark[idx]
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            eye_landmarks.append((x, y))
        
        return eye_landmarks
    
    def _calculate_eye_aspect_ratio(self, eye_landmarks: List[Tuple[int, int]]) -> float:
        """Calculate Eye Aspect Ratio (EAR) for blink detection."""
        if len(eye_landmarks) < 6:
            return 0.0
        
        # Vertical distances
        A = np.linalg.norm(np.array(eye_landmarks[1]) - np.array(eye_landmarks[5]))
        B = np.linalg.norm(np.array(eye_landmarks[2]) - np.array(eye_landmarks[4]))
        
        # Horizontal distance
        C = np.linalg.norm(np.array(eye_landmarks[0]) - np.array(eye_landmarks[3]))
        
        # EAR = (A + B) / (2.0 * C)
        ear = (A + B) / (2.0 * C) if C > 0 else 0.0
        
        return ear
    
    def _estimate_gaze_direction(self, left_eye: List[Tuple[int, int]], 
                                right_eye: List[Tuple[int, int]], w: int, h: int) -> Tuple[float, float]:
        """Estimate gaze direction based on eye center positions."""
        if not left_eye or not right_eye:
            return (0.0, 0.0)
        
        # Calculate eye centers
        left_center = np.mean(left_eye, axis=0)
        right_center = np.mean(right_eye, axis=0)
        
        # Calculate face center
        face_center_x = (left_center[0] + right_center[0]) / 2
        face_center_y = (left_center[1] + right_center[1]) / 2
        
        # Calculate gaze direction relative to frame center
        frame_center_x = w / 2
        frame_center_y = h / 2
        
        # Normalize gaze direction to [-1, 1] range
        gaze_x = (face_center_x - frame_center_x) / (w / 2)
        gaze_y = (face_center_y - frame_center_y) / (h / 2)
        
        # Clamp to [-1, 1]
        gaze_x = np.clip(gaze_x, -1.0, 1.0)
        gaze_y = np.clip(gaze_y, -1.0, 1.0)
        
        return (gaze_x, gaze_y)
    
    def _calculate_gaze_confidence(self, left_eye: List[Tuple[int, int]], 
                                  right_eye: List[Tuple[int, int]], avg_ear: float) -> float:
        """Calculate confidence in gaze estimation."""
        if not left_eye or not right_eye:
            return 0.0
        
        # Base confidence on eye visibility and EAR stability
        confidence = 0.5
        
        # Higher confidence if eyes are open
        if avg_ear > self.ear_threshold:
            confidence += 0.3
        
        # Higher confidence if EAR is stable (not blinking)
        if len(self.ear_history) > 1:
            ear_variance = np.var(self.ear_history)
            if ear_variance < 0.01:  # Low variance indicates stable gaze
                confidence += 0.2
        
        return min(confidence, 1.0)
    
    def _smooth_gaze_direction(self) -> Tuple[float, float]:
        """Smooth gaze direction using moving average."""
        if not self.gaze_history:
            return (0.0, 0.0)
        
        # Calculate moving average
        avg_x = np.mean([gaze[0] for gaze in self.gaze_history])
        avg_y = np.mean([gaze[1] for gaze in self.gaze_history])
        
        return (avg_x, avg_y)
    
    def _get_empty_gaze_result(self) -> Dict[str, Any]:
        """Return empty gaze estimation result."""
        return {
            'gaze_direction': (0.0, 0.0),
            'confidence': 0.0,
            'left_ear': 0.0,
            'right_ear': 0.0,
            'avg_ear': 0.0,
            'is_blinking': False,
            'left_eye_landmarks': [],
            'right_eye_landmarks': [],
            'backend': self.backend
        }
    
    def detect_blink(self, ear: float) -> bool:
        """Detect if the person is blinking based on EAR."""
        return ear < self.ear_threshold
    
    def get_blink_rate(self) -> float:
        """Calculate blink rate from recent EAR history."""
        if len(self.ear_history) < 2:
            return 0.0
        
        blink_count = 0
        for i in range(1, len(self.ear_history)):
            if self.ear_history[i] < self.ear_threshold and self.ear_history[i-1] >= self.ear_threshold:
                blink_count += 1
        
        # Assuming 30 FPS, calculate blinks per minute
        time_window = len(self.ear_history) / 30.0  # seconds
        blinks_per_minute = (blink_count / time_window) * 60.0
        
        return blinks_per_minute
    
    def draw_gaze_visualization(self, frame: np.ndarray, gaze_result: Dict[str, Any]) -> np.ndarray:
        """Draw gaze direction visualization on the frame."""
        result_frame = frame.copy()
        
        gaze_direction = gaze_result.get('gaze_direction', (0.0, 0.0))
        confidence = gaze_result.get('confidence', 0.0)
        
        h, w = frame.shape[:2]
        center_x, center_y = w // 2, h // 2
        
        # Draw gaze direction arrow
        arrow_length = 50
        arrow_x = int(center_x + gaze_direction[0] * arrow_length)
        arrow_y = int(center_y + gaze_direction[1] * arrow_length)
        
        # Color based on confidence
        color = (0, 255, 0) if confidence > 0.7 else (0, 255, 255) if confidence > 0.4 else (0, 0, 255)
        
        # Draw arrow
        cv2.arrowedLine(result_frame, (center_x, center_y), (arrow_x, arrow_y), color, 2, cv2.LINE_AA)
        
        # Draw eye landmarks if available
        left_eye = gaze_result.get('left_eye_landmarks', [])
        right_eye = gaze_result.get('right_eye_landmarks', [])
        
        for landmark in left_eye + right_eye:
            cv2.circle(result_frame, landmark, 1, (255, 255, 255), -1)
            cv2.circle(result_frame, landmark, 3, color, 1, cv2.LINE_AA)
        
        return result_frame 
```

## `src/core/multimodal_fusion.py`

```python
"""
Multimodal Fusion Module

This module fuses features from gaze estimation, pose estimation, and behavioral cues
into a comprehensive attention score using various fusion strategies.
"""

import numpy as np
from typing import Dict, Any, List, Optional
import time

from ..utils.logger import get_logger

logger = get_logger(__name__)


class MultimodalFusion:
    """Fuses multiple modalities for comprehensive attention assessment."""
    
    def __init__(self, fusion_strategy: str = "weighted_sum"):
        """
        Initialize multimodal fusion.
        
        Args:
            fusion_strategy: Fusion strategy ("weighted_sum", "attention", "ensemble")
        """
        self.fusion_strategy = fusion_strategy
        
        # Feature weights for weighted sum fusion (pose is critical)
        self.gaze_weight = 0.35
        self.pose_weight = 0.45  # Increased - head pose is strong indicator
        self.behavioral_weight = 0.2  # Reduced - less critical
        
        # Attention thresholds (stricter for accuracy)
        self.attention_thresholds = {
            'high': 0.70,
            'medium': 0.50,
            'low': 0.30
        }
        
        # History for smoothing
        self.attention_history = []
        self.max_history_length = 30
        
        # Performance tracking
        self.fusion_times = []
        
        logger.info(f"Multimodal fusion initialized with strategy: {fusion_strategy}")
    
    def fuse_features(self, gaze_result: Dict[str, Any], 
                     pose_result: Dict[str, Any], 
                     behavioral_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fuse features from multiple modalities.
        
        Args:
            gaze_result: Gaze estimation results
            pose_result: Pose estimation results
            behavioral_result: Behavioral cues results
            
        Returns:
            Dictionary containing fused attention score and confidence
        """
        start_time = time.time()
        
        try:
            # Extract features
            gaze_features = self._extract_gaze_features(gaze_result)
            pose_features = self._extract_pose_features(pose_result)
            behavioral_features = self._extract_behavioral_features(behavioral_result)
            
            # Apply fusion strategy
            if self.fusion_strategy == "weighted_sum":
                attention_score = self._weighted_sum_fusion(gaze_features, pose_features, behavioral_features)
            elif self.fusion_strategy == "attention":
                attention_score = self._attention_fusion(gaze_features, pose_features, behavioral_features)
            elif self.fusion_strategy == "ensemble":
                attention_score = self._ensemble_fusion(gaze_features, pose_features, behavioral_features)
            else:
                attention_score = self._weighted_sum_fusion(gaze_features, pose_features, behavioral_features)
            
            # Calculate confidence
            confidence = self._calculate_fusion_confidence(gaze_result, pose_result, behavioral_result)
            
            # Update history for smoothing
            self._update_attention_history(attention_score)
            
            # Smooth attention score
            smoothed_score = self._smooth_attention_score()
            
            # Determine attention level
            attention_level = self._determine_attention_level(smoothed_score)
            
            # Calculate processing time
            processing_time = time.time() - start_time
            self.fusion_times.append(processing_time)
            if len(self.fusion_times) > 100:
                self.fusion_times.pop(0)
            
            return {
                'attention_score': smoothed_score,
                'attention_level': attention_level,
                'confidence': confidence,
                'gaze_contribution': gaze_features['contribution'],
                'pose_contribution': pose_features['contribution'],
                'behavioral_contribution': behavioral_features['contribution'],
                'processing_time_ms': processing_time * 1000,
                'fusion_strategy': self.fusion_strategy
            }
            
        except Exception as e:
            logger.error(f"Error in multimodal fusion: {e}")
            return self._get_empty_fusion_result()
    
    def _extract_gaze_features(self, gaze_result: Dict[str, Any]) -> Dict[str, Any]:
        """Extract features from gaze estimation results with improved sensitivity."""
        gaze_direction = gaze_result.get('gaze_direction', (0.0, 0.0))
        gaze_confidence = gaze_result.get('confidence', 0.0)
        is_blinking = gaze_result.get('is_blinking', False)
        
        # Calculate gaze magnitude (distance from center, normalized to 0-1)
        gaze_magnitude = np.sqrt(gaze_direction[0]**2 + gaze_direction[1]**2)
        
        # Improved gaze scoring (same as attentiveness_scoring)
        if gaze_magnitude <= 0.2:
            gaze_score = 1.0 - (gaze_magnitude / 0.2) * 0.1  # 1.0 to 0.9
        elif gaze_magnitude <= 0.4:
            gaze_score = 0.9 - ((gaze_magnitude - 0.2) / 0.2) * 0.2  # 0.9 to 0.7
        elif gaze_magnitude <= 0.6:
            gaze_score = 0.7 - ((gaze_magnitude - 0.4) / 0.2) * 0.3  # 0.7 to 0.4
        elif gaze_magnitude <= 0.8:
            gaze_score = 0.4 - ((gaze_magnitude - 0.6) / 0.2) * 0.25  # 0.4 to 0.15
        else:
            gaze_score = max(0.0, 0.15 - (gaze_magnitude - 0.8) * 0.5)  # < 0.15
        
        gaze_score = max(0.0, min(1.0, gaze_score))
        gaze_score *= gaze_confidence
        
        # Penalty for blinking
        if is_blinking:
            gaze_score *= 0.92
        
        return {
            'score': gaze_score,
            'confidence': gaze_confidence,
            'direction': gaze_direction,
            'magnitude': gaze_magnitude,
            'is_blinking': is_blinking,
            'contribution': gaze_score * self.gaze_weight
        }
    
    def _extract_pose_features(self, pose_result: Dict[str, Any]) -> Dict[str, Any]:
        """Extract features from pose estimation - lenient for normal angles, strict for extreme."""
        pitch = abs(pose_result.get('pitch', 0.0))
        yaw = abs(pose_result.get('yaw', 0.0))
        roll = abs(pose_result.get('roll', 0.0))
        pose_confidence = pose_result.get('confidence', 0.0)
        is_moving = pose_result.get('is_moving', False)
        
        # Calculate pose stability - use maximum angle deviation
        max_angle = max(pitch, yaw, roll)
        
        # Lenient scoring for normal head movements, strict for extreme angles (same as attentiveness_scoring)
        if max_angle <= 30.0:
            pose_score = 1.0 - (max_angle / 30.0) * 0.3  # 1.0 to 0.7
        elif max_angle <= 60.0:
            pose_score = 0.7 - ((max_angle - 30.0) / 30.0) * 0.4  # 0.7 to 0.3
        elif max_angle <= 90.0:
            pose_score = 0.3 - ((max_angle - 60.0) / 30.0) * 0.2  # 0.3 to 0.1
        elif max_angle <= 120.0:
            normalized = (max_angle - 90.0) / 30.0
            pose_score = 0.1 * (1.0 - normalized)  # 0.1 to 0.0
        elif max_angle <= 180.0:
            normalized = (max_angle - 120.0) / 60.0
            pose_score = 0.01 * (1.0 - normalized)  # Near zero
        else:
            pose_score = 0.0
        
        pose_score = max(0.0, min(1.0, pose_score))
        pose_score *= pose_confidence
        
        # Minimal penalty for movement
        if is_moving:
            pose_score *= 0.95
        
        return {
            'score': pose_score,
            'confidence': pose_confidence,
            'angles': (pitch, yaw, roll),
            'max_angle': max_angle,
            'is_moving': is_moving,
            'contribution': pose_score * self.pose_weight
        }
    
    def _extract_behavioral_features(self, behavioral_result: Dict[str, Any]) -> Dict[str, Any]:
        """Extract features from behavioral cues results."""
        blink_rate = behavioral_result.get('blink_rate', 0.0)
        yawn_rate = behavioral_result.get('yawn_rate', 0.0)
        fatigue_score = behavioral_result.get('fatigue_score', 0.0)
        movement_level = behavioral_result.get('movement_level', 0.0)
        
        # Normalize behavioral features
        normalized_blink_rate = min(blink_rate / 20.0, 1.0)  # Normal blink rate ~15-20/min
        normalized_yawn_rate = min(yawn_rate / 5.0, 1.0)     # Normal yawn rate ~0-5/hour
        
        # Calculate behavioral score (inverse of fatigue)
        behavioral_score = 1.0 - fatigue_score
        
        # Penalize excessive movement
        if movement_level > 0.3:
            behavioral_score *= 0.8
        
        return {
            'score': behavioral_score,
            'blink_rate': blink_rate,
            'yawn_rate': yawn_rate,
            'fatigue_score': fatigue_score,
            'movement_level': movement_level,
            'contribution': behavioral_score * self.behavioral_weight
        }
    
    def _weighted_sum_fusion(self, gaze_features: Dict[str, Any], 
                            pose_features: Dict[str, Any], 
                            behavioral_features: Dict[str, Any]) -> float:
        """Fuse features using weighted sum."""
        attention_score = (
            gaze_features['contribution'] +
            pose_features['contribution'] +
            behavioral_features['contribution']
        )
        
        return min(max(attention_score, 0.0), 1.0)
    
    def _attention_fusion(self, gaze_features: Dict[str, Any], 
                         pose_features: Dict[str, Any], 
                         behavioral_features: Dict[str, Any]) -> float:
        """Fuse features using attention mechanism."""
        # Calculate attention weights based on confidence
        total_confidence = (gaze_features['confidence'] + 
                          pose_features['confidence'] + 
                          0.5)  # Behavioral confidence is implicit
        
        if total_confidence > 0:
            gaze_weight = gaze_features['confidence'] / total_confidence
            pose_weight = pose_features['confidence'] / total_confidence
            behavioral_weight = 0.5 / total_confidence
        else:
            gaze_weight = pose_weight = behavioral_weight = 1.0 / 3.0
        
        # Apply attention weights
        attention_score = (
            gaze_features['score'] * gaze_weight +
            pose_features['score'] * pose_weight +
            behavioral_features['score'] * behavioral_weight
        )
        
        return min(max(attention_score, 0.0), 1.0)
    
    def _ensemble_fusion(self, gaze_features: Dict[str, Any], 
                        pose_features: Dict[str, Any], 
                        behavioral_features: Dict[str, Any]) -> float:
        """Fuse features using ensemble method."""
        scores = [
            gaze_features['score'],
            pose_features['score'],
            behavioral_features['score']
        ]
        
        # Use median for robustness
        attention_score = np.median(scores)
        
        return min(max(attention_score, 0.0), 1.0)
    
    def _calculate_fusion_confidence(self, gaze_result: Dict[str, Any], 
                                   pose_result: Dict[str, Any], 
                                   behavioral_result: Dict[str, Any]) -> float:
        """Calculate confidence in the fusion result."""
        gaze_conf = gaze_result.get('confidence', 0.0)
        pose_conf = pose_result.get('confidence', 0.0)
        
        # Behavioral confidence is implicit (based on detection quality)
        behavioral_conf = 0.5  # Default confidence
        
        # Weighted average of confidences
        total_confidence = (
            gaze_conf * self.gaze_weight +
            pose_conf * self.pose_weight +
            behavioral_conf * self.behavioral_weight
        )
        
        return min(total_confidence, 1.0)
    
    def _update_attention_history(self, attention_score: float) -> None:
        """Update attention score history for smoothing."""
        self.attention_history.append(attention_score)
        if len(self.attention_history) > self.max_history_length:
            self.attention_history.pop(0)
    
    def _smooth_attention_score(self) -> float:
        """Smooth attention score using moving average."""
        if not self.attention_history:
            return 0.0
        
        # Use exponential moving average for more responsive smoothing
        alpha = 0.3  # Smoothing factor
        smoothed_score = self.attention_history[0]
        
        for score in self.attention_history[1:]:
            smoothed_score = alpha * score + (1 - alpha) * smoothed_score
        
        return smoothed_score
    
    def _determine_attention_level(self, attention_score: float) -> str:
        """Determine attention level based on score."""
        if attention_score >= self.attention_thresholds['high']:
            return "High"
        elif attention_score >= self.attention_thresholds['medium']:
            return "Medium"
        elif attention_score >= self.attention_thresholds['low']:
            return "Low"
        else:
            return "Very Low"
    
    def _get_empty_fusion_result(self) -> Dict[str, Any]:
        """Return empty fusion result."""
        return {
            'attention_score': 0.0,
            'attention_level': "Very Low",
            'confidence': 0.0,
            'gaze_contribution': 0.0,
            'pose_contribution': 0.0,
            'behavioral_contribution': 0.0,
            'processing_time_ms': 0.0,
            'fusion_strategy': self.fusion_strategy
        }
    
    def get_attention_summary(self, fusion_result: Dict[str, Any]) -> str:
        """Get human-readable attention summary."""
        attention_level = fusion_result.get('attention_level', "Very Low")
        confidence = fusion_result.get('confidence', 0.0)
        
        if confidence < 0.3:
            return f"{attention_level} Attention (Low Confidence)"
        else:
            return f"{attention_level} Attention"
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get fusion performance metrics."""
        avg_processing_time = np.mean(self.fusion_times) if self.fusion_times else 0.0
        
        return {
            'fusion_strategy': self.fusion_strategy,
            'avg_processing_time_ms': avg_processing_time * 1000,
            'attention_history_length': len(self.attention_history),
            'gaze_weight': self.gaze_weight,
            'pose_weight': self.pose_weight,
            'behavioral_weight': self.behavioral_weight
        } 
```

## `src/core/pose_estimation.py`

```python
"""
Head Pose Estimation Module

This module estimates 3D head pose (pitch, yaw, roll) using facial landmarks.
It supports multiple backends including MediaPipe and optional Dlib.
"""

import cv2
import numpy as np
from typing import Tuple, Optional, Dict, Any, List
import logging
import warnings
import os

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')

from ..utils.mediapipe_solutions import mp_solutions, SOLUTIONS_AVAILABLE as MP_AVAILABLE

# Optional imports
try:
    import dlib
    DLIB_AVAILABLE = True
except ImportError:
    DLIB_AVAILABLE = False
    # Suppress warning
    pass

from ..utils.logger import get_logger

logger = get_logger(__name__)


class PoseEstimator:
    """Estimates 3D head pose using facial landmarks."""
    
    def __init__(self, backend: str = "mediapipe"):
        """
        Initialize pose estimator.
        
        Args:
            backend: Estimation backend ("mediapipe", "dlib")
        """
        self.backend = backend
        self.pose_history = []  # Store recent pose estimates for smoothing
        
        # Initialize MediaPipe face mesh
        if MP_AVAILABLE and mp_solutions is not None and backend == "mediapipe":
            self.mp_face_mesh = mp_solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
        else:
            self.mp_face_mesh = None
            self.face_mesh = None
        
        # 3D model points for pose estimation
        self.model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, -330.0, -65.0),        # Chin
            (-225.0, 170.0, -135.0),     # Left eye left corner
            (225.0, 170.0, -135.0),      # Right eye right corner
            (-150.0, -150.0, -125.0),    # Left mouth corner
            (150.0, -150.0, -125.0),     # Right mouth corner
        ], dtype=np.float64)
        
        # Camera matrix (assumed values, should be calibrated)
        self.camera_matrix = np.array([
            [1000.0, 0.0, 320.0],
            [0.0, 1000.0, 240.0],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)
        
        # Distortion coefficients
        self.dist_coeffs = np.zeros((4, 1))
        
        logger.info(f"Pose estimator initialized with backend: {backend}")
    
    def estimate_pose(self, frame: np.ndarray, face_bbox: Optional[Tuple[int, int, int, int]] = None) -> Dict[str, Any]:
        """
        Estimate head pose for the detected face.
        
        Args:
            frame: Input frame
            face_bbox: Face bounding box (x, y, w, h)
            
        Returns:
            Dictionary containing pose angles, confidence, and movement metrics
        """
        if self.backend == "mediapipe":
            return self._estimate_pose_mediapipe(frame, face_bbox)
        elif self.backend == "dlib" and DLIB_AVAILABLE:
            return self._estimate_pose_dlib(frame, face_bbox)
        else:
            # Fallback to MediaPipe
            logger.warning(f"Backend {self.backend} not available, using MediaPipe")
            return self._estimate_pose_mediapipe(frame, face_bbox)
    
    def _estimate_pose_mediapipe(self, frame: np.ndarray, face_bbox: Optional[Tuple[int, int, int, int]] = None) -> Dict[str, Any]:
        """Estimate pose using MediaPipe face mesh."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return self._get_empty_pose_result()
        
        # Use the first detected face
        landmarks = results.multi_face_landmarks[0]
        h, w = frame.shape[:2]
        
        # Extract key facial landmarks for pose estimation
        image_points = self._extract_pose_landmarks(landmarks, w, h)
        
        if len(image_points) < 6:
            return self._get_empty_pose_result()
        
        # Solve PnP to get rotation and translation vectors
        success, rotation_vec, translation_vec = cv2.solvePnP(
            self.model_points, image_points, self.camera_matrix, self.dist_coeffs
        )
        
        if not success:
            return self._get_empty_pose_result()
        
        # Convert rotation vector to rotation matrix
        rotation_matrix, _ = cv2.Rodrigues(rotation_vec)
        
        # Extract Euler angles (pitch, yaw, roll)
        pitch, yaw, roll = self._rotation_matrix_to_euler_angles(rotation_matrix)
        
        # Convert to degrees
        pitch_deg = np.degrees(pitch)
        yaw_deg = np.degrees(yaw)
        roll_deg = np.degrees(roll)
        
        # CRITICAL: Normalize angles to reasonable ranges for head pose
        # Euler angles can be -180 to +180, but head pose should be -90 to +90
        # Normalize by converting angles > 90° or < -90° to equivalent angles in [-90, 90]
        def normalize_angle(angle):
            """Normalize angle to [-90, 90] range."""
            while angle > 90.0:
                angle -= 180.0
            while angle < -90.0:
                angle += 180.0
            return angle
        
        pitch_deg = normalize_angle(pitch_deg)
        yaw_deg = normalize_angle(yaw_deg)
        roll_deg = normalize_angle(roll_deg)
        
        # Calculate confidence based on landmark visibility and pose stability
        confidence = self._calculate_pose_confidence(image_points, rotation_matrix)
        
        # Detect significant head movement
        is_moving = self._detect_head_movement(pitch_deg, yaw_deg, roll_deg)
        
        # Update pose history for smoothing
        current_pose = (pitch_deg, yaw_deg, roll_deg)
        self.pose_history.append(current_pose)
        if len(self.pose_history) > 10:
            self.pose_history.pop(0)
        
        # Smooth pose angles
        smoothed_pose = self._smooth_pose_angles()
        
        return {
            'pitch': smoothed_pose[0],
            'yaw': smoothed_pose[1],
            'roll': smoothed_pose[2],
            'confidence': confidence,
            'is_moving': is_moving,
            'rotation_matrix': rotation_matrix,
            'translation_vector': translation_vec,
            'image_points': image_points,
            'backend': 'mediapipe'
        }
    
    def _estimate_pose_dlib(self, frame: np.ndarray, face_bbox: Optional[Tuple[int, int, int, int]] = None) -> Dict[str, Any]:
        """Estimate pose using Dlib (if available)."""
        if not DLIB_AVAILABLE:
            return self._get_empty_pose_result()
        
        try:
            # This would require dlib facial landmarks
            # For now, return empty result
            return self._get_empty_pose_result()
        except Exception as e:
            logger.error(f"Dlib pose estimation failed: {e}")
            return self._get_empty_pose_result()
    
    def _extract_pose_landmarks(self, landmarks, w: int, h: int) -> np.ndarray:
        """Extract key facial landmarks for pose estimation."""
        # MediaPipe face mesh indices for key facial points
        landmark_indices = [
            1,    # Nose tip
            152,  # Chin
            226,  # Left eye left corner
            446,  # Right eye right corner
            57,   # Left mouth corner
            287,  # Right mouth corner
        ]
        
        image_points = []
        for idx in landmark_indices:
            if idx < len(landmarks.landmark):
                landmark = landmarks.landmark[idx]
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                image_points.append([x, y])
        
        return np.array(image_points, dtype=np.float64)
    
    def _rotation_matrix_to_euler_angles(self, R: np.ndarray) -> Tuple[float, float, float]:
        """Convert rotation matrix to Euler angles (pitch, yaw, roll)."""
        # Extract rotation angles from rotation matrix
        sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
        
        singular = sy < 1e-6
        
        if not singular:
            pitch = np.arctan2(R[2, 1], R[2, 2])
            yaw = np.arctan2(-R[2, 0], sy)
            roll = np.arctan2(R[1, 0], R[0, 0])
        else:
            pitch = np.arctan2(-R[1, 2], R[1, 1])
            yaw = np.arctan2(-R[2, 0], sy)
            roll = 0
        
        return pitch, yaw, roll
    
    def _calculate_pose_confidence(self, image_points: np.ndarray, rotation_matrix: np.ndarray) -> float:
        """Calculate confidence in pose estimation."""
        if len(image_points) < 6:
            return 0.0
        
        # Base confidence
        confidence = 0.5
        
        # Higher confidence if landmarks are well distributed
        if len(image_points) >= 6:
            confidence += 0.3
        
        # Higher confidence if rotation matrix is valid
        if np.linalg.det(rotation_matrix) > 0.9:  # Valid rotation matrix
            confidence += 0.2
        
        return min(confidence, 1.0)
    
    def _detect_head_movement(self, pitch: float, yaw: float, roll: float) -> bool:
        """Detect significant head movement."""
        if len(self.pose_history) < 2:
            return False
        
        # Calculate movement magnitude
        last_pose = self.pose_history[-1]
        movement = np.sqrt(
            (pitch - last_pose[0])**2 + 
            (yaw - last_pose[1])**2 + 
            (roll - last_pose[2])**2
        )
        
        # Threshold for significant movement (degrees)
        movement_threshold = 5.0
        
        return movement > movement_threshold
    
    def _smooth_pose_angles(self) -> Tuple[float, float, float]:
        """Smooth pose angles using moving average."""
        if not self.pose_history:
            return (0.0, 0.0, 0.0)
        
        # Calculate moving average
        avg_pitch = np.mean([pose[0] for pose in self.pose_history])
        avg_yaw = np.mean([pose[1] for pose in self.pose_history])
        avg_roll = np.mean([pose[2] for pose in self.pose_history])
        
        return (avg_pitch, avg_yaw, avg_roll)
    
    def _get_empty_pose_result(self) -> Dict[str, Any]:
        """Return empty pose estimation result."""
        return {
            'pitch': 0.0,
            'yaw': 0.0,
            'roll': 0.0,
            'confidence': 0.0,
            'is_moving': False,
            'rotation_matrix': np.eye(3),
            'translation_vector': np.zeros(3),
            'image_points': [],
            'backend': self.backend
        }
    
    def get_pose_direction(self, pose_result: Dict[str, Any]) -> str:
        """Get human-readable pose direction."""
        yaw = pose_result.get('yaw', 0.0)
        
        if yaw < -15:
            return "Looking Left"
        elif yaw > 15:
            return "Looking Right"
        else:
            return "Looking Forward"
    
    def get_pose_level(self, pose_result: Dict[str, Any]) -> str:
        """Get pose level based on angles."""
        pitch = abs(pose_result.get('pitch', 0.0))
        yaw = abs(pose_result.get('yaw', 0.0))
        roll = abs(pose_result.get('roll', 0.0))
        
        max_angle = max(pitch, yaw, roll)
        
        if max_angle < 10:
            return "Neutral"
        elif max_angle < 25:
            return "Slight"
        elif max_angle < 45:
            return "Moderate"
        else:
            return "Extreme"
    
    def draw_pose_visualization(self, frame: np.ndarray, pose_result: Dict[str, Any]) -> np.ndarray:
        """Draw pose visualization on the frame."""
        result_frame = frame.copy()
        
        pitch = pose_result.get('pitch', 0.0)
        yaw = pose_result.get('yaw', 0.0)
        roll = pose_result.get('roll', 0.0)
        confidence = pose_result.get('confidence', 0.0)
        is_moving = pose_result.get('is_moving', False)
        
        h, w = frame.shape[:2]
        
        # Draw pose axes
        image_points = pose_result.get('image_points', [])
        if len(image_points) >= 6:
            # Draw coordinate axes
            nose_point = tuple(map(int, image_points[0]))
            
            # Scale for visualization
            axis_length = 50
            
            # Draw axes (simplified)
            color = (0, 255, 0) if confidence > 0.7 else (0, 255, 255) if confidence > 0.4 else (0, 0, 255)
            
            # X-axis (red)
            cv2.arrowedLine(result_frame, nose_point, 
                           (nose_point[0] + axis_length, nose_point[1]), (0, 0, 255), 2)
            
            # Y-axis (green)
            cv2.arrowedLine(result_frame, nose_point, 
                           (nose_point[0], nose_point[1] - axis_length), (0, 255, 0), 2)
            
            # Z-axis (blue)
            cv2.arrowedLine(result_frame, nose_point, 
                           (nose_point[0], nose_point[1] + axis_length), (255, 0, 0), 2)
        
        # Draw pose information
        y_offset = 30
        cv2.putText(result_frame, f"Pitch: {pitch:.1f}°", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(result_frame, f"Yaw: {yaw:.1f}°", (10, y_offset + 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(result_frame, f"Roll: {roll:.1f}°", (10, y_offset + 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(result_frame, f"Confidence: {confidence:.2f}", (10, y_offset + 75), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw movement indicator
        if is_moving:
            cv2.putText(result_frame, "MOVING", (w - 120, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        return result_frame 
```

## `src/core/robust_attentiveness.py`

```python
"""
Robust Attentiveness Calculator (Corrected & Production-Ready)

Implements precise attentiveness scoring with:
- Corrected penalty formulas (human-scaled, dwell-aware)
- NaN-safe clamping and robust baselines
- Signal quality trust mapping
- Face absence decay and sudden-turn refractory
- Per-user calibration with IQR sanity checks
"""

import numpy as np
import cv2
import time
from typing import Dict, Any, List, Optional, Tuple
from collections import deque
from dataclasses import dataclass, field

from ..utils.logger import get_logger

logger = get_logger(__name__)


def clamp01(x: float) -> float:
    """Clamp value to [0, 1] with NaN safety."""
    if x != x:  # NaN check
        return 0.0
    return max(0.0, min(1.0, x))


@dataclass
class AttentivenessState:
    """State container for attentiveness calculation."""
    # Raw measurements
    face_present: bool = False
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    gaze_off_axis_deg: float = 0.0
    movement_px_per_sec: float = 0.0
    blink_rate_per_min: Optional[float] = None
    signal_quality: float = 0.0
    
    # Temporal state
    last_face_time: float = 0.0
    face_absent_duration: float = 0.0
    score01: float = 0.5  # Start neutral, let actual measurements determine
    last_good_score: float = 0.5
    
    # Calibration state
    is_calibrating: bool = True
    calibration_samples: List[Dict[str, float]] = field(default_factory=list)
    calibration_start_time: float = 0.0
    
    # Per-user baselines (learned during calibration)
    movement_baseline: float = 5.0  # M_base (median)
    movement_high: float = 50.0  # M_hi (90th percentile)
    movement_iqr: float = 10.0  # IQR for sanity checks
    gaze_jitter_baseline: float = 5.0  # degrees
    pose_variance_baseline: float = 2.0  # degrees
    
    # Gaze dwell tracking
    gaze_off_axis_history: deque = field(default_factory=lambda: deque(maxlen=50))  # ~1.7s at 30fps (larger to allow accurate time window calculation)
    gaze_timestamps: deque = field(default_factory=lambda: deque(maxlen=50))  # Timestamps for each gaze measurement
    dwell_time_offaxis: float = 0.0
    last_gaze_off_axis_time: float = 0.0
    
    # Sudden turn refractory
    sudden_turn_detected: bool = False
    sudden_turn_time: float = 0.0
    last_yaw: float = 0.0
    last_yaw_time: float = 0.0
    
    # Temporal smoothing buffers
    pose_history: deque = field(default_factory=lambda: deque(maxlen=150))  # 5s at 30fps
    gaze_history: deque = field(default_factory=lambda: deque(maxlen=150))
    movement_history: deque = field(default_factory=lambda: deque(maxlen=150))
    score_history: deque = field(default_factory=lambda: deque(maxlen=30))  # 1s at 30fps
    
    # Hysteresis state for binary label (timers in seconds)
    label_state: bool = False  # Start as not attentive
    t_above: float = 0.0  # Time above 65 threshold
    t_below: float = 0.0  # Time below 55 threshold
    last_hysteresis_update: float = 0.0
    
    # Constants
    HYSTERESIS_HIGH_THRESHOLD: float = 65.0
    HYSTERESIS_LOW_THRESHOLD: float = 55.0
    HYSTERESIS_TIME_SEC: float = 2.0
    GAZE_DWELL_THRESHOLD_DEG: float = 15.0
    GAZE_DWELL_TIME_SEC: float = 1.2
    SUDDEN_TURN_THRESHOLD_DEG: float = 40.0
    SUDDEN_TURN_WINDOW_MS: float = 300.0
    REFRACTORY_WINDOW_SEC: float = 1.0


class RobustAttentivenessCalculator:
    """
    Production-grade attentiveness calculator with corrected formulas,
    robust baselines, and human-friendly thresholds.
    """
    
    def __init__(self, calibration_duration_sec: float = 8.0, fps: float = 30.0):
        """
        Initialize robust attentiveness calculator.
        
        Args:
            calibration_duration_sec: Duration of calibration phase (default: 8s)
            fps: Expected frame rate for temporal calculations
        """
        self.calibration_duration_sec = calibration_duration_sec
        self.fps = fps
        self.state = AttentivenessState()
        self.state.calibration_start_time = time.time()
        self.state.last_face_time = time.time()
        self.state.last_hysteresis_update = time.time()
        self.state.last_yaw_time = time.time()
        
        # EWMA parameters (tuned per specification)
        self.ewma_alpha_pose = 0.25
        self.ewma_alpha_gaze = 0.35
        self.ewma_alpha_movement = 0.30
        self.ewma_alpha_score = 0.30  # For second-level smoothing
        
        # Reference thresholds (human-scaled per specification)
        self.theta_max_yaw_deg = 25.0  # Yaw threshold for penalty calculation
        self.theta_max_pitch_deg = 20.0  # Pitch threshold for penalty calculation
        self.gaze_max_deg = 30.0
        self.movement_decay_rate = 0.2  # 20% per second (0.8^seconds)
        
        # Optical flow for movement tracking
        self.prev_gray = None
        self.flow = None
        
        logger.info(f"Robust attentiveness calculator initialized (calibration: {calibration_duration_sec}s)")
    
    def calculate_attentiveness(
        self,
        frame: np.ndarray,
        face_detected: bool,
        pose_result: Optional[Dict[str, Any]] = None,
        gaze_result: Optional[Dict[str, Any]] = None,
        behavioral_result: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Calculate attentiveness score and binary label from current frame.
        
        Returns:
            Dictionary with score [0, 100], attentive bool, and all diagnostics
        """
        start_time = time.time()
        current_time = time.time()
        
        # Update face presence state
        self._update_face_presence(face_detected, current_time)
        
        # Calculate movement magnitude from optical flow
        movement_px_per_sec = self._calculate_movement_magnitude(frame)
        
        # Extract and smooth pose measurements
        yaw, pitch, roll, pose_confidence = self._extract_and_smooth_pose(pose_result, current_time)
        
        # Extract and smooth gaze measurements
        gaze_off_axis, gaze_confidence = self._extract_and_smooth_gaze(gaze_result, current_time)
        
        # Extract blink rate (may be None if unreliable)
        blink_rate = self._extract_blink_rate(behavioral_result)
        
        # Calculate signal quality
        signal_quality = self._calculate_signal_quality(
            face_detected, pose_confidence, gaze_confidence, frame
        )
        
        # Update state
        self.state.yaw_deg = yaw
        self.state.pitch_deg = pitch
        self.state.roll_deg = roll
        self.state.gaze_off_axis_deg = gaze_off_axis
        self.state.movement_px_per_sec = movement_px_per_sec
        self.state.blink_rate_per_min = blink_rate
        self.state.signal_quality = signal_quality
        
        # Handle calibration phase
        if self.state.is_calibrating:
            self._update_calibration(yaw, pitch, roll, gaze_off_axis, movement_px_per_sec, current_time)
        
        # Calculate raw attentiveness score
        raw_score = self._calculate_raw_attentiveness_score(
            yaw, pitch, roll, gaze_off_axis, movement_px_per_sec, blink_rate, signal_quality, current_time
        )
        
        # Apply temporal smoothing and face absence decay
        smoothed_score = self._apply_temporal_smoothing_and_decay(raw_score, current_time)
        self.state.score01 = smoothed_score
        
        # Convert to [0, 100] scale
        attentiveness_score = int(round(100.0 * clamp01(smoothed_score)))
        
        # Determine binary label with hysteresis (timer-based)
        attentive = self._determine_binary_label_with_hysteresis(attentiveness_score, current_time)
        
        # Handle edge cases
        if not self.state.face_present and self.state.face_absent_duration > 2.0:
            attentive = False
        
        latency_ms = (time.time() - start_time) * 1000
        
        return {
            'score': attentiveness_score,
            'attentive': attentive,
            'face_present': self.state.face_present,
            'yaw': round(yaw, 1),
            'pitch': round(pitch, 1),
            'roll': round(roll, 1),
            'gaze_off_axis': round(gaze_off_axis, 1),
            'movement': round(movement_px_per_sec, 1),
            'blink_rate': round(blink_rate, 1) if blink_rate is not None else None,
            'signal_quality': round(signal_quality, 2),
            'is_calibrating': self.state.is_calibrating,
            'latency_ms': round(latency_ms, 1),
            'calibration_progress': self._get_calibration_progress(current_time)
        }
    
    def _update_face_presence(self, face_detected: bool, current_time: float) -> None:
        """Update face presence state and track absence duration."""
        if face_detected:
            self.state.face_present = True
            self.state.last_face_time = current_time
            self.state.face_absent_duration = 0.0
        else:
            if self.state.face_present:
                self.state.face_present = False
            self.state.face_absent_duration = current_time - self.state.last_face_time
    
    def _calculate_movement_magnitude(self, frame: np.ndarray) -> float:
        """Calculate movement magnitude using optical flow. Returns pixels per second."""
        try:
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame
            
            if self.prev_gray is None:
                self.prev_gray = gray
                return 0.0
            
            corners = cv2.goodFeaturesToTrack(
                self.prev_gray,
                maxCorners=100,
                qualityLevel=0.01,
                minDistance=10,
                blockSize=3
            )
            
            if corners is not None and len(corners) > 0:
                next_pts, status, err = cv2.calcOpticalFlowPyrLK(
                    self.prev_gray, gray, corners, None,
                    winSize=(15, 15),
                    maxLevel=2,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
                )
                
                good_pts = corners[status == 1]
                good_next = next_pts[status == 1]
                
                if len(good_pts) > 0:
                    displacements = np.linalg.norm(good_next - good_pts, axis=1)
                    avg_displacement = np.mean(displacements)
                    movement_px_per_sec = avg_displacement * self.fps
                else:
                    movement_px_per_sec = 0.0
            else:
                movement_px_per_sec = 0.0
            
            self.prev_gray = gray
            return movement_px_per_sec
            
        except Exception as e:
            logger.debug(f"Error calculating movement: {e}")
            return 0.0
    
    def _extract_and_smooth_pose(
        self, pose_result: Optional[Dict[str, Any]], current_time: float
    ) -> Tuple[float, float, float, float]:
        """Extract pose angles and apply temporal smoothing. Detect sudden turns."""
        if pose_result is None:
            if len(self.state.pose_history) > 0:
                last_pose = self.state.pose_history[-1]
                return last_pose[0], last_pose[1], last_pose[2], 0.3
            return 0.0, 0.0, 0.0, 0.0
        
        yaw = pose_result.get('yaw', 0.0)
        pitch = pose_result.get('pitch', 0.0)
        roll = pose_result.get('roll', 0.0)
        confidence = pose_result.get('confidence', 0.5)
        
        # CRITICAL: Validate pose angles - reject physically impossible values
        # Head pose angles should be in reasonable ranges:
        # Yaw: -90° to +90° (left-right turn)
        # Pitch: -90° to +90° (up-down nod) - but typically -45° to +45° for normal use
        # Roll: -90° to +90° (head tilt)
        
        # If angles are clearly wrong (beyond physical limits), use last known good value
        if abs(yaw) > 90.0 or abs(pitch) > 90.0 or abs(roll) > 90.0:
            logger.warning(f"Invalid pose angles detected: yaw={yaw:.1f}°, pitch={pitch:.1f}°, roll={roll:.1f}° - using last known good value")
            if len(self.state.pose_history) > 0:
                last_pose = self.state.pose_history[-1]
                # Only use last value if it was valid
                if abs(last_pose[0]) <= 90.0 and abs(last_pose[1]) <= 90.0 and abs(last_pose[2]) <= 90.0:
                    return last_pose[0], last_pose[1], last_pose[2], 0.3
            # If no good history, return neutral (0, 0, 0) with low confidence
            return 0.0, 0.0, 0.0, 0.2
        
        # Additional sanity check: pitch > 45° or < -45° is very unusual (looking up/down extremely)
        # But don't reject it - just note lower confidence
        if abs(pitch) > 60.0:
            confidence = min(confidence, 0.5)  # Reduce confidence for extreme pitch
        
        # Detect sudden turns
        if self.state.last_yaw_time > 0:
            dt_ms = (current_time - self.state.last_yaw_time) * 1000.0
            dyaw = abs(yaw - self.state.last_yaw)
            
            if dt_ms < self.state.SUDDEN_TURN_WINDOW_MS and dyaw > self.state.SUDDEN_TURN_THRESHOLD_DEG:
                self.state.sudden_turn_detected = True
                self.state.sudden_turn_time = current_time
                logger.debug(f"Sudden turn detected: {dyaw:.1f}° in {dt_ms:.0f}ms")
        
        self.state.last_yaw = yaw
        self.state.last_yaw_time = current_time
        
        # Apply EWMA smoothing
        if len(self.state.pose_history) > 0:
            last_yaw, last_pitch, last_roll = self.state.pose_history[-1]
            yaw = self.ewma_alpha_pose * yaw + (1 - self.ewma_alpha_pose) * last_yaw
            pitch = self.ewma_alpha_pose * pitch + (1 - self.ewma_alpha_pose) * last_pitch
            roll = self.ewma_alpha_pose * roll + (1 - self.ewma_alpha_pose) * last_roll
        
        self.state.pose_history.append((yaw, pitch, roll))
        return yaw, pitch, roll, confidence
    
    def _extract_and_smooth_gaze(
        self, gaze_result: Optional[Dict[str, Any]], current_time: float
    ) -> Tuple[float, float]:
        """Extract gaze off-axis angle and apply temporal smoothing. Track dwell time."""
        if gaze_result is None:
            if len(self.state.gaze_history) > 0:
                return self.state.gaze_history[-1], 0.3
            return 0.0, 0.0
        
        gaze_direction = gaze_result.get('gaze_direction', (0.0, 0.0))
        gaze_magnitude = np.sqrt(gaze_direction[0]**2 + gaze_direction[1]**2)
        gaze_off_axis_raw = gaze_magnitude * 30.0  # Convert to degrees
        
        if 'gaze_off_axis' in gaze_result:
            gaze_off_axis_raw = gaze_result['gaze_off_axis']
        
        confidence = gaze_result.get('confidence', 0.5)
        
        # Store raw value in history BEFORE smoothing (for dwell tracking)
        self.state.gaze_off_axis_history.append(gaze_off_axis_raw)
        self.state.gaze_timestamps.append(current_time)
        
        # Apply EWMA smoothing to raw value
        if len(self.state.gaze_history) > 0:
            last_gaze = self.state.gaze_history[-1]
            gaze_off_axis = self.ewma_alpha_gaze * gaze_off_axis_raw + (1 - self.ewma_alpha_gaze) * last_gaze
        else:
            gaze_off_axis = gaze_off_axis_raw
        
        self.state.gaze_history.append(gaze_off_axis)
        
        # Track dwell time for sustained off-axis using ACTUAL elapsed time
        # Per specification: "mean off-axis >15° for ≥1.2s"
        if len(self.state.gaze_off_axis_history) > 0 and len(self.state.gaze_timestamps) > 0:
            # Calculate mean of last 36 frames (1.2s at 30fps) for the threshold check
            # But use all available history for time window calculation to get accurate elapsed time
            frames_in_history = len(self.state.gaze_off_axis_history)
            recent_history = list(self.state.gaze_off_axis_history)[-36:] if frames_in_history >= 36 else list(self.state.gaze_off_axis_history)
            mean_gaze_off_axis = np.mean(recent_history) if len(recent_history) > 0 else 0.0
            
            # Calculate ACTUAL time window from timestamps
            all_timestamps = list(self.state.gaze_timestamps)
            if len(all_timestamps) > 1:
                # For sustained check: use last 36 frames (1.2s at 30fps) if available
                if len(all_timestamps) >= 36:
                    last_36_timestamps = all_timestamps[-36:]
                    window_1_2s = last_36_timestamps[-1] - last_36_timestamps[0]
                    # Check if mean > threshold and time window is sufficient (with small tolerance for timing variations)
                    if mean_gaze_off_axis > self.state.GAZE_DWELL_THRESHOLD_DEG:
                        # If we have 36+ frames with mean > threshold, consider it sustained
                        # Allow tolerance of 0.1s for timing variations in tests
                        if window_1_2s >= (self.state.GAZE_DWELL_TIME_SEC - 0.1) or len(all_timestamps) >= 40:
                            # Sustained: set dwell time to at least the threshold
                            self.state.dwell_time_offaxis = max(self.state.GAZE_DWELL_TIME_SEC, window_1_2s)
                        else:
                            self.state.dwell_time_offaxis = 0.0
                    else:
                        self.state.dwell_time_offaxis = 0.0
                else:
                    # Fewer than 36 frames: use full history time
                    actual_time_window = all_timestamps[-1] - all_timestamps[0]
                    if mean_gaze_off_axis > self.state.GAZE_DWELL_THRESHOLD_DEG and actual_time_window >= (self.state.GAZE_DWELL_TIME_SEC - 0.1):
                        self.state.dwell_time_offaxis = max(self.state.GAZE_DWELL_TIME_SEC, actual_time_window)
                    else:
                        self.state.dwell_time_offaxis = 0.0
            else:
                self.state.dwell_time_offaxis = 0.0
        else:
            self.state.dwell_time_offaxis = 0.0
        
        return gaze_off_axis, confidence
    
    def _extract_blink_rate(self, behavioral_result: Optional[Dict[str, Any]]) -> Optional[float]:
        """Extract blink rate in blinks per minute. Returns None if unreliable."""
        if behavioral_result is None:
            return None
        blink_rate = behavioral_result.get('blink_rate', None)
        # Only return if we have a valid measurement
        if blink_rate is not None and blink_rate >= 0:
            return blink_rate
        return None
    
    def _calculate_signal_quality(
        self,
        face_detected: bool,
        pose_confidence: float,
        gaze_confidence: float,
        frame: np.ndarray
    ) -> float:
        """Calculate overall signal quality [0, 1]."""
        if not face_detected:
            return 0.0
        
        quality = (pose_confidence + gaze_confidence) / 2.0
        
        # Assess lighting quality
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
            mean_brightness = np.mean(gray) / 255.0
            
            if 0.3 <= mean_brightness <= 0.7:
                brightness_factor = 1.0
            elif mean_brightness < 0.1:
                brightness_factor = 0.3
            elif mean_brightness > 0.9:
                brightness_factor = 0.7
            else:
                brightness_factor = 0.5 + 0.5 * (1.0 - abs(mean_brightness - 0.5) / 0.5)
            
            quality *= brightness_factor
        except:
            pass
        
        return clamp01(quality)
    
    def _update_calibration(
        self,
        yaw: float,
        pitch: float,
        roll: float,
        gaze_off_axis: float,
        movement_px_per_sec: float,
        current_time: float
    ) -> None:
        """Update calibration baselines during calibration phase."""
        if not self.state.face_present:
            return
        
        self.state.calibration_samples.append({
            'yaw': yaw,
            'pitch': pitch,
            'roll': roll,
            'gaze_off_axis': gaze_off_axis,
            'movement_px_per_sec': movement_px_per_sec,
            'time': current_time
        })
        
        elapsed = current_time - self.state.calibration_start_time
        if elapsed >= self.calibration_duration_sec and len(self.state.calibration_samples) > 30:
            self._finalize_calibration()
    
    def _finalize_calibration(self) -> None:
        """Finalize calibration by computing per-user baselines with IQR sanity checks."""
        if len(self.state.calibration_samples) < 10:
            return
        
        movements = [s['movement_px_per_sec'] for s in self.state.calibration_samples]
        gaze_offsets = [s['gaze_off_axis'] for s in self.state.calibration_samples]
        poses = [(s['yaw'], s['pitch'], s['roll']) for s in self.state.calibration_samples]
        
        # Calculate baselines
        self.state.movement_baseline = np.median(movements)
        self.state.movement_high = np.percentile(movements, 90)
        
        # IQR for sanity check
        q1 = np.percentile(movements, 25)
        q3 = np.percentile(movements, 75)
        self.state.movement_iqr = q3 - q1
        
        # Gaze jitter baseline
        self.state.gaze_jitter_baseline = np.std(gaze_offsets) if len(gaze_offsets) > 1 else 5.0
        
        # Pose variance baseline
        pose_vars = [np.sqrt(y**2 + p**2 + r**2) for y, p, r in poses]
        self.state.pose_variance_baseline = np.std(pose_vars) if len(pose_vars) > 1 else 2.0
        
        # Ensure reasonable bounds
        self.state.movement_baseline = max(1.0, min(20.0, self.state.movement_baseline))
        self.state.movement_high = max(self.state.movement_baseline + 10.0, min(100.0, self.state.movement_high))
        
        self.state.is_calibrating = False
        logger.info(f"Calibration complete: M_base={self.state.movement_baseline:.1f}, "
                   f"M_hi={self.state.movement_high:.1f}, IQR={self.state.movement_iqr:.1f}")
    
    def _get_calibration_progress(self, current_time: float) -> float:
        """Get calibration progress [0, 1]."""
        if not self.state.is_calibrating:
            return 1.0
        elapsed = current_time - self.state.calibration_start_time
        return clamp01(elapsed / self.calibration_duration_sec)
    
    def _calculate_raw_attentiveness_score(
        self,
        yaw: float,
        pitch: float,
        roll: float,
        gaze_off_axis: float,
        movement_px_per_sec: float,
        blink_rate: Optional[float],
        signal_quality: float,
        current_time: float
    ) -> float:
        """
        Calculate raw attentiveness score [0, 1] with corrected formulas.
        """
        # Pose penalty: max(|yaw|/25, |pitch|/20) - human-scaled
        # CRITICAL: Only calculate if angles are valid (already validated in _extract_and_smooth_pose)
        # If we somehow get invalid angles here, treat as neutral
        if abs(yaw) > 90.0 or abs(pitch) > 90.0:
            # Invalid angles - don't penalize (use neutral)
            pose_penalty = 0.0
            logger.debug(f"Skipping pose penalty for invalid angles: yaw={yaw:.1f}°, pitch={pitch:.1f}°")
        else:
            pose_penalty_base = max(
                abs(yaw) / self.theta_max_yaw_deg,
                abs(pitch) / self.theta_max_pitch_deg
            )
            
            # Clamp penalty to [0, 1] - if base >= 1.0, penalty is 1.0
            pose_penalty = clamp01(pose_penalty_base)
        
        # Gaze penalty: dwell-aware (only full penalty if sustained >15° for ≥1.2s)
        # Use raw gaze value from history for penalty calculation when dwell condition is met
        # to ensure penalty reflects actual sustained off-axis, not smoothed value
        if self.state.dwell_time_offaxis >= self.state.GAZE_DWELL_TIME_SEC and len(self.state.gaze_off_axis_history) > 0:
            # Sustained off-axis: use mean of recent history (raw values) for penalty
            recent_history = list(self.state.gaze_off_axis_history)[-36:] if len(self.state.gaze_off_axis_history) >= 36 else list(self.state.gaze_off_axis_history)
            mean_raw_gaze = np.mean(recent_history) if len(recent_history) > 0 else gaze_off_axis
            gaze_penalty_inst = clamp01(mean_raw_gaze / self.gaze_max_deg)
            gaze_penalty = gaze_penalty_inst  # Full penalty for sustained off-axis
        else:
            # Not sustained: use smoothed value with reduced penalty
            gaze_penalty_inst = clamp01(gaze_off_axis / self.gaze_max_deg)
            gaze_penalty = 0.5 * gaze_penalty_inst  # Reduced penalty for momentary off-axis
        
        # Movement penalty: robust with safe denominator
        denom = max(self.state.movement_high - self.state.movement_baseline, 1e-6)
        movement_penalty = clamp01((movement_px_per_sec - self.state.movement_baseline) / denom)
        
        # Determine weights based on conditions
        movement_weight = 0.2
        
        # If pose is extreme (looking away significantly), rely more on pose, less on gaze
        # But be lenient - yaw up to 30° and pitch up to 25° are still reasonable
        if abs(yaw) > 40.0 or abs(pitch) > 35.0:
            # When looking away significantly, gaze estimation may be unreliable
            # Increase pose weight, decrease gaze weight
            pose_weight = 0.6
            gaze_weight = 0.2
            movement_weight = 0.2
        elif (self.state.movement_high - self.state.movement_baseline) < 5.0:
            # Fidgety user: down-weight movement
            movement_weight = 0.1
            pose_weight = 0.45
            gaze_weight = 0.45
        else:
            # Normal weights
            pose_weight = 0.4
            gaze_weight = 0.4
        
        # Combined penalty
        combined_penalty = (
            pose_weight * pose_penalty +
            gaze_weight * gaze_penalty +
            movement_weight * movement_penalty
        )
        
        # If pose is extreme, ensure penalty is high enough
        # But only if it's truly extreme (not just slightly over threshold)
        if pose_penalty >= 1.0 and (abs(yaw) > 40.0 or abs(pitch) > 35.0):
            # Truly extreme pose: ensure combined penalty reflects this
            combined_penalty = max(combined_penalty, 0.7)  # At least 70% penalty
        
        # Blink bonus: 0.05 in 0-1 space (not +5 points)
        blink_bonus = 0.0
        if blink_rate is not None and 8.0 <= blink_rate <= 25.0:
            blink_bonus = 0.05
        
        # Raw score
        raw_score = clamp01(1.0 - combined_penalty + blink_bonus)
        
        # Signal quality trust mapping (only apply when quality is actually low)
        # High quality (>=0.7): full trust, no adjustment
        # Medium quality (0.4-0.7): partial trust
        # Low quality (<0.4): pull toward neutral
        if signal_quality < 0.4:
            # Low quality: pull toward neutral but not too aggressively
            trust = clamp01(signal_quality / 0.4)  # 0 at 0.0, 1 at 0.4
            raw_score = (1.0 - trust) * 0.5 + trust * raw_score
        elif signal_quality < 0.7:
            # Medium quality: slight adjustment
            trust = clamp01((signal_quality - 0.4) / 0.3)  # 0 at 0.4, 1 at 0.7
            raw_score = (1.0 - trust) * (0.5 + 0.2 * raw_score) + trust * raw_score
        # High quality (>=0.7): no adjustment, use raw_score as-is
        
        # Apply sudden turn refractory (grace period)
        if self.state.sudden_turn_detected:
            refractory_elapsed = current_time - self.state.sudden_turn_time
            if refractory_elapsed < self.state.REFRACTORY_WINDOW_SEC:
                # Don't allow large drops during refractory period
                raw_score = max(raw_score, self.state.last_good_score * 0.7)
            else:
                self.state.sudden_turn_detected = False
        
        return clamp01(raw_score)
    
    def _apply_temporal_smoothing_and_decay(self, raw_score: float, current_time: float) -> float:
        """
        Apply temporal smoothing and handle face absence decay.
        Uses 0.8^seconds_absent for exponential decay.
        """
        if not self.state.face_present:
            # Exponential decay: 20% per second (0.8^seconds)
            decay_factor = 0.8 ** self.state.face_absent_duration
            smoothed_score = self.state.last_good_score * decay_factor
            
            if raw_score > 0.3:
                self.state.last_good_score = raw_score
        else:
            # Normal operation: second-level EWMA smoothing
            # Use more responsive smoothing to allow scores to reach high values and drop properly
            if len(self.state.score_history) > 0:
                last_score = self.state.score_history[-1]
                # More responsive: allow faster updates in both directions
                # When score drops significantly, be very responsive to penalize inattentiveness quickly
                score_diff = raw_score - last_score
                if score_diff < -0.1:  # Dropping by more than 10 points (0.1 in 0-1 scale)
                    # Fast response to significant drops - heavily weight the new (lower) score
                    alpha = 0.85  # Very responsive to drops - penalize immediately
                elif raw_score > last_score:
                    # When improving, be more responsive (higher alpha)
                    alpha = 0.5  # More responsive to improvements
                else:
                    # When declining slightly, be moderately stable but still responsive
                    alpha = 0.6  # Moderate response to small drops
                smoothed_score = alpha * raw_score + (1 - alpha) * last_score
            else:
                smoothed_score = raw_score
            
            self.state.last_good_score = smoothed_score
        
        self.state.score_history.append(smoothed_score)
        return smoothed_score
    
    def _determine_binary_label_with_hysteresis(self, score: float, current_time: float) -> bool:
        """
        Determine binary attentive label with hysteresis using timers (seconds, not frames).
        Requires score >= 65 for 2s to become attentive, <= 55 for 2s to become inattentive.
        """
        dt = current_time - self.state.last_hysteresis_update
        self.state.last_hysteresis_update = current_time
        
        if score >= self.state.HYSTERESIS_HIGH_THRESHOLD:
            self.state.t_above += dt
            self.state.t_below = 0.0
        elif score <= self.state.HYSTERESIS_LOW_THRESHOLD:
            self.state.t_below += dt
            self.state.t_above = 0.0
        else:
            # In hysteresis zone, reset timers
            self.state.t_above = 0.0
            self.state.t_below = 0.0
        
        # Update label based on timers
        if not self.state.label_state and self.state.t_above >= self.state.HYSTERESIS_TIME_SEC:
            self.state.label_state = True
            self.state.t_above = 0.0
            self.state.t_below = 0.0
        
        if self.state.label_state and self.state.t_below >= self.state.HYSTERESIS_TIME_SEC:
            self.state.label_state = False
            self.state.t_above = 0.0
            self.state.t_below = 0.0
        
        return self.state.label_state
    
    def reset(self, new_calibration: bool = True) -> None:
        """Reset calculator state (e.g., for new session)."""
        self.state = AttentivenessState()
        if new_calibration:
            self.state.calibration_start_time = time.time()
            self.state.is_calibrating = True
        self.state.last_face_time = time.time()
        self.state.last_hysteresis_update = time.time()
        self.state.last_yaw_time = time.time()
        self.prev_gray = None
        logger.info("Attentiveness calculator reset")
    
    def get_state_summary(self) -> Dict[str, Any]:
        """Get current state summary for debugging."""
        return {
            'is_calibrating': self.state.is_calibrating,
            'calibration_samples': len(self.state.calibration_samples),
            'movement_baseline': self.state.movement_baseline,
            'movement_high': self.state.movement_high,
            'movement_iqr': self.state.movement_iqr,
            'gaze_jitter_baseline': self.state.gaze_jitter_baseline,
            'pose_variance_baseline': self.state.pose_variance_baseline,
            'face_present': self.state.face_present,
            'face_absent_duration': self.state.face_absent_duration,
            'dwell_time_offaxis': self.state.dwell_time_offaxis,
            'sudden_turn_detected': self.state.sudden_turn_detected
        }
```

## `src/core/video_capture.py`

```python
"""
Video capture module with GPU acceleration for real-time processing.
"""

import cv2
import numpy as np
import time
from typing import Optional, Tuple, Dict, Any
import threading
from queue import Queue
import torch

from ..utils.config import config
from ..utils.logger import logger, log_performance_metrics
from ..utils.privacy import anonymize_video_frame


class VideoCapture:
    """Enhanced video capture with GPU acceleration and real-time processing."""
    
    def __init__(self, device_id: int = 0):
        """Initialize video capture with specified device."""
        self.device_id = device_id
        self.cap = None
        self.is_running = False
        self.frame_queue = Queue(maxsize=10)  # Buffer for frames
        self.processing_thread = None
        self.gpu_available = torch.cuda.is_available() if config.gpu.use_gpu else False
        
        # Performance tracking
        self.fps_counter = 0
        self.last_fps_time = time.time()
        self.current_fps = 0.0
        self.processing_times = []
        
        # Initialize camera
        self._initialize_camera()
        
        logger.info(f"Video capture initialized - Device: {device_id}, GPU: {self.gpu_available}")
    
    def _initialize_camera(self) -> None:
        """Initialize camera with optimal settings."""
        try:
            self.cap = cv2.VideoCapture(self.device_id)
            
            if not self.cap.isOpened():
                raise RuntimeError(f"Could not open camera device {self.device_id}")
            
            # Set camera properties for optimal performance
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.camera.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.camera.height)
            self.cap.set(cv2.CAP_PROP_FPS, config.camera.fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, config.camera.buffer_size)
            
            # Enable GPU acceleration if available
            if self.gpu_available and config.gpu.enable_nvdec:
                self._setup_gpu_acceleration()
            
            logger.info(f"Camera initialized: {config.camera.width}x{config.camera.height} @ {config.camera.fps}fps")
            
        except Exception as e:
            logger.log_error_with_context(e, "camera_initialization")
            raise
    
    def _setup_gpu_acceleration(self) -> None:
        """Setup GPU acceleration for video processing."""
        try:
            # Set CUDA device
            if torch.cuda.is_available():
                torch.cuda.set_device(config.gpu.cuda_device)
                logger.info(f"GPU acceleration enabled on device {config.gpu.cuda_device}")
            
            # Configure memory usage
            if hasattr(torch.cuda, 'empty_cache'):
                torch.cuda.empty_cache()
            
        except Exception as e:
            logger.log_error_with_context(e, "gpu_acceleration_setup")
            self.gpu_available = False
    
    @log_performance_metrics
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a frame from the camera with performance tracking."""
        if not self.cap or not self.cap.isOpened():
            return False, None
        
        try:
            ret, frame = self.cap.read()
            
            if not ret:
                logger.warning("Failed to read frame from camera")
                return False, None
            
            # Update FPS counter
            self._update_fps()
            
            # Apply privacy anonymization if enabled
            if config.privacy.anonymize_data:
                frame = anonymize_video_frame(frame)
            
            return True, frame
            
        except Exception as e:
            logger.log_error_with_context(e, "frame_reading")
            return False, None
    
    def _update_fps(self) -> None:
        """Update FPS calculation."""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.last_fps_time >= 1.0:
            self.current_fps = self.fps_counter / (current_time - self.last_fps_time)
            self.fps_counter = 0
            self.last_fps_time = current_time
    
    def start_processing_thread(self) -> None:
        """Start background processing thread for continuous frame capture."""
        if self.is_running:
            return
        
        self.is_running = True
        self.processing_thread = threading.Thread(target=self._processing_loop, daemon=True)
        self.processing_thread.start()
        logger.info("Started video processing thread")
    
    def stop_processing_thread(self) -> None:
        """Stop background processing thread."""
        self.is_running = False
        if self.processing_thread:
            self.processing_thread.join(timeout=2.0)
            logger.info("Stopped video processing thread")
    
    def _processing_loop(self) -> None:
        """Background processing loop for continuous frame capture."""
        while self.is_running:
            try:
                ret, frame = self.read_frame()
                
                if ret and frame is not None:
                    # Add frame to queue, remove oldest if full
                    if self.frame_queue.full():
                        try:
                            self.frame_queue.get_nowait()
                        except:
                            pass
                    
                    self.frame_queue.put(frame)
                
                # Small delay to prevent excessive CPU usage
                time.sleep(1.0 / config.camera.fps)
                
            except Exception as e:
                logger.log_error_with_context(e, "processing_loop")
                time.sleep(0.1)  # Brief pause on error
    
    def get_frame(self) -> Optional[np.ndarray]:
        """Get the latest frame from the processing queue."""
        try:
            if not self.frame_queue.empty():
                return self.frame_queue.get_nowait()
        except:
            pass
        return None
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics."""
        avg_processing_time = np.mean(self.processing_times) if self.processing_times else 0.0
        
        gpu_usage = None
        if self.gpu_available:
            try:
                gpu_usage = torch.cuda.memory_allocated() / torch.cuda.max_memory_allocated() * 100
            except:
                pass
        
        return {
            'fps': self.current_fps,
            'avg_processing_time_ms': avg_processing_time * 1000,
            'gpu_usage_percent': gpu_usage,
            'queue_size': self.frame_queue.qsize(),
            'is_running': self.is_running
        }
    
    def set_camera_properties(self, width: int = None, height: int = None, fps: int = None) -> bool:
        """Update camera properties dynamically."""
        try:
            if width is not None:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                config.camera.width = width
            
            if height is not None:
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                config.camera.height = height
            
            if fps is not None:
                self.cap.set(cv2.CAP_PROP_FPS, fps)
                config.camera.fps = fps
            
            logger.info(f"Updated camera properties: {config.camera.width}x{config.camera.height} @ {config.camera.fps}fps")
            return True
            
        except Exception as e:
            logger.log_error_with_context(e, "camera_properties_update")
            return False
    
    def get_camera_info(self) -> Dict[str, Any]:
        """Get camera information and capabilities."""
        if not self.cap or not self.cap.isOpened():
            return {}
        
        try:
            info = {
                'device_id': self.device_id,
                'width': int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                'height': int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                'fps': self.cap.get(cv2.CAP_PROP_FPS),
                'brightness': self.cap.get(cv2.CAP_PROP_BRIGHTNESS),
                'contrast': self.cap.get(cv2.CAP_PROP_CONTRAST),
                'gpu_acceleration': self.gpu_available,
                'backend': self.cap.getBackendName()
            }
            
            return info
            
        except Exception as e:
            logger.log_error_with_context(e, "camera_info_retrieval")
            return {}
    
    def release(self) -> None:
        """Release camera resources."""
        self.stop_processing_thread()
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        logger.info("Camera resources released")
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()


class GPUFrameProcessor:
    """GPU-accelerated frame processing utilities."""
    
    def __init__(self):
        """Initialize GPU frame processor."""
        self.gpu_available = torch.cuda.is_available() if config.gpu.use_gpu else False
        
        if self.gpu_available:
            self.device = torch.device(f'cuda:{config.gpu.cuda_device}')
            logger.info(f"GPU frame processor initialized on {self.device}")
        else:
            self.device = torch.device('cpu')
            logger.info("GPU frame processor initialized on CPU")
    
    def to_gpu(self, frame: np.ndarray) -> torch.Tensor:
        """Convert frame to GPU tensor."""
        if not self.gpu_available:
            return torch.from_numpy(frame).to(self.device)
        
        try:
            # Convert BGR to RGB and normalize
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_tensor = torch.from_numpy(frame_rgb).float() / 255.0
            return frame_tensor.to(self.device)
        except Exception as e:
            logger.log_error_with_context(e, "gpu_frame_conversion")
            return torch.from_numpy(frame).to(self.device)
    
    def to_cpu(self, tensor: torch.Tensor) -> np.ndarray:
        """Convert GPU tensor back to CPU numpy array."""
        try:
            # Convert back to BGR format
            frame_cpu = tensor.cpu().numpy()
            if frame_cpu.shape[-1] == 3:  # RGB to BGR
                frame_bgr = cv2.cvtColor(frame_cpu, cv2.COLOR_RGB2BGR)
                return (frame_bgr * 255).astype(np.uint8)
            return (frame_cpu * 255).astype(np.uint8)
        except Exception as e:
            logger.log_error_with_context(e, "cpu_frame_conversion")
            return tensor.cpu().numpy()
    
    def resize_frame(self, frame: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """Resize frame with GPU acceleration if available."""
        if not self.gpu_available:
            return cv2.resize(frame, target_size)
        
        try:
            # Convert to GPU tensor
            frame_tensor = self.to_gpu(frame)
            
            # Resize on GPU
            frame_tensor = torch.nn.functional.interpolate(
                frame_tensor.unsqueeze(0).permute(0, 3, 1, 2),
                size=target_size,
                mode='bilinear',
                align_corners=False
            ).permute(0, 2, 3, 1).squeeze(0)
            
            # Convert back to CPU
            return self.to_cpu(frame_tensor)
            
        except Exception as e:
            logger.log_error_with_context(e, "gpu_frame_resize")
            return cv2.resize(frame, target_size)


# Global instances
video_capture = None
gpu_processor = GPUFrameProcessor()


def initialize_video_capture(device_id: int = 0) -> VideoCapture:
    """Initialize and return video capture instance."""
    global video_capture
    if video_capture is None:
        video_capture = VideoCapture(device_id)
    return video_capture


def get_video_capture() -> Optional[VideoCapture]:
    """Get the global video capture instance."""
    return video_capture


def release_video_capture() -> None:
    """Release the global video capture instance."""
    global video_capture
    if video_capture:
        video_capture.release()
        video_capture = None 
```

## `src/gui/__init__.py`

```python
"""
GUI components for the attentiveness detection system.
""" 
```

## `src/gui/camera_widget.py`

```python
"""
Enhanced Camera Widget with Professional Visualizations
"""

import cv2
import numpy as np
from typing import Optional, Dict, Any
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap, QImage, QPainter, QPen, QColor, QFont

from src.utils.logger import get_logger

logger = get_logger(__name__)


class CameraWidget(QWidget):
    """Enhanced widget for displaying camera feed with professional visualizations."""
    
    def __init__(self):
        super().__init__()
        self.current_frame = None
        self.current_results = {}
        
        self.init_ui()
        
        # Timer for frame updates
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self.update_display)
        self.update_timer.start(33)  # ~30 FPS
    
    def init_ui(self):
        """Initialize the user interface."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Create camera display label
        self.camera_label = QLabel()
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setMinimumSize(800, 600)
        self.camera_label.setStyleSheet("""
            QLabel {
                border: 2px solid rgba(138, 180, 248, 0.3);
                border-radius: 16px;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #0f1419, stop:1 #1a2332);
                padding: 4px;
            }
        """)
        
        # Set placeholder text with modern design
        self.camera_label.setText(
            "<div style='text-align: center; color: #8ab4f8; font-size: 20px; font-weight: 600; padding: 40px;'>"
            "📹 Camera Feed<br><br>"
            "<span style='font-size: 15px; color: #9aa0a6; font-weight: 400;'>Click 'Start Monitoring' to begin</span>"
            "</div>"
        )
        
        layout.addWidget(self.camera_label)
    
    def update_frame(self, frame: np.ndarray, results: Dict[str, Any]):
        """Update the camera frame and processing results."""
        try:
            # Always keep a full-resolution BGR copy for screenshots and display
            display = frame.copy()
            self.current_results = results

            # Overlays only when a face is detected; otherwise show raw camera feed
            if results.get('face_detected', False):
                display = self._apply_visualizations(display, results)

            self.current_frame = display

        except Exception as e:
            logger.error(f"Error updating frame: {e}")
    
    def _apply_visualizations(self, frame: np.ndarray, results: Dict[str, Any]) -> np.ndarray:
        """Apply professional visualizations to the frame."""
        try:
            vis_frame = frame.copy()
            h, w = vis_frame.shape[:2]
            
            # Draw face detection with modern style
            if 'faces' in results and results['faces']:
                vis_frame = self._draw_face_detection(vis_frame, results['faces'])
            
            # Draw attention overlay
            if 'scoring_result' in results:
                vis_frame = self._draw_attention_overlay(vis_frame, results['scoring_result'], w, h)
            
            # Draw gaze visualization
            if 'gaze_result' in results:
                vis_frame = self._draw_gaze_visualization(vis_frame, results['gaze_result'], w, h)
            
            # Draw pose information
            if 'pose_result' in results:
                vis_frame = self._draw_pose_info(vis_frame, results['pose_result'], w, h)
            
            # Draw metrics panel
            vis_frame = self._draw_metrics_panel(vis_frame, results, w, h)
            
            return vis_frame
            
        except Exception as e:
            logger.error(f"Error applying visualizations: {e}")
            return frame
    
    def _draw_face_detection(self, frame: np.ndarray, faces: list) -> np.ndarray:
        """Draw modern professional face detection visualization."""
        try:
            if not faces:
                return frame
            
            face = faces[0]  # Use first face
            bbox = face.get('bbox', (0, 0, 100, 100))
            confidence = face.get('confidence', 0.0)
            
            x, y, w, h = bbox
            
            # Draw modern rounded rectangle with professional styling
            # Outer glow effect
            cv2.rectangle(frame, (x-3, y-3), (x+w+3, y+h+3), (138, 180, 248), 2)
            # Main rectangle with thicker border
            cv2.rectangle(frame, (x, y), (x+w, y+h), (66, 133, 244), 4)
            # Inner highlight for depth
            cv2.rectangle(frame, (x+3, y+3), (x+w-3, y+h-3), (138, 180, 248), 1)
            
            # Draw corner indicators for modern look
            corner_length = 20
            thickness = 3
            # Top-left
            cv2.line(frame, (x, y), (x+corner_length, y), (138, 180, 248), thickness)
            cv2.line(frame, (x, y), (x, y+corner_length), (138, 180, 248), thickness)
            # Top-right
            cv2.line(frame, (x+w, y), (x+w-corner_length, y), (138, 180, 248), thickness)
            cv2.line(frame, (x+w, y), (x+w, y+corner_length), (138, 180, 248), thickness)
            # Bottom-left
            cv2.line(frame, (x, y+h), (x+corner_length, y+h), (138, 180, 248), thickness)
            cv2.line(frame, (x, y+h), (x, y+h-corner_length), (138, 180, 248), thickness)
            # Bottom-right
            cv2.line(frame, (x+w, y+h), (x+w-corner_length, y+h), (138, 180, 248), thickness)
            cv2.line(frame, (x+w, y+h), (x+w, y+h-corner_length), (138, 180, 248), thickness)
            
            # Draw modern confidence badge with rounded corners effect
            conf_text = f"{confidence:.0%}"
            font_scale = 0.7
            thickness = 2
            (text_w, text_h), baseline = cv2.getTextSize(conf_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            badge_x = x + w - text_w - 15
            badge_y = y + text_h + 20
            
            # Badge background with padding
            padding = 8
            cv2.rectangle(frame, (badge_x-padding, badge_y-text_h-padding), 
                         (badge_x+text_w+padding, badge_y+baseline+padding), (66, 133, 244), -1)
            # Badge border
            cv2.rectangle(frame, (badge_x-padding, badge_y-text_h-padding), 
                         (badge_x+text_w+padding, badge_y+baseline+padding), (255, 255, 255), 1)
            # Badge text
            cv2.putText(frame, conf_text, (badge_x, badge_y),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
            
            return frame
            
        except Exception as e:
            logger.error(f"Error drawing face: {e}")
            return frame
    
    def _draw_attention_overlay(self, frame: np.ndarray, scoring_result: Dict[str, Any], w: int, h: int) -> np.ndarray:
        """Draw modern professional attention level overlay."""
        try:
            attention_score = scoring_result.get('attention_score', 0.0)
            attention_level = scoring_result.get('attention_level', 'Unknown')
            
            # Enhanced color scheme based on attention level
            colors = {
                'High': (52, 168, 83),      # Green
                'Medium': (251, 188, 5),    # Yellow/Orange
                'Low': (234, 67, 53),       # Red-Orange
                'Very Low': (234, 67, 53)   # Red
            }
            color = colors.get(attention_level, (138, 180, 248))
            
            # Draw modern attention indicator at top center
            indicator_y = 30
            indicator_w = 380
            indicator_h = 70
            
            # Create semi-transparent background panel with rounded corners effect
            panel = np.zeros((indicator_h, indicator_w, 3), dtype=np.uint8)
            panel[:] = (15, 20, 25)  # Dark background
            overlay = frame.copy()
            
            x_offset = (w - indicator_w) // 2
            overlay[indicator_y:indicator_y+indicator_h, x_offset:x_offset+indicator_w] = panel
            
            # Blend with original (more transparent for modern look)
            cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
            
            # Draw border for modern card effect
            cv2.rectangle(frame, (x_offset, indicator_y), (x_offset+indicator_w, indicator_y+indicator_h),
                         color, 2)
            
            # Draw attention level text with larger, bolder font
            text = f"{attention_level} Attention"
            font_scale = 1.0
            thickness = 3
            (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            text_x = x_offset + (indicator_w - text_w) // 2
            text_y = indicator_y + 35
            
            # Text shadow for depth
            cv2.putText(frame, text, (text_x+2, text_y+2),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)
            # Main text
            cv2.putText(frame, text, (text_x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
            
            # Draw score with modern styling
            score_text = f"{attention_score:.1%}"
            score_font_scale = 0.75
            (score_w, score_h), _ = cv2.getTextSize(score_text, cv2.FONT_HERSHEY_SIMPLEX, score_font_scale, 2)
            score_x = x_offset + (indicator_w - score_w) // 2
            score_y = indicator_y + indicator_h - 12
            
            cv2.putText(frame, score_text, (score_x, score_y),
                       cv2.FONT_HERSHEY_SIMPLEX, score_font_scale, (255, 255, 255), 2)
            
            # Draw progress bar indicator
            bar_w = indicator_w - 40
            bar_h = 6
            bar_x = x_offset + 20
            bar_y = indicator_y + indicator_h - 25
            
            # Background bar
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x+bar_w, bar_y+bar_h), (50, 50, 50), -1)
            # Progress bar
            progress_w = int(bar_w * attention_score)
            if progress_w > 0:
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x+progress_w, bar_y+bar_h), color, -1)
            
            return frame
            
        except Exception as e:
            logger.error(f"Error drawing attention overlay: {e}")
            return frame
    
    def _draw_gaze_visualization(self, frame: np.ndarray, gaze_result: Dict[str, Any], w: int, h: int) -> np.ndarray:
        """Draw simple, clean gaze visualization."""
        try:
            left_eye = gaze_result.get('left_eye_landmarks', [])
            right_eye = gaze_result.get('right_eye_landmarks', [])
            gaze_direction = gaze_result.get('gaze_direction', (0.0, 0.0))
            confidence = gaze_result.get('confidence', 0.0)
            
            if not left_eye or not right_eye:
                return frame
            
            # Calculate eye centers
            left_center = np.mean(left_eye, axis=0).astype(int)
            right_center = np.mean(right_eye, axis=0).astype(int)
            
            # Simple eye center dots
            cv2.circle(frame, tuple(left_center), 4, (66, 133, 244), -1)
            cv2.circle(frame, tuple(right_center), 4, (66, 133, 244), -1)
            
            # Calculate center between eyes
            eye_center_x = int((left_center[0] + right_center[0]) / 2)
            eye_center_y = int((left_center[1] + right_center[1]) / 2)
            
            # Simple gaze direction indicator
            arrow_length = 60
            end_x = int(eye_center_x + gaze_direction[0] * arrow_length)
            end_y = int(eye_center_y + gaze_direction[1] * arrow_length)
            
            # Color based on confidence
            if confidence > 0.6:
                arrow_color = (52, 168, 83)  # Green
            elif confidence > 0.3:
                arrow_color = (251, 188, 5)  # Yellow
            else:
                arrow_color = (234, 67, 53)  # Red
            
            # Simple arrow
            cv2.arrowedLine(frame, (eye_center_x, eye_center_y), (end_x, end_y), 
                          arrow_color, 2, tipLength=0.2, lineType=cv2.LINE_AA)
            
            return frame
            
        except Exception as e:
            logger.error(f"Error drawing gaze: {e}")
            return frame
    
    def _draw_pose_info(self, frame: np.ndarray, pose_result: Dict[str, Any], w: int, h: int) -> np.ndarray:
        """Draw modern professional pose information."""
        try:
            pitch = pose_result.get('pitch', 0.0)
            yaw = pose_result.get('yaw', 0.0)
            roll = pose_result.get('roll', 0.0)
            
            # Draw pose info at bottom left with modern styling
            y_start = h - 110
            x_start = 20
            
            # Background panel with modern design
            panel_h = 90
            panel_w = 220
            panel = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
            panel[:] = (15, 20, 25)  # Dark background
            overlay = frame.copy()
            overlay[y_start:y_start+panel_h, x_start:x_start+panel_w] = panel
            cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
            
            # Draw border
            cv2.rectangle(frame, (x_start, y_start), (x_start+panel_w, y_start+panel_h),
                         (138, 180, 248), 2)
            
            # Draw title
            title = "Head Pose"
            (title_w, title_h), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.putText(frame, title, (x_start + (panel_w - title_w) // 2, y_start + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (138, 180, 248), 2)
            
            # Draw pose angles with color coding
            y_offset = y_start + 40
            x_offset = x_start + 10
            
            # Pitch
            pitch_color = (232, 234, 237) if abs(pitch) < 30 else (251, 188, 5) if abs(pitch) < 60 else (234, 67, 53)
            cv2.putText(frame, f"Pitch: {pitch:+.1f}°", (x_offset, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, pitch_color, 2)
            
            # Yaw
            yaw_color = (232, 234, 237) if abs(yaw) < 30 else (251, 188, 5) if abs(yaw) < 60 else (234, 67, 53)
            cv2.putText(frame, f"Yaw: {yaw:+.1f}°", (x_offset, y_offset+25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, yaw_color, 2)
            
            # Roll
            roll_color = (232, 234, 237) if abs(roll) < 15 else (251, 188, 5) if abs(roll) < 30 else (234, 67, 53)
            cv2.putText(frame, f"Roll: {roll:+.1f}°", (x_offset, y_offset+50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, roll_color, 2)
            
            return frame
            
        except Exception as e:
            logger.error(f"Error drawing pose: {e}")
            return frame
    
    def _draw_metrics_panel(self, frame: np.ndarray, results: Dict[str, Any], w: int, h: int) -> np.ndarray:
        """Draw modern professional metrics panel on the right side."""
        try:
            panel_w = 220
            panel_h = 240
            panel_x = w - panel_w - 20
            panel_y = 20
            
            # Create modern semi-transparent panel with darker background
            panel = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
            panel[:] = (15, 20, 25)  # Darker background
            overlay = frame.copy()
            overlay[panel_y:panel_y+panel_h, panel_x:panel_x+panel_w] = panel
            cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
            
            # Draw modern border with color
            cv2.rectangle(frame, (panel_x, panel_y), (panel_x+panel_w, panel_y+panel_h),
                         (138, 180, 248), 2)
            
            # Draw title
            title = "Metrics"
            (title_w, title_h), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            title_x = panel_x + (panel_w - title_w) // 2
            cv2.putText(frame, title, (title_x, panel_y + 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (138, 180, 248), 2)
            
            # Draw metrics with better spacing
            y_offset = panel_y + 50
            x_offset = panel_x + 15
            
            # Gaze score
            gaze_score = results.get('gaze_score', 0.0)
            cv2.putText(frame, f"Gaze:", (x_offset, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, (232, 234, 237), 2)
            score_text = f"{gaze_score:.0%}"
            (score_w, _), _ = cv2.getTextSize(score_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.putText(frame, score_text, (panel_x + panel_w - score_w - 15, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, (52, 168, 83), 2)
            
            # Pose score
            pose_score = results.get('pose_score', 0.0)
            cv2.putText(frame, f"Pose:", (x_offset, y_offset+35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, (232, 234, 237), 2)
            score_text = f"{pose_score:.0%}"
            (score_w, _), _ = cv2.getTextSize(score_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.putText(frame, score_text, (panel_x + panel_w - score_w - 15, y_offset+35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, (251, 188, 5), 2)
            
            # Behavioral score
            behavioral_score = results.get('behavioral_score', 0.0)
            cv2.putText(frame, f"Behavior:", (x_offset, y_offset+70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, (232, 234, 237), 2)
            score_text = f"{behavioral_score:.0%}"
            (score_w, _), _ = cv2.getTextSize(score_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.putText(frame, score_text, (panel_x + panel_w - score_w - 15, y_offset+70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, (138, 180, 248), 2)
            
            # Draw enhanced progress bars
            bar_w = 190
            bar_h = 10
            bar_y = y_offset + 95
            
            # Gaze bar with modern styling
            cv2.rectangle(frame, (x_offset, bar_y), (x_offset+bar_w, bar_y+bar_h), (40, 40, 40), -1)
            gaze_w = int(bar_w * gaze_score)
            if gaze_w > 0:
                cv2.rectangle(frame, (x_offset, bar_y), (x_offset+gaze_w, bar_y+bar_h), (52, 168, 83), -1)
                # Highlight
                cv2.rectangle(frame, (x_offset, bar_y), (x_offset+gaze_w, bar_y+2), (102, 221, 170), -1)
            
            # Pose bar
            bar_y += 28
            cv2.rectangle(frame, (x_offset, bar_y), (x_offset+bar_w, bar_y+bar_h), (40, 40, 40), -1)
            pose_w = int(bar_w * pose_score)
            if pose_w > 0:
                cv2.rectangle(frame, (x_offset, bar_y), (x_offset+pose_w, bar_y+bar_h), (251, 188, 5), -1)
                # Highlight
                cv2.rectangle(frame, (x_offset, bar_y), (x_offset+pose_w, bar_y+2), (255, 214, 10), -1)
            
            # Behavioral bar
            bar_y += 28
            cv2.rectangle(frame, (x_offset, bar_y), (x_offset+bar_w, bar_y+bar_h), (40, 40, 40), -1)
            behavioral_w = int(bar_w * behavioral_score)
            if behavioral_w > 0:
                cv2.rectangle(frame, (x_offset, bar_y), (x_offset+behavioral_w, bar_y+bar_h), (138, 180, 248), -1)
                # Highlight
                cv2.rectangle(frame, (x_offset, bar_y), (x_offset+behavioral_w, bar_y+2), (174, 199, 252), -1)
            
            return frame
            
        except Exception as e:
            logger.error(f"Error drawing metrics: {e}")
            return frame
    
    def update_display(self):
        """Update the camera display."""
        try:
            if self.current_frame is not None:
                pixmap = self._frame_to_pixmap(self.current_frame)
                if pixmap.isNull():
                    return

                # Clear rich-text placeholder so pixmap is visible (mixing HTML + pixmap can hide video)
                self.camera_label.setText("")

                scaled_pixmap = pixmap.scaled(
                    self.camera_label.size(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
                self.camera_label.setPixmap(scaled_pixmap)

        except Exception as e:
            logger.error(f"Error updating display: {e}")

    def _frame_to_pixmap(self, frame: np.ndarray) -> QPixmap:
        """Convert OpenCV BGR frame to QPixmap (copies pixel data so Qt does not use freed numpy memory)."""
        try:
            if frame is None or frame.size == 0:
                return QPixmap()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb = np.ascontiguousarray(rgb)
            height, width, _ = rgb.shape
            bytes_per_line = rgb.strides[0]

            q_image = QImage(
                rgb.data,
                width,
                height,
                bytes_per_line,
                QImage.Format_RGB888,
            )
            # Deep copy: QImage must not reference numpy buffer after this function returns
            q_image = q_image.copy()
            return QPixmap.fromImage(q_image)

        except Exception as e:
            logger.error(f"Error converting frame: {e}")
            return QPixmap(800, 600)
    
    def clear_display(self):
        """Clear the camera display."""
        self.current_frame = None
        self.current_results = {}
        self.camera_label.setText(
            "<div style='text-align: center; color: #8ab4f8; font-size: 20px; font-weight: 600; padding: 40px;'>"
            "📹 Camera Feed<br><br>"
            "<span style='font-size: 15px; color: #9aa0a6; font-weight: 400;'>Click 'Start Monitoring' to begin</span>"
            "</div>"
        )
```

## `src/gui/main_window.py`

```python
"""
Modern Professional GUI for Attentiveness Detection System
"""

import sys
import os
import platform
import time
import threading
from typing import Optional, Dict, Any
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                               QHBoxLayout, QPushButton, QLabel, QProgressBar,
                               QTextEdit, QGroupBox, QGridLayout, QMessageBox,
                               QSlider, QCheckBox, QComboBox, QSpinBox, QTabWidget,
                               QFrame, QGraphicsDropShadowEffect)
from PySide6.QtCore import Qt, QTimer, Signal, QThread, QPropertyAnimation, QEasingCurve, QRect
from PySide6.QtGui import QPixmap, QImage, QFont, QPalette, QColor, QLinearGradient, QPainter, QBrush
import cv2
import numpy as np

from src.core.face_detection import FaceDetector
from src.core.gaze_estimation import GazeEstimator
from src.core.pose_estimation import PoseEstimator
from src.core.behavioral_cues import BehavioralCuesDetector
from src.core.multimodal_fusion import MultimodalFusion
from src.core.attentiveness_scoring import AttentivenessScorer
from .camera_widget import CameraWidget
from .permission_handler import PermissionHandler


class ProcessingThread(QThread):
    """Thread for processing video frames."""
    
    frame_processed = Signal(np.ndarray, dict)
    status_updated = Signal(dict)
    error_occurred = Signal(str)
    
    def __init__(self, camera_index=0, width=640, height=480, fps=30, backend="mediapipe"):
        super().__init__()
        self.is_running = False
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.backend = backend
        
        self.video_capture = None
        self.face_detector = None
        self.gaze_estimator = None
        self.pose_estimator = None
        self.behavioral_detector = None
        self.fusion = None
        self.scorer = None
    
    def initialize_components(self):
        """Initialize all processing components."""
        try:
            # Windows: DirectShow is more reliable than the default MSMF backend (matches CLI main.py)
            if platform.system() == "Windows":
                try:
                    self.video_capture = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
                except Exception:
                    self.video_capture = cv2.VideoCapture(self.camera_index)
            else:
                self.video_capture = cv2.VideoCapture(self.camera_index)

            if not self.video_capture.isOpened():
                self.error_occurred.emit(f"Could not open camera {self.camera_index}")
                return False

            self.video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.video_capture.set(cv2.CAP_PROP_FPS, self.fps)

            # Discard a few startup frames (often black or stale on some drivers)
            for _ in range(5):
                self.video_capture.read()
            
            # Initialize components
            self.face_detector = FaceDetector(backend=self.backend)
            self.gaze_estimator = GazeEstimator(backend=self.backend)
            self.pose_estimator = PoseEstimator(backend=self.backend)
            self.behavioral_detector = BehavioralCuesDetector()
            self.fusion = MultimodalFusion(fusion_strategy="weighted_sum")
            self.scorer = AttentivenessScorer()
            
            return True
        except Exception as e:
            self.error_occurred.emit(f"Failed to initialize components: {str(e)}")
            return False
    
    def start_processing(self):
        """Start the processing loop."""
        self.is_running = True
        self.start()
    
    def stop_processing(self):
        """Stop the processing loop."""
        self.is_running = False
        self.wait()
    
    def run(self):
        """Main processing loop."""
        frame_count = 0
        start_time = time.time()
        
        while self.is_running:
            try:
                ret, frame = self.video_capture.read()
                if not ret or frame is None:
                    time.sleep(0.01)
                    continue
                
                # Process frame
                results = self._process_frame(frame)
                
                # Calculate FPS
                frame_count += 1
                elapsed = time.time() - start_time
                fps = frame_count / elapsed if elapsed > 0 else 0
                results['fps'] = fps
                
                # Emit a copy: `frame` is reused every loop iteration; queued GUI slots
                # would otherwise read stale or corrupted buffer data.
                self.frame_processed.emit(frame.copy(), results)
                
                # Update status
                status = {
                    'face_detected': results.get('face_detected', False),
                    'attention_score': results.get('attention_score', 0.0),
                    'attention_level': results.get('attention_level', 'Unknown'),
                    'fps': fps,
                    'frame_count': frame_count
                }
                self.status_updated.emit(status)
                
                # Control processing rate
                time.sleep(1.0 / self.fps)
                
            except Exception as e:
                self.error_occurred.emit(f"Processing error: {str(e)}")
                time.sleep(0.1)
    
    def _process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """Process a single frame."""
        results = {
            'face_detected': False,
            'attention_score': 0.0,
            'attention_level': 'Very Low',
            'gaze_score': 0.0,
            'pose_score': 0.0,
            'behavioral_score': 0.0,
            'scoring_result': {
                'attention_score': 0.0,
                'attention_level': 'Very Low',
                'confidence': 0.0
            }
        }
        
        try:
            # Detect faces
            faces = self.face_detector.detect_faces(frame)
            
            if not faces:
                return results
            
            # Get largest face
            largest_face = self.face_detector.get_largest_face(faces)
            if not largest_face:
                return results
            
            bbox = largest_face['bbox']
            
            # Estimate gaze
            gaze_result = self.gaze_estimator.estimate_gaze(frame, bbox)
            
            # Estimate pose
            pose_result = self.pose_estimator.estimate_pose(frame, bbox)
            
            # Detect behavioral cues
            behavioral_result = self.behavioral_detector.detect_cues(frame, {
                'landmarks': largest_face.get('landmarks', [])
            })
            
            # Fuse features
            fusion_result = self.fusion.fuse_features(gaze_result, pose_result, behavioral_result)
            
            # Calculate attention score
            scoring_result = self.scorer.calculate_attention_score(gaze_result, pose_result, behavioral_result)
            
            results = {
                'face_detected': True,
                'faces': faces,
                'gaze_result': gaze_result,
                'pose_result': pose_result,
                'behavioral_result': behavioral_result,
                'fusion_result': fusion_result,
                'scoring_result': scoring_result,
                'attention_score': scoring_result.get('attention_score', 0.0),
                'attention_level': scoring_result.get('attention_level', 'Very Low'),
                'gaze_score': scoring_result.get('gaze_score', 0.0),
                'pose_score': scoring_result.get('pose_score', 0.0),
                'behavioral_score': scoring_result.get('behavioral_score', 0.0),
            }
            
        except Exception as e:
            results['error'] = str(e)
        
        return results
    
    def cleanup(self):
        """Clean up resources."""
        try:
            if self.video_capture:
                self.video_capture.release()
        except:
            pass


class MainWindow(QMainWindow):
    """Modern Professional Main Window."""
    
    def __init__(self):
        super().__init__()
        self.processing_thread = None
        self.permission_handler = PermissionHandler()
        self.current_attention_score = 0.0
        
        self.init_ui()
        self.setup_connections()
    
    def init_ui(self):
        """Initialize the modern UI."""
        self.setWindowTitle("AI Attentiveness Detection System - Professional Edition")
        self.setGeometry(100, 100, 1600, 950)
        
        # Apply modern professional styling
        self.apply_modern_style()
        
        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Create main layout with better spacing
        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(20)
        main_layout.setContentsMargins(25, 25, 25, 25)
        
        # Left panel (controls and metrics)
        left_panel = self.create_left_panel()
        main_layout.addWidget(left_panel, 1)
        
        # Right panel (camera and visualizations)
        right_panel = self.create_right_panel()
        main_layout.addWidget(right_panel, 2)
    
    def apply_modern_style(self):
        """Apply modern professional styling."""
        self.setStyleSheet("""
            QMainWindow {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #0f1419, stop:0.5 #1a2332, stop:1 #0f1419);
            }
            QWidget {
                color: #e8eaed;
                font-family: 'Segoe UI', 'Roboto', 'Inter', Arial, sans-serif;
                font-size: 13px;
            }
            QGroupBox {
                font-weight: 600;
                font-size: 14px;
                border: 1px solid rgba(255, 255, 255, 0.1);
                border-radius: 12px;
                margin-top: 18px;
                padding-top: 18px;
                background-color: rgba(255, 255, 255, 0.03);
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 18px;
                padding: 0 12px 0 12px;
                color: #8ab4f8;
                font-size: 13px;
                font-weight: 600;
            }
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #4285f4, stop:1 #1a73e8);
                border: none;
                border-radius: 10px;
                padding: 14px 28px;
                color: #ffffff;
                font-weight: 600;
                font-size: 14px;
                min-height: 24px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #5a95f5, stop:1 #2979ff);
                transform: scale(1.02);
            }
            QPushButton:pressed {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #1a73e8, stop:1 #1557b0);
            }
            QPushButton:disabled {
                background: rgba(255, 255, 255, 0.1);
                color: rgba(255, 255, 255, 0.4);
            }
            QPushButton#stopButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #ea4335, stop:1 #c5221f);
            }
            QPushButton#stopButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #f15c4f, stop:1 #d93025);
            }
            QLabel {
                color: #ffffff;
            }
            QProgressBar {
                border: 2px solid rgba(255, 255, 255, 0.15);
                border-radius: 12px;
                text-align: center;
                font-weight: 600;
                font-size: 13px;
                height: 36px;
                background-color: rgba(0, 0, 0, 0.4);
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #34a853, stop:0.5 #66bb6a, stop:1 #34a853);
                border-radius: 10px;
            }
            QComboBox, QSpinBox {
                background-color: rgba(255, 255, 255, 0.1);
                border: 1px solid rgba(255, 255, 255, 0.3);
                border-radius: 5px;
                padding: 5px;
                color: #ffffff;
                min-height: 25px;
            }
            QComboBox:hover, QSpinBox:hover {
                background-color: rgba(255, 255, 255, 0.15);
            }
            QCheckBox {
                color: #ffffff;
                spacing: 8px;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border: 2px solid rgba(255, 255, 255, 0.5);
                border-radius: 3px;
                background-color: rgba(255, 255, 255, 0.1);
            }
            QCheckBox::indicator:checked {
                background-color: #42a5f5;
                border-color: #42a5f5;
            }
            QTextEdit {
                background-color: rgba(0, 0, 0, 0.3);
                border: 1px solid rgba(255, 255, 255, 0.2);
                border-radius: 5px;
                color: #ffffff;
                padding: 10px;
            }
        """)
    
    def create_left_panel(self) -> QWidget:
        """Create the left control panel."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setSpacing(20)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Title with modern design
        title = QLabel("AI Attentiveness\nDetection System")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("""
            QLabel {
                font-size: 26px;
                font-weight: 700;
                color: #8ab4f8;
                padding: 24px;
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 rgba(138, 180, 248, 0.1), stop:1 rgba(138, 180, 248, 0.05));
                border: 1px solid rgba(138, 180, 248, 0.2);
                border-radius: 14px;
            }
        """)
        layout.addWidget(title)
        
        # Control buttons with better spacing
        control_group = QGroupBox("System Controls")
        control_layout = QVBoxLayout(control_group)
        control_layout.setSpacing(12)
        control_layout.setContentsMargins(15, 25, 15, 15)
        
        self.start_button = QPushButton("Start")
        self.start_button.setMinimumHeight(55)
        self.start_button.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #34a853, stop:1 #2d8f47);
                border: none;
                border-radius: 12px;
                padding: 16px 32px;
                color: #ffffff;
                font-weight: 700;
                font-size: 16px;
                min-height: 24px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #4caf50, stop:1 #388e3c);
            }
            QPushButton:pressed {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #2d8f47, stop:1 #1b5e20);
            }
        """)
        self.start_button.clicked.connect(self.start_monitoring)
        control_layout.addWidget(self.start_button)
        
        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("stopButton")
        self.stop_button.setMinimumHeight(55)
        self.stop_button.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #ea4335, stop:1 #c5221f);
                border: none;
                border-radius: 12px;
                padding: 16px 32px;
                color: #ffffff;
                font-weight: 700;
                font-size: 16px;
                min-height: 24px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #f15c4f, stop:1 #d93025);
            }
            QPushButton:pressed {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #c5221f, stop:1 #a50e0e);
            }
        """)
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_monitoring)
        control_layout.addWidget(self.stop_button)
        
        self.screenshot_button = QPushButton("📷 Screenshot")
        self.screenshot_button.setMinimumHeight(50)
        self.screenshot_button.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #8ab4f8, stop:1 #5a95f5);
                border: none;
                border-radius: 12px;
                padding: 14px 28px;
                color: #ffffff;
                font-weight: 600;
                font-size: 14px;
                min-height: 24px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #9ab4f8, stop:1 #6aa5f5);
            }
            QPushButton:pressed {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #5a95f5, stop:1 #4285f4);
            }
        """)
        self.screenshot_button.clicked.connect(self.take_screenshot)
        control_layout.addWidget(self.screenshot_button)
        
        layout.addWidget(control_group)
        
        # Real-time Metrics with better spacing
        metrics_group = QGroupBox("Real-time Metrics")
        metrics_layout = QVBoxLayout(metrics_group)
        metrics_layout.setSpacing(20)
        metrics_layout.setContentsMargins(15, 25, 15, 15)
        
        # Attention Score with enhanced display - more spacing
        attention_frame = QFrame()
        attention_frame.setStyleSheet("""
            QFrame {
                background: rgba(138, 180, 248, 0.05);
                border: 1px solid rgba(138, 180, 248, 0.2);
                border-radius: 12px;
                padding: 16px;
            }
        """)
        attention_layout = QVBoxLayout(attention_frame)
        attention_layout.setSpacing(12)
        
        self.attention_label = QLabel("📊 Attention Score")
        self.attention_label.setStyleSheet("font-size: 14px; font-weight: 600; color: #9aa0a6; padding-bottom: 8px;")
        attention_layout.addWidget(self.attention_label)
        
        self.attention_progress = QProgressBar()
        self.attention_progress.setRange(0, 100)
        self.attention_progress.setValue(0)
        self.attention_progress.setFormat("  %p%  ")
        self.attention_progress.setStyleSheet("""
            QProgressBar {
                border: 2px solid rgba(255, 255, 255, 0.15);
                border-radius: 12px;
                text-align: center;
                font-weight: 700;
                font-size: 15px;
                height: 45px;
                background-color: rgba(0, 0, 0, 0.4);
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #34a853, stop:0.5 #66bb6a, stop:1 #34a853);
                border-radius: 10px;
            }
        """)
        attention_layout.addWidget(self.attention_progress)
        
        self.attention_level_label = QLabel("Level: Not Started")
        self.attention_level_label.setStyleSheet("font-size: 18px; font-weight: 700; color: #8ab4f8; padding-top: 10px;")
        self.attention_level_label.setAlignment(Qt.AlignCenter)
        attention_layout.addWidget(self.attention_level_label)
        
        metrics_layout.addWidget(attention_frame)
        
        # Detailed scores with better spacing - Grid layout to prevent overlap
        scores_frame = QFrame()
        scores_frame.setStyleSheet("""
            QFrame {
                background: rgba(138, 180, 248, 0.05);
                border: 1px solid rgba(138, 180, 248, 0.2);
                border-radius: 12px;
                padding: 16px;
            }
        """)
        scores_layout = QGridLayout(scores_frame)
        scores_layout.setSpacing(16)
        scores_layout.setContentsMargins(10, 10, 10, 10)
        
        # Gaze Score
        gaze_label = QLabel("👁 Gaze:")
        gaze_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #9aa0a6;")
        scores_layout.addWidget(gaze_label, 0, 0)
        self.gaze_score_label = QLabel("--")
        self.gaze_score_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #e8eaed;")
        self.gaze_score_label.setAlignment(Qt.AlignRight)
        scores_layout.addWidget(self.gaze_score_label, 0, 1)
        
        # Pose Score
        pose_label = QLabel("🎯 Head Pose:")
        pose_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #9aa0a6;")
        scores_layout.addWidget(pose_label, 1, 0)
        self.pose_score_label = QLabel("--")
        self.pose_score_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #e8eaed;")
        self.pose_score_label.setAlignment(Qt.AlignRight)
        scores_layout.addWidget(self.pose_score_label, 1, 1)
        
        # Behavioral Score
        behavior_label = QLabel("😊 Behavior:")
        behavior_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #9aa0a6;")
        scores_layout.addWidget(behavior_label, 2, 0)
        self.behavioral_score_label = QLabel("--")
        self.behavioral_score_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #e8eaed;")
        self.behavioral_score_label.setAlignment(Qt.AlignRight)
        scores_layout.addWidget(self.behavioral_score_label, 2, 1)
        
        metrics_layout.addWidget(scores_frame)
        
        # Status indicators with better spacing - Grid layout
        status_frame = QFrame()
        status_frame.setStyleSheet("""
            QFrame {
                background: rgba(138, 180, 248, 0.05);
                border: 1px solid rgba(138, 180, 248, 0.2);
                border-radius: 12px;
                padding: 16px;
            }
        """)
        status_layout = QGridLayout(status_frame)
        status_layout.setSpacing(16)
        status_layout.setContentsMargins(10, 10, 10, 10)
        
        # FPS
        fps_title = QLabel("⚡ FPS:")
        fps_title.setStyleSheet("font-size: 13px; font-weight: 600; color: #9aa0a6;")
        status_layout.addWidget(fps_title, 0, 0)
        self.fps_label = QLabel("--")
        self.fps_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #e8eaed;")
        self.fps_label.setAlignment(Qt.AlignRight)
        status_layout.addWidget(self.fps_label, 0, 1)
        
        # Face Status
        face_title = QLabel("👤 Face:")
        face_title.setStyleSheet("font-size: 13px; font-weight: 600; color: #9aa0a6;")
        status_layout.addWidget(face_title, 1, 0)
        self.face_status_label = QLabel("Not Detected")
        self.face_status_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #ea4335;")
        self.face_status_label.setAlignment(Qt.AlignRight)
        status_layout.addWidget(self.face_status_label, 1, 1)
        
        metrics_layout.addWidget(status_frame)
        
        layout.addWidget(metrics_group)
        
        # Settings with modern styling - better spacing
        settings_group = QGroupBox("⚙️ Settings")
        settings_layout = QGridLayout(settings_group)
        settings_layout.setSpacing(16)
        settings_layout.setContentsMargins(15, 25, 15, 15)
        
        camera_label = QLabel("📷 Camera:")
        camera_label.setStyleSheet("font-size: 12px; font-weight: 500; color: #e8eaed;")
        settings_layout.addWidget(camera_label, 0, 0)
        self.camera_combo = QComboBox()
        self.camera_combo.addItems(["Default Camera", "Camera 1", "Camera 2"])
        self.camera_combo.setStyleSheet("""
            QComboBox {
                background-color: rgba(255, 255, 255, 0.1);
                border: 1px solid rgba(138, 180, 248, 0.3);
                border-radius: 8px;
                padding: 8px;
                color: #e8eaed;
                min-height: 28px;
                font-size: 12px;
            }
            QComboBox:hover {
                background-color: rgba(255, 255, 255, 0.15);
                border-color: rgba(138, 180, 248, 0.5);
            }
            QComboBox::drop-down {
                border: none;
                width: 30px;
            }
            QComboBox::down-arrow {
                image: none;
                border-left: 5px solid transparent;
                border-right: 5px solid transparent;
                border-top: 6px solid #8ab4f8;
                margin-right: 8px;
            }
        """)
        settings_layout.addWidget(self.camera_combo, 0, 1)
        
        resolution_label = QLabel("📐 Resolution:")
        resolution_label.setStyleSheet("font-size: 12px; font-weight: 500; color: #e8eaed;")
        settings_layout.addWidget(resolution_label, 1, 0)
        self.resolution_combo = QComboBox()
        self.resolution_combo.addItems(["640x480", "1280x720", "1920x1080"])
        self.resolution_combo.setStyleSheet(self.camera_combo.styleSheet())
        settings_layout.addWidget(self.resolution_combo, 1, 1)
        
        self.privacy_checkbox = QCheckBox("🔒 Enable Privacy Mode")
        self.privacy_checkbox.setChecked(True)
        self.privacy_checkbox.setStyleSheet("""
            QCheckBox {
                color: #e8eaed;
                font-size: 12px;
                font-weight: 500;
                spacing: 10px;
            }
            QCheckBox::indicator {
                width: 20px;
                height: 20px;
                border: 2px solid rgba(138, 180, 248, 0.5);
                border-radius: 4px;
                background-color: rgba(255, 255, 255, 0.1);
            }
            QCheckBox::indicator:checked {
                background-color: #4285f4;
                border-color: #4285f4;
            }
            QCheckBox::indicator:hover {
                border-color: #8ab4f8;
            }
        """)
        settings_layout.addWidget(self.privacy_checkbox, 2, 0, 1, 2)
        
        layout.addWidget(settings_group)
        
        # Session info with better layout
        session_group = QGroupBox("Session Information")
        session_layout = QGridLayout(session_group)
        session_layout.setSpacing(16)
        session_layout.setContentsMargins(15, 25, 15, 15)
        
        duration_title = QLabel("⏱ Duration:")
        duration_title.setStyleSheet("font-size: 13px; font-weight: 600; color: #9aa0a6;")
        session_layout.addWidget(duration_title, 0, 0)
        self.session_time_label = QLabel("00:00:00")
        self.session_time_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #e8eaed;")
        self.session_time_label.setAlignment(Qt.AlignRight)
        session_layout.addWidget(self.session_time_label, 0, 1)
        
        frames_title = QLabel("📊 Frames:")
        frames_title.setStyleSheet("font-size: 13px; font-weight: 600; color: #9aa0a6;")
        session_layout.addWidget(frames_title, 1, 0)
        self.frame_count_label = QLabel("0")
        self.frame_count_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #e8eaed;")
        self.frame_count_label.setAlignment(Qt.AlignRight)
        session_layout.addWidget(self.frame_count_label, 1, 1)
        
        layout.addWidget(session_group)
        
        layout.addStretch()
        
        return panel
    
    def create_right_panel(self) -> QWidget:
        """Create the right panel with camera view."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setSpacing(15)
        
        # Camera widget with modern styling
        camera_group = QGroupBox("Live Camera Feed")
        camera_layout = QVBoxLayout(camera_group)
        camera_layout.setContentsMargins(10, 10, 10, 10)
        
        self.camera_widget = CameraWidget()
        camera_layout.addWidget(self.camera_widget)
        
        layout.addWidget(camera_group)
        
        # Modern status bar at bottom
        status_frame = QFrame()
        status_frame.setStyleSheet("""
            QFrame {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 rgba(138, 180, 248, 0.1), stop:1 rgba(138, 180, 248, 0.05));
                border: 1px solid rgba(138, 180, 248, 0.2);
                border-radius: 10px;
                padding: 12px 16px;
            }
        """)
        status_layout = QHBoxLayout(status_frame)
        status_layout.setSpacing(15)
        
        self.status_label = QLabel("● Ready")
        self.status_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #34a853;")
        status_layout.addWidget(self.status_label)
        
        status_layout.addStretch()
        
        self.time_label = QLabel(time.strftime("%H:%M:%S"))
        self.time_label.setStyleSheet("font-size: 13px; font-weight: 500; color: #9aa0a6;")
        status_layout.addWidget(self.time_label)
        
        layout.addWidget(status_frame)
        
        return panel
    
    def setup_connections(self):
        """Set up signal connections."""
        # Timer for UI updates
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self.update_ui)
        self.update_timer.start(100)  # Update every 100ms
        
        # Timer for session time
        self.session_timer = QTimer()
        self.session_timer.timeout.connect(self.update_session_time)
        self.session_start_time = None
    
    def start_monitoring(self):
        """Start the attentiveness monitoring."""
        try:
            if not self.permission_handler.check_camera_permission():
                QMessageBox.warning(self, "Camera Permission", 
                                  "Camera permission is required to start monitoring.")
                return
            
            # Get settings
            resolution = self.resolution_combo.currentText().split('x')
            width, height = int(resolution[0]), int(resolution[1])
            
            # Initialize processing thread
            self.processing_thread = ProcessingThread(
                camera_index=0,
                width=width,
                height=height,
                fps=30,
                backend="mediapipe"
            )
            
            if not self.processing_thread.initialize_components():
                QMessageBox.critical(self, "Initialization Error", 
                                   "Failed to initialize system components.")
                return
            
            # Connect signals
            self.processing_thread.frame_processed.connect(self.on_frame_processed)
            self.processing_thread.status_updated.connect(self.update_status)
            self.processing_thread.error_occurred.connect(self.handle_error)
            
            # Start processing
            self.processing_thread.start_processing()
            
            # Update UI
            self.start_button.setEnabled(False)
            self.stop_button.setEnabled(True)
            self.status_label.setText("● Monitoring Active")
            self.status_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #34a853;")
            
            # Start session timer
            self.session_start_time = time.time()
            self.session_timer.start(1000)
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to start monitoring: {str(e)}")
    
    def stop_monitoring(self):
        """Stop the attentiveness monitoring."""
        try:
            if self.processing_thread:
                self.processing_thread.stop_processing()
                self.processing_thread.cleanup()
                self.processing_thread = None
            
            # Update UI
            self.start_button.setEnabled(True)
            self.stop_button.setEnabled(False)
            self.status_label.setText("● Ready")
            self.status_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #34a853;")
            
            # Stop session timer
            self.session_timer.stop()
            self.session_start_time = None
            
            # Reset metrics
            self.attention_progress.setValue(0)
            self.attention_level_label.setText("Level: Not Started")
            self.face_status_label.setText("Not Detected")
            self.face_status_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #ea4335;")
            self.gaze_score_label.setText("--")
            self.gaze_score_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #e8eaed;")
            self.pose_score_label.setText("--")
            self.pose_score_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #e8eaed;")
            self.behavioral_score_label.setText("--")
            self.behavioral_score_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #e8eaed;")
            self.fps_label.setText("--")
            self.frame_count_label.setText("0")
            
            self.camera_widget.clear_display()
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to stop monitoring: {str(e)}")
    
    def take_screenshot(self):
        """Take a screenshot of the current frame."""
        try:
            if self.camera_widget.current_frame is not None:
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"screenshots/attentiveness_{timestamp}.jpg"
                os.makedirs("screenshots", exist_ok=True)
                cv2.imwrite(filename, self.camera_widget.current_frame)
                QMessageBox.information(self, "Screenshot", f"Screenshot saved:\n{filename}")
            else:
                QMessageBox.information(self, "Screenshot", "No frame available for screenshot.")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to take screenshot: {str(e)}")
    
    def update_status(self, status: Dict[str, Any]):
        """Update status indicators."""
        try:
            # Update attention score
            attention_score = status.get('attention_score', 0.0)
            self.current_attention_score = attention_score
            self.attention_progress.setValue(int(attention_score * 100))
            
            # Update attention level with enhanced colors
            attention_level = status.get('attention_level', 'Unknown')
            level_colors = {
                'High': '#34a853',      # Google Green
                'Medium': '#fbbc04',    # Google Yellow
                'Low': '#ea4335',       # Google Red
                'Very Low': '#ea4335'   # Google Red
            }
            color = level_colors.get(attention_level, '#8ab4f8')
            self.attention_level_label.setText(f"Level: {attention_level}")
            self.attention_level_label.setStyleSheet(f"font-size: 16px; font-weight: 700; color: {color}; padding-top: 8px;")
            
            # Update progress bar color based on attention level
            if attention_level == 'High':
                progress_color = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #34a853, stop:1 #66bb6a);"
            elif attention_level == 'Medium':
                progress_color = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #fbbc04, stop:1 #fdd663);"
            else:
                progress_color = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #ea4335, stop:1 #f28b82);"
            
            self.attention_progress.setStyleSheet(f"""
                QProgressBar {{
                    border: 2px solid rgba(255, 255, 255, 0.15);
                    border-radius: 12px;
                    text-align: center;
                    font-weight: 700;
                    font-size: 14px;
                    height: 40px;
                    background-color: rgba(0, 0, 0, 0.4);
                }}
                QProgressBar::chunk {{
                    background: {progress_color}
                    border-radius: 10px;
                }}
            """)
            
            # Update face status
            if status.get('face_detected', False):
                self.face_status_label.setText("Detected")
                self.face_status_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #34a853;")
            else:
                self.face_status_label.setText("Not Detected")
                self.face_status_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #ea4335;")
            
            # Update FPS
            fps = status.get('fps', 0.0)
            self.fps_label.setText(f"{fps:.1f}")
            
            # Update frame count
            frame_count = status.get('frame_count', 0)
            self.frame_count_label.setText(f"{frame_count}")
            
            # Update detailed scores from processing thread results
            # These will be updated when frame_processed signal is received
            
        except Exception as e:
            pass
    
    def update_ui(self):
        """Update UI elements."""
        # Update time
        self.time_label.setText(time.strftime("%H:%M:%S"))
    
    def update_session_time(self):
        """Update session duration."""
        if self.session_start_time:
            elapsed = time.time() - self.session_start_time
            hours = int(elapsed // 3600)
            minutes = int((elapsed % 3600) // 60)
            seconds = int(elapsed % 60)
            self.session_time_label.setText(f"Duration: {hours:02d}:{minutes:02d}:{seconds:02d}")
    
    def on_frame_processed(self, frame: np.ndarray, results: Dict[str, Any]):
        """Handle processed frame and update detailed scores."""
        # Update camera widget
        self.camera_widget.update_frame(frame, results)
        
        # Update detailed scores in UI
        scoring_result = results.get('scoring_result', {})
        if scoring_result:
            gaze_score = scoring_result.get('gaze_score', 0.0)
            pose_score = scoring_result.get('pose_score', 0.0)
            behavioral_score = scoring_result.get('behavioral_score', 0.0)
            
            # Update gaze score with color coding
            if gaze_score > 0.7:
                color = "#34a853"
            elif gaze_score > 0.4:
                color = "#fbbc04"
            else:
                color = "#ea4335"
            self.gaze_score_label.setText(f"{gaze_score:.1%}")
            self.gaze_score_label.setStyleSheet(f"font-size: 13px; font-weight: 600; color: {color};")
            
            # Update pose score with color coding
            if pose_score > 0.7:
                color = "#34a853"
            elif pose_score > 0.4:
                color = "#fbbc04"
            else:
                color = "#ea4335"
            self.pose_score_label.setText(f"{pose_score:.1%}")
            self.pose_score_label.setStyleSheet(f"font-size: 13px; font-weight: 600; color: {color};")
            
            # Update behavioral score with color coding
            if behavioral_score > 0.7:
                color = "#34a853"
            elif behavioral_score > 0.4:
                color = "#fbbc04"
            else:
                color = "#ea4335"
            self.behavioral_score_label.setText(f"{behavioral_score:.1%}")
            self.behavioral_score_label.setStyleSheet(f"font-size: 13px; font-weight: 600; color: {color};")
    
    def handle_error(self, error_message: str):
        """Handle processing errors."""
        self.status_label.setText(f"● Error: {error_message[:30]}")
        self.status_label.setStyleSheet("font-size: 12px; font-weight: bold; color: #ea4335;")
    
    def closeEvent(self, event):
        """Handle application close event."""
        try:
            if self.processing_thread:
                self.stop_monitoring()
            event.accept()
        except:
            event.accept()


def run_gui():
    """Run the GUI application."""
    try:
        app = QApplication(sys.argv)
        
        # Set application properties
        app.setApplicationName("AI Attentiveness Detection System")
        app.setApplicationVersion("2.0.0")
        
        # Create and show main window
        window = MainWindow()
        window.show()
        
        # Run application
        sys.exit(app.exec())
        
    except Exception as e:
        print(f"Error running GUI: {e}")
        return 1


if __name__ == "__main__":
    run_gui()
```

## `src/gui/permission_handler.py`

```python
"""
Permission handler for managing camera access and privacy permissions.
"""

import os
import sys
import platform
from typing import Optional, Dict, Any
from PySide6.QtWidgets import QMessageBox, QApplication
from PySide6.QtCore import QObject, Signal

from ..utils.logger import logger


class PermissionHandler(QObject):
    """Handler for camera and privacy permissions."""
    
    permission_granted = Signal()
    permission_denied = Signal(str)
    
    def __init__(self):
        super().__init__()
        self.camera_permission_granted = False
        self.privacy_permission_granted = False
        
        logger.info("Permission handler initialized")
    
    def check_camera_permission(self) -> bool:
        """Check if camera permission is granted."""
        try:
            # Check if camera is accessible
            import cv2
            
            # Try to open camera (match GUI/CLI: DirectShow on Windows)
            if platform.system() == "Windows":
                try:
                    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                except Exception:
                    cap = cv2.VideoCapture(0)
            else:
                cap = cv2.VideoCapture(0)
            if cap.isOpened():
                cap.release()
                self.camera_permission_granted = True
                return True
            else:
                self.camera_permission_granted = False
                return False
                
        except Exception as e:
            logger.log_error_with_context(e, "camera_permission_check")
            self.camera_permission_granted = False
            return False
    
    def request_camera_permission(self, parent_widget=None) -> bool:
        """Request camera permission from user."""
        try:
            # Show permission request dialog
            msg_box = QMessageBox(parent_widget)
            msg_box.setWindowTitle("Camera Permission Required")
            msg_box.setText("This application needs access to your camera to monitor attentiveness.")
            msg_box.setInformativeText("Do you want to grant camera access?")
            msg_box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
            msg_box.setDefaultButton(QMessageBox.Yes)
            
            # Set icon
            msg_box.setIcon(QMessageBox.Question)
            
            # Show dialog
            result = msg_box.exec()
            
            if result == QMessageBox.Yes:
                # Test camera access
                if self.check_camera_permission():
                    self.camera_permission_granted = True
                    self.permission_granted.emit()
                    logger.info("Camera permission granted")
                    return True
                else:
                    self.camera_permission_granted = False
                    self.permission_denied.emit("Camera access failed")
                    logger.warning("Camera permission denied - camera not accessible")
                    return False
            else:
                self.camera_permission_granted = False
                self.permission_denied.emit("User denied camera permission")
                logger.warning("Camera permission denied by user")
                return False
                
        except Exception as e:
            logger.log_error_with_context(e, "camera_permission_request")
            return False
    
    def check_privacy_permission(self) -> bool:
        """Check if privacy permissions are properly configured."""
        try:
            # Check if privacy settings are enabled
            from ..utils.config import config
            
            # Check anonymization setting
            if not config.privacy.anonymize_data:
                logger.warning("Data anonymization is disabled")
                return False
            
            # Check data retention setting
            if config.privacy.data_retention_days <= 0:
                logger.warning("Data retention is disabled")
                return False
            
            self.privacy_permission_granted = True
            return True
            
        except Exception as e:
            logger.log_error_with_context(e, "privacy_permission_check")
            return False
    
    def request_privacy_permission(self, parent_widget=None) -> bool:
        """Request privacy permission from user."""
        try:
            # Show privacy policy dialog
            msg_box = QMessageBox(parent_widget)
            msg_box.setWindowTitle("Privacy Policy")
            msg_box.setText("This application collects anonymized data for attentiveness analysis.")
            msg_box.setInformativeText("""
Privacy Features:
• All data is anonymized and contains no personal information
• Data is automatically deleted after 7 days
• No facial images are stored permanently
• You can disable data collection at any time

Do you accept the privacy policy?
            """)
            msg_box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
            msg_box.setDefaultButton(QMessageBox.Yes)
            
            # Set icon
            msg_box.setIcon(QMessageBox.Information)
            
            # Show dialog
            result = msg_box.exec()
            
            if result == QMessageBox.Yes:
                self.privacy_permission_granted = True
                self.permission_granted.emit()
                logger.info("Privacy permission granted")
                return True
            else:
                self.privacy_permission_granted = False
                self.permission_denied.emit("User denied privacy permission")
                logger.warning("Privacy permission denied by user")
                return False
                
        except Exception as e:
            logger.log_error_with_context(e, "privacy_permission_request")
            return False
    
    def check_system_permissions(self) -> Dict[str, bool]:
        """Check all system permissions."""
        try:
            permissions = {
                'camera': self.check_camera_permission(),
                'privacy': self.check_privacy_permission(),
                'storage': self._check_storage_permission(),
                'network': self._check_network_permission()
            }
            
            logger.info(f"System permissions: {permissions}")
            return permissions
            
        except Exception as e:
            logger.log_error_with_context(e, "system_permissions_check")
            return {
                'camera': False,
                'privacy': False,
                'storage': False,
                'network': False
            }
    
    def _check_storage_permission(self) -> bool:
        """Check if storage permission is available."""
        try:
            # Check if we can write to data directory
            data_dir = "data"
            test_file = os.path.join(data_dir, "test_permission.txt")
            
            # Create data directory if it doesn't exist
            os.makedirs(data_dir, exist_ok=True)
            
            # Try to write test file
            with open(test_file, 'w') as f:
                f.write("test")
            
            # Clean up test file
            if os.path.exists(test_file):
                os.remove(test_file)
            
            return True
            
        except Exception as e:
            logger.log_error_with_context(e, "storage_permission_check")
            return False
    
    def _check_network_permission(self) -> bool:
        """Check if network permission is available (for future features)."""
        try:
            # For now, assume network is available
            # This could be expanded for cloud features
            return True
            
        except Exception as e:
            logger.log_error_with_context(e, "network_permission_check")
            return False
    
    def request_all_permissions(self, parent_widget=None) -> Dict[str, bool]:
        """Request all necessary permissions."""
        try:
            permissions = {}
            
            # Request camera permission
            permissions['camera'] = self.request_camera_permission(parent_widget)
            
            # Request privacy permission
            permissions['privacy'] = self.request_privacy_permission(parent_widget)
            
            # Check other permissions
            permissions['storage'] = self._check_storage_permission()
            permissions['network'] = self._check_network_permission()
            
            logger.info(f"All permissions requested: {permissions}")
            return permissions
            
        except Exception as e:
            logger.log_error_with_context(e, "all_permissions_request")
            return {
                'camera': False,
                'privacy': False,
                'storage': False,
                'network': False
            }
    
    def get_permission_status(self) -> Dict[str, Any]:
        """Get current permission status."""
        try:
            return {
                'camera_granted': self.camera_permission_granted,
                'privacy_granted': self.privacy_permission_granted,
                'system_permissions': self.check_system_permissions(),
                'platform': platform.system(),
                'python_version': sys.version
            }
            
        except Exception as e:
            logger.log_error_with_context(e, "permission_status")
            return {
                'camera_granted': False,
                'privacy_granted': False,
                'system_permissions': {},
                'platform': 'Unknown',
                'python_version': 'Unknown'
            }
    
    def show_permission_help(self, parent_widget=None):
        """Show help dialog for permission issues."""
        try:
            msg_box = QMessageBox(parent_widget)
            msg_box.setWindowTitle("Permission Help")
            msg_box.setText("Having trouble with permissions?")
            msg_box.setInformativeText("""
Camera Permission Issues:
• Ensure your camera is not being used by another application
• Check your system's camera privacy settings
• Try restarting the application

Privacy Settings:
• Data anonymization can be disabled in settings
• All data is stored locally by default
• No data is transmitted without explicit consent

For more help, check the application documentation.
            """)
            msg_box.setStandardButtons(QMessageBox.Ok)
            msg_box.setIcon(QMessageBox.Information)
            
            msg_box.exec()
            
        except Exception as e:
            logger.log_error_with_context(e, "permission_help_display")
    
    def reset_permissions(self):
        """Reset all permission states."""
        try:
            self.camera_permission_granted = False
            self.privacy_permission_granted = False
            logger.info("Permissions reset")
            
        except Exception as e:
            logger.log_error_with_context(e, "permission_reset")


def check_platform_permissions() -> Dict[str, bool]:
    """Check platform-specific permissions."""
    try:
        platform_name = platform.system().lower()
        
        if platform_name == "windows":
            return _check_windows_permissions()
        elif platform_name == "darwin":  # macOS
            return _check_macos_permissions()
        elif platform_name == "linux":
            return _check_linux_permissions()
        else:
            logger.warning(f"Unknown platform: {platform_name}")
            return {
                'camera': True,  # Assume available
                'privacy': True,
                'storage': True,
                'network': True
            }
            
    except Exception as e:
        logger.log_error_with_context(e, "platform_permissions_check")
        return {
            'camera': False,
            'privacy': False,
            'storage': False,
            'network': False
        }


def _check_windows_permissions() -> Dict[str, bool]:
    """Check Windows-specific permissions."""
    try:
        # Windows typically doesn't require explicit camera permissions
        # but we should check if camera is accessible
        import cv2
        if platform.system() == "Windows":
            try:
                cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            except Exception:
                cap = cv2.VideoCapture(0)
        else:
            cap = cv2.VideoCapture(0)
        camera_available = cap.isOpened()
        cap.release()
        
        return {
            'camera': camera_available,
            'privacy': True,  # Assume privacy settings are configurable
            'storage': True,  # Assume storage is available
            'network': True   # Assume network is available
        }
        
    except Exception as e:
        logger.log_error_with_context(e, "windows_permissions_check")
        return {
            'camera': False,
            'privacy': False,
            'storage': False,
            'network': False
        }


def _check_macos_permissions() -> Dict[str, bool]:
    """Check macOS-specific permissions."""
    try:
        # macOS requires explicit camera permissions
        # This is a simplified check - in practice, you'd need to check system settings
        import cv2
        cap = cv2.VideoCapture(0)
        camera_available = cap.isOpened()
        cap.release()
        
        return {
            'camera': camera_available,
            'privacy': True,
            'storage': True,
            'network': True
        }
        
    except Exception as e:
        logger.log_error_with_context(e, "macos_permissions_check")
        return {
            'camera': False,
            'privacy': False,
            'storage': False,
            'network': False
        }


def _check_linux_permissions() -> Dict[str, bool]:
    """Check Linux-specific permissions."""
    try:
        # Linux typically doesn't require explicit camera permissions
        # but we should check if camera is accessible
        import cv2
        cap = cv2.VideoCapture(0)
        camera_available = cap.isOpened()
        cap.release()
        
        return {
            'camera': camera_available,
            'privacy': True,
            'storage': True,
            'network': True
        }
        
    except Exception as e:
        logger.log_error_with_context(e, "linux_permissions_check")
        return {
            'camera': False,
            'privacy': False,
            'storage': False,
            'network': False
        } 
```

## `src/utils/__init__.py`

```python
"""
Utility modules for the attentiveness detection system.
""" 
```

## `src/utils/config.py`

```python
"""
Configuration management for the attentiveness detection system.
"""

import os
from dataclasses import dataclass
from typing import Dict, Any, Optional
import json


@dataclass
class CameraConfig:
    """Camera configuration settings."""
    device_id: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    buffer_size: int = 1


@dataclass
class GPUConfig:
    """GPU acceleration configuration."""
    use_gpu: bool = True
    cuda_device: int = 0
    enable_nvdec: bool = True
    memory_fraction: float = 0.8


@dataclass
class ModelConfig:
    """Model configuration settings."""
    face_detection_backend: str = "mediapipe"  # mediapipe, deepface, opencv
    gaze_estimation_model: str = "openface"    # openface, dlib
    pose_estimation_model: str = "dlib"        # dlib, openface
    confidence_threshold: float = 0.7
    max_faces: int = 1


@dataclass
class PrivacyConfig:
    """Privacy and data protection settings."""
    anonymize_data: bool = True
    store_raw_video: bool = False
    store_facial_data: bool = False
    data_retention_days: int = 7
    enable_logging: bool = True
    log_level: str = "INFO"


@dataclass
class PerformanceConfig:
    """Performance optimization settings."""
    enable_motion_estimation: bool = True
    enable_model_compression: bool = True
    quantization_bits: int = 8
    enable_pruning: bool = True
    target_fps: int = 30
    max_latency_ms: int = 100


@dataclass
class AttentivenessConfig:
    """Attentiveness scoring configuration."""
    gaze_weight: float = 0.4
    pose_weight: float = 0.3
    blink_weight: float = 0.2
    yawn_weight: float = 0.1
    attention_threshold: float = 0.6
    smoothing_window: int = 10
    update_interval_ms: int = 100


class Config:
    """Main configuration class for the attentiveness detection system."""
    
    def __init__(self, config_file: Optional[str] = None):
        """Initialize configuration with optional config file."""
        self.camera = CameraConfig()
        self.gpu = GPUConfig()
        self.model = ModelConfig()
        self.privacy = PrivacyConfig()
        self.performance = PerformanceConfig()
        self.attentiveness = AttentivenessConfig()
        
        if config_file and os.path.exists(config_file):
            self.load_from_file(config_file)
    
    def load_from_file(self, config_file: str) -> None:
        """Load configuration from JSON file."""
        try:
            with open(config_file, 'r') as f:
                config_data = json.load(f)
            
            # Update each config section
            for section_name, section_data in config_data.items():
                if hasattr(self, section_name):
                    section = getattr(self, section_name)
                    for key, value in section_data.items():
                        if hasattr(section, key):
                            setattr(section, key, value)
        except Exception as e:
            print(f"Warning: Could not load config file {config_file}: {e}")
    
    def save_to_file(self, config_file: str) -> None:
        """Save current configuration to JSON file."""
        config_data = {}
        
        # Convert each config section to dictionary
        for section_name in ['camera', 'gpu', 'model', 'privacy', 'performance', 'attentiveness']:
            section = getattr(self, section_name)
            config_data[section_name] = {
                key: getattr(section, key) 
                for key in section.__dataclass_fields__.keys()
            }
        
        try:
            with open(config_file, 'w') as f:
                json.dump(config_data, f, indent=2)
        except Exception as e:
            print(f"Warning: Could not save config file {config_file}: {e}")
    
    def get_gpu_info(self) -> Dict[str, Any]:
        """Get GPU information and capabilities."""
        import torch
        
        gpu_info = {
            'available': torch.cuda.is_available(),
            'device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
            'current_device': torch.cuda.current_device() if torch.cuda.is_available() else None,
            'device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'memory_allocated': torch.cuda.memory_allocated(0) if torch.cuda.is_available() else 0,
            'memory_reserved': torch.cuda.memory_reserved(0) if torch.cuda.is_available() else 0,
        }
        
        return gpu_info
    
    def validate_config(self) -> bool:
        """Validate configuration settings."""
        errors = []
        
        # Validate camera settings
        if self.camera.width <= 0 or self.camera.height <= 0:
            errors.append("Camera dimensions must be positive")
        
        if self.camera.fps <= 0:
            errors.append("Camera FPS must be positive")
        
        # Validate model settings
        if self.model.confidence_threshold < 0 or self.model.confidence_threshold > 1:
            errors.append("Confidence threshold must be between 0 and 1")
        
        # Validate attentiveness weights
        total_weight = (self.attentiveness.gaze_weight + 
                       self.attentiveness.pose_weight + 
                       self.attentiveness.blink_weight + 
                       self.attentiveness.yawn_weight)
        
        if abs(total_weight - 1.0) > 0.01:
            errors.append("Attentiveness weights must sum to 1.0")
        
        # Validate performance settings
        if self.performance.target_fps <= 0:
            errors.append("Target FPS must be positive")
        
        if self.performance.max_latency_ms <= 0:
            errors.append("Max latency must be positive")
        
        if errors:
            print("Configuration validation errors:")
            for error in errors:
                print(f"  - {error}")
            return False
        
        return True
    
    def get_optimal_settings(self) -> Dict[str, Any]:
        """Get optimal settings based on system capabilities."""
        gpu_info = self.get_gpu_info()
        
        # Adjust settings based on GPU availability
        if not gpu_info['available']:
            self.gpu.use_gpu = False
            self.gpu.enable_nvdec = False
            self.performance.enable_model_compression = True
            self.model.face_detection_backend = "opencv"  # Fallback to CPU-optimized backend
        
        # Adjust camera settings for performance
        if self.performance.target_fps > 30:
            self.camera.fps = 30  # Cap at 30 FPS for stability
        
        # Adjust model settings for performance
        if not self.gpu.use_gpu:
            self.model.confidence_threshold = 0.8  # Higher threshold for CPU processing
        
        return {
            'gpu_available': gpu_info['available'],
            'recommended_backend': self.model.face_detection_backend,
            'recommended_fps': self.camera.fps,
            'performance_mode': 'GPU' if self.gpu.use_gpu else 'CPU'
        }


# Global configuration instance
config = Config()

# Default configuration file path
DEFAULT_CONFIG_FILE = "data/configs/default_config.json"

# Create default config directory if it doesn't exist
os.makedirs("data/configs", exist_ok=True)

# Load default configuration if available
if os.path.exists(DEFAULT_CONFIG_FILE):
    config.load_from_file(DEFAULT_CONFIG_FILE)
else:
    # Save default configuration
    config.save_to_file(DEFAULT_CONFIG_FILE) 
```

## `src/utils/logger.py`

```python
"""
Logging utilities for the attentiveness detection system.
"""

import logging
import os
import sys
from datetime import datetime
from typing import Optional
from pathlib import Path

from .config import config


class AttentivenessLogger:
    """Custom logger for the attentiveness detection system."""
    
    def __init__(self, name: str = "attentiveness_detection", log_file: Optional[str] = None):
        """Initialize the logger."""
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.DEBUG)
        
        # Prevent duplicate handlers
        if self.logger.handlers:
            return
        
        # Create formatters
        detailed_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
        )
        simple_formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s'
        )
        
        # Console handler - suppress warnings
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.ERROR)  # Only show errors, suppress warnings
        console_handler.setFormatter(simple_formatter)
        self.logger.addHandler(console_handler)
        
        # File handler (if logging is enabled)
        if config.privacy.enable_logging:
            if log_file is None:
                # Create logs directory
                logs_dir = Path("logs")
                logs_dir.mkdir(exist_ok=True)
                
                # Create log file with timestamp
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                log_file = logs_dir / f"attentiveness_detection_{timestamp}.log"
            
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(detailed_formatter)
            self.logger.addHandler(file_handler)
    
    def debug(self, message: str) -> None:
        """Log debug message."""
        self.logger.debug(message)
    
    def info(self, message: str) -> None:
        """Log info message."""
        self.logger.info(message)
    
    def warning(self, message: str) -> None:
        """Log warning message."""
        self.logger.warning(message)
    
    def error(self, message: str) -> None:
        """Log error message."""
        self.logger.error(message)
    
    def critical(self, message: str) -> None:
        """Log critical message."""
        self.logger.critical(message)
    
    def log_performance(self, fps: float, latency: float, gpu_usage: Optional[float] = None) -> None:
        """Log performance metrics."""
        message = f"Performance - FPS: {fps:.2f}, Latency: {latency:.2f}ms"
        if gpu_usage is not None:
            message += f", GPU Usage: {gpu_usage:.1f}%"
        self.info(message)
    
    def log_attentiveness_score(self, score: float, gaze_score: float, pose_score: float, 
                               blink_score: float, yawn_score: float) -> None:
        """Log attentiveness scoring details."""
        self.debug(f"Attentiveness Score: {score:.3f} (Gaze: {gaze_score:.3f}, "
                  f"Pose: {pose_score:.3f}, Blink: {blink_score:.3f}, Yawn: {yawn_score:.3f})")
    
    def log_face_detection(self, num_faces: int, confidence: float, processing_time: float) -> None:
        """Log face detection results."""
        self.debug(f"Face Detection - Faces: {num_faces}, Confidence: {confidence:.3f}, "
                  f"Time: {processing_time:.2f}ms")
    
    def log_gaze_estimation(self, gaze_direction: tuple, confidence: float, processing_time: float) -> None:
        """Log gaze estimation results."""
        self.debug(f"Gaze Estimation - Direction: {gaze_direction}, Confidence: {confidence:.3f}, "
                  f"Time: {processing_time:.2f}ms")
    
    def log_pose_estimation(self, pitch: float, yaw: float, roll: float, processing_time: float) -> None:
        """Log pose estimation results."""
        self.debug(f"Pose Estimation - Pitch: {pitch:.2f}°, Yaw: {yaw:.2f}°, Roll: {roll:.2f}°, "
                  f"Time: {processing_time:.2f}ms")
    
    def log_behavioral_cues(self, blink_detected: bool, yawn_detected: bool, 
                           blink_rate: float, yawn_rate: float) -> None:
        """Log behavioral cues detection."""
        self.debug(f"Behavioral Cues - Blink: {blink_detected}, Yawn: {yawn_detected}, "
                  f"Blink Rate: {blink_rate:.2f}/min, Yawn Rate: {yawn_rate:.2f}/min")
    
    def log_privacy_event(self, event_type: str, data_type: str, anonymized: bool) -> None:
        """Log privacy-related events."""
        self.info(f"Privacy Event - Type: {event_type}, Data: {data_type}, Anonymized: {anonymized}")
    
    def log_error_with_context(self, error: Exception, context: str) -> None:
        """Log error with additional context."""
        self.error(f"Error in {context}: {str(error)}")
        if hasattr(error, '__traceback__'):
            import traceback
            self.debug(f"Traceback: {traceback.format_exc()}")
    
    def log_system_info(self) -> None:
        """Log system information."""
        import torch
        import cv2
        
        self.info("=== System Information ===")
        self.info(f"Python Version: {sys.version}")
        self.info(f"OpenCV Version: {cv2.__version__}")
        self.info(f"PyTorch Version: {torch.__version__}")
        self.info(f"CUDA Available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            self.info(f"CUDA Device Count: {torch.cuda.device_count()}")
            self.info(f"CUDA Device Name: {torch.cuda.get_device_name(0)}")
        
        # Log configuration
        self.info("=== Configuration ===")
        self.info(f"Camera: {config.camera.width}x{config.camera.height} @ {config.camera.fps}fps")
        self.info(f"GPU Enabled: {config.gpu.use_gpu}")
        self.info(f"Face Detection Backend: {config.model.face_detection_backend}")
        self.info(f"Privacy Mode: {'Enabled' if config.privacy.anonymize_data else 'Disabled'}")


# Global logger instance
logger = AttentivenessLogger()


def get_logger(name: str = "attentiveness_detection") -> AttentivenessLogger:
    """Get a logger instance."""
    return AttentivenessLogger(name)


def log_function_call(func):
    """Decorator to log function calls."""
    def wrapper(*args, **kwargs):
        logger.debug(f"Calling {func.__name__}")
        try:
            result = func(*args, **kwargs)
            logger.debug(f"Completed {func.__name__}")
            return result
        except Exception as e:
            logger.log_error_with_context(e, func.__name__)
            raise
    return wrapper


def log_performance_metrics(func):
    """Decorator to log performance metrics."""
    import time
    
    def wrapper(*args, **kwargs):
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            end_time = time.time()
            processing_time = (end_time - start_time) * 1000  # Convert to milliseconds
            logger.debug(f"{func.__name__} took {processing_time:.2f}ms")
            return result
        except Exception as e:
            logger.log_error_with_context(e, func.__name__)
            raise
    return wrapper 
```

## `src/utils/mediapipe_solutions.py`

```python
"""
Resolve MediaPipe `solutions` (face_detection, face_mesh, etc.) across versions.

mediapipe 0.10.22–0.10.30: still had mp.solutions.
mediapipe 0.10.31+: legacy `mediapipe.solutions` was removed; use pin: mediapipe<=0.10.21
  or migrate to mediapipe.tasks (larger change).

This module tries `from mediapipe import solutions` then falls back to `mp.solutions`.
"""
from __future__ import annotations

from typing import Any, Optional

mp = None  # type: ignore
mp_solutions: Optional[Any] = None

try:
    import mediapipe as mp  # type: ignore
except Exception:
    mp = None

if mp is not None:
    try:
        from mediapipe import solutions as mp_solutions  # type: ignore
    except Exception:
        mp_solutions = getattr(mp, "solutions", None)

SOLUTIONS_AVAILABLE = mp_solutions is not None
```

## `src/utils/privacy.py`

```python
"""
Privacy utilities for data anonymization and PII protection.
"""

import cv2
import numpy as np
from typing import Dict, Any, Optional, Tuple
import hashlib
import json
from datetime import datetime, timedelta
import os
from pathlib import Path

from .config import config
from .logger import logger


class PrivacyManager:
    """Manages data privacy and anonymization for the attentiveness detection system."""
    
    def __init__(self):
        """Initialize the privacy manager."""
        self.anonymization_enabled = config.privacy.anonymize_data
        self.data_retention_days = config.privacy.data_retention_days
        self.stored_data = {}
        self.data_hashes = {}
        
        # Create data directory if it doesn't exist
        self.data_dir = Path("data/anonymized")
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def anonymize_frame(self, frame: np.ndarray) -> np.ndarray:
        """Anonymize a video frame by blurring faces and removing identifiable features."""
        if not self.anonymization_enabled:
            return frame
        
        try:
            # Create a copy to avoid modifying the original
            anonymized_frame = frame.copy()
            
            # Detect faces for anonymization
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            gray = cv2.cvtColor(anonymized_frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            # Blur detected faces
            for (x, y, w, h) in faces:
                # Extract face region
                face_region = anonymized_frame[y:y+h, x:x+w]
                
                # Apply strong blur to face region
                blurred_face = cv2.GaussianBlur(face_region, (99, 99), 30)
                
                # Replace face region with blurred version
                anonymized_frame[y:y+h, x:x+w] = blurred_face
            
            logger.debug(f"Anonymized frame with {len(faces)} faces detected")
            return anonymized_frame
            
        except Exception as e:
            logger.log_error_with_context(e, "frame_anonymization")
            return frame
    
    def anonymize_facial_data(self, facial_data: Dict[str, Any]) -> Dict[str, Any]:
        """Anonymize facial landmark and feature data."""
        if not self.anonymization_enabled:
            return facial_data
        
        try:
            anonymized_data = {}
            
            for key, value in facial_data.items():
                if key in ['landmarks', 'face_bbox', 'eye_centers']:
                    # Hash the coordinates to remove direct PII
                    if isinstance(value, (list, tuple)):
                        anonymized_data[key] = [self._hash_coordinate(coord) for coord in value]
                    else:
                        anonymized_data[key] = self._hash_coordinate(value)
                elif key in ['gaze_direction', 'head_pose']:
                    # Normalize angles to remove absolute position information
                    if isinstance(value, (list, tuple)):
                        anonymized_data[key] = [self._normalize_angle(angle) for angle in value]
                    else:
                        anonymized_data[key] = self._normalize_angle(value)
                else:
                    # Keep non-PII data as is
                    anonymized_data[key] = value
            
            logger.debug("Anonymized facial data")
            return anonymized_data
            
        except Exception as e:
            logger.log_error_with_context(e, "facial_data_anonymization")
            return facial_data
    
    def _hash_coordinate(self, coord: Tuple[float, float]) -> str:
        """Hash coordinate data to remove direct PII."""
        coord_str = f"{coord[0]:.2f},{coord[1]:.2f}"
        return hashlib.sha256(coord_str.encode()).hexdigest()[:8]
    
    def _normalize_angle(self, angle: float) -> float:
        """Normalize angle to remove absolute position information."""
        # Normalize to 0-360 range and discretize
        normalized = (angle % 360) // 10 * 10  # Discretize to 10-degree bins
        return normalized
    
    def store_anonymized_data(self, data: Dict[str, Any], data_type: str) -> str:
        """Store anonymized data with privacy protection."""
        if not config.privacy.store_facial_data:
            return ""
        
        try:
            # Create timestamp for data identification
            timestamp = datetime.now().isoformat()
            
            # Generate unique identifier
            data_id = hashlib.sha256(f"{timestamp}{data_type}".encode()).hexdigest()[:16]
            
            # Store data with metadata
            stored_data = {
                'id': data_id,
                'type': data_type,
                'timestamp': timestamp,
                'data': data,
                'anonymized': True
            }
            
            # Save to file
            filename = f"{data_id}_{data_type}.json"
            filepath = self.data_dir / filename
            
            with open(filepath, 'w') as f:
                json.dump(stored_data, f, indent=2)
            
            # Store reference for cleanup
            self.stored_data[data_id] = {
                'filepath': filepath,
                'timestamp': datetime.now(),
                'type': data_type
            }
            
            logger.log_privacy_event("store", data_type, True)
            return data_id
            
        except Exception as e:
            logger.log_error_with_context(e, "data_storage")
            return ""
    
    def cleanup_old_data(self) -> int:
        """Remove data older than retention period."""
        if not config.privacy.store_facial_data:
            return 0
        
        try:
            cutoff_date = datetime.now() - timedelta(days=self.data_retention_days)
            removed_count = 0
            
            for data_id, data_info in list(self.stored_data.items()):
                if data_info['timestamp'] < cutoff_date:
                    try:
                        # Remove file
                        if data_info['filepath'].exists():
                            data_info['filepath'].unlink()
                        
                        # Remove from tracking
                        del self.stored_data[data_id]
                        removed_count += 1
                        
                        logger.debug(f"Removed old data: {data_id}")
                        
                    except Exception as e:
                        logger.log_error_with_context(e, f"cleanup_data_{data_id}")
            
            logger.info(f"Cleaned up {removed_count} old data files")
            return removed_count
            
        except Exception as e:
            logger.log_error_with_context(e, "data_cleanup")
            return 0
    
    def get_privacy_summary(self) -> Dict[str, Any]:
        """Get privacy protection summary."""
        return {
            'anonymization_enabled': self.anonymization_enabled,
            'data_retention_days': self.data_retention_days,
            'stored_data_count': len(self.stored_data),
            'data_directory': str(self.data_dir),
            'privacy_compliance': self._check_privacy_compliance()
        }
    
    def _check_privacy_compliance(self) -> Dict[str, bool]:
        """Check privacy compliance status."""
        return {
            'data_anonymization': self.anonymization_enabled,
            'no_raw_video_storage': not config.privacy.store_raw_video,
            'limited_data_retention': self.data_retention_days <= 30,
            'logging_privacy_respect': config.privacy.enable_logging
        }
    
    def create_privacy_report(self) -> str:
        """Create a privacy compliance report."""
        summary = self.get_privacy_summary()
        compliance = summary['privacy_compliance']
        
        report = f"""
Privacy Protection Report
========================

Configuration:
- Data Anonymization: {'Enabled' if summary['anonymization_enabled'] else 'Disabled'}
- Data Retention: {summary['data_retention_days']} days
- Stored Data Files: {summary['stored_data_count']}
- Data Directory: {summary['data_directory']}

Compliance Status:
- Data Anonymization: {'✓' if compliance['data_anonymization'] else '✗'}
- No Raw Video Storage: {'✓' if compliance['no_raw_video_storage'] else '✗'}
- Limited Data Retention: {'✓' if compliance['limited_data_retention'] else '✗'}
- Privacy-Respectful Logging: {'✓' if compliance['logging_privacy_respect'] else '✗'}

Overall Compliance: {'✓' if all(compliance.values()) else '✗'}
        """
        
        return report


class DataAnonymizer:
    """Utility class for data anonymization operations."""
    
    @staticmethod
    def blur_sensitive_regions(image: np.ndarray, regions: list) -> np.ndarray:
        """Blur sensitive regions in an image."""
        anonymized_image = image.copy()
        
        for region in regions:
            x, y, w, h = region
            # Apply strong blur to sensitive region
            region_blurred = cv2.GaussianBlur(anonymized_image[y:y+h, x:x+w], (99, 99), 30)
            anonymized_image[y:y+h, x:x+w] = region_blurred
        
        return anonymized_image
    
    @staticmethod
    def remove_metadata(data: Dict[str, Any]) -> Dict[str, Any]:
        """Remove metadata that could contain PII."""
        sensitive_keys = ['timestamp', 'user_id', 'session_id', 'device_id', 'location']
        
        cleaned_data = {}
        for key, value in data.items():
            if key not in sensitive_keys:
                cleaned_data[key] = value
        
        return cleaned_data
    
    @staticmethod
    def quantize_coordinates(coordinates: list, precision: int = 2) -> list:
        """Quantize coordinate data to reduce precision and privacy risk."""
        return [[round(coord[0], precision), round(coord[1], precision)] for coord in coordinates]


# Global privacy manager instance
privacy_manager = PrivacyManager()


def anonymize_video_frame(frame: np.ndarray) -> np.ndarray:
    """Anonymize a video frame."""
    return privacy_manager.anonymize_frame(frame)


def anonymize_facial_features(facial_data: Dict[str, Any]) -> Dict[str, Any]:
    """Anonymize facial feature data."""
    return privacy_manager.anonymize_facial_data(facial_data)


def store_anonymized_data(data: Dict[str, Any], data_type: str) -> str:
    """Store anonymized data."""
    return privacy_manager.store_anonymized_data(data, data_type)


def cleanup_old_data() -> int:
    """Clean up old data files."""
    return privacy_manager.cleanup_old_data()


def get_privacy_summary() -> Dict[str, Any]:
    """Get privacy protection summary."""
    return privacy_manager.get_privacy_summary() 
```

