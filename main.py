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