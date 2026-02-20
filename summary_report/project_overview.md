# Real-Time Attentiveness Tracker: Project Overview

The **Real-Time Attentiveness Tracker** is a professional-grade, high-performance desktop application designed to continuously monitor and quantify a user's focus and engagement. By seamlessly analyzing non-verbal cues in real-time, the application provides an accurate assessment of attentiveness, making it an ideal solution for online education, professional training, and remote work monitoring.

## 🌟 Core Value Proposition
This application moves beyond simple camera monitoring by employing a sophisticated, multi-modal AI approach. It fuses different streams of visual information—head pose, eye gaze, and micro-behavioral cues—into a singular, unified "Attention Score." The interface provides a futuristic, cinematic Heads-Up Display (HUD) that delivers real-time telemetry and immediate feedback to the user.

---

## 🎯 Key Features

### 1. Advanced Computer Vision Pipeline
- **Real-time Face Detection:** Robust face tracking using MediaPipe as the primary engine with OpenCV fallback mechanisms ensuring constant lock-on.
- **Precision Gaze Estimation:** Tracks iris and pupil movements to determine exact focal direction and off-axis deviation.
- **6D Head Pose Estimation:** Accurately calculates Pitch, Yaw, and Roll to measure physical orientation towards the screen.
- **Behavioral Analysis:** Detects granular user states such as blinking frequency, yawning, and subtle movement patterns indicating fatigue or distraction.

### 2. Multi-Modal Fusion Engine
Rather than relying on a single metric, the system uses a **weighted multi-modal fusion architecture**. It intelligently combines gaze direction, head pose, and behavioral cues to generate a highly accurate, unified attention score ranging from "Very Low" to "High."

### 3. Professional Cinematic HUD
The software features a sleek, high-performance UI/HUD overlay rendered directly over the video feed:
- **Telemetry Panels:** Real-time metrics for Attention Status, Head Pose, Gaze & Behavior, and System FPS.
- **Dynamic Alerts:** High-visibility pulsing alerts for critical events (e.g., multiple faces detected, severe loss of attention).
- **Splash Screen:** A beautiful, animated "Senior Developer" startup sequence with particle effects and system initialization telemetry.

### 4. Enterprise-Ready Architecture
- **Session Data Management:** Automatically records and saves session telemetry with sequential, timestamped file naming for post-session analysis.
- **Performance Optimized:** Employs a low-latency processing loop, capable of utilizing optional GPU acceleration.
- **Directory-Based Deployment:** Ensures rapid launch speeds and isolated, clean execution environments.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Camera Input] --> B[Face Detection Module]
    B --> C{Face Detected?}
    C -- Yes --> D[Feature Extraction Pipeline]
    C -- No --> Z[Wait / Alert]
    
    D --> E[Gaze Estimator]
    D --> F[Pose Estimator]
    D --> G[Behavioral Cues Detector]
    
    E --> H[Multimodal Fusion Engine]
    F --> H
    G --> H
    
    H --> I[Attentiveness Scorer]
    I --> J[Cinematic HUD Renderer]
    J --> K[Session Data Logger]
```

---

## 💻 Technology Stack

The project is built on a modern, highly efficient Python ecosystem:

### Core Frameworks & Computer Vision
- **Python (3.9+):** The primary programming language, ensuring wide compatibility and strong library support.
- **MediaPipe:** Google's state-of-the-art framework for high-fidelity face mesh generation, gaze tracking, and pose estimation.
- **OpenCV (`opencv-python`):** The backbone for video capture, image processing, and high-performance HUD rendering.

### Deep Learning & Machine Learning
- **PyTorch (`torch`, `torchvision`, `torchaudio`):** Provides the foundational deep learning tensors and models.
- **Scikit-Learn (`scikit-learn`):** Utilized for underlying machine learning utilities and statistical modeling.

### Mathematics & Data Processing
- **NumPy & SciPy:** Handles the complex, high-speed matrix multiplications required for real-time 3D coordinate transformations and scoring algorithms.

### User Interface & Utilities
- **PySide6:** A modern Python binding for the Qt framework, providing the sleek external GUI launcher.
- **FFmpeg (`ffmpeg-python`):** Handles robust video encoding and processing for recording sessions.

---

## 🔒 Privacy & Security

The system is built with a **Privacy-Conscious** design philosophy:
- **Local Processing:** All AI inference and video processing happens entirely on the local machine. No video feeds are sent to the cloud.
- **Minimal Permissions:** The system only requests access to the specific hardware required.
- **Anonymization:** Built-in capabilities to strip identifiable visual data before any session telemetry is saved.

## 🚀 Getting Started

The application offers multiple entry points depending on the user's technical preference:
1. **GUI Launcher:** `python gui.py` (For a standard desktop application experience)
2. **CLI Mode:** `python main.py` (For developers wanting detailed console logs and parameter tweaking)
3. **Demo Mode:** `python demo.py` (For a quick, lightweight demonstration of capabilities)

The code is highly modular, with core detection logics cleanly separated in the `src/core/` directory, allowing for easy expansion or integration into larger platforms.
