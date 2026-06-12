# AI Motion Source Classifier

## Overview
AI Motion Source Classifier is a computer vision and deep learning project designed to classify the motion source inside videos as either **human** or **animal**. The system analyzes video clips frame-by-frame, extracts motion patterns, and combines multiple AI signals to produce a final classification with confidence details.

The project focuses on video understanding rather than simple image classification. Instead of looking at one static frame, it samples a sequence of frames, processes temporal motion, and uses neural networks that can learn behavior across time.

## AI Focus
This project is mainly an **AI / Computer Vision / Deep Learning** system. The uploaded code includes several AI components:

- **3D CNN model** for learning spatial-temporal features directly from video tensors.
- **CNN + BiLSTM model** for extracting visual features per frame and learning motion sequence behavior.
- **Advanced CNN + BiLSTM + Attention** model to focus on the most important frames in the sequence.
- **YOLOv8 integration** for object-detection support.
- **Optical Flow analysis** for motion-based signal extraction.
- **Fusion-based decision logic** combining model prediction, YOLO signal, and motion-flow evidence.
- **Mixed Precision Training** support for GPU optimization.
- **Mixup / CutMix augmentation** support to improve generalization.

## Problem
Traditional video classification based on one or two frames is weak because motion is temporal. A frame may look ambiguous, but the movement pattern across time can reveal whether the source is human or animal.

The project solves this by treating video as a sequence and applying deep learning models that can learn temporal behavior.

## Main Features
- Upload a video and classify the motion source.
- Support for live webcam prediction through a separate script.
- Streamlit dashboard for interactive testing.
- Configurable training parameters.
- Frame extraction and preprocessing pipeline.
- CLAHE-based frame enhancement.
- Compressed dataset generation using gzip pickle.
- Evaluation script for test performance.
- Modular model architecture selection.

## AI Pipeline
1. **Video Input**
   - The user provides a video file or webcam stream.

2. **Frame Sampling**
   - The system samples a fixed number of frames from the video.
   - Default setting: 20 frames per video.

3. **Preprocessing**
   - Frames are resized to 192x192.
   - Frames are converted from BGR to RGB.
   - Optional enhancement is applied using CLAHE and blur.

4. **Deep Learning Inference**
   - The selected model processes the frame sequence.
   - Supported architectures include 3D CNN, LSTM, advanced LSTM, and fusion.

5. **Fusion Decision**
   - Backbone model prediction is combined with YOLO object-detection evidence and optical-flow motion statistics.

6. **Final Output**
   - The system returns the predicted class and confidence score.

## Classes
The project currently supports two classes:

```text
0 -> human
1 -> animal
```

## Model Architectures
### 1. MotionClassifier3D
A 3D Convolutional Neural Network that processes the video tensor directly and learns spatial-temporal features.

### 2. MotionClassifierLSTM
A CNN feature extractor followed by a bidirectional LSTM. Each frame is processed visually, then the frame sequence is passed to the LSTM.

### 3. AdvancedMotionLSTM
A stronger version of the LSTM approach with deeper convolutional layers and attention-based sequence handling.

### 4. AdvancedMotionClassifier / Fusion
A fusion wrapper that combines:

- Neural backbone prediction
- YOLO detection summary
- Optical Flow statistics

This is the strongest AI part of the project because it uses more than one evidence source before deciding.

## AI Results / Model Performance
The final test results are available from the submitted `test_results.txt` output for the Motion Source Classifier model.

### Final Test Summary
| Metric | Value |
|---|---:|
| Total Accuracy | **95.4%** |
| Average Loss | **0.2130** |
| Test Samples | **670** |
| Number of Classes | **2** |

### Per-Class Accuracy
| Class | Accuracy |
|---|---:|
| Human | **94.72%** |
| Animal | **96.19%** |

### Classification Report
| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Human | **0.96** | **0.94** | **0.95** | **337** |
| Animal | **0.95** | **0.96** | **0.93** | **333** |
| Accuracy | - | - | **0.95** | **670** |
| Macro Avg | **0.95** | **0.95** | **0.95** | **670** |
| Weighted Avg | **0.95** | **0.95** | **0.95** | **670** |

### Training / Dataset Details Available in Code
| Item | Value |
|---|---|
| Frames sampled per video | **20 frames** |
| Frame size | **192 × 192** |
| Training epochs configured | **50** |
| Batch size | **8** |
| Early stopping patience | **7** |
| Learning rate | **1e-4** |
| Train/validation/test split | Folder-based: `data/train`, `data/validation`, `data/test` |
| Exact training video count | Not specified in submitted files |
| Benchmark / baseline | No separate saved baseline metrics found |


## Technology Stack
- Python
- PyTorch
- Torchvision
- OpenCV
- YOLOv8 / Ultralytics
- Streamlit
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- TQDM
- CUDA / AMP when available

## Project Structure
```text
motion_source_classifier/
├── app/
│   └── ui_app.py
├── models/
│   └── advanced_models.py
├── scripts/
│   ├── train_model.py
│   ├── evaluate_test.py
│   ├── predict_video.py
│   ├── predict_webcam.py
│   └── run_processing.py
├── utils/
│   └── video_processing.py
├── config.py
├── main.py
└── requirements.txt
```

## Running the Project
Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit UI:

```bash
streamlit run app/ui_app.py
```

Run webcam prediction:

```bash
python scripts/predict_webcam.py
```

Train the model:

```bash
python scripts/train_model.py
```

Evaluate the model:

```bash
python scripts/evaluate_test.py
```

## Configuration Highlights
Important settings are centralized in `config.py`:

```text
NUM_CLASSES = 2
NUM_FRAMES = 20
FRAME_SIZE = (192, 192)
MODEL_TYPE_TO_TRAIN = "lstm_advanced"
USE_AMP = True
USE_MIXUP = True
USE_CUTMIX = True
```

## Strengths
- Strong focus on real AI, not just UI.
- Uses temporal modeling, which is suitable for video classification.
- Fusion design makes the prediction more explainable than a single black-box model.
- Includes both training and inference scripts.
- Includes Streamlit interface for demonstration.

## Limitations
- The current class set is limited to human and animal.
- Performance depends heavily on dataset quality and class balance.
- YOLO and Optical Flow fusion require careful calibration.
- Real-time webcam performance depends on GPU availability.

## Future Improvements
- Add more motion-source classes.
- Add multi-object tracking.
- Improve anomaly detection.
- Add Grad-CAM or visual explanations.
- Add model versioning and experiment tracking.
- Deploy inference as FastAPI service.

## Summary
This project is a strong AI computer vision project because it combines deep learning, motion analysis, object detection, and sequence modeling. The AI value is not superficial; the main logic of the project depends on video-based intelligent classification.
