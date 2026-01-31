# Multi-Detection Script

This Python script performs real-time detection of eye openness, hand presence, and noise levels using computer vision and audio processing.

## Features

- **Eye Detection**: Uses MediaPipe Face Mesh to detect if eyes are open or closed based on Eye Aspect Ratio (EAR).
- **Hand Detection**: Uses MediaPipe Hands to detect the presence of hands in the frame.
- **Noise Detection**: Uses PyAudio to monitor audio input and detect noise above a threshold.

## Requirements

- Python 3.x
- Webcam (for video detection)
- Microphone (for audio detection)

## Installation

1. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

## Usage

Run the script:
```
python multi_detection.py
```

- The script will open a window showing the camera feed with detection results overlaid.
- Press 'q' to quit.

## Troubleshooting

- **Camera not opening**: Ensure your webcam is connected and not in use by another application.
- **Microphone issues**: Check microphone permissions and settings.
- **Low performance**: Adjust detection confidence in the code or use a more powerful machine.
- **False positives in noise detection**: Tune the THRESHOLD value in the script based on your environment.
- **Eyes not detecting properly**: Ensure good lighting and face is clearly visible.

## Notes

- Eye openness is determined by a threshold on EAR; you may need to adjust it for different users.
- Noise detection is basic RMS-based; for more advanced audio analysis, consider additional libraries like Librosa.