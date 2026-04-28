# VisionSonic

A simple Python application that converts images into sound (sonification). It scans an image from left to right, translating the brightness and color of each pixel column into a real-time audio soundscape.

![VisionSonic UI](images/image.png)

## Features

- **Real-time Sonification:** Translates pixel data into a continuous spectral audio blend.
- **Adjustable Controls:** Change scan speed, frequency bands, smoothing (EMA), and harmonic richness on the fly.
- **NASA Image Catalog:** Search and download space images directly from the NASA Image and Video Library within the app.
- **Dark UI:** Built with PySide6 for a clean, minimalist interface.

## Requirements

- Python 3.8+

Install dependencies:

```bash
pip install PySide6 numpy sounddevice opencv-python requests
```

## Usage

1. Run the application:
   ```bash
   python app.py
   ```
2. **Local Image:** Click "Load Image" to select an image from your computer.
3. **NASA Image:** Go to the "Space Catalog" tab, search for a space phenomenon (e.g., "Nebula"), and click "Sonify" on any result.
4. Click **START SCAN** to begin the audio playback. Adjust the sliders to shape the resulting sound.

## Architecture

- `app.py`: Entry point.
- `ui/`: PySide6 interface components, including the main window, visualizer, and NASA catalog tab.
- `core/`: Real-time audio generation (`synth_engine.py`) and image pixel processing (`image_processor.py`).
- `api/`: NASA API wrapper.

