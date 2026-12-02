# 🎬 Toddler Subtitles

An intelligent video subtitle generation tool specifically designed for toddler speech recognition. This application uses advanced audio processing and speech recognition to automatically generate accurate subtitles for videos featuring toddlers, with optional speaker isolation to focus exclusively on the child's voice.

## ✨ Features

### Core Functionality
- **Automatic Speech Recognition**: Uses OpenAI's Whisper model (via faster-whisper) to transcribe toddler speech with high accuracy
- **Toddler-Specific Voice Isolation**: Leverages pitch detection to identify and isolate toddler speech (300-600 Hz range) from adult voices (85-255 Hz)
- **Context-Aware Transcription**: Accepts optional child name and common words to improve transcription accuracy
- **Background Noise Removal**: Optional demucs-based voice isolation to remove background noise for clearer results
- **Flexible Speaker Filtering**: Choose between toddler-only subtitles or subtitles for all speakers in the video

### Subtitle Management
- **Interactive Subtitle Editor**: Web-based interface to review and manually edit generated subtitles before finalization
- **Customizable Timing**: Adjust start and end times for each subtitle with precision controls
- **SRT Export**: Download subtitles in standard .srt format for compatibility with any video player
- **Video Embedding**: Burn subtitles directly into videos with customizable styling (font, size, outline, positioning)

### Supported Video Formats
- MP4
- MOV
- M4V

## 🛠️ Tech Stack

### Core Technologies
- **Python 3.x**: Primary programming language
- **[Streamlit](https://streamlit.io/)**: Web UI framework for interactive interface
- **[Faster-Whisper](https://github.com/SYSTRAN/faster-whisper)**: Optimized speech-to-text using OpenAI's Whisper model (large-v3)

### Audio Processing
- **[PyAV](https://github.com/PyAV-Org/PyAV)**: Audio and video format handling
- **[NumPy](https://numpy.org/)**: Numerical computing for audio signal processing
- **[Pandas](https://pandas.pydata.org/)**: Data manipulation and subtitle management

### Optional Dependencies
- **[Demucs](https://github.com/adefossez/demucs)**: Facebook's music source separation for background noise removal (optional, requires PyTorch)

### Infrastructure
- **FFmpeg**: Video/audio encoding and subtitle burning
- **FFmpeg (libass)**: Subtitle rendering support

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- FFmpeg (with libass support for subtitle rendering)
- ~3 GB disk space for the first run (Whisper model download)

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd toddler-subtitles
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. (Optional) Install demucs for background noise removal:
```bash
pip install demucs
```

### Running the Application

```bash
streamlit run app.py
```

The application will launch in your default browser at `http://localhost:8501`

## 📋 How to Use

1. **Upload Video**: Select an MP4, MOV, or M4V video file
2. **Provide Context** (Optional):
   - Enter the child's name to personalize transcription
   - List words the child often says to improve recognition
3. **Choose Processing Options**:
   - Toggle "Only subtitle the toddler" to isolate child voice
   - Enable "Remove background noise" for clearer results (slower processing)
4. **Generate Subtitles**: Click "Generate subtitles" and wait for processing
5. **Review & Edit**: Fine-tune the generated subtitles in the interactive editor
6. **Export**:
   - Download the .srt file for use with other video players
   - Or create a subtitled video with embedded subtitles

## 🔧 Advanced Features

### Voice Isolation Algorithm
The application uses sophisticated pitch-tracking to identify toddler speech:
- **Pitch Range Analysis**: Detects frames with pitch in the toddler range (300+ Hz)
- **Confidence Filtering**: Only processes regions where ≥60% of voiced frames are child-pitched
- **Context Merging**: Automatically merges nearby speech regions for natural segmentation
- **Dynamic Gain Adjustment**: Boosts quiet toddler speech for better recognition

### Subtitle Timing
- Whisper timestamps are remapped from isolated voice segments back to original video timeline
- Automatic word chunking based on:
  - Maximum line length: 40 characters
  - Maximum word gap: 0.7 seconds (creates new subtitle when exceeded)
- Configurable silence padding between regions

### Output Quality
- Video encoding uses H.264 codec with optimized settings:
  - CRF 20 for good quality/size balance
  - Fast encoding preset for reasonable processing time
  - AAC audio codec with faststart flag for streaming

## 📊 Project Structure

```
toddler-subtitles/
├── app.py              # Main Streamlit application
├── subtitle.py         # Audio processing and speech recognition engine
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## 🎯 Configuration Constants

Key tunable parameters in `subtitle.py`:
- `CHILD_MIN_PITCH_HZ`: Minimum pitch for toddler detection (300 Hz)
- `MAX_CHARS_PER_LINE`: Maximum characters per subtitle (40)
- `MAX_WORD_GAP_S`: Time gap to trigger new subtitle (0.7 seconds)
- `FRAME_LEN`: Audio frame length for pitch tracking (480 samples, 30ms)
- `FRAME_HOP`: Hop size between frames (160 samples, 10ms)

## 🐛 Troubleshooting

### No speech found
- Ensure the toddler is speaking clearly in the video
- Try unchecking "Only subtitle the toddler" to include all speakers
- Increase context by providing the child's name and common words

### Poor transcription accuracy
- Enable "Remove background noise" if available
- Provide context words the child frequently says
- Use videos with clearer audio quality

### FFmpeg errors
On macOS, ensure full FFmpeg with libass is installed:
```bash
brew install ffmpeg-full
```

## 📝 License

[Specify your license here]

## 👨‍💻 Contributing

[Add contribution guidelines if applicable]

## 🙏 Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) for the speech recognition model
- [Facebook Demucs](https://github.com/adefossez/demucs) for voice isolation
- [Streamlit](https://streamlit.io/) for the web framework

## 📧 Support

For issues and questions, please [specify support channel - GitHub issues, email, etc.]
