import shutil
import subprocess
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel, decode_audio

MODEL_NAME = "large-v3"
MAX_CHARS_PER_LINE = 40
# Start a new subtitle when words are further apart than this.
MAX_WORD_GAP_S = 0.7
SAMPLE_RATE = 16000
# Adults speak at ~85-255 Hz; a 3-year-old at ~300-600 Hz, higher when excited.
CHILD_MIN_PITCH_HZ = 300
# Excited adults briefly hit child pitches too, but their regions stay mixed with lower
# pitches, so a region only counts as the toddler if most voiced frames are child-pitched.
CHILD_FRAME_RATIO = 0.6
FRAME_LEN = 480  # 30 ms
FRAME_HOP = 160  # 10 ms
REGION_PAD_S = 0.2
REGION_MERGE_GAP_S = 0.5
# Silence inserted between toddler regions when they're concatenated for Whisper.
REGION_SEPARATOR_S = 0.4
# Homebrew's default ffmpeg lacks libass (needed for the subtitles filter); ffmpeg-full is keg-only.
_FFMPEG_FULL = Path("/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg")
FFMPEG = str(_FFMPEG_FULL) if _FFMPEG_FULL.exists() else "ffmpeg"


@dataclass
class Segment:
    start: float
    end: float
    text: str


@lru_cache(maxsize=1)
def get_model() -> WhisperModel:
    # int8 on CPU is the fastest option on Apple Silicon (no CUDA).
    return WhisperModel(MODEL_NAME, device="cpu", compute_type="int8")


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed:\n{result.stderr[-2000:]}")


def extract_audio(video: Path, out_dir: Path) -> Path:
    wav = out_dir / "audio.wav"
    _run([FFMPEG, "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(wav)])
    return wav


def demucs_available() -> bool:
    return shutil.which("demucs") is not None


def isolate_voice(wav: Path, out_dir: Path) -> Path:
    sep_dir = out_dir / "separated"
    _run(["demucs", "--two-stems=vocals", "-o", str(sep_dir), str(wav)])
    return next(sep_dir.glob(f"*/{wav.stem}/vocals.wav"))


def build_prompt(name: str, words: str) -> str:
    who = f"a 3-year-old girl named {name}" if name.strip() else "a 3-year-old girl"
    prompt = f"Video of {who} talking with her family in English."
    if words.strip():
        prompt += f" Words she often says: {words.strip()}."
    return prompt


def transcribe(audio: Path, prompt: str = "", toddler_only: bool = True) -> list[Segment]:
    samples = decode_audio(str(audio), sampling_rate=SAMPLE_RATE)
    if not toddler_only:
        return _whisper(samples, prompt)

    regions = find_toddler_regions(samples)
    if not regions:
        return []
    voice = _bandpass(samples)
    separator = np.zeros(int(REGION_SEPARATOR_S * SAMPLE_RATE), dtype=np.float32)
    parts: list[np.ndarray] = []
    # (start in concatenated audio, end in concatenated audio, start in original audio)
    offsets: list[tuple[float, float, float]] = []
    pos = 0.0
    for start, end in regions:
        clip = voice[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)]
        # The toddler is often far from the mic, so bring each region up to a normal level.
        gain = min(0.3 / max(float(np.percentile(np.abs(clip), 99)), 1e-4), 40.0)
        parts += [np.clip(clip * gain, -1.0, 1.0).astype(np.float32), separator]
        duration = len(clip) / SAMPLE_RATE
        offsets.append((pos, pos + duration, start))
        pos += duration + REGION_SEPARATOR_S

    words = []
    for seg in _whisper_segments(np.concatenate(parts), prompt):
        for w in seg.words or []:
            start = _to_original(w.start, offsets, is_end=False)
            words.append(replace(w, start=start, end=max(start, _to_original(w.end, offsets, is_end=True))))
    return _chunk_words(words)


def _whisper_segments(samples: np.ndarray, prompt: str):
    segments, _ = get_model().transcribe(
        samples,
        language="en",
        beam_size=5,
        word_timestamps=True,
        # Silero VAD drops quiet, high-pitched toddler speech, so it stays off and the
        # no-speech filter is relaxed to keep low-confidence child utterances.
        vad_filter=False,
        no_speech_threshold=0.9,
        log_prob_threshold=-2.0,
        initial_prompt=prompt or None,
        # Avoids hallucination loops on unclear child speech.
        condition_on_previous_text=False,
    )
    return segments


def _whisper(samples: np.ndarray, prompt: str) -> list[Segment]:
    result: list[Segment] = []
    for seg in _whisper_segments(samples, prompt):
        if seg.words:
            result.extend(_chunk_words(seg.words))
        elif seg.text.strip():
            result.append(Segment(seg.start, seg.end, seg.text.strip()))
    return result


def _to_original(t: float, offsets: list[tuple[float, float, float]], is_end: bool) -> float:
    """Map a time in the concatenated toddler audio back to the original audio.

    Times inside a separator snap to the next region's start (for word starts)
    or the previous region's end (for word ends).
    """
    for cat_start, cat_end, orig_start in offsets:
        if t <= cat_end or (is_end and t <= cat_end + REGION_SEPARATOR_S):
            return orig_start + min(max(t - cat_start, 0.0), cat_end - cat_start)
    cat_start, cat_end, orig_start = offsets[-1]
    return orig_start + (cat_end - cat_start)


def _bandpass(samples: np.ndarray, low_hz: float = 200, high_hz: float = 5000) -> np.ndarray:
    # Removes wind/traffic rumble below the toddler's voice and hiss above speech.
    spectrum = np.fft.rfft(samples)
    freqs = np.fft.rfftfreq(len(samples), 1 / SAMPLE_RATE)
    spectrum[(freqs < low_hz) | (freqs > high_hz)] = 0
    return np.fft.irfft(spectrum, len(samples)).astype(np.float32)


def pitch_track(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (frame centre times, pitch in Hz) per 10 ms hop; pitch is 0 for unvoiced frames."""
    x = _bandpass(samples)
    starts = np.arange(0, max(len(x) - FRAME_LEN, 0), FRAME_HOP)
    pitch = np.zeros(len(starts))
    min_lag, max_lag = SAMPLE_RATE // 1000, SAMPLE_RATE // 80
    for b in range(0, len(starts), 2000):
        idx = starts[b:b + 2000, None] + np.arange(FRAME_LEN)
        frames = x[idx] - x[idx].mean(axis=1, keepdims=True)
        energy = (frames ** 2).sum(axis=1)
        ac = np.fft.irfft(np.abs(np.fft.rfft(frames, 2 * FRAME_LEN)) ** 2)[:, :FRAME_LEN]
        ac /= np.maximum(energy[:, None], 1e-12)
        r = ac[:, min_lag:max_lag]
        # First strong autocorrelation peak; taking the first avoids octave-down errors.
        peaks = (r > 0.6) & (r >= ac[:, min_lag - 1:max_lag - 1]) & (r >= ac[:, min_lag + 1:max_lag + 1])
        found = peaks.any(axis=1) & (energy >= 1e-5)
        pitch[b:b + 2000][found] = SAMPLE_RATE / (min_lag + peaks[found].argmax(axis=1))
    return (starts + FRAME_LEN / 2) / SAMPLE_RATE, pitch


def find_toddler_regions(samples: np.ndarray) -> list[tuple[float, float]]:
    times, pitch = pitch_track(samples)
    child = (pitch >= CHILD_MIN_PITCH_HZ).astype(float)
    voiced = (pitch > 0).astype(float)
    window = np.ones(30)  # 300 ms
    child_near = np.convolve(child, window, "same")
    voiced_near = np.convolve(voiced, window, "same")
    active = (child_near >= 6) & (child_near >= CHILD_FRAME_RATIO * voiced_near)

    total = len(samples) / SAMPLE_RATE
    regions: list[list[float]] = []
    i = 0
    while i < len(active):
        if not active[i]:
            i += 1
            continue
        j = i
        while j < len(active) and active[j]:
            j += 1
        start, end = max(0.0, times[i] - REGION_PAD_S), min(total, times[j - 1] + REGION_PAD_S)
        if regions and start - regions[-1][1] < REGION_MERGE_GAP_S:
            regions[-1][1] = end
        else:
            regions.append([start, end])
        i = j

    kept = []
    for start, end in regions:
        inside = (times >= start) & (times < end)
        if child[inside].sum() >= CHILD_FRAME_RATIO * voiced[inside].sum():
            kept.append((start, end))
    return kept


def _chunk_words(words) -> list[Segment]:
    chunks: list[Segment] = []
    current: list = []
    for word in words:
        candidate = "".join(w.word for w in current + [word]).strip()
        if current and (len(candidate) > MAX_CHARS_PER_LINE or word.start - current[-1].end > MAX_WORD_GAP_S):
            chunks.append(_words_to_segment(current))
            current = []
        current.append(word)
    if current:
        chunks.append(_words_to_segment(current))
    return [c for c in chunks if c.text]


def _words_to_segment(words) -> Segment:
    return Segment(words[0].start, words[-1].end, "".join(w.word for w in words).strip())


def _fmt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def to_srt(segments: list[Segment]) -> str:
    blocks = []
    for i, seg in enumerate(segments, start=1):
        blocks.append(f"{i}\n{_fmt_time(seg.start)} --> {_fmt_time(seg.end)}\n{seg.text}\n")
    return "\n".join(blocks)


def burn_subtitles(video: Path, srt_text: str, out_dir: Path) -> Path:
    srt = out_dir / "subs.srt"
    srt.write_text(srt_text, encoding="utf-8")
    output = out_dir / "subtitled.mp4"
    style = "FontName=Arial,FontSize=22,Outline=2,Shadow=1,MarginV=40"
    # Run inside out_dir so the subtitles filter gets a plain relative path (no escaping issues).
    _run(
        [
            FFMPEG, "-y", "-i", str(video.resolve()),
            "-vf", f"subtitles=subs.srt:force_style='{style}'",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-movflags", "+faststart",
            output.name,
        ],
        cwd=out_dir,
    )
    return output
