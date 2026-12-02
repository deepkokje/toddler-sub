import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

import subtitle as sub

ALLOWED_TYPES = ["mp4", "mov", "m4v"]

st.set_page_config(page_title="Toddler Subtitles", page_icon="🎬")
st.title("Toddler Subtitles")

if "work_dir" not in st.session_state:
    st.session_state.work_dir = Path(tempfile.mkdtemp(prefix="toddler_subs_"))
work_dir: Path = st.session_state.work_dir

uploaded = st.file_uploader("Upload a video", type=ALLOWED_TYPES)
name = st.text_input("Child's name (optional)")
words = st.text_input("Words she often says (optional, comma separated)", placeholder="mama, papa, doggy, juice")
toddler_only = st.checkbox(
    "Only subtitle the toddler",
    value=True,
    help="Picks out her voice by pitch, mutes everyone else and boosts her if she's far from the mic. "
    "Untick to subtitle everyone.",
)
use_demucs = st.checkbox(
    "Remove background noise (slower)",
    value=False,
    disabled=not sub.demucs_available(),
    help=None if sub.demucs_available() else "Install with: pip install demucs",
)

if uploaded:
    suffix = Path(uploaded.name).suffix.lower().lstrip(".")
    if suffix not in ALLOWED_TYPES:
        st.error("Unsupported file type.")
        st.stop()
    video_path = work_dir / f"input.{suffix}"
    if st.session_state.get("uploaded_id") != uploaded.file_id:
        video_path.write_bytes(uploaded.getbuffer())
        st.session_state.uploaded_id = uploaded.file_id
        st.session_state.pop("segments", None)
        st.session_state.pop("output", None)
    st.video(str(video_path))

    if st.button("Generate subtitles", type="primary"):
        try:
            with st.status("Working...", expanded=True) as status:
                st.write("Extracting audio...")
                audio = sub.extract_audio(video_path, work_dir)
                if use_demucs:
                    st.write("Removing background noise...")
                    audio = sub.isolate_voice(audio, work_dir)
                st.write("Transcribing (first run downloads the model, ~3 GB)...")
                segments = sub.transcribe(audio, sub.build_prompt(name, words), toddler_only)
                status.update(label="Done", state="complete")
            if not segments:
                st.warning("No speech found. Try unticking 'Only subtitle the toddler'.")
            st.session_state.segments = pd.DataFrame(
                [{"start": s.start, "end": s.end, "text": s.text} for s in segments],
                columns=["start", "end", "text"],
            )
            st.session_state.pop("output", None)
        except RuntimeError as e:
            st.error(str(e))

    if "segments" in st.session_state:
        st.subheader("Review and fix subtitles")
        edited = st.data_editor(
            st.session_state.segments,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "start": st.column_config.NumberColumn("Start (s)", format="%.2f", min_value=0.0),
                "end": st.column_config.NumberColumn("End (s)", format="%.2f", min_value=0.0),
                "text": st.column_config.TextColumn("Text", width="large"),
            },
        )
        edited = edited.dropna(subset=["start", "end"]).sort_values("start")
        srt_text = sub.to_srt(
            [sub.Segment(float(r.start), float(r.end), str(r.text or "").strip()) for r in edited.itertuples()]
        )

        col1, col2 = st.columns(2)
        col1.download_button("Download .srt", srt_text, file_name="subtitles.srt")
        if col2.button("Create subtitled video", type="primary"):
            try:
                with st.spinner("Burning subtitles into video..."):
                    st.session_state.output = sub.burn_subtitles(video_path, srt_text, work_dir)
            except RuntimeError as e:
                st.error(str(e))

        if "output" in st.session_state:
            output: Path = st.session_state.output
            st.video(str(output))
            st.download_button(
                "Download video",
                output.read_bytes(),
                file_name=f"{Path(uploaded.name).stem}_subtitled.mp4",
                mime="video/mp4",
            )
