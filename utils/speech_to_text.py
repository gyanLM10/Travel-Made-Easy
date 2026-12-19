import os
from openai import OpenAI


def transcribe_audio(uploaded_file) -> str:
    """Transcribe an uploaded Streamlit audio file using OpenAI Whisper."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set.")

    client = OpenAI(api_key=api_key)
    filename = getattr(uploaded_file, "name", "audio.wav")
    uploaded_file.seek(0)
    transcript = client.audio.transcriptions.create(
        model="whisper-1",
        file=(filename, uploaded_file.read()),
    )
    return transcript.text.strip()
