"""
Transcribes voice messages using WhisperX via a subprocess call to the
separate whisperx_venv (Python 3.11), since WhisperX's dependencies would
conflict with the main rag_chatbot environment.
"""

import subprocess
import json
import os
import uuid

WHISPERX_VENV_PYTHON = r"C:\Users\admin\Desktop\ai_chatbot\whisperx_venv\Scripts\python.exe"
WORKER_SCRIPT = os.path.join(os.path.dirname(__file__), "whisperx_worker.py")


def transcribe_audio(audio_file_path: str) -> str:
    """
    Runs the WhisperX worker script in the whisperx_venv subprocess and
    returns the transcribed text. Result is passed via a temporary JSON
    file to avoid stdout noise from model-loading warnings.
    """
    run_id = uuid.uuid4().hex[:8]
    output_path = f"{audio_file_path}.result_{run_id}.json"

    try:
        result = subprocess.run(
            [WHISPERX_VENV_PYTHON, WORKER_SCRIPT, audio_file_path, output_path],
            capture_output=True,
            text=True,
            timeout=600,
        )

        if not os.path.exists(output_path):
            return f"[Transcription failed: worker crashed. STDERR: {result.stderr[-500:]}]"

        with open(output_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        os.remove(output_path)

        if data["status"] != "ok":
            return f"[Transcription error: {data['message']}]"

        return data["text"]

    except Exception as e:
        return f"[Transcription failed: {str(e)}]"