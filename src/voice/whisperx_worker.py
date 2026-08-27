"""
Standalone worker script for WhisperX transcription. This runs inside the
separate whisperx_venv environment (invoked via subprocess from the main
app), since WhisperX requires specific package versions that would
conflict with the main rag_chatbot environment.

This does plain transcription only (no speaker diarization), since a
single voice message has one speaker.

Usage: python whisperx_worker.py <audio_path> <output_path>
"""

import sys
import json


def main():
    audio_path = sys.argv[1]
    output_path = sys.argv[2]

    try:
        import whisperx  # type: ignore[import]

        device = "cpu"
        model = whisperx.load_model("medium", device, compute_type="int8")
        audio = whisperx.load_audio(audio_path)
        result = model.transcribe(audio, batch_size=8)

        text = " ".join(seg["text"].strip() for seg in result["segments"])

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({"status": "ok", "text": text}, f)

    except Exception as e:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({"status": "error", "message": str(e)}, f)


if __name__ == "__main__":
    main()