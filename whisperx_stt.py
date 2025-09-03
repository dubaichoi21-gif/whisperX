import argparse
from pathlib import Path

import whisperx
import torch



def transcribe(
    audio_path: str,
    device: str | None = None,
    language: str | None = None,
    diarize: bool = True,
    hf_token: str | None = None,
    xlsx_path: str | None = None,
) -> str:
    """Transcribe an audio file using WhisperX.

    Parameters
    ----------
    audio_path: str
        Path to the audio file.
    device: str, optional
        Torch device to use. Defaults to ``"cuda"`` if available, otherwise ``"cpu"``.
    language: str, optional
        Optional language code to skip language detection.
    diarize: bool, optional
        Whether to perform speaker diarization. Defaults to ``True``.
    hf_token: str, optional
        HuggingFace access token required for diarization model.
    xlsx_path: str, optional
        Optional path to save segments as an Excel file.

    Returns
    -------
    str
        The concatenated transcription text. If ``diarize`` is ``True``, speaker
        labels are included per line.
    """

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    audio = whisperx.load_audio(audio_path)
    model = whisperx.load_model("large-v2", device=device, language=language)
    result = model.transcribe(audio, batch_size=16)
    model_a, metadata = whisperx.load_align_model(
        language_code=result["language"], device=device
    )
    result = whisperx.align(result["segments"], model_a, metadata, audio, device)

    if diarize:
        if hf_token is None:
            raise ValueError("hf_token is required for diarization")
        diarize_model = whisperx.DiarizationPipeline(
            use_auth_token=hf_token, device=device
        )
        diarize_segments = diarize_model(audio)
        result = whisperx.assign_word_speakers(diarize_segments, result)

    segments = result["segments"]
    if diarize:
        text = "\n".join(
            f"{seg.get('speaker', 'UNKNOWN')}: {seg['text'].strip()}" for seg in segments
        )
    else:
        text = " ".join(seg["text"].strip() for seg in segments)

    if xlsx_path:
        import pandas as pd

        rows = []
        for seg in segments:
            rows.append(
                {
                    "start": seg.get("start"),
                    "end": seg.get("end"),
                    "speaker": seg.get("speaker"),
                    "text": seg["text"].strip(),
                }
            )
        pd.DataFrame(rows).to_excel(xlsx_path, index=False)

    return text



def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe audio with WhisperX")
    parser.add_argument("audio", type=Path, help="Path to audio file to transcribe")
    parser.add_argument(
        "--device", default=None, help="Inference device; defaults to CUDA if available"
    )
    parser.add_argument("--language", help="Optional language code")
    parser.add_argument(
        "--no-diarize",
        action="store_false",
        dest="diarize",
        default=True,
        help="Disable speaker diarization",
    )
    parser.add_argument(
        "--hf-token", dest="hf_token", help="HuggingFace token for diarization"
    )
    parser.add_argument(
        "--xlsx-out",
        dest="xlsx_path",
        type=Path,
        help="Path to save transcription as an Excel file",
    )
    args = parser.parse_args()

    text = transcribe(
        str(args.audio),
        device=args.device,
        language=args.language,
        diarize=args.diarize,
        hf_token=args.hf_token,
        xlsx_path=str(args.xlsx_path) if args.xlsx_path else None,
    )
    print(text)


if __name__ == "__main__":
    main()
