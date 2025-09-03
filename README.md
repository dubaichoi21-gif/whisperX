# WhisperX STT 예제

이 저장소는 [WhisperX](https://github.com/m-bain/whisperX)를 사용하여, 기본적으로 GPU(CUDA)와 가장 정확한 `large-v2` 모델을 통해 화자 분리를 포함한 음성-텍스트 전사를 수행하는 간단한 예시를 제공합니다.

## 사용 방법

1. 의존성 설치:
   ```bash
   pip install whisperx pandas openpyxl
   ```

2. 오디오 파일과 함께 스크립트 실행:
   ```bash
   python whisperx_stt.py path/to/audio.wav --hf-token YOUR_TOKEN
   ```
   GPU가 있다면 자동으로 사용하며, 없으면 CPU로 동작합니다.

3. 화자 분리를 비활성화하려면 `--no-diarize` 플래그를 사용합니다:
   ```bash
   python whisperx_stt.py path/to/audio.wav --hf-token YOUR_TOKEN --no-diarize
   ```

4. 전사 결과를 Excel 파일로 저장하려면 출력 경로를 지정합니다:
   ```bash
   python whisperx_stt.py path/to/audio.wav --hf-token YOUR_TOKEN --xlsx-out result.xlsx
   ```

스크립트는 전사된 텍스트를 표준 출력으로 표시하고 선택적으로 `.xlsx` 파일을 생성합니다.
