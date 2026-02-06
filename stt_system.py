import whisper
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import json
import os
from pathlib import Path
from datetime import datetime

# Load Whisper model
model = whisper.load_model("medium")
print("Model loaded successfully")

# Speech-to-Text function
def transcribe_audio(audio_path, language=None, task="transcribe"):
    try:
        print(f"Processing: {audio_path}")

        if language:
            result = model.transcribe(
                audio_path,
                language = language,
                task = task,
                verbose = False
            )
        else:
            # Auto-detect language
            result = model.transcribe(
                audio_path,
                task = task,
                verbose = False
            )

        # Extract key information
        transcription_data = {
            'text': result['text'].strip(),
            'language': result['language'],
            'segments': [],
            'metadata': {
                'audio_file': audio_path,
                'timestamp': datetime.now().isoformat(),
                'task': task,
                'model': 'whisper-medium'
            }
        }

        # Process segments with timestamps
        for segment in result['segments']:
            transcription_data['segments'].append({
                'id': segment['id'],
                'start_time': segment['start'],
                'end_time': segment['end'],
                'text': segment['text'].strip(),
                'confidence': segment.get('avg_logprob', 0)
            })
    
        return transcription_data
    
    except Exception as e:
        print(f"Error during transcriptions: {str(e)}")
        return None
    
def batch_transcribe(audio_files, languages=None):
    results = []

    if languages is None:
        languages = [None] * len(audio_files)
    
    for audio_path, lang in zip(audio_files, languages):
        result = transcribe_audio(audio_path, language=lang)
        if result:
            results.append(result)
    
    return results

def export_to_json(transcription_data, output_dir='transcriptions'):
    try:
        os.makedirs(output_dir, exist_ok=True)

        audio_path = transcription_data['metadata']['audio_file']
        base_name = os.path.splitext(os.path.basename(audio_path))[0]
        output_path = os.path.join(output_dir, f"{base_name}.json")

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(transcription_data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Error exporting to json {str(e)}")
        return False

def get_audio_files(folder_path):
    audio_extensions = ('.wav', '.mp3', '.m4a')
    return [str(p) for p in Path(folder_path).rglob('*') if p.suffix.lower() in audio_extensions]

def infer_language_from_path(audio_path):
    for lang in ['ms', 'en', 'zh', 'ta']:
        if f"{os.sep}{lang}{os.sep}" in audio_path:
            return lang
    return None

# Single File Transcription
print("Single File Transcription")
audio_file_path = r"sample_audio\en\en_01.m4a"
result = transcribe_audio(audio_file_path)
export_to_json(result)

# Multiple Files Transcription
# print("Batch processing multiple languages")
# audio_folder = r"sample_audio"

# audio_files = get_audio_files(audio_folder)

# languages = [infer_language_from_path(p) for p in audio_files]

# batch_results = batch_transcribe(audio_files, languages)

# for result in batch_results:
#     export_to_json(result)
