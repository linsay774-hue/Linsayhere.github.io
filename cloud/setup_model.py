"""Download official MediaPipe weights for local use; do not commit weights."""
from pathlib import Path
import urllib.request

destination = Path(__file__).resolve().parent / 'models' / 'pose_landmarker_full.task'
destination.parent.mkdir(parents=True, exist_ok=True)
if destination.exists():
    print('Model already exists:', destination)
else:
    temporary = destination.with_suffix('.download')
    urllib.request.urlretrieve(
        'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task',
        temporary,
    )
    temporary.replace(destination)
    print('Model downloaded:', destination)
