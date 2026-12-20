#!/usr/bin/env bash
# Downloads the speech model (about 480 MB). System packages also needed: ffmpeg, tesseract-ocr.
set -e
mkdir -p models && cd models
curl -L -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2
tar xjf sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2 && rm sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2
# Optional face tracking: place face_detection_yunet_2023mar.onnx (OpenCV Zoo) in this folder.
