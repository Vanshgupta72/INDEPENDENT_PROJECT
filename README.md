# Face Recognition Attendance — Early Prototype

An earlier prototype of a local face-recognition attendance workflow using OpenCV, an ONNX Runtime embedding model, Streamlit, and an Excel attendance log.

## Prototype components

- OpenCV DNN face detection using a Caffe model definition and weights.
- ONNX Runtime for face-embedding inference.
- NumPy distance comparison against locally stored reference embeddings.
- Streamlit interface for camera start/stop and attendance display.
- Pandas / Excel for attendance records.

## Current status: archived and incomplete

This repository is retained as an early experiment, not as the maintained or runnable version.

The current code expects a MODELS directory, a facenet.onnx file, and a KNOWN_IMAGES directory. The checked-in files do not provide that complete asset layout, and the current prototype has not been verified end to end.

For the maintained project, use:

**[02-face-recognition-attendance](https://github.com/Vanshgupta72/02-face-recognition-attendance)**

It includes a refactored application structure, explicit asset documentation, model-independent tests, and more complete setup and privacy guidance.

## Running the historical prototype

No supported run instructions are provided because its model and reference-image assets are incomplete. Do not copy private biometric images or attendance records into a public repository.

## Privacy and responsible use

Face photographs and embeddings are biometric data. Use only with informed consent and a legitimate purpose. Restrict access, set retention/deletion rules, and offer a non-biometric alternative. This prototype has no liveness detection or anti-spoofing and must not be used as the sole basis for consequential decisions.

## Maintainer

[Vansh Gupta](https://github.com/Vanshgupta72)
