# Pothole Detection with YOLOv4-tiny

Real-time pothole detection on road video, with a severity rating for each pothole and its GPS location logged for reporting. Built as a road-safety project: a dashcam feed goes in, a geo-tagged list of potholes comes out, and a map page shows where they are.

## How it works

1. **Detect**: each frame runs through a YOLOv4-tiny model trained on pothole images, using OpenCV's DNN module on CUDA (FP16) for real-time speed. Confidence threshold 0.5, NMS 0.4.
2. **Filter**: the bottom 15% of the frame (the car's bonnet) is masked out, and only detections with score >= 0.7 are kept, which removes most false positives.
3. **Rate severity** by the pothole's share of the frame: **Low** up to 0.7%, **Medium** up to 2%, otherwise **High**.
4. **Log**: at most once every 2 seconds, the annotated frame is saved to `pothole_coordinates/potN.jpg` with its latitude/longitude and severity in `potN.txt`.
5. **Map**: `index.html` plots the logged points on a Leaflet map.

The output video with boxes and severity labels is written to `result.avi`.

## Files

| File | What it is |
|---|---|
| `pothole_detection.py` | Main pipeline (masking, detection, severity, logging) |
| `main.py` | Earlier, simpler version of the same loop |
| `utils/yolov4_tiny.cfg`, `utils/yolov4_tiny.weights` | Trained model |
| `utils/obj.names` | Class names |
| `index.html` | Map of detected potholes |
| `test.mp4` / `result.avi` | Sample input and annotated output |
| `pothole_coordinates/` | Example detections with coordinates |

## Run

```bash
pip install -r requirements.txt
python pothole_detection.py      # press q to stop
```

Needs an NVIDIA GPU with an OpenCV build that has CUDA enabled. On CPU, change the two `setPreferable...` lines to `cv.dnn.DNN_BACKEND_OPENCV` / `cv.dnn.DNN_TARGET_CPU` (slower, still works).

Location comes from `geocoder.ip('me')`, i.e. the machine's IP location. A real deployment would read GPS from the dashcam instead.
