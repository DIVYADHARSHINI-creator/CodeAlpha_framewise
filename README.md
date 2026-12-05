# CodeAlpha_framewise - Framewise

Framewise is a browser-based object detection and tracking studio. Use your webcam or upload a video to identify 80 object types with YOLOX-S. View bounding boxes, confidence scores, live object counts, and tracking IDs. Video is processed locally with OpenCV.js and ONNX Runtime, so your footage stays on your device.

Built with React, TypeScript, OpenCV.js, and ONNX Runtime Web. Webcam and local-video frames are processed on your device and are never uploaded to a server.

## Features

- Live webcam input and local video-file playback
- YOLOX-S pretrained on COCO with 80 object classes
- Adjustable confidence threshold and visible inference FPS
- Bounding boxes with class, confidence, and stable tracking IDs
- SORT-style IoU association, with short missed-detection tolerance
- WebAssembly CPU inference with no server-side video processing
- Responsive dashboard with scene counts and active-track details

## Run locally

Requirements: Node.js 20+ and a modern browser. Webcam access requires `localhost` or HTTPS and user permission.

```bash
npm install
npm run dev
```

Open the Vite URL shown in the terminal. Use **Start webcam** or switch to **Video file** and choose a local video. On first start, the app downloads the 35 MB YOLOX-S ONNX model from OpenCV Zoo; model inference then runs in the browser.

To create a production build:

```bash
npm run build
npm run preview
```

## Host on GitHub Pages

The GitHub Actions workflow builds and deploys the site whenever changes are pushed to `main`. In the repository, set **Settings → Pages → Build and deployment → Source** to **GitHub Actions**. The public site is served at:

`https://divyadharshini-creator.github.io/CodeAlpha_framewise/`

The YOLOX-S model downloads the first time detection starts. Webcam and video frames remain on the visitor's device.

## Model and licenses

The pretrained YOLOX-S COCO model is provided by [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox) under Apache-2.0. OpenCV.js is Apache-2.0 and ONNX Runtime Web is MIT. The model is loaded from OpenCV Zoo at runtime and is not included in this repository.

## Privacy and limitations

Frames remain local to the browser. The ONNX model is downloaded from OpenCV Zoo when needed. Detection speed depends on the device and browser; inference uses WebAssembly CPU. Tracking IDs are temporary and reset when a new input is started.
