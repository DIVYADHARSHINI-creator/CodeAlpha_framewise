import cvModule from '@techstark/opencv-js';
import * as ort from 'onnxruntime-web/webgpu';
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.jsep.wasm?url';
import wasmMjsUrl from 'onnxruntime-web/ort-wasm-simd-threaded.jsep.mjs?url';

export type Detection = {
  label: string;
  classId: number;
  confidence: number;
  x: number;
  y: number;
  width: number;
  height: number;
};

type ModelProgress = (message: string, progress: number) => void;
type CvMat = {
  data: Uint8Array;
  delete: () => void;
};
type CvApi = {
  Mat: new (rows?: number, columns?: number, type?: number) => CvMat;
  imread: (canvas: HTMLCanvasElement) => CvMat;
  cvtColor: (input: CvMat, output: CvMat, conversion: number) => void;
  COLOR_RGBA2RGB: number;
  onRuntimeInitialized?: () => void;
};

const INPUT_SIZE = 640;
const CLASS_COUNT = 80;
const MODEL_URL = 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx';
const COCO_CLASSES = [
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
  'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
  'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
  'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
  'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
  'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork',
  'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli',
  'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant',
  'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
  'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book',
  'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush',
];

export type Detector = {
  detect: (video: HTMLVideoElement, threshold: number) => Promise<Detection[]>;
  dispose: () => void;
  provider: string;
};

let detectorPromise: Promise<Detector> | undefined;

export function loadDetector(onProgress: ModelProgress): Promise<Detector> {
  if (!detectorPromise) {
    detectorPromise = createDetector(onProgress).catch(error => {
      detectorPromise = undefined;
      throw error;
    });
  }
  return detectorPromise;
}

async function loadOpenCV(): Promise<CvApi> {
  const moduleOrPromise = cvModule as unknown as CvApi | Promise<CvApi>;
  const cv = await Promise.resolve(moduleOrPromise);
  if (cv.Mat) return cv;

  await new Promise<void>((resolve, reject) => {
    const timer = window.setTimeout(() => reject(new Error('OpenCV.js took too long to initialize.')), 30000);
    cv.onRuntimeInitialized = () => {
      window.clearTimeout(timer);
      resolve();
    };
  });
  return cv;
}

async function downloadModel(onProgress: ModelProgress): Promise<Uint8Array> {
  const response = await fetch(MODEL_URL);
  if (!response.ok) throw new Error(`Could not download the YOLOX model (${response.status}). Check your internet connection and retry.`);
  const total = Number(response.headers.get('content-length')) || 0;
  if (!response.body) {
    const buffer = await response.arrayBuffer();
    onProgress('Preparing YOLOX model', 0.62);
    return new Uint8Array(buffer);
  }

  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      received += value.byteLength;
      const ratio = total ? received / total : 0;
      onProgress(`Downloading YOLOX model · ${Math.round(received / 1_048_576)} MB`, 0.1 + ratio * 0.55);
    }
  }
  const model = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    model.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return model;
}

async function createDetector(onProgress: ModelProgress): Promise<Detector> {
  onProgress('Starting OpenCV.js', 0.05);
  const cv = await loadOpenCV();
  onProgress('Loading ONNX Runtime', 0.1);
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = { wasm: wasmUrl, mjs: wasmMjsUrl };

  const model = await downloadModel(onProgress);
  onProgress('Preparing YOLOX inference', 0.68);
  const session = await ort.InferenceSession.create(model, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  const provider = 'WebAssembly CPU';
  onProgress('Ready for detection', 1);

  const scratch = document.createElement('canvas');
  scratch.width = INPUT_SIZE;
  scratch.height = INPUT_SIZE;
  const context = scratch.getContext('2d', { willReadFrequently: true });
  if (!context) throw new Error('Could not create an image-processing canvas.');

  let disposed = false;
  return {
    provider,
    dispose: () => {
      if (disposed) return;
      disposed = true;
      detectorPromise = undefined;
      void session.release();
    },
    detect: async (video, threshold) => {
      const width = video.videoWidth;
      const height = video.videoHeight;
      if (!width || !height || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return [];

      const scale = Math.min(INPUT_SIZE / width, INPUT_SIZE / height);
      const resizedWidth = Math.max(1, Math.floor(width * scale));
      const resizedHeight = Math.max(1, Math.floor(height * scale));
      context.fillStyle = 'rgb(114, 114, 114)';
      context.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
      context.drawImage(video, 0, 0, resizedWidth, resizedHeight);

      const rgba = cv.imread(scratch);
      const rgb = new cv.Mat();
      try {
        cv.cvtColor(rgba, rgb, cv.COLOR_RGBA2RGB);
        const pixels = rgb.data;
        const planeSize = INPUT_SIZE * INPUT_SIZE;
        const tensorData = new Float32Array(planeSize * 3);
        for (let pixel = 0; pixel < planeSize; pixel++) {
          const rgbOffset = pixel * 3;
          tensorData[pixel] = pixels[rgbOffset];
          tensorData[planeSize + pixel] = pixels[rgbOffset + 1];
          tensorData[planeSize * 2 + pixel] = pixels[rgbOffset + 2];
        }
        const tensor = new ort.Tensor('float32', tensorData, [1, 3, INPUT_SIZE, INPUT_SIZE]);
        const outputs = await session.run({ [session.inputNames[0]]: tensor });
        const output = outputs[session.outputNames[0]];
        if (!output || !(output.data instanceof Float32Array)) throw new Error('YOLOX returned an unsupported output tensor.');
        return decodeYolox(output.dims, output.data, width, height, scale, threshold);
      } finally {
        rgba.delete();
        rgb.delete();
      }
    },
  };
}

function decodeYolox(
  dimensions: readonly number[],
  output: Float32Array,
  sourceWidth: number,
  sourceHeight: number,
  scale: number,
  threshold: number,
): Detection[] {
  const featuresLast = dimensions[dimensions.length - 1] === CLASS_COUNT + 5;
  const rowCount = featuresLast ? dimensions[dimensions.length - 2] : dimensions[dimensions.length - 1];
  const featureCount = featuresLast ? CLASS_COUNT + 5 : dimensions[dimensions.length - 2];
  if (featureCount !== CLASS_COUNT + 5 || !rowCount || output.length < rowCount * featureCount) {
    throw new Error('The downloaded model returned an unexpected output shape.');
  }
  const valueAt = (row: number, feature: number) =>
    featuresLast ? output[row * featureCount + feature] : output[feature * rowCount + row];

  const candidates: Detection[] = [];
  let anchor = 0;
  for (const stride of [8, 16, 32]) {
    const gridSize = INPUT_SIZE / stride;
    for (let gridY = 0; gridY < gridSize; gridY++) {
      for (let gridX = 0; gridX < gridSize; gridX++, anchor++) {
        if (anchor >= rowCount) break;
        const objectness = valueAt(anchor, 4);
        if (objectness < threshold) continue;

        let classId = 0;
        let classScore = 0;
        for (let candidateClass = 0; candidateClass < CLASS_COUNT; candidateClass++) {
          const score = valueAt(anchor, candidateClass + 5);
          if (score > classScore) {
            classScore = score;
            classId = candidateClass;
          }
        }
        const confidence = objectness * classScore;
        if (confidence < threshold) continue;

        const centerX = (valueAt(anchor, 0) + gridX) * stride;
        const centerY = (valueAt(anchor, 1) + gridY) * stride;
        const boxWidth = Math.exp(Math.min(valueAt(anchor, 2), 20)) * stride;
        const boxHeight = Math.exp(Math.min(valueAt(anchor, 3), 20)) * stride;
        const x = Math.max(0, (centerX - boxWidth / 2) / scale);
        const y = Math.max(0, (centerY - boxHeight / 2) / scale);
        const right = Math.min(sourceWidth, (centerX + boxWidth / 2) / scale);
        const bottom = Math.min(sourceHeight, (centerY + boxHeight / 2) / scale);
        if (right <= x || bottom <= y) continue;
        candidates.push({
          label: COCO_CLASSES[classId],
          classId,
          confidence,
          x,
          y,
          width: right - x,
          height: bottom - y,
        });
      }
    }
  }
  return suppressOverlaps(candidates, 0.45, 80);
}

function suppressOverlaps(detections: Detection[], threshold: number, maximum: number): Detection[] {
  detections.sort((left, right) => right.confidence - left.confidence);
  const selected: Detection[] = [];
  for (const candidate of detections) {
    if (selected.some(item => item.classId === candidate.classId && intersectionOverUnion(item, candidate) > threshold)) continue;
    selected.push(candidate);
    if (selected.length >= maximum) break;
  }
  return selected;
}

function intersectionOverUnion(left: Detection, right: Detection): number {
  const overlapWidth = Math.max(0, Math.min(left.x + left.width, right.x + right.width) - Math.max(left.x, right.x));
  const overlapHeight = Math.max(0, Math.min(left.y + left.height, right.y + right.height) - Math.max(left.y, right.y));
  const overlap = overlapWidth * overlapHeight;
  return overlap / (left.width * left.height + right.width * right.height - overlap || 1);
}
