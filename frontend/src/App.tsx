import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity, ArrowUpRight, Boxes, Camera, Check, CircleDot, Cpu, FileVideo,
  Gauge, Pause, Play, ScanLine, ShieldCheck, Sparkles, Square, Upload, X, Zap,
} from 'lucide-react';
import type { Detection, Detector } from './vision/detector';
import { SortStyleTracker, type TrackedDetection } from './vision/sortTracker';

type SourceMode = 'camera' | 'file';
type VideoSize = { width: number; height: number };
type Count = { label: string; count: number };

function waitForVideo(video: HTMLVideoElement): Promise<void> {
  if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && video.videoWidth > 0) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const timer = window.setTimeout(() => {
      cleanUp();
      reject(new Error('The video did not start in time. Try a different camera or video file.'));
    }, 15000);
    const loaded = () => {
      cleanUp();
      resolve();
    };
    const failed = () => {
      cleanUp();
      reject(new Error('This video could not be opened by your browser.'));
    };
    const cleanUp = () => {
      window.clearTimeout(timer);
      video.removeEventListener('loadeddata', loaded);
      video.removeEventListener('error', failed);
    };
    video.addEventListener('loadeddata', loaded, { once: true });
    video.addEventListener('error', failed, { once: true });
  });
}

function getErrorMessage(error: unknown): string {
  if (error instanceof DOMException && error.name === 'NotAllowedError') {
    return 'Camera permission was denied. Allow camera access in your browser and retry.';
  }
  if (error instanceof DOMException && error.name === 'NotFoundError') {
    return 'No camera was found. Connect a webcam or select a video file instead.';
  }
  return error instanceof Error ? error.message : 'Something went wrong while starting detection.';
}

function drawBoxes(canvas: HTMLCanvasElement, video: HTMLVideoElement, tracks: TrackedDetection[]) {
  const width = video.videoWidth;
  const height = video.videoHeight;
  if (!width || !height) return;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const context = canvas.getContext('2d');
  if (!context) return;
  context.clearRect(0, 0, width, height);
  const lineWidth = Math.max(2, width / 500);
  context.lineWidth = lineWidth;
  context.font = `600 ${Math.max(14, width / 55)}px Inter, Arial, sans-serif`;
  context.textBaseline = 'middle';

  for (const track of tracks) {
    const color = `hsl(${(track.trackId * 67) % 360} 88% 62%)`;
    const label = `${track.label}  #${track.trackId}`;
    const confidence = `${Math.round(track.confidence * 100)}%`;
    const badge = `${label}  ·  ${confidence}`;
    const textWidth = context.measureText(badge).width;
    const labelHeight = Math.max(24, width / 32);
    const labelY = Math.max(0, track.y - labelHeight);
    context.strokeStyle = color;
    context.strokeRect(track.x, track.y, track.width, track.height);
    context.globalAlpha = 0.1;
    context.fillStyle = color;
    context.fillRect(track.x, track.y, track.width, track.height);
    context.globalAlpha = 1;
    context.fillStyle = color;
    context.fillRect(track.x, labelY, textWidth + 18, labelHeight);
    context.fillStyle = '#11131a';
    context.fillText(badge, track.x + 9, labelY + labelHeight / 2);
  }
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const fileUrlRef = useRef<string | null>(null);
  const detectorRef = useRef<Detector | null>(null);
  const trackerRef = useRef(new SortStyleTracker());
  const [sourceMode, setSourceMode] = useState<SourceMode>('camera');
  const [running, setRunning] = useState(false);
  const [paused, setPaused] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [modelStatus, setModelStatus] = useState('Model is ready on demand');
  const [modelProgress, setModelProgress] = useState(0);
  const [provider, setProvider] = useState('');
  const [confidence, setConfidence] = useState(0.35);
  const [detections, setDetections] = useState<Detection[]>([]);
  const [tracks, setTracks] = useState<TrackedDetection[]>([]);
  const [fps, setFps] = useState(0);
  const [videoSize, setVideoSize] = useState<VideoSize | null>(null);
  const [fileName, setFileName] = useState('');

  const counts = useMemo<Count[]>(() => {
    const tally = new Map<string, number>();
    for (const item of detections) tally.set(item.label, (tally.get(item.label) || 0) + 1);
    return [...tally.entries()].map(([label, count]) => ({ label, count })).sort((a, b) => b.count - a.count);
  }, [detections]);

  function releaseSource() {
    setRunning(false);
    setPaused(false);
    streamRef.current?.getTracks().forEach(track => track.stop());
    streamRef.current = null;
    const video = videoRef.current;
    if (video) {
      video.pause();
      video.srcObject = null;
      video.removeAttribute('src');
      video.load();
    }
    if (fileUrlRef.current) URL.revokeObjectURL(fileUrlRef.current);
    fileUrlRef.current = null;
    setFileName('');
    setVideoSize(null);
    setDetections([]);
    setTracks([]);
    setFps(0);
    trackerRef.current.reset();
    const canvas = overlayRef.current;
    canvas?.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height);
  }

  useEffect(() => () => {
    streamRef.current?.getTracks().forEach(track => track.stop());
    if (fileUrlRef.current) URL.revokeObjectURL(fileUrlRef.current);
    detectorRef.current?.dispose();
  }, []);

  async function prepareDetector() {
    const { loadDetector } = await import('./vision/detector');
    const detector = await loadDetector((message, progress) => {
      setModelStatus(message);
      setModelProgress(progress);
    });
    detectorRef.current = detector;
    setProvider(detector.provider);
  }

  async function startCamera() {
    setError('');
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Camera access is not available. Use a modern browser on localhost or HTTPS, or choose a video file.');
      return;
    }
    releaseSource();
    setSourceMode('camera');
    setLoading(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'environment' },
      });
      streamRef.current = stream;
      const video = videoRef.current;
      if (!video) throw new Error('The video preview is not ready.');
      video.srcObject = stream;
      await waitForVideo(video);
      await video.play();
      setVideoSize({ width: video.videoWidth, height: video.videoHeight });
      await prepareDetector();
      trackerRef.current.reset();
      setPaused(false);
      setRunning(true);
    } catch (reason) {
      streamRef.current?.getTracks().forEach(track => track.stop());
      streamRef.current = null;
      releaseSource();
      setError(getErrorMessage(reason));
    } finally {
      setLoading(false);
    }
  }

  async function startFile(file: File | undefined) {
    if (!file) return;
    if (!file.type.startsWith('video/')) {
      setError('Choose a video file, such as MP4, WebM, or MOV.');
      return;
    }
    releaseSource();
    setError('');
    setSourceMode('file');
    setLoading(true);
    setFileName(file.name);
    try {
      const video = videoRef.current;
      if (!video) throw new Error('The video preview is not ready.');
      const url = URL.createObjectURL(file);
      fileUrlRef.current = url;
      video.src = url;
      await waitForVideo(video);
      setVideoSize({ width: video.videoWidth, height: video.videoHeight });
      await prepareDetector();
      await video.play();
      trackerRef.current.reset();
      setPaused(false);
      setRunning(true);
    } catch (reason) {
      releaseSource();
      setError(getErrorMessage(reason));
    } finally {
      setLoading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  }

  function togglePause() {
    const video = videoRef.current;
    if (!video || !running) return;
    if (paused) void video.play();
    else video.pause();
    setPaused(value => !value);
  }

  useEffect(() => {
    if (!running || paused) return undefined;
    let cancelled = false;
    let frameId = 0;
    let inferenceActive = false;
    let lastInference = 0;

    const tick = (time: number) => {
      if (cancelled) return;
      const video = videoRef.current;
      if (!video || video.ended) {
        if (video?.ended) setRunning(false);
        return;
      }
      if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && !inferenceActive && time - lastInference > 120) {
        inferenceActive = true;
        lastInference = time;
        const startedAt = performance.now();
        void (async () => {
          try {
            const detector = detectorRef.current;
            if (!detector) throw new Error('The detector is not initialized. Stop and start detection again.');
            const found = await detector.detect(video, confidence);
            if (cancelled) return;
            const tracked = trackerRef.current.update(found);
            setDetections(found);
            setTracks(tracked);
            drawBoxes(overlayRef.current!, video, tracked);
            const elapsed = Math.max(1, performance.now() - startedAt);
            setFps(current => current ? current * 0.7 + (1000 / elapsed) * 0.3 : 1000 / elapsed);
          } catch (reason) {
            if (!cancelled) {
              setError(getErrorMessage(reason));
              setRunning(false);
              streamRef.current?.getTracks().forEach(track => track.stop());
              streamRef.current = null;
            }
          } finally {
            inferenceActive = false;
            if (!cancelled) frameId = requestAnimationFrame(tick);
          }
        })();
        return;
      }
      frameId = requestAnimationFrame(tick);
    };

    frameId = requestAnimationFrame(tick);
    return () => {
      cancelled = true;
      cancelAnimationFrame(frameId);
    };
  }, [running, paused, confidence]);

  const liveLabel = loading ? 'INITIALIZING' : running ? (paused ? 'PAUSED' : 'LIVE DETECTION') : 'STANDBY';
  const sourceLabel = sourceMode === 'camera' ? 'Webcam input' : fileName || 'Video file';

  return (
    <div className="studio">
      <header className="topbar">
        <a className="brand" href="#" aria-label="Framewise home">
          <span className="brand-icon"><ScanLine size={21} /></span>
          <span><strong>framewise</strong><small>VISION STUDIO</small></span>
        </a>
        <div className="topbar-center"><span className="secure-dot" /> ON-DEVICE PROCESSING <span className="topbar-divider">/</span> NO VIDEO UPLOADS</div>
        <div className="topbar-right">
          <span className={`status-pill ${running && !paused ? 'is-live' : loading ? 'is-loading' : ''}`}><i />{liveLabel}</span>
          <span className="avatar">FW</span>
        </div>
      </header>

      <main className="workspace">
        <section className="page-intro">
          <div>
            <div className="eyebrow"><Sparkles size={14} /> COMPUTER VISION WORKSPACE</div>
            <h1>Object detection <span>&amp; tracking</span></h1>
            <p>See what’s in every frame. Follow objects with persistent track IDs in real time.</p>
          </div>
          <div className="model-badge"><div className="model-badge-icon"><Cpu size={17} /></div><div><b>YOLOX-S · COCO</b><span>80 object classes</span></div><Check size={16} /></div>
        </section>

        <section className="control-bar">
          <div className="source-switch" role="tablist" aria-label="Input source">
            <button className={sourceMode === 'camera' ? 'selected' : ''} onClick={() => setSourceMode('camera')} role="tab" aria-selected={sourceMode === 'camera'}>
              <Camera size={16} /> Webcam
            </button>
            <button className={sourceMode === 'file' ? 'selected' : ''} onClick={() => setSourceMode('file')} role="tab" aria-selected={sourceMode === 'file'}>
              <FileVideo size={16} /> Video file
            </button>
          </div>
          <div className="control-actions">
            {running ? <>
              <button className="button button-muted" onClick={togglePause}>{paused ? <Play size={16} /> : <Pause size={16} />}{paused ? 'Resume' : 'Pause'}</button>
              <button className="button button-stop" onClick={releaseSource}><Square size={14} fill="currentColor" /> Stop</button>
            </> : sourceMode === 'camera' ? (
              <button className="button button-primary" onClick={() => void startCamera()} disabled={loading}>
                {loading ? <span className="spinner" /> : <Camera size={16} />}
                {loading ? modelStatus : 'Start webcam'}
              </button>
            ) : (
              <>
                <input ref={fileInputRef} className="visually-hidden" type="file" accept="video/*" onChange={event => void startFile(event.target.files?.[0])} />
                <button className="button button-primary" onClick={() => fileInputRef.current?.click()} disabled={loading}>
                  {loading ? <span className="spinner" /> : <Upload size={16} />}
                  {loading ? modelStatus : 'Choose video'}
                </button>
              </>
            )}
          </div>
        </section>

        {loading && <div className="model-progress" role="status">
          <div className="progress-copy"><span>{modelStatus}</span><b>{Math.round(modelProgress * 100)}%</b></div>
          <div className="progress-track"><span style={{ width: `${Math.round(modelProgress * 100)}%` }} /></div>
          <small>The YOLOX model downloads once from OpenCV Zoo, then runs locally in your browser.</small>
        </div>}
        {error && <div className="error-banner" role="alert"><span>{error}</span><button onClick={() => setError('')} aria-label="Dismiss error"><X size={16} /></button></div>}

        <div className="dashboard-grid">
          <section className="video-card">
            <div className="video-card-head">
              <div><span className="card-kicker">LIVE VIEW</span><h2>{sourceLabel}</h2></div>
              <div className="view-meta"><span><span className={`view-dot ${running && !paused ? 'active' : ''}`} />{running ? paused ? 'Paused' : 'Analyzing' : 'Waiting for input'}</span><span>{videoSize ? `${videoSize.width} × ${videoSize.height}` : '16:9'}</span></div>
            </div>
            <div className={`video-stage ${videoSize ? 'has-video' : ''}`}>
              <video
                ref={videoRef}
                muted
                playsInline
                onLoadedMetadata={event => setVideoSize({ width: event.currentTarget.videoWidth, height: event.currentTarget.videoHeight })}
                onEnded={() => { setRunning(false); setPaused(false); }}
                aria-label="Video input preview"
              />
              <canvas ref={overlayRef} aria-hidden="true" />
              {!videoSize && <div className="empty-stage">
                <div className="empty-orbit"><div><ScanLine size={29} /></div><span /><span /></div>
                <h3>Your vision workspace is ready</h3>
                <p>Start your webcam or load a video to see objects detected and tracked.</p>
                <div className="stage-shortcuts"><span><Camera size={13} /> CAMERA</span><span><FileVideo size={13} /> VIDEO</span></div>
              </div>}
              <div className="stage-label"><CircleDot size={13} /> {running && !paused ? 'PROCESSING FRAME' : 'PREVIEW'}</div>
              {running && <div className="stage-counter">{tracks.length} TRACK{tracks.length === 1 ? '' : 'S'}</div>}
              {loading && <div className="stage-loading"><span className="spinner" />{modelStatus}</div>}
            </div>
            <div className="video-card-foot">
              <div className="foot-source"><span className="source-dot" />{sourceMode === 'camera' ? 'Camera stream' : 'Local video'}<span className="foot-separator">·</span>Framewise local inference</div>
              <div className="foot-fps"><Activity size={14} />{fps.toFixed(1)} <span>FPS</span></div>
            </div>
          </section>

          <aside className="insights-column">
            <section className="stats-row">
              <div className="stat-card stat-lime"><span className="stat-icon"><Boxes size={17} /></span><small>OBJECTS NOW</small><strong>{detections.length.toString().padStart(2, '0')}</strong><span className="stat-foot">in current frame</span></div>
              <div className="stat-card stat-purple"><span className="stat-icon"><Activity size={17} /></span><small>ACTIVE TRACKS</small><strong>{tracks.length.toString().padStart(2, '0')}</strong><span className="stat-foot">unique IDs</span></div>
            </section>

            <section className="insight-card">
              <div className="card-head"><div><span className="card-kicker">SCENE BREAKDOWN</span><h2>Detected objects</h2></div><span className="count-chip">{counts.length} TYPES</span></div>
              {counts.length ? <div className="object-list">
                {counts.slice(0, 6).map(item => (
                  <div className="object-row" key={item.label}>
                    <span className="object-bullet" style={{ background: objectColor(item.label) }} />
                    <span className="object-name">{item.label}</span>
                    <span className="object-count">{item.count}</span>
                    <div className="object-bar"><span style={{ width: `${Math.max(14, (item.count / Math.max(...counts.map(count => count.count))) * 100)}%`, background: objectColor(item.label) }} /></div>
                  </div>
                ))}
              </div> : <div className="empty-list"><div className="empty-list-icon"><Boxes size={18} /></div><span>Detected objects will appear here.</span></div>}
            </section>

            <section className="insight-card tracks-card">
              <div className="card-head"><div><span className="card-kicker">IDENTITY CONTINUITY</span><h2>Tracking IDs</h2></div><span className="count-chip">{tracks.length} ACTIVE</span></div>
              {tracks.length ? <div className="track-list">
                {tracks.slice(0, 5).map(track => (
                  <div className="track-row" key={track.trackId}>
                    <span className="track-avatar" style={{ color: objectColor(track.label), background: `${objectColor(track.label)}19` }}>#{track.trackId}</span>
                    <span className="track-name">{track.label}<small>{Math.round(track.confidence * 100)}% confidence</small></span>
                    <span className="track-live"><i />LIVE</span>
                  </div>
                ))}
              </div> : <div className="empty-list compact"><div className="empty-list-icon"><CircleDot size={17} /></div><span>Track IDs lock on when an object is found.</span></div>}
            </section>
          </aside>
        </div>

        <section className="bottom-grid">
          <div className="settings-card">
            <div className="settings-title"><span className="settings-icon"><Gauge size={17} /></span><div><b>Detection settings</b><small>Fine-tune what counts as a match</small></div></div>
            <label className="confidence-setting" htmlFor="confidence">
              <span>Confidence threshold</span><strong>{Math.round(confidence * 100)}%</strong>
              <input
                id="confidence"
                type="range"
                min="0.15"
                max="0.8"
                step="0.05"
                value={confidence}
                style={{ background: `linear-gradient(90deg, #c7f36b 0%, #c7f36b ${((confidence - 0.15) / 0.65) * 100}%, #363a46 ${((confidence - 0.15) / 0.65) * 100}%, #363a46 100%)` }}
                onChange={event => setConfidence(Number(event.target.value))}
              />
              <span className="range-hints"><small>More detections</small><small>Higher accuracy</small></span>
            </label>
          </div>
          <div className="privacy-card">
            <div className="privacy-icon"><ShieldCheck size={20} /></div>
            <div><b>Your video stays yours.</b><p>Frames are processed on this device. Nothing is uploaded or stored.</p></div>
            <Zap className="privacy-zap" size={17} />
          </div>
        </section>

        <footer className="app-footer">
          <span>FRAMEWISE <i>·</i> OBJECT DETECTION STUDIO</span>
          <span><span className="footer-dot" />{provider || 'YOLOX-S · ONNX Runtime Web · OpenCV.js'}</span>
        </footer>
      </main>
      <a className="help-button" href="https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox" target="_blank" rel="noreferrer" aria-label="YOLOX model information"><ArrowUpRight size={16} /></a>
    </div>
  );
}

function objectColor(label: string): string {
  let hash = 0;
  for (const character of label) hash = (hash * 31 + character.charCodeAt(0)) | 0;
  return `hsl(${Math.abs(hash) % 360} 68% 58%)`;
}
