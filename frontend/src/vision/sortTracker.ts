import type { Detection } from './detector';

export type TrackedDetection = Detection & { trackId: number };
type Track = TrackedDetection & { missedFrames: number };
type Match = { trackIndex: number; detectionIndex: number; overlap: number };

export class SortStyleTracker {
  private nextId = 1;
  private tracks: Track[] = [];

  constructor(
    private readonly minimumOverlap = 0.25,
    private readonly maximumMissedFrames = 7,
  ) {}

  reset() {
    this.nextId = 1;
    this.tracks = [];
  }

  update(detections: Detection[]): TrackedDetection[] {
    const matches: Match[] = [];
    for (let trackIndex = 0; trackIndex < this.tracks.length; trackIndex++) {
      const track = this.tracks[trackIndex];
      for (let detectionIndex = 0; detectionIndex < detections.length; detectionIndex++) {
        const detection = detections[detectionIndex];
        if (track.classId !== detection.classId) continue;
        const overlap = intersectionOverUnion(track, detection);
        if (overlap >= this.minimumOverlap) matches.push({ trackIndex, detectionIndex, overlap });
      }
    }

    matches.sort((left, right) => right.overlap - left.overlap);
    const matchedTracks = new Set<number>();
    const matchedDetections = new Set<number>();
    for (const match of matches) {
      if (matchedTracks.has(match.trackIndex) || matchedDetections.has(match.detectionIndex)) continue;
      const track = this.tracks[match.trackIndex];
      Object.assign(track, detections[match.detectionIndex], { missedFrames: 0 });
      matchedTracks.add(match.trackIndex);
      matchedDetections.add(match.detectionIndex);
    }

    this.tracks = this.tracks
      .map((track, index) => matchedTracks.has(index) ? track : { ...track, missedFrames: track.missedFrames + 1 })
      .filter(track => track.missedFrames <= this.maximumMissedFrames);

    detections.forEach((detection, index) => {
      if (!matchedDetections.has(index)) this.tracks.push({ ...detection, trackId: this.nextId++, missedFrames: 0 });
    });

    return this.tracks
      .filter(track => track.missedFrames === 0)
      .map(({ missedFrames: _missedFrames, ...track }) => track);
  }
}

function intersectionOverUnion(left: Detection, right: Detection): number {
  const width = Math.max(0, Math.min(left.x + left.width, right.x + right.width) - Math.max(left.x, right.x));
  const height = Math.max(0, Math.min(left.y + left.height, right.y + right.height) - Math.max(left.y, right.y));
  const intersection = width * height;
  const union = left.width * left.height + right.width * right.height - intersection;
  return intersection / (union || 1);
}
