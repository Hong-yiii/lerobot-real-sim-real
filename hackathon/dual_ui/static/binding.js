// WHY: A question's options name objects; this keeps each option on its object's
// live tracked box frame by frame, instead of where the object was when asked.
export const BIND_IOU = 0.3;

export function iou(a, b) {
  const width = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const height = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = width * height;
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

// Returns the options to draw and the next memory; never mutates its inputs.
// memory: { [choice_id]: { trackId, box, lastSeen } }
export function bindOptions(options, detections, memory, now) {
  const byId = new Map(detections.map((d) => [d.id, d]));
  const claimed = new Set(
    options
      .map((o) => memory[o.choice_id]?.trackId ?? (o.detection_id >= 0 ? o.detection_id : null))
      .filter((id) => id != null),
  );
  const nextMemory = {};
  const drawn = options.map((option, index) => {
    const known = memory[option.choice_id];
    let trackId = known?.trackId ?? (option.detection_id >= 0 ? option.detection_id : null);
    if (trackId == null || !byId.has(trackId)) {
      // WHY: A model-drawn option, or one whose object came back under a new track id
      // (hidden by a hand for a moment), adopts the live track over its last box.
      const reference = known?.box ?? option.box;
      const match = detections
        .filter((d) => !claimed.has(d.id))
        .map((d) => ({ d, overlap: iou(reference, d.box) }))
        .filter(({ overlap }) => overlap >= BIND_IOU)
        .sort((a, b) => b.overlap - a.overlap)[0];
      if (match) {
        claimed.delete(trackId);
        trackId = match.d.id;
        claimed.add(trackId);
      }
    }
    const live = trackId != null ? byId.get(trackId) : undefined;
    const box = live?.box ?? known?.box ?? option.box;
    const lastSeen = live ? now : known?.lastSeen ?? null;
    nextMemory[option.choice_id] = { trackId, box, lastSeen };
    return {
      ...option,
      number: index + 1,
      box,
      trackId,
      state: live ? "live" : trackId != null ? "lost" : "untracked",
      lastSeen,
    };
  });
  return { drawn, memory: nextMemory };
}
