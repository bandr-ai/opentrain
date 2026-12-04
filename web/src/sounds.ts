// Playback and the saved preference. The decision of *whether* to play lives in notifyPolicy.ts.
// Files: /sounds/reply-complete.mp3 and /sounds/needs-input.mp3 (see web/public/sounds/NOTICE.txt).

import { createWatch, note, resetWatch, type Cue, type HearCtx } from "./notifyPolicy";

const KEY = "ot.sounds";

export type SoundSettings = { mode: HearCtx["mode"]; volume: number };

export const DEFAULT_SOUNDS: SoundSettings = { mode: "all", volume: 0.7 };

const SRC: Record<Cue, string> = {
  "reply-complete": "/sounds/reply-complete.mp3",
  "needs-input": "/sounds/needs-input.mp3",
};

export function loadSettings(): SoundSettings {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return { ...DEFAULT_SOUNDS };
    const p = JSON.parse(raw) as Partial<SoundSettings>;
    const mode = p.mode === "off" || p.mode === "background" || p.mode === "all" ? p.mode : DEFAULT_SOUNDS.mode;
    const volume = typeof p.volume === "number" && p.volume >= 0 && p.volume <= 1 ? p.volume : DEFAULT_SOUNDS.volume;
    return { mode, volume };
  } catch {
    return { ...DEFAULT_SOUNDS };
  }
}

export function saveSettings(s: SoundSettings) {
  try { localStorage.setItem(KEY, JSON.stringify({ mode: s.mode, volume: s.volume })); } catch { /* private mode */ }
}

type Clip = HTMLAudioElement & { _unlock?: object | null };

const clips = new Map<Cue, Clip>();
let unlocked = false;
const watch = createWatch();

function clip(cue: Cue): Clip {
  let a = clips.get(cue);
  if (!a) {
    a = new Audio(SRC[cue]) as Clip;
    a.preload = "auto";
    clips.set(cue, a);
  }
  return a;
}

/** Call from a click or keypress. Browsers ignore later play() until a gesture has started audio. */
export function armAudio(): void {
  if (unlocked) return;
  for (const cue of Object.keys(SRC) as Cue[]) {
    const a = clip(cue);
    const token = {};
    a._unlock = token;
    a.volume = 0;
    const p = a.play();
    if (!p) { unlocked = true; continue; }
    p.then(() => {
      if (a._unlock !== token) return; // a real play started; don't pause it
      a.pause();
      a.currentTime = 0;
      unlocked = true;
    }).catch(() => { /* still locked, or no device: the next gesture tries again */ });
  }
}

export function playCue(cue: Cue, volume: number): void {
  const a = clip(cue);
  a._unlock = null;
  try {
    a.pause();
    a.currentTime = 0;
    a.volume = Math.min(1, Math.max(0, volume));
    const p = a.play();
    if (p) p.catch(() => { /* autoplay rejected, or the file is missing: stay quiet */ });
  } catch { /* a thrown play() is the same as a rejection */ }
}

/** Settings preview: always tries to play, including when sounds are off, at the saved volume. */
export function preview(cue: Cue): void {
  armAudio();
  playCue(cue, loadSettings().volume);
}

export function resetSoundWatch(): void {
  resetWatch(watch);
}

/** Live server event. Selected chat and focus are read at the moment the event arrives, not at render. */
export function hear(event: { type: string; data?: Record<string, any> }, selectedId: string | null): void {
  const settings = loadSettings();
  const cue = note(watch, event, {
    selectedId,
    hidden: document.hidden,
    focused: typeof document.hasFocus === "function" ? document.hasFocus() : true,
    mode: settings.mode,
  });
  if (cue) playCue(cue, settings.volume);
}
