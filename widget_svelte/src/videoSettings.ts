import { writable, type Writable } from "svelte/store";

export interface VideoSettings {
  autoplay: boolean;
  loop: boolean;
  muted: boolean;
}

/**
 * Whether to convert all the videos to the formats that restricted players support (see `media.to_compatible_mp4`
 * on the Python side) before playing them. That's needed in Electron apps (VS Code in particular), whose builds of
 * Chromium may lack codecs: VS Code can't play WebM at all, nor AAC audio (the usual one in MP4s), so videos would
 * fail to load or play without sound. Elsewhere, only the videos that fail to load are converted (see `Viewer`).
 */
export const restrictedPlayer: boolean = /\bElectron\//.test(globalThis.navigator?.userAgent ?? "");

const DEFAULTS: VideoSettings = { autoplay: true, loop: true, muted: true };

/**
 * How the videos are played, shared by all the widgets and remembered in the browser's local storage.
 *
 * Stored on `globalThis` for the same reason as `enabledHotkeys` (see `hotkeys.ts`).
 */

const KEY = Symbol.for("sd_toolkit.video_settings");
const STORAGE_KEY = "sd_toolkit.video_settings";

type SettingsGlobal = typeof globalThis & Record<symbol, Writable<VideoSettings> | undefined>;

function loadSettings(): VideoSettings {
  try {
    const stored = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "{}");
    // Note: Sound is always off initially, so that a page doesn't start making noise on load
    return { ...DEFAULTS, ...stored, muted: true };
  } catch {
    return { ...DEFAULTS };
  }
}

function createSettings(): Writable<VideoSettings> {
  const store = writable(loadSettings());
  store.subscribe((settings) => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
    } catch {
      // E.g. storage disabled; the settings just aren't remembered then
    }
  });
  return store;
}

export const videoSettings: Writable<VideoSettings> =
  ((globalThis as SettingsGlobal)[KEY] ??= createSettings());
