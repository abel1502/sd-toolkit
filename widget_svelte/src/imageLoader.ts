import type { Experimental } from "./anywidget.svelte";
import { invoke } from "./anywidget.svelte";

/** A video that wasn't sent in full because it's too large. See `DeferredVideo` on the Python side. */
export interface DeferredVideo {
  size: number;
  duration: number | null;
}

export interface LoadedImage {
  /** Identifies the version of the file. See `image_key` on the Python side. */
  key: string;
  url: string;
  /** E.g. `video/mp4` for videos. */
  mime: string;
  /** If set, `url` is only the first frame of the video. Request it with `full: true` to get the video itself. */
  deferred: DeferredVideo | null;
}

type ImageOptions = { thumbnail?: number, full?: boolean, compatible?: boolean };
export type ImageRequest = ({ idx: number } | { path: string }) & ImageOptions;

interface Entry {
  promise: Promise<LoadedImage>;
  url?: string;
  /** Set once the entry leaves the cache. A URL created after that is revoked right away. */
  evicted?: boolean;
}

/**
 * Fetches images from Python (as binary buffers) and caches them as object URLs.
 */
export class ImageLoader {
  #experimental: Experimental;
  #maxEntries: number;
  // Map preserves insertion order, which is used for LRU eviction
  #cache = new Map<string, Entry>();

  constructor(experimental: Experimental, { maxEntries = 24 }: { maxEntries?: number } = {}) {
    this.#experimental = experimental;
    this.#maxEntries = maxEntries;
  }

  /**
   * @param expectedKey If specified, a cached image with a different key is considered stale.
   */
  load(request: ImageRequest, expectedKey?: string): Promise<LoadedImage> {
    const cacheKey = JSON.stringify(request);

    const cached = this.#cache.get(cacheKey);
    if (cached) {
      this.#cache.delete(cacheKey);
      this.#cache.set(cacheKey, cached);

      return cached.promise.then(
        (result) => {
          if (expectedKey === undefined || result.key === expectedKey) {
            return result;
          }
          this.#evict(cacheKey, cached);
          return this.load(request, expectedKey);
        },
        () => {
          // Retry failures
          this.#evict(cacheKey, cached);
          return this.load(request, expectedKey);
        },
      );
    }

    const entry: Entry = {
      promise: invoke<{ key: string, mime: string, deferred: DeferredVideo | null }>(this.#experimental, "get_image", request)
        .then(([{ key, mime, deferred }, [buffer]]) => {
          // Buffers received from the kernel are never shared
          const url = URL.createObjectURL(new Blob([buffer as DataView<ArrayBuffer>], { type: mime }));
          entry.url = url;
          if (entry.evicted) {
            // Note: Only happens after `dispose` (pending entries aren't trimmed), so nobody displays it anymore
            URL.revokeObjectURL(url);
          }
          return { key, url, mime, deferred: deferred ?? null };
        }),
    };

    entry.promise.catch(() => this.#evict(cacheKey, entry));

    this.#cache.set(cacheKey, entry);
    // Note: The entry that just arrived is kept, since it's about to be displayed
    entry.promise.then(() => this.#trim(entry), () => {});
    this.#trim();

    return entry.promise;
  }

  /** Loads an image in the background, ignoring errors. */
  prefetch(request: ImageRequest) {
    this.load(request).catch(() => {});
  }

  dispose() {
    for (const [cacheKey, entry] of [...this.#cache]) {
      this.#evict(cacheKey, entry);
    }
  }

  #evict(cacheKey: string, entry: Entry) {
    if (this.#cache.get(cacheKey) === entry) {
      this.#cache.delete(cacheKey);
    }
    entry.evicted = true;
    if (entry.url) {
      URL.revokeObjectURL(entry.url);
    }
  }

  #trim(keep?: Entry) {
    // Note: Pending entries are kept (someone may be waiting for them), so the cache can exceed the limit for a while
    for (const [cacheKey, entry] of [...this.#cache]) {
      if (this.#cache.size <= this.#maxEntries) break;
      if (entry.url && entry !== keep) this.#evict(cacheKey, entry);
    }
  }
}
