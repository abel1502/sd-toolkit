<script lang="ts">
  import type { Snippet } from "svelte";
  import IconLoader from "@lucide/svelte/icons/loader-circle";
  import IconCheck from "@lucide/svelte/icons/check";
  import IconAlert from "@lucide/svelte/icons/circle-alert";
  import IconPlay from "@lucide/svelte/icons/play";
  import { fade } from "svelte/transition";

  import type { ImageButton, MarkStyle } from "./types";
  import type { Notice } from "./notifier.svelte";
  import type { DeferredVideo } from "./imageLoader";
  import { videoSettings } from "./videoSettings";

  interface Props {
    url: string | null;
    /** The mime type of `url`. Videos are shown with a player. */
    mime?: string;
    /** If set, `url` is only the first frame of this video, and a play button loads it (see `onplay`). */
    deferred?: DeferredVideo | null;
    onplay?: () => void;
    /** Called when the browser can't play the video (e.g. its format or codec isn't supported). */
    onvideoerror?: () => void;
    loading?: boolean;
    error?: string | null;
    badge?: MarkStyle | null;
    buttons?: ImageButton[];
    /** A status message shown over the image (e.g. when an action fails). */
    notice?: Notice | null;
    /** Replaces the plain `<img>`. */
    content?: Snippet;
    class?: string;
  };

  let {
    url,
    mime = "",
    deferred = null,
    onplay,
    onvideoerror,
    loading = false,
    error = null,
    badge = null,
    buttons = [],
    notice = null,
    content,
    class: extraClass = "",
  }: Props = $props();

  function formatSize(bytes: number): string {
    const units = ["B", "KB", "MB", "GB"];
    let value = bytes;
    let unit = 0;
    while (value >= 1024 && unit < units.length - 1) {
      value /= 1024;
      unit++;
    }
    return `${value.toFixed(unit == 0 ? 0 : 1)} ${units[unit]}`;
  }

  function formatDuration(seconds: number): string {
    const minutes = Math.floor(seconds / 60);
    const rest = Math.floor(seconds % 60);
    return `${minutes}:${rest.toString().padStart(2, "0")}`;
  }
</script>

<div class={[
  "relative grid place-items-center aspect-square bg-gray-100 rounded-lg border border-gray-300 overflow-hidden",
  extraClass,
]}>
  {#if content}
    {@render content()}
  {:else if url && mime.startsWith("video/")}
    <!-- svelte-ignore a11y_media_has_caption -->
    <!-- Note: `muted` is bound, so that changing it with the native controls is remembered too -->
    <video
      src={url}
      class="w-full h-full object-contain aspect-square"
      controls
      loop={$videoSettings.loop}
      autoplay={$videoSettings.autoplay}
      bind:muted={$videoSettings.muted}
      onerror={onvideoerror}
      onloadedmetadata={(event) => {
        // Note: Browsers may "play" a video whose codec they don't support without an error, showing nothing
        if (event.currentTarget.videoWidth == 0) onvideoerror?.();
      }}
    ></video>
  {:else if url}
    <img src={url} alt="Preview" class="w-full h-full object-contain aspect-square"/>
    {#if deferred}
      <button
        class="absolute inset-0 m-auto w-fit h-fit flex flex-col items-center gap-1 text-white disabled:opacity-60 group"
        title="Load and play the video"
        disabled={loading}
        onclick={onplay}
      >
        <span class="grid place-items-center w-16 h-16 rounded-full bg-black/50 group-hover:bg-black/70 transition-colors">
          <IconPlay class="w-8 h-8 ml-1" fill="currentColor" />
        </span>
        <span class="px-2 py-0.5 rounded-full bg-black/50 text-xs tabular-nums">
          {deferred.duration !== null ? `${formatDuration(deferred.duration)} · ` : ""}{formatSize(deferred.size)}
        </span>
      </button>
    {/if}
  {:else if error}
    <span class="text-red-500 text-sm text-center p-4 break-all">{error}</span>
  {:else if !loading}
    <span class="text-gray-400 text-sm text-center">No Image</span>
  {/if}

  {#if loading}
    <div class="absolute top-0 left-0 m-2 text-gray-500" title="Loading">
      <IconLoader class="w-6 h-6 animate-spin" />
    </div>
  {/if}

  {#if badge}
    <div
      class="absolute top-0 right-0 m-1.5 px-2 py-0.5 rounded-full text-xs font-semibold text-white shadow-sm"
      style:background-color={badge.color}
    >
      {badge.label}
    </div>
  {/if}

  {#if notice}
    <div
      class={[
        "absolute bottom-10 left-0 m-2 max-w-[calc(100%-1rem)] flex flex-row items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs shadow-sm ring-1 whitespace-pre-wrap break-words",
        notice.kind == "error" ? "bg-red-50 text-red-700 ring-red-200" : "bg-white/90 text-slate-700 ring-slate-200",
      ]}
      transition:fade={{ duration: 150 }}
    >
      {#if notice.kind == "pending"}
        <IconLoader class="w-3.5 h-3.5 shrink-0 animate-spin" />
      {:else if notice.kind == "success"}
        <IconCheck class="w-3.5 h-3.5 shrink-0 text-emerald-600" />
      {:else}
        <IconAlert class="w-3.5 h-3.5 shrink-0" />
      {/if}
      {notice.text}
    </div>
  {/if}

  <!--
    TODO: The buttons (and the notices) cover the right end of the native video controls (the volume, fullscreen
      and menu buttons). Possible fixes:
      - Move the buttons out of the image (e.g. into a toolbar row under it), at the cost of some image height;
      - For videos, move them to the top edge (next to the badge);
      - Hide them while the pointer is over the bottom part of a video (the native controls show on hover too).
  -->
  {#if buttons.length > 0}
    <div class="absolute bottom-0 right-0 px-2 py-1 bg-black/20 h-10 flex gap-2 items-center rounded-tl-lg">
      {#each buttons as { icon: Icon, title, onclick, status = "idle" }}
        <button
          class={["text-white rounded-full", status == "success" && "flash-success", status == "error" && "flash-error"]}
          {title}
          aria-busy={status == "pending"}
          {onclick}
        >
          {#if status == "pending"}
            <IconLoader class="w-6 h-6 animate-spin" />
          {:else}
            <Icon class="w-6 h-6" />
          {/if}
        </button>
      {/each}
    </div>
  {/if}
</div>

<style>
  .flash-success {
    animation: flash-success 900ms ease-out;
  }

  .flash-error {
    animation: flash-error 1500ms ease-out;
  }

  @keyframes flash-success {
    from {
      color: rgb(110 231 183);
      filter: drop-shadow(0 0 4px rgb(52 211 153));
    }
  }

  @keyframes flash-error {
    from {
      color: rgb(252 165 165);
      filter: drop-shadow(0 0 4px rgb(248 113 113));
    }
  }
</style>
