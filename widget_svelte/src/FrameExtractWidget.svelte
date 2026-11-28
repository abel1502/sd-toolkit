<script lang="ts">
  import IconImagePlus from "@lucide/svelte/icons/image-plus";
  import IconTrash from "@lucide/svelte/icons/trash-2";
  import IconLock from "@lucide/svelte/icons/lock";
  import IconChevronLeft from "@lucide/svelte/icons/chevron-left";
  import IconChevronRight from "@lucide/svelte/icons/chevron-right";
  import IconLoader from "@lucide/svelte/icons/loader-circle";
  import { onDestroy, untrack } from "svelte";
  import type { WidgetProps } from "./anywidget.svelte";
  import { useTrait, sendMessage, invoke } from "./anywidget.svelte";
  import { Notifier, ActionStatus } from "./notifier.svelte";
  import { ImageLoader } from "./imageLoader";
  import type { Shortcut } from "./hotkeys";
  import type { ViewerTraits } from "./types";
  import { TwoStepConfirm } from "./confirm.svelte";
  import Viewer from "./Viewer.svelte";
  import Thumbnail from "./Thumbnail.svelte";
  import Button from "./Button.svelte";

  interface FrameInfo {
    path: string;
    frame: number;
    /** Only the frames extracted in this widget can be deleted. */
    locked: boolean;
    key: string;
  };

  type Traits = ViewerTraits & {
    frame_times: number[];
    frames: FrameInfo[];
  };

  // These mustn't ever change, so we get rid of reactivity here.
  let _props: WidgetProps<Traits> = $props();
  let { model, experimental } = untrack(() => _props);

  const loader = new ImageLoader(experimental, { maxEntries: 64 });
  onDestroy(() => loader.dispose());

  const imageKey = useTrait(model, "image_key");
  const frameTimes = useTrait(model, "frame_times");
  const frames = useTrait(model, "frames");

  let frameCount = $derived(frameTimes.value.length);
  let current: number = $state(0);
  let currentTime = $derived(frameTimes.value[current] ?? 0);
  let extracted = $derived(frames.value.find(frame => frame.frame == current) ?? null);

  // Start at the first frame when switching images
  $effect(() => {
    imageKey.value;
    current = 0;
  });

  // Frame previews. Only one request is in flight at a time, so that scrubbing doesn't queue up decoding work:
  // when it finishes, the latest requested frame is loaded next.
  let frameUrl: string | null = $state(null);
  let frameError: string | null = $state(null);
  let shownFrame: string = $state("");
  let inFlight = false;

  function frameId(key: string, frame: number): string {
    return `${key}|${frame}`;
  }

  async function loadFrame() {
    if (inFlight) return;

    const key = imageKey.value;
    const frame = current;
    const id = frameId(key, frame);
    if (!key || id == shownFrame) return;

    inFlight = true;
    try {
      const [, [buffer]] = await invoke<{ key: string, mime: string }>(experimental, "get_frame", { frame });
      const url = URL.createObjectURL(new Blob([buffer as DataView<ArrayBuffer>]));
      if (frameUrl) URL.revokeObjectURL(frameUrl);
      frameUrl = url;
      frameError = null;
      shownFrame = id;
    } catch (e) {
      frameError = String(e);
      shownFrame = id;
    } finally {
      inFlight = false;
    }

    // The frame (or the image) may have changed in the meantime
    if (frameId(imageKey.value, current) != shownFrame) {
      loadFrame();
    }
  }

  $effect(() => {
    imageKey.value;
    current;
    untrack(() => loadFrame());
  });

  onDestroy(() => { if (frameUrl) URL.revokeObjectURL(frameUrl); });

  let loadingFrame = $derived(frameId(imageKey.value, current) != shownFrame);

  function step(delta: number) {
    if (frameCount == 0) return;
    current = Math.max(0, Math.min(current + delta, frameCount - 1));
  }

  const notifier = new Notifier();
  const extractStatus = new ActionStatus(notifier);

  function extract() {
    if (frameCount == 0 || extracted) return;
    extractStatus.run(invoke(experimental, "extract_frame", { frame: current }));
  }

  const confirmDelete = new TwoStepConfirm<string>();

  function deleteFrame(frame: FrameInfo) {
    if (confirmDelete.request(frame.path)) {
      sendMessage(model, "delete_frame", { path: frame.path });
    }
  }

  const shortcuts: Shortcut[] = [
    { code: "KeyF", callback: extract },
    { code: "Comma", callback: () => step(-1), repeat: true },
    { code: "Period", callback: () => step(1), repeat: true },
    { code: "Comma", modifiers: ["shift"], callback: () => step(-10), repeat: true },
    { code: "Period", modifiers: ["shift"], callback: () => step(10), repeat: true },
  ];
</script>

<Viewer
  {model}
  {experimental}
  {loader}
  {notifier}
  {shortcuts}
  loadImage={false}
  help={[
    { keys: [[","], ["."]], text: "previous/next frame" },
    { keys: [["Shift", ","], ["Shift", "."]], text: "10 frames back/forward" },
    { keys: [["F"]], text: "extract the frame" },
  ]}
>
  {#snippet imageContent()}
    {#if frameUrl}
      <img src={frameUrl} alt="Frame {current}" class="w-full h-full object-contain aspect-square" />
    {:else if frameError}
      <span class="text-red-500 text-sm text-center p-4 break-all">{frameError}</span>
    {/if}
    {#if loadingFrame}
      <div class="absolute top-0 left-0 m-2 text-gray-500" title="Loading the frame">
        <IconLoader class="w-6 h-6 animate-spin" />
      </div>
    {/if}
  {/snippet}

  {#snippet side()}
    <div class="flex flex-col gap-2">
      <div class="flex flex-row items-baseline justify-between text-sm text-slate-600">
        <span class="font-semibold">Frame {current + 1} / {frameCount}</span>
        <span class="tabular-nums">{currentTime.toFixed(2)} s</span>
      </div>
      <input
        type="range"
        class="w-full accent-amber-600"
        min="0"
        max={Math.max(0, frameCount - 1)}
        bind:value={current}
        disabled={frameCount == 0}
      />
      <div class="flex flex-row flex-wrap items-center gap-2">
        <Button icon={IconChevronLeft} onclick={() => step(-1)} title="Previous frame (,)" disabled={current <= 0}></Button>
        <Button icon={IconChevronRight} onclick={() => step(1)} title="Next frame (.)" disabled={current >= frameCount - 1}></Button>
        <Button
          variant="primary"
          icon={IconImagePlus}
          status={extractStatus.state}
          onclick={extract}
          disabled={frameCount == 0 || extracted !== null}
          title={extracted ? "This frame is extracted already" : undefined}
        >
          Extract frame
        </Button>
      </div>
    </div>

    <span class="text-sm font-semibold text-slate-600">Extracted frames ({frames.value.length})</span>

    <div class="flex flex-row flex-wrap gap-3">
      {#each frames.value as frame (frame.path)}
        <div class="flex flex-col gap-1 w-28">
          <button
            class={["rounded-md", frame.frame == current && "ring-2 ring-amber-500"]}
            title="Go to frame {frame.frame + 1}"
            onclick={() => { current = frame.frame; }}
          >
            {#if frame.key}
              <Thumbnail {loader} path={frame.path} imageKey={frame.key} size={112} />
            {:else}
              <div class="w-28 h-28 grid place-items-center text-xs text-red-500 bg-gray-100 rounded-md border border-gray-300">Missing</div>
            {/if}
          </button>
          <span class="text-xs text-slate-600">
            Frame {frame.frame + 1} <span class="text-slate-400">({(frameTimes.value[frame.frame] ?? 0).toFixed(2)} s)</span>
          </span>
          {#if frame.locked}
            <span class="flex flex-row items-center gap-1 text-xs text-gray-400" title="Not made in this widget, so it can't be changed here">
              <IconLock class="w-3 h-3" /> Locked
            </span>
          {:else}
            <Button
              size="sm"
              variant={confirmDelete.pending == frame.path ? "confirm-danger" : "danger"}
              icon={IconTrash}
              onclick={() => deleteFrame(frame)}
            >
              {confirmDelete.pending == frame.path ? "Sure?" : "Delete"}
            </Button>
          {/if}
        </div>
      {:else}
        <span class="text-sm text-gray-400">None yet</span>
      {/each}
    </div>
  {/snippet}
</Viewer>
