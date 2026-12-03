<script lang="ts">
  import type { Snippet } from "svelte";
  import { onDestroy, untrack } from "svelte";
  import { SvelteSet } from "svelte/reactivity";
  import { Confetti } from "svelte-confetti";
  import { slide } from "svelte/transition";
  import IconZoomIn from "@lucide/svelte/icons/zoom-in";
  import IconInfo from "@lucide/svelte/icons/info";
  import IconSave from "@lucide/svelte/icons/save";
  import IconSaveOff from "@lucide/svelte/icons/save-off";
  import IconLayoutGrid from "@lucide/svelte/icons/layout-grid";
  import IconImage from "@lucide/svelte/icons/image";
  import IconRepeat from "@lucide/svelte/icons/repeat";
  import IconRepeatOff from "@lucide/svelte/icons/repeat-off";
  import IconPlay from "@lucide/svelte/icons/play";
  import IconPlayOff from "@lucide/svelte/icons/play-off";

  import type { AnyModel, Experimental } from "./anywidget.svelte";
  import { useTrait, sendMessage, invoke } from "./anywidget.svelte";
  import { Notifier, ActionStatus } from "./notifier.svelte";
  import { ImageLoader } from "./imageLoader";
  import type { DeferredVideo } from "./imageLoader";
  import type { Shortcut, ShortcutHelp } from "./hotkeys";
  import type { ImageButton, SwitchImageEvent, ViewerImage, ViewerTraits } from "./types";
  import NavBar from "./NavBar.svelte";
  import HotkeyBar from "./HotkeyBar.svelte";
  import ImagePreview from "./ImagePreview.svelte";
  import InfoPanel from "./InfoPanel.svelte";
  import GridView from "./GridView.svelte";
  import { videoSettings, restrictedPlayer } from "./videoSettings";
  import { viewStateOf } from "./viewState";

  interface Props {
    model: AnyModel<ViewerTraits>;
    experimental: Experimental;
    loader: ImageLoader;
    /** Shows status messages (e.g. errors) over the image. Pass one to show messages from the widget too. */
    notifier?: Notifier;
    /** The panel to the right of the image. */
    side: Snippet;
    /** Replaces the plain image (e.g. to draw on top of it). */
    imageContent?: Snippet<[ViewerImage]>;
    imageButtons?: ImageButton[];
    shortcuts?: Shortcut[];
    help?: ShortcutHelp[];
    /** Awaited before switching to another image. */
    beforeNavigate?: () => Promise<void> | void;
    showInfo?: boolean;
    /** Classes for the main area (the image and the side panel), e.g. to change its height. */
    areaClass?: string;
    /** Whether to load the image file itself. If `false`, `imageContent` must show something else instead. */
    loadImage?: boolean;
    /**
     * Widget-specific actions in the grid view (e.g. on Shift+click). Returns whether the click was handled
     * (otherwise, the image is opened). Describe them in `gridHelp`.
     */
    gridAction?: (idx: number, event: MouseEvent) => boolean;
    gridHelp?: ShortcutHelp[];
    /**
     * If given, several images can be selected in the grid view (Ctrl+click, Ctrl+Shift+click for a range, X for the
     * highlighted one), e.g. for acting on all of them with `globalShortcuts`. It's cleared when the images change (see
     * `grid_version`), since the indices may not match anymore.
     */
    gridSelection?: SvelteSet<number>;
    /** The highlighted image in the grid view. */
    gridCursor?: number;
    /** Shortcuts that don't depend on the current image, so they also work in the grid view. */
    globalShortcuts?: Shortcut[];
    globalHelp?: ShortcutHelp[];
    /** Extra controls in the bottom bar, shown in both views (e.g. for actions on all the images). */
    bar?: Snippet;
  };

  let {
    model,
    experimental,
    loader,
    notifier = new Notifier(),
    side,
    imageContent,
    imageButtons = [],
    shortcuts = [],
    help = [],
    beforeNavigate,
    showInfo = $bindable(false),
    areaClass = "h-144",
    loadImage = true,
    gridAction,
    gridHelp = [],
    gridSelection,
    gridCursor = $bindable(-1),
    globalShortcuts = [],
    globalHelp = [],
    bar,
  }: Props = $props();

  // The model mustn't ever change, so we get rid of reactivity here.
  const _model = untrack(() => model);

  const imageIdx = useTrait(_model, "image_idx");
  const imageCount = useTrait(_model, "image_count");
  const imageKey = useTrait(_model, "image_key");
  const imagePath = useTrait(_model, "image_path");
  const imageInfo = useTrait(_model, "image_info");
  const imageMarks = useTrait(_model, "image_marks");
  const markStyles = useTrait(_model, "mark_styles");
  const hasDoneScreen = useTrait(_model, "has_done_screen");
  const saveUnchanged = useTrait(_model, "save_unchanged");
  const grid = useTrait(_model, "grid");
  const gridSize = useTrait(_model, "grid_size");
  const gridVersion = useTrait(_model, "grid_version");

  let maxIdx = $derived(hasDoneScreen.value ? imageCount.value : Math.max(0, imageCount.value - 1));
  let isDone = $derived(hasDoneScreen.value && imageIdx.value >= imageCount.value);
  let badge = $derived.by(() => {
    const style = markStyles.value[imageMarks.value[imageIdx.value] ?? 0] ?? null;
    return style?.dashed ? null : style;
  });

  let imageUrl: string | null = $state(null);
  let imageMime: string = $state("");
  let imageDeferred: DeferredVideo | null = $state(null);
  let loadedKey: string = $state("");
  let loading: boolean = $state(false);
  let error: string | null = $state(null);

  /** The keys of the videos that failed to play, which are requested in a compatible format instead. */
  const incompatibleVideos = new SvelteSet<string>();

  function videoOptions(key: string | null): { compatible?: boolean } {
    return restrictedPlayer || (key !== null && incompatibleVideos.has(key)) ? { compatible: true } : {};
  }

  function onVideoError() {
    const key = loadedKey;
    if (!key || restrictedPlayer || incompatibleVideos.has(key)) {
      notifier.show("The browser can't play the video", "error");
      return;
    }
    incompatibleVideos.add(key);
  }

  $effect(() => {
    const idx = imageIdx.value;
    const key = imageKey.value;
    const count = imageCount.value;
    const options = videoOptions(key);

    // Note: Nothing is loaded in the grid view (the image may be a large video)
    if (!key || !loadImage || grid.value) {
      imageUrl = null;
      imageDeferred = null;
      loadedKey = "";
      loading = false;
      error = !key && imagePath.value ? `Cannot find ${imagePath.value}` : null;
      return;
    }

    let cancelled = false;
    loading = true;

    loader.load({ idx, ...options }, key).then(
      (result) => {
        if (cancelled) return;
        imageUrl = result.url;
        imageMime = result.mime;
        imageDeferred = result.deferred;
        loadedKey = result.key;
        loading = false;
        error = null;
      },
      (e) => {
        if (cancelled) return;
        imageUrl = null;
        loadedKey = "";
        loading = false;
        error = String(e);
      },
    );

    for (const delta of [1, -1, 2]) {
      if (idx + delta >= 0 && idx + delta < count) {
        loader.prefetch({ idx: idx + delta, ...videoOptions(null) });
      }
    }

    return () => { cancelled = true; };
  });

  /** Loads the video in full, if only its first frame was loaded (see `DeferredVideo`). */
  function loadDeferred() {
    const idx = imageIdx.value;
    const key = imageKey.value;
    if (!imageDeferred || !key) return;

    loading = true;
    loader.load({ idx, full: true, ...videoOptions(key) }, key).then(
      (result) => {
        // The image may have changed in the meantime
        if (imageIdx.value != idx || imageKey.value != key) return;
        imageUrl = result.url;
        imageMime = result.mime;
        imageDeferred = result.deferred;
        loadedKey = result.key;
        loading = false;
      },
      (e) => {
        if (imageIdx.value != idx || imageKey.value != key) return;
        loading = false;
        notifier.show(`Failed to load the video: ${e}`, "error");
      },
    );
  }

  const viewState = viewStateOf(_model);

  // Note: -1 means that the parent doesn't set it
  untrack(() => {
    if (gridCursor < 0) {
      gridCursor = viewState.gridCursor ?? Math.max(0, Math.min(imageIdx.value, imageCount.value - 1));
    }
  });
  let gridScroll: number | null = $state(viewState.gridScroll);
  let gridColumns: number = $state(1);

  $effect(() => {
    viewState.gridCursor = gridCursor;
    viewState.gridScroll = gridScroll;
  });

  /**
   * Keeps the height the user resized the main area to, so that it's the same in both views (each has its own element,
   * which is re-created on switching) and when the widget is rendered again. Only a resize by the user (or by this)
   * sets the element's inline height.
   */
  function rememberHeight(element: HTMLElement) {
    if (viewState.areaHeight) {
      element.style.height = viewState.areaHeight;
    }
    const observer = new ResizeObserver(() => {
      if (element.style.height) {
        viewState.areaHeight = element.style.height;
      }
    });
    observer.observe(element);
    return () => observer.disconnect();
  }

  function showGrid() {
    gridCursor = Math.max(0, Math.min(imageIdx.value, imageCount.value - 1));
    // Centered on the current image
    gridScroll = null;
    grid.value = true;
  }

  async function openFromGrid(idx: number) {
    if (idx != imageIdx.value) {
      await goToImage({ idx });
    }
    grid.value = false;
  }

  function moveGridCursor(delta: number) {
    gridCursor = Math.max(0, Math.min(gridCursor + delta, imageCount.value - 1));
  }

  /** The image a range selection starts from (the last one clicked). */
  let selectionAnchor: number | null = null;

  let selectionVersion = untrack(() => gridVersion.value);
  $effect(() => {
    const version = gridVersion.value;
    if (version === selectionVersion) return;
    selectionVersion = version;
    selectionAnchor = null;
    untrack(() => gridSelection?.clear());
  });

  function toggleSelected(idx: number) {
    if (!gridSelection || idx < 0 || idx >= imageCount.value) return;
    if (gridSelection.has(idx)) {
      gridSelection.delete(idx);
    } else {
      gridSelection.add(idx);
    }
    selectionAnchor = idx;
  }

  /** Handles the selection clicks (with Ctrl). Returns whether the click was one. */
  function selectionClick(idx: number, event: MouseEvent): boolean {
    if (!gridSelection || !(event.ctrlKey || event.metaKey)) return false;
    if (event.shiftKey && selectionAnchor !== null) {
      const [from, to] = selectionAnchor < idx ? [selectionAnchor, idx] : [idx, selectionAnchor];
      for (let i = from; i <= to; i++) gridSelection.add(i);
      selectionAnchor = idx;
    } else {
      toggleSelected(idx);
    }
    return true;
  }

  function selectAll() {
    if (!gridSelection) return;
    for (let i = 0; i < imageCount.value; i++) gridSelection.add(i);
  }

  async function goToImage(event: SwitchImageEvent) {
    const idx = Math.max(0, Math.min(event.idx, maxIdx));

    await beforeNavigate?.();

    // TODO: Toggle a spinner until image changes?
    sendMessage(_model, "switch_image", { idx });
  }

  function nextImage() {
    goToImage({ idx: imageIdx.value + 1 });
  }

  function prevImage() {
    goToImage({ idx: imageIdx.value - 1 });
  }

  const viewStatus = new ActionStatus(untrack(() => notifier));

  let isVideo = $derived(imageMime.startsWith("video/") && !imageDeferred);

  let videoButtons: ImageButton[] = $derived(isVideo ? [
    {
      icon: $videoSettings.loop ? IconRepeat : IconRepeatOff,
      title: $videoSettings.loop ? "Videos loop (click to play them once)" : "Videos play once (click to loop them)",
      onclick: () => videoSettings.update((settings) => ({ ...settings, loop: !settings.loop })),
    },
    {
      icon: $videoSettings.autoplay ? IconPlay : IconPlayOff,
      title: $videoSettings.autoplay
        ? "Videos start playing automatically (click to disable)"
        : "Videos don't start automatically (click to enable autoplay)",
      onclick: () => videoSettings.update((settings) => ({ ...settings, autoplay: !settings.autoplay })),
    },
  ] : []);

  let allButtons: ImageButton[] = $derived([
    ...videoButtons,
    ...(saveUnchanged.value !== null ? [{
      icon: saveUnchanged.value ? IconSave : IconSaveOff,
      title: saveUnchanged.value
        ? "Unchanged images are marked as reviewed when leaving them (click to disable)"
        : "Unchanged images are left unreviewed (click to mark them as reviewed when leaving them)",
      onclick: () => { saveUnchanged.value = !saveUnchanged.value; },
    }] : []),
    ...imageButtons,
    {
      icon: IconInfo,
      title: (showInfo ? "Hide" : "Show") + " image info",
      onclick: () => { showInfo = !showInfo; },
    },
    {
      icon: IconZoomIn,
      title: "Open in external viewer",
      onclick: () => viewStatus.run(invoke(experimental, "view_image", {})),
      status: viewStatus.state,
    },
  ]);

  // Note: The widget's own shortcuts act on the current image, so they're disabled in the grid view
  let allShortcuts: Shortcut[] = $derived(grid.value ? [
    { code: "ArrowRight", callback: () => moveGridCursor(1), repeat: true },
    { code: "ArrowLeft", callback: () => moveGridCursor(-1), repeat: true },
    { code: "ArrowDown", callback: () => moveGridCursor(gridColumns), repeat: true },
    { code: "ArrowUp", callback: () => moveGridCursor(-gridColumns), repeat: true },
    { code: "Enter", callback: () => openFromGrid(gridCursor) },
    { code: "KeyG", modifiers: ["shift"], callback: () => { grid.value = false; } },
    ...(gridSelection ? [
      { code: "KeyX", callback: () => toggleSelected(gridCursor) },
      { code: "KeyA", modifiers: ["ctrl"], callback: selectAll } satisfies Shortcut,
      { code: "Escape", callback: () => gridSelection.clear() },
    ] : []),
    ...globalShortcuts,
  ] : [
    ...shortcuts,
    { code: "Space", callback: nextImage },
    { code: "ArrowRight", callback: nextImage },
    { code: "Space", modifiers: ["shift"], callback: prevImage },
    { code: "ArrowLeft", callback: prevImage },
    { code: "KeyG", modifiers: ["shift"], callback: showGrid },
    ...globalShortcuts,
  ]);

  let allHelp: ShortcutHelp[] = $derived(grid.value ? [
    { keys: [["←"], ["→"], ["↑"], ["↓"]], text: "move" },
    { keys: [["Enter"], ["Click"]], text: "open the image" },
    ...(gridSelection ? [
      { keys: [["Ctrl", "Click"], ["X"]], text: "select" },
      { keys: [["Ctrl", "Shift", "Click"]], text: "select a range" },
      { keys: [["Ctrl", "A"], ["Esc"]], text: "select all/none" },
    ] : []),
    ...gridHelp,
    ...globalHelp,
    { keys: [["Shift", "G"]], text: "back to the current image" },
  ] : [
    { keys: [["Space"], ["→"]], text: "next image" },
    { keys: [["Shift", "Space"], ["←"]], text: "previous image" },
    ...help,
    ...globalHelp,
    { keys: [["Shift", "G"]], text: "grid view" },
  ]);

  let width: number = $state(0);
  let root: HTMLElement | undefined = $state();

  // Note: Lives as long as the widget, so that switching views doesn't refetch the thumbnails
  const gridLoader = new ImageLoader(untrack(() => experimental), { maxEntries: 600 });
  onDestroy(() => gridLoader.dispose());
</script>


<!--
  Focusable, so that clicks on the non-interactive parts move the focus into the widget. Otherwise, VS Code focuses the
  first focusable element of the output itself (e.g. a cell of the grid above the visible ones), scrolling to it.
-->
<div
  class="@container flex flex-col w-full resize-x min-w-2xl max-w-full p-4 border rounded-lg bg-white shadow-sm overflow-hidden text-black outline-none"
  tabindex="-1"
  bind:this={root}
  bind:clientWidth={width}
>
  {#if grid.value && imageCount.value > 0}
    <GridView
      {experimental}
      loader={gridLoader}
      class={["resize-y min-h-48 overflow-hidden", areaClass].join(" ")}
      {@attach rememberHeight}
      count={imageCount.value}
      marks={imageMarks.value}
      markStyles={markStyles.value}
      version={gridVersion.value}
      bind:size={gridSize.value}
      cursor={gridCursor}
      selected={gridSelection}
      bind:columns={gridColumns}
      bind:scrollPosition={gridScroll}
      notice={notifier.current}
      onopen={openFromGrid}
      onaction={(gridAction || gridSelection) && ((idx, event) => {
        gridCursor = idx;
        return selectionClick(idx, event) || (gridAction?.(idx, event) ?? false);
      })}
    />
  {:else}
    <!-- Nested, so that the (local) transition doesn't play when switching to and from the grid view -->
    {#if isDone}
      <div class="grid place-items-center h-16 border border-green-300 p-4 rounded-lg bg-green-200 shadow-sm">
        {#if imageCount.value > 0}
          <Confetti x={[-width / 400.0, width / 400.0]} y={[-0.5, 0.25]} amount={100} />
        {/if}
        <span class="text-green-800 font-bold absolute">Done!</span>
      </div>
    {:else if imageCount.value == 0}
      <div class="grid place-items-center h-16 border border-gray-300 p-4 rounded-lg bg-gray-100 text-gray-500">
        The dataset is empty
      </div>
    {:else}
      <div class={["flex flex-row gap-6 resize-y min-h-48 overflow-hidden", areaClass]} {@attach rememberHeight} transition:slide>
        <!-- Note: The image stops growing at a share of the widget's width (the `@container`), however tall the area is -->
        <ImagePreview
          class="h-full max-h-[40cqw] shrink-0"
          url={imageUrl}
          mime={imageMime}
          deferred={imageDeferred}
          onplay={loadDeferred}
          onvideoerror={onVideoError}
          {loading}
          {error}
          {badge}
          buttons={allButtons}
          notice={notifier.current}
          content={imageContent && (!loadImage || imageUrl || loading) ? imageContentSnippet : undefined}
        />

        <!-- Padded, so that the outlines (rings) of the elements at the edges aren't clipped -->
        <div class="flex-1 min-w-0 p-1 overflow-y-auto scrollbar-hidden flex flex-col gap-3">
          {#if showInfo}
            <InfoPanel items={imageInfo.value} />
          {/if}
          {@render side()}
        </div>
      </div>
    {/if}
  {/if}

  {#if !grid.value}
    <NavBar
      class="mt-6"
      curImageIdx={imageIdx.value}
      totalImages={imageCount.value}
      {maxIdx}
      marks={imageMarks.value}
      markStyles={markStyles.value}
      {goToImage}
      {nextImage}
      {prevImage}
    />
  {/if}

  <HotkeyBar class="mt-4" shortcuts={allShortcuts} help={allHelp} container={root}>
    {@render bar?.()}
    {#if imageCount.value > 0}
      <button
        class="shrink-0 flex flex-row items-center gap-1.5 px-2 py-0.5 border rounded text-gray-700 hover:bg-gray-50"
        title={grid.value ? "Back to the current image (Shift+G)" : "Show all the images in a grid (Shift+G)"}
        onclick={() => grid.value ? (grid.value = false) : showGrid()}
      >
        {#if grid.value}
          <IconImage class="w-4 h-4" />
          Image
        {:else}
          <IconLayoutGrid class="w-4 h-4" />
          Grid
        {/if}
      </button>
    {/if}
  </HotkeyBar>
</div>

{#snippet imageContentSnippet()}
  {@render imageContent!({ idx: imageIdx.value, url: imageUrl, key: loadedKey })}
{/snippet}
