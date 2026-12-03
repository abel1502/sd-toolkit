<script lang="ts">
  import { untrack } from "svelte";

  import type { Experimental } from "./anywidget.svelte";
  import { invoke } from "./anywidget.svelte";
  import type { ImageLoader } from "./imageLoader";
  import type { GridItem, MarkStyle } from "./types";
  import type { Notice } from "./notifier.svelte";
  import GridCell from "./GridCell.svelte";

  interface Props {
    experimental: Experimental;
    /** For the thumbnails. Owned by the parent, so that the thumbnails stay cached while the grid is hidden. */
    loader: ImageLoader;
    count: number;
    marks: number[];
    markStyles: (MarkStyle | null)[];
    /** A change reloads the items (see `grid_version` on the Python side). */
    version: number;
    /** The cell size in CSS pixels. Adjustable with a slider. */
    size: number;
    /** The highlighted image (moved with the keyboard). */
    cursor: number;
    /** The selected images, if the grid supports selecting several. */
    selected?: ReadonlySet<number>;
    /** The number of columns (set by the grid). */
    columns?: number;
    /** The scroll position, kept up to date by the grid. If `null` initially, the grid is centered on the cursor. */
    scrollPosition?: number | null;
    /** Called on a click (unless `onaction` handled it). */
    onopen: (idx: number) => void;
    /** Widget-specific actions (e.g. on Shift+click). Returns whether the click was handled. */
    onaction?: (idx: number, event: MouseEvent) => boolean;
    /** A status message (e.g. when an action fails). */
    notice?: Notice | null;
    class?: string;
  };

  let {
    experimental,
    loader,
    count,
    marks,
    markStyles,
    version,
    size = $bindable(),
    cursor,
    selected,
    columns = $bindable(1),
    scrollPosition = $bindable(null),
    onopen,
    onaction,
    notice = null,
    class: extraClass = "",
    // Note: Passes the attachments (`{@attach}`) on to the root element
    ...rest
  }: Props = $props();

  const GAP = 12;
  /** The height of the label under each thumbnail (including the gap above it). */
  const LABEL_HEIGHT = 20;
  const PADDING = 6;
  const PAGE_SIZE = 64;
  const MIN_SIZE = 64;
  const MAX_SIZE = 480;
  /** Thumbnails are requested in a few fixed sizes, so that they can be reused (and cached) across cell sizes. */
  const THUMBNAIL_SIZES = [128, 256, 512];

  let scroller: HTMLDivElement | undefined = $state();
  let width = $state(0);
  let viewHeight = $state(0);
  let scrollTop = $state(0);

  let cols = $derived(Math.max(1, Math.floor((width - 2 * PADDING + GAP) / (size + GAP))));
  $effect(() => { columns = cols; });

  let rowHeight = $derived(size + LABEL_HEIGHT + GAP);
  let rows = $derived(Math.ceil(count / cols));
  let totalHeight = $derived(Math.max(0, rows * rowHeight - GAP) + 2 * PADDING);
  let offsetX = $derived(Math.max(PADDING, (width - (cols * (size + GAP) - GAP)) / 2));

  // Only the visible rows (plus a margin) are rendered
  let firstRow = $derived(Math.max(0, Math.floor((scrollTop - PADDING) / rowHeight) - 2));
  let lastRow = $derived(Math.min(rows, Math.ceil((scrollTop + viewHeight) / rowHeight) + 2));
  let visible = $derived.by(() => {
    const result: number[] = [];
    for (let idx = firstRow * cols; idx < Math.min(count, lastRow * cols); idx++) {
      result.push(idx);
    }
    return result;
  });

  let thumbnailSize = $derived(
    THUMBNAIL_SIZES.find((s) => s >= size * (globalThis.devicePixelRatio ?? 1)) ?? THUMBNAIL_SIZES.at(-1)!,
  );

  let scrolled = $derived(totalHeight <= viewHeight ? 1 : Math.min(1, scrollTop / (totalHeight - viewHeight)));

  // Item info, loaded by pages as they come into view
  let items: Record<number, GridItem> = $state({});
  let requestedPages = new Set<number>();
  let loadedVersion = -1;

  $effect(() => {
    if (version !== loadedVersion) {
      loadedVersion = version;
      requestedPages = new Set();
      untrack(() => { items = {}; });
    }

    const pagesVersion = version;
    const firstPage = Math.floor((visible[0] ?? 0) / PAGE_SIZE);
    const lastPage = Math.floor((visible.at(-1) ?? 0) / PAGE_SIZE);

    for (let page = firstPage; page <= lastPage; page++) {
      if (requestedPages.has(page)) continue;
      requestedPages.add(page);

      const start = page * PAGE_SIZE;
      invoke<GridItem[]>(experimental, "get_grid_items", { start, stop: start + PAGE_SIZE }).then(
        ([result]) => {
          if (pagesVersion !== loadedVersion) return;
          const updated = { ...items };
          result.forEach((item, i) => { updated[start + i] = item; });
          items = updated;
        },
        () => {
          // Retried when the page comes into view again
          requestedPages.delete(page);
        },
      );
    }
  });

  function cellTop(idx: number): number {
    return PADDING + Math.floor(idx / cols) * rowHeight;
  }

  /** Scrolls the minimal amount needed to show the image. */
  function reveal(idx: number, center: boolean = false) {
    if (!scroller || idx < 0 || idx >= count) return;

    const top = cellTop(idx);
    const bottom = top + rowHeight - GAP;
    if (center) {
      scroller.scrollTop = top - (viewHeight - rowHeight) / 2;
    } else if (top < scroller.scrollTop) {
      scroller.scrollTop = top - PADDING;
    } else if (bottom > scroller.scrollTop + viewHeight) {
      scroller.scrollTop = bottom - viewHeight + PADDING;
    }
  }

  // Initially, the previous scroll position is restored, or the current image is centered
  let initiallyRevealed = false;
  $effect(() => {
    if (initiallyRevealed || !scroller || viewHeight == 0 || width == 0) return;
    initiallyRevealed = true;
    untrack(() => {
      if (scrollPosition !== null) {
        scroller!.scrollTop = scrollPosition;
      } else {
        reveal(cursor, true);
      }
    });
  });

  // The browser resets the scroll position when the element is detached and attached again, without a scroll event.
  // Notebooks do that to outputs (e.g. when the focus changes), so the position is restored when the grid shows up again
  // (the height goes to 0 while it's detached).
  $effect(() => {
    if (viewHeight == 0) return;
    untrack(() => {
      if (initiallyRevealed && scroller && scroller.scrollTop != scrollTop) {
        scroller.scrollTop = scrollTop;
      }
    });
  });

  // Keeps the cursor in view when moving it with the keyboard
  $effect(() => {
    const idx = cursor;
    if (!initiallyRevealed) return;
    untrack(() => reveal(idx));
  });

  // Keeps the same images in view when changing the size
  let lastSize = untrack(() => size);
  $effect(() => {
    if (size === lastSize || !scroller) return;
    untrack(() => {
      const anchor = Math.floor((scrollTop - PADDING) / ((lastSize + LABEL_HEIGHT + GAP))) * columns;
      lastSize = size;
      queueMicrotask(() => reveal(Math.max(0, anchor), false));
    });
  });

  let markCounts = $derived.by(() => {
    const counts = new Map<number, number>();
    for (const mark of marks) {
      counts.set(mark, (counts.get(mark) ?? 0) + 1);
    }
    return [...counts.entries()].sort(([a], [b]) => a - b);
  });

  function onclick(idx: number, event: MouseEvent) {
    if (onaction?.(idx, event)) return;
    onopen(idx);
  }
</script>

<div class={["flex flex-col", extraClass]} {...rest}>
  <div
    class="flex-1 min-h-0 overflow-y-auto rounded-lg border border-gray-300 bg-white"
    bind:this={scroller}
    bind:clientWidth={width}
    bind:clientHeight={viewHeight}
    onscroll={(event) => {
      scrollTop = event.currentTarget.scrollTop;
      if (initiallyRevealed) scrollPosition = scrollTop;
    }}
  >
    <!--
      Clicks on the background don't move the focus, since the notebook may react to that (e.g. by scrolling to
      the focused element, or re-rendering the output).
    -->
    <div
      class="relative"
      style:height="{totalHeight}px"
      role="presentation"
      onmousedown={(event) => { if (event.target === event.currentTarget) event.preventDefault(); }}
    >
      {#each visible as idx (idx)}
        {@const mark = markStyles[marks[idx] ?? 0] ?? null}
        <div
          class="absolute"
          style:top="{cellTop(idx)}px"
          style:left="{offsetX + (idx % cols) * (size + GAP)}px"
        >
          <GridCell
            {loader}
            {idx}
            item={items[idx]}
            {thumbnailSize}
            {size}
            {mark}
            current={idx == cursor}
            selected={selected?.has(idx) ?? false}
            onclick={(event) => onclick(idx, event)}
          />
        </div>
      {/each}
    </div>
  </div>

  <div class="flex flex-row flex-wrap items-center gap-x-4 gap-y-1 mt-2 text-sm text-slate-600">
    <span class="tabular-nums">
      {count} image{count == 1 ? "" : "s"} · {Math.round(scrolled * 100)}% scrolled
      {#if selected?.size}
        · <b class="text-blue-700">{selected.size} selected</b>
      {/if}
    </span>
    <span class="flex flex-wrap gap-3 text-xs">
      {#each markCounts as [mark, markCount] (mark)}
        {@const style = markStyles[mark]}
        {#if style}
          <span class="flex items-center gap-1">
            <span
              class="inline-block w-2.5 h-2.5 rounded-sm"
              style:border="2px {style.dashed ? "dashed" : "solid"} {style.color}"
            ></span>
            {style.label}: {markCount}
          </span>
        {/if}
      {/each}
    </span>
    {#if notice}
      <span class={["text-xs whitespace-pre-wrap", notice.kind == "error" ? "text-red-700" : "text-slate-600"]}>
        {notice.text}
      </span>
    {/if}
    <label class="ml-auto flex items-center gap-2 text-xs">
      Size
      <input type="range" min={MIN_SIZE} max={MAX_SIZE} step="16" bind:value={size} class="w-32" />
    </label>
  </div>
</div>
