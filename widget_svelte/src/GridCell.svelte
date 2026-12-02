<script lang="ts">
  import IconLoader from "@lucide/svelte/icons/loader-circle";
  import IconPlay from "@lucide/svelte/icons/play";
  import IconCheck from "@lucide/svelte/icons/check";

  import type { ImageLoader } from "./imageLoader";
  import type { GridItem, MarkStyle } from "./types";

  interface Props {
    loader: ImageLoader;
    idx: number;
    /** `undefined` while the item's info is loading. */
    item: GridItem | undefined;
    /** The size of the requested thumbnail (may differ from the displayed size). */
    thumbnailSize: number;
    size: number;
    mark: MarkStyle | null;
    current: boolean;
    /** Whether the image is selected (see `gridSelection` in `Viewer`). */
    selected?: boolean;
    onclick: (event: MouseEvent) => void;
  };

  let { loader, idx, item, thumbnailSize, size, mark, current, selected = false, onclick }: Props = $props();

  let url: string | null = $state(null);
  let error: string | null = $state(null);

  $effect(() => {
    const key = item?.key;
    const request = { idx, thumbnail: thumbnailSize };
    if (!key) {
      url = null;
      error = item ? (item.error ?? "Cannot find the file") : null;
      return;
    }

    let cancelled = false;
    error = null;
    // Delayed a bit, so that scrolling quickly past cells doesn't flood the kernel with requests
    const timeout = setTimeout(() => {
      loader.load(request, key).then(
        (result) => { if (!cancelled) url = result.url; },
        (e) => { if (!cancelled) { url = null; error = String(e); } },
      );
    }, 60);

    return () => { cancelled = true; clearTimeout(timeout); };
  });

  let title = $derived([item?.name ?? `#${idx + 1}`, mark?.label, error].filter(Boolean).join("\n"));
</script>

<button
  class="flex flex-col gap-1 items-stretch text-left group"
  style:width="{size}px"
  {title}
  {onclick}
  onmousedown={(event) => { if (event.shiftKey || event.ctrlKey || event.metaKey) event.preventDefault(); }}
>
  <div
    class={[
      "relative grid place-items-center bg-gray-100 rounded-md overflow-hidden ring-1 group-hover:ring-gray-500",
      selected ? "ring-blue-500" : "ring-gray-300",
    ]}
    style:width="{size}px"
    style:height="{size}px"
    style:outline={mark ? `3px ${mark.dashed ? "dashed" : "solid"} ${mark.color}` : undefined}
    style:outline-offset="1px"
  >
    {#if url}
      <img src={url} alt={item?.name ?? ""} class="w-full h-full object-contain" draggable="false" />
    {:else if error}
      <span class="text-xs text-red-500 p-1 break-all line-clamp-3">{error}</span>
    {:else}
      <IconLoader class="w-5 h-5 text-gray-400 animate-spin" />
    {/if}

    {#if selected}
      <span class="absolute inset-0 bg-blue-500/20 pointer-events-none"></span>
      <span class="absolute right-1 top-1 grid place-items-center w-6 h-6 rounded-full bg-blue-600 text-white shadow" title="Selected">
        <IconCheck class="w-4 h-4" />
      </span>
    {/if}

    {#if item?.animated}
      <span class="absolute left-1 bottom-1 grid place-items-center w-6 h-6 rounded-full bg-black/50 text-white" title="Animated">
        <IconPlay class="w-3.5 h-3.5 ml-0.5" fill="currentColor" />
      </span>
    {/if}
  </div>
  <span class={[
    "px-1 rounded text-xs truncate",
    current ? "bg-blue-600 text-white" : "text-slate-600",
  ]}>
    {idx + 1}. {item?.name ?? ""}
  </span>
</button>
