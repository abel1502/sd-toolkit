<script lang="ts">
  import type { TagDisplay } from "./types";
  import TagList from "./TagList.svelte";
  import Toggle from "./Toggle.svelte";

  interface Props {
    tags: TagDisplay[];
    /** The tags as text (shown instead of the list on demand). */
    tagsText: string;
  };

  let { tags, tagsText }: Props = $props();

  let showText = $state(false);
</script>

<div class="flex flex-row items-center justify-between">
  <span class="text-sm font-semibold text-slate-600">Tags ({tags.length})</span>
  <Toggle size="sm" class="text-xs text-slate-500" bind:checked={showText}>as text</Toggle>
</div>
{#if showText}
  <textarea
    class="w-full min-h-24 text-sm font-mono p-2 border border-gray-300 rounded-lg bg-gray-50"
    readonly
    value={tagsText}
    onfocus={(event) => event.currentTarget.select()}
  ></textarea>
{:else}
  <TagList {tags} />
{/if}
