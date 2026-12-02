<script lang="ts">
  import IconCircleCheck from "@lucide/svelte/icons/circle-check";
  import IconCircleX from "@lucide/svelte/icons/circle-x";
  import IconCircleHelp from "@lucide/svelte/icons/circle-help";
  import IconRotateCCW from "@lucide/svelte/icons/rotate-ccw";
  import IconListRestart from "@lucide/svelte/icons/list-restart";
  import IconDice from "@lucide/svelte/icons/dices";
  import { onDestroy, untrack } from "svelte";
  import { SvelteSet } from "svelte/reactivity";
  import type { WidgetProps } from "./anywidget.svelte";
  import { useTrait, sendMessage } from "./anywidget.svelte";
  import { ImageLoader } from "./imageLoader";
  import type { Shortcut } from "./hotkeys";
  import type { ViewerTraits } from "./types";
  import Viewer from "./Viewer.svelte";
  import Toggle from "./Toggle.svelte";
  import Button from "./Button.svelte";
  import TagsSection from "./TagsSection.svelte";

  type Label = "present" | "absent" | "ambiguous";
  type SortMode = "uncertain" | "changes" | "random" | "certain";

  interface TagChoice {
    key: string;
    /** Whether the autotagger has the tag. */
    known: boolean;
  };

  interface ImageScores {
    label: Label | null;
    random: boolean;
    probability: number | null;
    ensemble: number | null;
    members: { name: string; probability: number }[];
    present: boolean;
    confidence: number | null;
    origin: string | null;
    confirmed: boolean;
    decided: boolean;
  };

  /** See `TagCorrectionReport`. */
  interface Stats {
    tag: string;
    positives: number;
    negatives: number;
    ambiguous: number;
    confirmed: number;
    unlabeled: number;
    expected_errors: number | null;
    changes: number;
    accuracy: number | null;
    ensemble_accuracy: number | null;
    random_labels: number;
    random_errors: number | null;
    random_ensemble_errors: number | null;
  };

  type Traits = ViewerTraits & {
    tag_choices: TagChoice[];
    tag_idx: number;
    sort_mode: SortMode;
    scores: ImageScores | null;
    stats: Stats | null;
    queue_start: number;
    pending: number;
    auto_advance: boolean;
  };

  // These mustn't ever change, so we get rid of reactivity here.
  let _props: WidgetProps<Traits> = $props();
  let { model, experimental } = untrack(() => _props);

  const loader = new ImageLoader(experimental);
  onDestroy(() => loader.dispose());

  const tagChoices = useTrait(model, "tag_choices");
  const tagIdx = useTrait(model, "tag_idx");
  const sortMode = useTrait(model, "sort_mode");
  const scores = useTrait(model, "scores");
  const stats = useTrait(model, "stats");
  const pending = useTrait(model, "pending");
  const autoAdvance = useTrait(model, "auto_advance");
  const grid = useTrait(model, "grid");
  const tags = useTrait(model, "tags");
  const tagsText = useTrait(model, "tags_text");

  const selection = new SvelteSet<number>();
  let gridCursor = $state(-1);

  let currentTag = $derived(tagChoices.value[tagIdx.value]);

  /** @param indices The images to label (the current one by default). */
  function setLabel(label: Label | null, indices: number[] | null = null) {
    sendMessage(model, "set_label", { label, indices });
  }

  /** Labels the selected images in the grid view, or the highlighted one if there's no selection. */
  function setGridLabel(label: Label | null) {
    const indices = selection.size ? [...selection].sort((a, b) => a - b) : gridCursor >= 0 ? [gridCursor] : [];
    if (!indices.length) return;
    setLabel(label, indices);
    selection.clear();
  }

  function setTag(idx: number) {
    const count = tagChoices.value.length;
    sendMessage(model, "set_tag", { idx: ((idx % count) + count) % count });
  }

  function setSort(mode: SortMode) {
    sendMessage(model, "set_sort", { mode });
  }

  function rerank() {
    sendMessage(model, "rerank");
  }

  const SORT_MODES: { mode: SortMode; label: string; title: string }[] = [
    { mode: "uncertain", label: "Uncertain", title: "The most uncertain predictions first (the labels that teach the most), with some random picks" },
    { mode: "changes", label: "Changes", title: "The images whose tags would change first (the most confident first)" },
    { mode: "random", label: "Random", title: "In a random order" },
    { mode: "certain", label: "Certain", title: "The most certain predictions first" },
  ];

  const LABELS: { label: Label; text: string; key: string; icon: any; on: string; off: string }[] = [
    {
      label: "present", text: "Present", key: "S", icon: IconCircleCheck,
      on: "bg-green-600 text-white ring-green-700", off: "bg-green-50 text-green-800 ring-green-300 hover:bg-green-100",
    },
    {
      label: "absent", text: "Absent", key: "D", icon: IconCircleX,
      on: "bg-red-600 text-white ring-red-700", off: "bg-red-50 text-red-800 ring-red-300 hover:bg-red-100",
    },
    {
      label: "ambiguous", text: "Ambiguous", key: "U", icon: IconCircleHelp,
      on: "bg-amber-500 text-white ring-amber-600", off: "bg-amber-50 text-amber-800 ring-amber-300 hover:bg-amber-100",
    },
  ];

  function labelShortcuts(set: (label: Label | null) => void): Shortcut[] {
    return [
      { code: "KeyS", callback: () => set("present") },
      { code: "KeyY", callback: () => set("present") },
      { code: "KeyD", callback: () => set("absent") },
      { code: "KeyN", callback: () => set("absent") },
      { code: "KeyU", callback: () => set("ambiguous") },
      { code: "KeyA", callback: () => set(null) },
      { code: "Backspace", callback: () => set(null) },
    ];
  }

  const shortcuts = labelShortcuts((label) => setLabel(label));

  let globalShortcuts: Shortcut[] = $derived([
    ...(grid.value ? labelShortcuts(setGridLabel) : []),
    { code: "KeyR", callback: rerank },
    { code: "BracketLeft", callback: () => setTag(tagIdx.value - 1) },
    { code: "BracketRight", callback: () => setTag(tagIdx.value + 1) },
  ]);

  function percent(value: number | null | undefined): string {
    return value === null || value === undefined ? "n/a" : `${Math.round(value * 100)}%`;
  }
</script>

<Viewer
  {model}
  {experimental}
  {loader}
  {shortcuts}
  gridSelection={selection}
  bind:gridCursor
  help={[
    { keys: [["S"], ["Y"]], text: "present" },
    { keys: [["D"], ["N"]], text: "absent" },
    { keys: [["U"]], text: "ambiguous" },
    { keys: [["A"], ["Backspace"]], text: "clear the label" },
  ]}
  gridHelp={[
    { keys: [["S"], ["D"], ["U"], ["A"]], text: "label the selected images (or the highlighted one)" },
  ]}
  {globalShortcuts}
  globalHelp={[
    { keys: [["["], ["]"]], text: "previous/next tag" },
    { keys: [["R"]], text: "sort again" },
  ]}
>
  {#snippet side()}
    {#if tagChoices.value.length > 1}
      <div class="flex flex-row flex-wrap gap-1.5">
        {#each tagChoices.value as choice, idx (choice.key)}
          <button
            class={[
              "px-2.5 py-1 rounded-full text-sm ring-1 transition-colors duration-100",
              idx == tagIdx.value ? "bg-slate-800 text-white ring-slate-900" : "bg-white text-slate-700 ring-slate-300 hover:bg-slate-100",
              !choice.known && "italic",
            ]}
            title={choice.known ? choice.key : `${choice.key} (unknown to the autotagger: learned from your labels alone)`}
            onclick={() => setTag(idx)}
          >
            {choice.key}
          </button>
        {/each}
      </div>
    {/if}

    <div class="flex flex-row items-baseline gap-2">
      <span class="text-lg font-semibold text-slate-800">{currentTag?.key}</span>
      {#if currentTag && !currentTag.known}
        <span class="text-xs text-slate-500">unknown to the autotagger</span>
      {/if}
      {#if scores.value?.random}
        <span class="ml-auto flex items-center gap-1 text-xs text-violet-700" title="Picked at random (for unbiased error estimates), rather than for being uncertain">
          <IconDice class="w-4 h-4" /> random pick
        </span>
      {/if}
    </div>

    <div class="flex flex-row gap-2">
      {#each LABELS as item (item.label)}
        {@const Icon = item.icon}
        <button
          class={["label-btn", scores.value?.label == item.label ? item.on : item.off]}
          onclick={() => setLabel(item.label)}
        >
          <Icon class="w-5 h-5" />
          {item.text}
          <kbd class="label-kbd">{item.key}</kbd>
        </button>
      {/each}
    </div>

    {#if scores.value}
      {@const s = scores.value}
      <div class="flex flex-col gap-1 text-sm">
        {#snippet bar(name: string, value: number | null, strong: boolean = false)}
          <div class={["flex flex-row items-center gap-3", !strong && "text-slate-600"]}>
            <span class={["w-28 shrink-0 truncate", strong && "font-semibold"]} title={name}>{name}</span>
            <span class="relative flex-1 h-2 rounded-full bg-slate-200 overflow-hidden" aria-hidden="true">
              {#if value !== null}
                <span
                  class={["block h-full", value >= 0.5 ? "bg-green-600" : "bg-red-500", !strong && "opacity-60"]}
                  style:width={`${value * 100}%`}
                ></span>
              {/if}
              <span class="absolute top-0 bottom-0 left-1/2 w-px bg-slate-500"></span>
            </span>
            <span class="w-10 shrink-0 text-right tabular-nums">{percent(value)}</span>
          </div>
        {/snippet}

        {@render bar("Prediction", s.probability, true)}
        {#if s.ensemble !== null}
          {@render bar("Autotagger", s.ensemble)}
          {#if s.members.length > 1}
            {#each s.members as member (member.name)}
              {@render bar(`· ${member.name}`, member.probability)}
            {/each}
          {/if}
        {/if}

        <div class="flex flex-row flex-wrap gap-x-4 gap-y-1 mt-1 text-slate-600">
          <span>
            Tagged now:
            {#if s.present}
              <b class="text-green-700">yes</b>
              <span class="text-xs">({s.origin}{s.confidence !== null && s.confidence < 1 ? `, ${percent(s.confidence)}` : ""})</span>
            {:else}
              <b class="text-red-700">no</b>
            {/if}
          </span>
          <span>
            After applying:
            <b class={s.decided ? "text-green-700" : "text-red-700"}>{s.decided ? "yes" : "no"}</b>
            {#if s.decided != s.present}<span class="text-xs text-blue-700">(changed)</span>{/if}
          </span>
          {#if s.confirmed}
            <span class="text-xs text-teal-700" title="The tag has a confidence of 1, so it counts as labeled (and isn't changed)">confirmed in the tags</span>
          {/if}
        </div>
      </div>
    {/if}

    <div class="flex flex-row items-center gap-3 text-sm text-slate-600">
      <Toggle size="sm" bind:checked={autoAdvance.value}>Advance after labeling</Toggle>
      {#if scores.value?.label}
        <button class="ml-auto flex items-center gap-1 text-slate-500 hover:text-slate-800" onclick={() => setLabel(null)}>
          <IconRotateCCW class="w-4 h-4" />
          Clear the label
        </button>
      {/if}
    </div>

    {#if stats.value}
      {@const st = stats.value}
      <div class="grid grid-cols-[auto_1fr] gap-x-4 gap-y-0.5 p-2 rounded-lg bg-slate-50 ring-1 ring-slate-200 text-sm text-slate-700">
        <span class="text-slate-500">Labels</span>
        <span>
          <b class="text-green-700">{st.positives}</b> present,
          <b class="text-red-700">{st.negatives}</b> absent,
          <b class="text-amber-700">{st.ambiguous}</b> ambiguous
          {#if st.confirmed}<span class="text-slate-500">(+{st.confirmed} confirmed)</span>{/if}
        </span>
        <span class="text-slate-500">Errors left</span>
        <span title="The expected number of wrong predictions among the unlabeled images (assuming calibrated probabilities)">
          {#if st.expected_errors === null}
            not predicted yet (needs present and absent labels)
          {:else}
            ~<b>{st.expected_errors.toFixed(1)}</b> of {st.unlabeled} · {st.changes} change{st.changes == 1 ? "" : "s"} to the tags
          {/if}
        </span>
        <span class="text-slate-500">Accuracy</span>
        <span title="Cross-validated, on the labeled images (which are mostly hard ones)">
          {percent(st.accuracy)}
          {#if st.ensemble_accuracy !== null}<span class="text-slate-500">(autotagger: {percent(st.ensemble_accuracy)})</span>{/if}
        </span>
        {#if st.random_labels}
          <span class="text-slate-500">Random picks</span>
          <span title="Unbiased, but noisy: the errors among the images labeled after being picked at random">
            {st.random_errors ?? "n/a"} of {st.random_labels} wrong
            {#if st.random_ensemble_errors !== null}<span class="text-slate-500">(autotagger: {st.random_ensemble_errors})</span>{/if}
          </span>
        {/if}
      </div>
    {/if}

    <TagsSection tags={tags.value} tagsText={tagsText.value} />
  {/snippet}

  {#snippet bar()}
    <div class="shrink-0 flex flex-row rounded border overflow-hidden text-sm">
      {#each SORT_MODES as item (item.mode)}
        <button
          class={["px-2 py-0.5", sortMode.value == item.mode ? "bg-slate-800 text-white" : "text-gray-700 hover:bg-gray-50"]}
          title={item.title}
          onclick={() => setSort(item.mode)}
        >
          {item.label}
        </button>
      {/each}
    </div>
    <Button
      size="sm"
      class="shrink-0"
      icon={IconListRestart}
      variant={pending.value > 0 ? "primary" : "default"}
      title="Sort the unlabeled images again with the current predictions, and go to the first one (R)"
      onclick={rerank}
    >
      Sort again{pending.value > 0 ? ` (${pending.value} new)` : ""}
    </Button>
  {/snippet}
</Viewer>

<style lang="postcss">
  @reference "./app.css";

  .label-btn {
    @apply flex-1 flex flex-row items-center justify-center gap-2 py-3 rounded-lg ring-1 text-base font-semibold transition-colors duration-100;
  }

  .label-kbd {
    @apply ml-1 px-1.5 text-xs font-semibold rounded-md ring-1 ring-current/30 opacity-70;
  }
</style>
