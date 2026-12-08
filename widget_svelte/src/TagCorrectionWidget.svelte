<script lang="ts">
  import IconCircleCheck from "@lucide/svelte/icons/circle-check";
  import IconCircleX from "@lucide/svelte/icons/circle-x";
  import IconCircleHelp from "@lucide/svelte/icons/circle-help";
  import IconRotateCCW from "@lucide/svelte/icons/rotate-ccw";
  import IconListRestart from "@lucide/svelte/icons/list-restart";
  import IconDice from "@lucide/svelte/icons/dices";
  import IconBrush from "@lucide/svelte/icons/brush";
  import IconEraser from "@lucide/svelte/icons/eraser";
  import IconUndo from "@lucide/svelte/icons/undo-2";
  import IconTrash from "@lucide/svelte/icons/trash-2";
  import IconContrast from "@lucide/svelte/icons/contrast";
  import IconSave from "@lucide/svelte/icons/save";
  import IconCircleSlash from "@lucide/svelte/icons/circle-slash";
  import { onDestroy, untrack } from "svelte";
  import type { WidgetProps } from "./anywidget.svelte";
  import { useTrait, sendMessage, invoke } from "./anywidget.svelte";
  import { ImageLoader } from "./imageLoader";
  import type { Shortcut, ShortcutHelp } from "./hotkeys";
  import type { ViewerImage, ViewerTraits } from "./types";
  import { Notifier } from "./notifier.svelte";
  import Viewer from "./Viewer.svelte";
  import Toggle from "./Toggle.svelte";
  import Button from "./Button.svelte";
  import TagsSection from "./TagsSection.svelte";
  import MaskCanvas, { type BrushMode } from "./MaskCanvas.svelte";

  type Label = "present" | "absent" | "ambiguous";
  type SortMode = "uncertain" | "changes" | "random" | "certain" | "probability";

  interface TagChoice {
    key: string;
    /** Whether the autotagger has the tag. */
    known: boolean;
  };

  interface ImageScores {
    label: Label | null;
    /** The label inferred from the image it was made from, if any. */
    inferred: Label | null;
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
    inferred: number;
    crops: number;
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
    masks_enabled: boolean;
    mask_path: string;
    mask_key: string;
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

  const imageIdx = useTrait(model, "image_idx");
  const imageKey = useTrait(model, "image_key");
  const masksEnabled = useTrait(model, "masks_enabled");
  const maskPath = useTrait(model, "mask_path");
  const maskKey = useTrait(model, "mask_key");
  const marks = useTrait(model, "image_marks");

  let gridCursor = $state(-1);

  let currentTag = $derived(tagChoices.value[tagIdx.value]);

  const notifier = new Notifier();

  // Drawing the masks of the tag (see `TagCorrectionWidget`), as in `MaskWidget`

  let maskMode: boolean = $state(false);
  let brushMode: BrushMode = $state("brush");
  let brushSize: number = $state(40);
  let dirty: boolean = $state(false);
  let saving: boolean = $state(false);
  let maskCanvas: MaskCanvas | undefined = $state();

  // The saved mask of the current image: `undefined` while loading
  let maskUrl: string | null | undefined = $state(undefined);
  let maskUrlFor: string = $state("");

  $effect(() => {
    const path = maskPath.value;
    const key = maskKey.value;
    const forImage = imageKey.value;
    let cancelled = false;

    if (!key || !maskMode) {
      maskUrl = null;
      maskUrlFor = forImage;
      return;
    }

    maskUrl = undefined;
    loader.load({ path }, key).then(
      (result) => {
        if (cancelled) return;
        maskUrl = result.url;
        maskUrlFor = forImage;
      },
      (e) => {
        if (cancelled) return;
        notifier.show(`Failed to load the saved mask: ${e}`, "error");
        maskUrl = null;
        maskUrlFor = forImage;
      },
    );

    return () => { cancelled = true; };
  });

  /** Saves the drawn mask (which also labels the image as having the tag), or deletes it if it's empty. */
  async function saveMask() {
    if (!maskCanvas || saving) return;

    saving = true;
    try {
      const blob = await maskCanvas.exportMask();
      if (blob === null) {
        if (maskKey.value) sendMessage(model, "delete_mask");
      } else {
        const buffer = new DataView(await blob.arrayBuffer());
        await invoke(experimental, "save_mask", { idx: imageIdx.value }, [buffer]);
      }
    } catch (e) {
      notifier.show(`Failed to save the mask: ${e}`, "error");
      throw e;
    } finally {
      saving = false;
    }
  }

  async function saveIfDirty() {
    if (maskMode && dirty) await saveMask();
  }

  function deleteMask() {
    sendMessage(model, "delete_mask");
  }

  async function toggleMaskMode() {
    await saveIfDirty();
    maskMode = !maskMode;
  }

  function changeBrushSize(factor: number) {
    brushSize = Math.round(Math.max(2, Math.min(400, brushSize * factor)));
  }

  /** @param idx The image to label (the current one by default). */
  async function setLabel(label: Label | null, idx: number | null = null) {
    // Note: The label may move on to the next image, so the mask is saved first
    if (idx === null) await saveIfDirty();
    sendMessage(model, "set_label", { label, idx });
  }

  /** Labels the highlighted image in the grid view. */
  function setGridLabel(label: Label | null) {
    if (gridCursor < 0) return;
    setLabel(label, gridCursor);
  }

  // Marks: 1 is present, 4 is confirmed in the tags and 5 is predicted present (see `_MARK_STYLES` in Python)
  const PRESENT_MARKS = [1, 4, 5];

  /** Shift+click toggles whether the image has the tag (as it's shown), Alt+click clears its label. */
  function gridAction(idx: number, event: MouseEvent): boolean {
    if (event.altKey) {
      setLabel(null, idx);
      return true;
    }
    if (event.shiftKey) {
      setLabel(PRESENT_MARKS.includes(marks.value[idx] ?? 0) ? "absent" : "present", idx);
      return true;
    }
    return false;
  }

  async function setTag(idx: number) {
    await saveIfDirty();
    const count = tagChoices.value.length;
    sendMessage(model, "set_tag", { idx: ((idx % count) + count) % count });
  }

  async function setSort(mode: SortMode) {
    await saveIfDirty();
    sendMessage(model, "set_sort", { mode });
  }

  async function rerank() {
    await saveIfDirty();
    sendMessage(model, "rerank");
  }

  const SORT_MODES: { mode: SortMode; label: string; title: string }[] = [
    { mode: "uncertain", label: "Uncertain", title: "The most uncertain predictions first (the labels that teach the most), with some random picks" },
    { mode: "changes", label: "Changes", title: "The images whose tags would change first (the most confident first)" },
    { mode: "random", label: "Random", title: "In a random order" },
    { mode: "certain", label: "Certain", title: "The most certain predictions first" },
    {
      mode: "probability", label: "Probability",
      title: "All the images by the predicted probability, with the labeled ones at the start (present) and the end (absent), " +
        "so that the uncertain ones are in the middle (where labeling starts)",
    },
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

  // Note: In the mask mode, the mask's shortcuts come first, so `[` and `]` change the brush size instead of the tag
  let shortcuts: Shortcut[] = $derived([
    ...(maskMode ? [
      { code: "KeyB", callback: () => { brushMode = "brush"; } },
      { code: "KeyE", callback: () => { brushMode = "eraser"; } },
      { code: "BracketLeft", callback: () => changeBrushSize(1 / 1.2), repeat: true },
      { code: "BracketRight", callback: () => changeBrushSize(1.2), repeat: true },
      { code: "KeyZ", modifiers: ["ctrl"], callback: () => maskCanvas?.undo(), repeat: true },
      { code: "KeyS", modifiers: ["ctrl"], callback: () => { saveMask(); } },
      { code: "KeyI", callback: () => maskCanvas?.invert() },
      { code: "Delete", callback: () => maskCanvas?.clear() },
    ] satisfies Shortcut[] : []),
    ...(masksEnabled.value ? [{ code: "KeyM", callback: () => { toggleMaskMode(); } }] : []),
    ...labelShortcuts((label) => setLabel(label)),
  ]);

  let help: ShortcutHelp[] = $derived([
    { keys: [["S"], ["Y"]], text: "present" },
    { keys: [["D"], ["N"]], text: "absent" },
    { keys: [["U"]], text: "ambiguous" },
    { keys: [["A"], ["Backspace"]], text: "clear the label" },
    ...(masksEnabled.value ? [{ keys: [["M"]], text: maskMode ? "stop drawing the mask" : "draw the mask of the tag" }] : []),
    ...(maskMode ? [
      { keys: [["B"], ["E"]], text: "brush/eraser" },
      { keys: [["["], ["]"]], text: "brush size" },
      { keys: [["Ctrl", "Z"]], text: "undo" },
      { keys: [["Ctrl", "S"]], text: "save the mask (also when labeling or leaving the image)" },
      { keys: [["I"]], text: "invert" },
      { keys: [["Del"]], text: "clear" },
    ] : []),
  ]);

  let globalShortcuts: Shortcut[] = $derived([
    ...(grid.value ? labelShortcuts(setGridLabel) : []),
    { code: "KeyR", callback: () => { rerank(); } },
    { code: "BracketLeft", callback: () => { setTag(tagIdx.value - 1); } },
    { code: "BracketRight", callback: () => { setTag(tagIdx.value + 1); } },
  ]);

  function percent(value: number | null | undefined): string {
    return value === null || value === undefined ? "n/a" : `${Math.round(value * 100)}%`;
  }
</script>

<Viewer
  {model}
  {experimental}
  {loader}
  {notifier}
  {shortcuts}
  {help}
  beforeNavigate={saveIfDirty}
  imageContent={maskMode ? maskContent : undefined}
  bind:gridCursor
  {gridAction}
  gridHelp={[
    { keys: [["Shift", "Click"]], text: "present/absent" },
    { keys: [["Alt", "Click"]], text: "clear the label" },
    { keys: [["S"], ["D"], ["U"], ["A"]], text: "label the highlighted image" },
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
          {#if s.inferred}
            <span
              class="text-xs text-violet-700"
              title="From the label (and the mask) of the image it was cropped from. Label it to override."
            >
              inferred: <b>{s.inferred}</b>
            </span>
          {/if}
        </div>
      </div>
    {/if}

    {#if masksEnabled.value}
      <div class="flex flex-col gap-2 p-2 rounded-lg ring-1 ring-slate-200">
        <div class="flex flex-row flex-wrap items-center gap-2 text-sm">
          <Button size="sm" icon={IconBrush} active={maskMode} onclick={() => { toggleMaskMode(); }} title="Draw the mask of the tag: everything that makes it apply (M)">
            {maskMode ? "Drawing the mask" : "Draw the mask"}
          </Button>
          <span class="text-slate-500">
            {#if dirty}
              Unsaved changes
            {:else if maskKey.value}
              Has a mask
            {:else}
              No mask
            {/if}
          </span>
          {#if maskKey.value}
            <Button size="sm" variant="danger" icon={IconTrash} class="ml-auto" onclick={deleteMask}>Delete the mask</Button>
          {/if}
        </div>
        {#if maskMode}
          <div class="flex flex-row flex-wrap items-center gap-2">
            <Button size="sm" icon={IconBrush} active={brushMode == "brush"} onclick={() => { brushMode = "brush"; }}>Brush</Button>
            <Button size="sm" icon={IconEraser} active={brushMode == "eraser"} onclick={() => { brushMode = "eraser"; }}>Eraser</Button>
            <Button size="sm" icon={IconUndo} onclick={() => maskCanvas?.undo()}>Undo</Button>
            <Button size="sm" icon={IconContrast} onclick={() => maskCanvas?.invert()}>Invert</Button>
            <Button size="sm" icon={IconCircleSlash} onclick={() => maskCanvas?.clear()}>Clear</Button>
            <Button size="sm" icon={IconSave} active={dirty} disabled={!dirty || saving} onclick={() => { saveMask(); }}>
              {saving ? "Saving..." : "Save"}
            </Button>
          </div>
          <label class="flex flex-row items-center gap-3 text-sm text-slate-600">
            Size
            <input type="range" min="2" max="400" bind:value={brushSize} class="flex-1" />
            <span class="w-12 text-right">{brushSize}px</span>
          </label>
          <span class="text-xs text-slate-500">
            Saving a mask labels the image as having the tag. Its crops (with and without the mask) are then trained on too.
          </span>
        {/if}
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
          {#if st.confirmed || st.inferred}
            <span class="text-slate-500">
              (+{[st.confirmed && `${st.confirmed} confirmed`, st.inferred && `${st.inferred} inferred`].filter(Boolean).join(", ")})
            </span>
          {/if}
        </span>
        {#if st.crops}
          <span class="text-slate-500">Crops</span>
          <span title="Crops of the masked images, trained on along with the images">{st.crops} from the masks</span>
        {/if}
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

{#snippet maskContent(image: ViewerImage)}
  {#if image.url && image.key == imageKey.value && maskUrl !== undefined && maskUrlFor == imageKey.value}
    <MaskCanvas bind:this={maskCanvas} bind:dirty imageUrl={image.url} {maskUrl} mode={brushMode} {brushSize} />
  {/if}
{/snippet}

<style lang="postcss">
  @reference "./app.css";

  .label-btn {
    @apply flex-1 flex flex-row items-center justify-center gap-2 py-3 rounded-lg ring-1 text-base font-semibold transition-colors duration-100;
  }

  .label-kbd {
    @apply ml-1 px-1.5 text-xs font-semibold rounded-md ring-1 ring-current/30 opacity-70;
  }
</style>
