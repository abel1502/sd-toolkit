<script lang="ts">
  import { onDestroy, tick, untrack } from "svelte";
  import type { Component } from "svelte";
  import IconPlay from "@lucide/svelte/icons/play";
  import IconSquare from "@lucide/svelte/icons/square";
  import IconSave from "@lucide/svelte/icons/save";
  import IconImagePlus from "@lucide/svelte/icons/image-plus";
  import IconLoader from "@lucide/svelte/icons/loader-circle";
  import IconCheck from "@lucide/svelte/icons/circle-check";
  import IconAlert from "@lucide/svelte/icons/circle-alert";
  import IconPause from "@lucide/svelte/icons/circle-pause";
  import IconClock from "@lucide/svelte/icons/clock";
  import IconX from "@lucide/svelte/icons/x";
  import IconZoomOut from "@lucide/svelte/icons/zoom-out";

  import type { WidgetProps } from "./anywidget.svelte";
  import { useTrait, invoke } from "./anywidget.svelte";
  import { Notifier, ActionStatus } from "./notifier.svelte";
  import { TwoStepConfirm } from "./confirm.svelte";
  import { ImageLoader } from "./imageLoader";
  import Button from "./Button.svelte";
  import Toggle from "./Toggle.svelte";
  import Thumbnail from "./Thumbnail.svelte";
  import LinePlot from "./LinePlot.svelte";
  import type { PlotSeries } from "./LinePlot.svelte";

  type JobState = "new" | "queued" | "running" | "stopping" | "stopped" | "error" | "completed";

  interface JobStatus {
    state: JobState;
    step: number;
    total_steps: number;
    info: string;
    speed: string;
  }

  interface Sample {
    path: string;
    key: string;
    step: number;
    prompt_idx: number;
  }

  interface AITKTrainingTraits {
    name: string;
    status: JobStatus | null;
    controllable: boolean;
    eta: number | null;
    metrics: Record<string, { steps: DataView<ArrayBuffer>, values: DataView<ArrayBuffer> }>;
    samples: Sample[];
    prompts: string[];
    log: string;
    problem: string;
  }

  // These mustn't ever change, so we get rid of reactivity here.
  let _props: WidgetProps<AITKTrainingTraits> = $props();
  let { model, experimental } = untrack(() => _props);

  const name = useTrait(model, "name");
  const status = useTrait(model, "status");
  const controllable = useTrait(model, "controllable");
  const eta = useTrait(model, "eta");
  const metrics = useTrait(model, "metrics");
  const samples = useTrait(model, "samples");
  const prompts = useTrait(model, "prompts");
  const log = useTrait(model, "log");
  const problem = useTrait(model, "problem");

  // Status

  const STATES: Record<JobState, { label: string, icon: Component<any>, class: string }> = {
    new: { label: "Not started", icon: IconClock, class: "bg-gray-100 text-gray-700 ring-gray-300" },
    queued: { label: "Queued", icon: IconClock, class: "bg-gray-100 text-gray-700 ring-gray-300" },
    running: { label: "Running", icon: IconLoader, class: "bg-blue-50 text-blue-800 ring-blue-300" },
    stopping: { label: "Stopping", icon: IconLoader, class: "bg-amber-50 text-amber-800 ring-amber-300" },
    stopped: { label: "Stopped", icon: IconPause, class: "bg-amber-50 text-amber-800 ring-amber-300" },
    error: { label: "Failed", icon: IconAlert, class: "bg-red-50 text-red-800 ring-red-300" },
    completed: { label: "Completed", icon: IconCheck, class: "bg-emerald-50 text-emerald-800 ring-emerald-300" },
  };

  function formatDuration(seconds: number): string {
    const minutes = Math.round(seconds / 60);
    if (minutes < 1) return "less than a minute";
    return minutes < 60 ? `${minutes} min` : `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
  }

  const notifier = new Notifier();
  const confirm = new TwoStepConfirm<string>();
  const actions = {
    start: new ActionStatus(notifier),
    stop: new ActionStatus(notifier),
    save_now: new ActionStatus(notifier),
    sample_now: new ActionStatus(notifier),
  };

  async function act(action: keyof typeof actions) {
    await actions[action].run(invoke(experimental, "job_action", { action }, [], { timeoutMs: 30_000 }));
    // It might have been completed before
    startRefreshing();
  }

  // Updates

  const REFRESH_INTERVAL_MS = 3000;
  let refreshTimer: ReturnType<typeof setTimeout> | undefined;
  let refreshing = false;
  let destroyed = false;

  async function refresh() {
    refreshing = true;
    let live = true;
    try {
      // If the kernel is busy, this waits for as long as it takes, so that the requests don't pile up
      const [response] = await invoke<{ live: boolean }>(experimental, "do_refresh", {}, [], { timeoutMs: 24 * 3600 * 1000 });
      live = response.live;
    } catch (e) {
      console.error(e);
    }
    refreshing = false;
    if (live && !destroyed) refreshTimer = setTimeout(refresh, REFRESH_INTERVAL_MS);
  }

  function startRefreshing() {
    if (refreshing || !controllable.value) return;
    clearTimeout(refreshTimer);
    refresh();
  }

  startRefreshing();
  onDestroy(() => {
    destroyed = true;
    clearTimeout(refreshTimer);
  });

  // Metrics

  const COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];

  /** Metrics are only plotted together if they're on the same scale, which is the case for the losses. */
  const groups = $derived.by(() => {
    const result = new Map<string, string[]>();
    for (const key of Object.keys(metrics.value)) {
      const group = key.startsWith("loss/") ? "loss" : key;
      result.set(group, [...(result.get(group) ?? []), key]);
    }
    return result;
  });
  let selectedGroup: string | null = $state(null);
  const group = $derived(
    selectedGroup !== null && groups.has(selectedGroup) ? selectedGroup
      : groups.has("loss") ? "loss" : [...groups.keys()][0] ?? null,
  );
  const groupKeys = $derived(group !== null ? groups.get(group)! : []);
  let hidden: string[] = $state([]);

  const series = $derived.by((): PlotSeries[] => groupKeys.flatMap((key, i) => {
    // Note: There are never that many of them in practice
    if (hidden.includes(key) || i >= COLORS.length) return [];
    const { steps, values } = metrics.value[key];
    // Copied, since the arrays require alignment
    const copy = (view: DataView<ArrayBuffer>) => view.buffer.slice(view.byteOffset, view.byteOffset + view.byteLength);
    return [{
      name: key.replace(/^loss\//, ""),
      color: COLORS[i],
      steps: new Int32Array(copy(steps)),
      values: new Float32Array(copy(values)),
    }];
  }));

  let smoothing = $state(60);
  let logScale = $state(false);
  let showOutliers = $state(false);
  let zoom: [number, number] | null = $state(null);

  // Samples

  const loader = new ImageLoader(experimental, { maxEntries: 512 });
  onDestroy(() => loader.dispose());

  const samplesByPrompt = $derived.by(() => {
    const result = new Map<number, Sample[]>();
    for (const sample of samples.value) {
      result.set(sample.prompt_idx, [...(result.get(sample.prompt_idx) ?? []), sample]);
    }
    return [...result.entries()].sort(([a], [b]) => a - b);
  });

  /** Keeps the strip scrolled to the latest sample, unless the user has scrolled away from it. */
  function followEnd(count: () => number) {
    return (element: HTMLElement) => {
      let following = true;
      const onscroll = () => {
        following = element.scrollLeft + element.clientWidth >= element.scrollWidth - 8;
      };
      element.addEventListener("scroll", onscroll);
      $effect(() => {
        count();
        if (following) element.scrollLeft = element.scrollWidth;
      });
      return () => element.removeEventListener("scroll", onscroll);
    };
  }

  let openedPath: string | null = $state(null);
  const opened = $derived(samples.value.find(sample => sample.path == openedPath) ?? null);
  let fullImage: { url: string } | null = $state(null);
  let viewer: HTMLElement | undefined = $state();

  $effect(() => {
    if (!opened) return;
    let cancelled = false;
    loader.load({ path: opened.path }, opened.key).then(
      ({ url }) => { if (!cancelled) fullImage = { url }; },
      (e) => { if (!cancelled) notifier.show(String(e), "error"); },
    );
    return () => { cancelled = true; };
  });

  async function open(sample: Sample) {
    openedPath = sample.path;
    await tick();
    viewer?.focus({ preventScroll: true });
  }

  function onViewerKey(event: KeyboardEvent) {
    if (!opened || event.ctrlKey || event.altKey || event.metaKey) return;

    const move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    if (move) {
      const row = samplesByPrompt.findIndex(([idx]) => idx == opened.prompt_idx);
      const nextRow = samplesByPrompt[row + move[1]]?.[1];
      const next = move[1] != 0
        ? nextRow?.find(sample => sample.step == opened.step)
        : samplesByPrompt[row][1][samplesByPrompt[row][1].indexOf(opened) + move[0]];
      if (next) openedPath = next.path;
    } else if (event.key == "Escape") {
      openedPath = null;
    } else {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
  }

  // Log

  /** Keeps the log scrolled to the end, unless the user has scrolled up. */
  function followLog(element: HTMLElement) {
    let following = true;
    const onscroll = () => {
      following = element.scrollTop + element.clientHeight >= element.scrollHeight - 8;
    };
    element.addEventListener("scroll", onscroll);
    $effect(() => {
      log.value;
      if (following) element.scrollTop = element.scrollHeight;
    });
    return () => element.removeEventListener("scroll", onscroll);
  }
</script>

<!-- Focusable, so that VS Code doesn't focus (and scroll to) the first button when the output is clicked -->
<div
  class="flex flex-col gap-4 w-full p-4 border rounded-lg bg-white shadow-sm overflow-hidden text-black outline-none"
  tabindex="-1"
>
  <div class="flex flex-wrap items-center gap-x-3 gap-y-2">
    {#if status.value}
      {@const { label, icon: Icon, class: stateClass } = STATES[status.value.state]}
      <span class={["inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-sm ring-1", stateClass]}>
        <Icon class={["w-4 h-4", Icon == IconLoader && "animate-spin"]} />
        {label}
      </span>
    {/if}
    <span class="font-semibold break-all">{name.value}</span>
    {#if status.value?.info && status.value.state != "completed"}
      <span class="text-sm text-gray-600 min-w-0 line-clamp-3" title={status.value.info}>{status.value.info}</span>
    {/if}

    {#if status.value && controllable.value}
      <div class="flex flex-wrap gap-2 ml-auto">
        {#if status.value.state == "running"}
          <Button size="sm" icon={IconImagePlus} status={actions.sample_now.state} onclick={() => act("sample_now")} title="Generate the samples after the current step">
            Sample now
          </Button>
          <Button size="sm" icon={IconSave} status={actions.save_now.state} onclick={() => act("save_now")} title="Save a checkpoint after the current step">
            Save now
          </Button>
        {/if}
        {#if status.value.state == "running" || status.value.state == "queued"}
          <Button
            size="sm"
            icon={IconSquare}
            variant={confirm.pending == "stop" ? "confirm-danger" : "danger"}
            status={actions.stop.state}
            onclick={() => { if (confirm.request("stop")) act("stop"); }}
            title="What was trained since the last checkpoint will be lost"
          >
            {confirm.pending == "stop" ? "Click again to stop" : "Stop"}
          </Button>
        {:else if ["new", "stopped", "error"].includes(status.value.state)}
          <Button size="sm" variant="primary" icon={IconPlay} status={actions.start.state} onclick={() => act("start")}>
            {status.value.state == "new" ? "Start" : "Resume"}
          </Button>
        {/if}
      </div>
    {/if}
  </div>

  {#if notifier.current}
    <div class={["text-sm", notifier.current.kind == "error" ? "text-red-700" : "text-gray-700"]}>{notifier.current.text}</div>
  {/if}
  {#if problem.value}
    <div class="flex items-start gap-1.5 text-sm text-amber-800">
      <IconAlert class="w-4 h-4 mt-0.5 shrink-0" />
      <span class="whitespace-pre-wrap break-words min-w-0">{problem.value}</span>
    </div>
  {/if}

  {#if status.value && status.value.total_steps > 0}
    {@const { step, total_steps, speed, state } = status.value}
    <div>
      <div class="h-2 rounded-full bg-gray-200 overflow-hidden">
        <div class="h-full rounded-full bg-blue-500 transition-[width]" style:width="{Math.min(step / total_steps, 1) * 100}%"></div>
      </div>
      <div class="flex flex-wrap gap-x-4 mt-1 text-sm text-gray-600 tabular-nums">
        <span>Step {step} / {total_steps}</span>
        {#if state == "running" && speed}<span>{speed}</span>{/if}
        {#if eta.value !== null}<span>{formatDuration(eta.value)} left</span>{/if}
      </div>
    </div>
  {/if}

  <section>
    <div class="flex flex-wrap items-center gap-x-4 gap-y-1 mb-1 text-sm text-gray-700">
      {#if groups.size > 1}
        <select
          class="px-2 py-0.5 border border-gray-300 rounded-md bg-white"
          aria-label="Metric"
          value={group}
          onchange={(event) => { selectedGroup = event.currentTarget.value; }}
        >
          {#each groups.keys() as key (key)}<option value={key}>{key}</option>{/each}
        </select>
      {:else}
        <h3 class="font-semibold">{group ?? "Loss"}</h3>
      {/if}

      {#if groupKeys.length > 1}
        {#each groupKeys.slice(0, COLORS.length) as key, i (key)}
          <label class="inline-flex items-center gap-1.5 cursor-pointer">
            <input
              type="checkbox"
              checked={!hidden.includes(key)}
              onchange={() => { hidden = hidden.includes(key) ? hidden.filter(k => k != key) : [...hidden, key]; }}
            />
            <span class="w-4 h-0.5 rounded-full" style:background-color={COLORS[i]}></span>
            {key.replace(/^loss\//, "")}
          </label>
        {/each}
      {/if}

      {#if group !== null}
        <div class="flex flex-wrap items-center gap-x-4 gap-y-1 ml-auto">
          {#if zoom}
            <Button size="sm" icon={IconZoomOut} onclick={() => { zoom = null; }}>Reset zoom</Button>
          {/if}
          <label class="inline-flex items-center gap-2">
            Smoothing
            <input type="range" min="0" max="100" bind:value={smoothing} class="w-24" />
          </label>
          <Toggle size="sm" bind:checked={logScale}>Log scale</Toggle>
          <Toggle size="sm" bind:checked={showOutliers} title="Fit the plot to all the values, not just 98% of them">Outliers</Toggle>
        </div>
      {/if}
    </div>

    {#if group !== null}
      <!-- The slider is logarithmic in the number of the averaged steps: 0 is none, 50 is 30, 100 is 1000 -->
      <LinePlot
        class="h-64"
        {series}
        smoothing={smoothing == 0 ? 0 : 1 - 1 / 1000 ** (smoothing / 100)}
        {logScale}
        {showOutliers}
        bind:zoom
      />
    {:else}
      <div class="grid place-items-center h-24 rounded-md bg-gray-50 text-sm text-gray-500">No losses logged yet</div>
    {/if}
  </section>

  <section>
    <h3 class="mb-1 text-sm font-semibold text-gray-700">Samples</h3>
    {#if opened}
      <!-- svelte-ignore a11y_no_noninteractive_tabindex (for the keyboard navigation) -->
      <div
        bind:this={viewer}
        class="relative flex flex-col h-144 mb-3 rounded-md bg-gray-100 outline-none focus-visible:ring-2 ring-blue-300"
        tabindex="0"
        role="group"
        aria-label="Sample viewer"
        onkeydown={onViewerKey}
      >
        <!-- The previous one is shown until the next one is loaded, so that they can be compared without flickering -->
        <img src={fullImage?.url} alt="Step {opened.step}" class="flex-1 min-h-0 w-full object-contain" />
        <div class="px-3 py-1.5 text-sm text-gray-700">
          Step {opened.step}
          <span class="text-gray-500">&ndash; <kbd>←</kbd>/<kbd>→</kbd> other steps, <kbd>↑</kbd>/<kbd>↓</kbd> other prompts, <kbd>Esc</kbd> close</span>
        </div>
        <Button size="sm" class="absolute top-2 right-2" icon={IconX} title="Close" aria-label="Close" onclick={() => { openedPath = null; }} />
      </div>
    {/if}

    {#each samplesByPrompt as [promptIdx, row] (promptIdx)}
      <div class="mb-2">
        {#if prompts.value[promptIdx]}
          <div class="mb-1 text-xs text-gray-500 truncate" title={prompts.value[promptIdx]}>{prompts.value[promptIdx]}</div>
        {/if}
        <div class="flex gap-2 pb-1 overflow-x-auto" {@attach followEnd(() => row.length)}>
          {#each row as sample (sample.key)}
            <button
              type="button"
              class={["shrink-0 rounded-md overflow-hidden border-2", sample.path == openedPath ? "border-blue-500" : "border-transparent"]}
              onclick={() => open(sample)}
            >
              <Thumbnail {loader} path={sample.path} imageKey={sample.key} size={160} />
              <div class="text-xs text-gray-600 tabular-nums">{sample.step}</div>
            </button>
          {/each}
        </div>
      </div>
    {:else}
      <div class="grid place-items-center h-16 rounded-md bg-gray-50 text-sm text-gray-500">No samples yet</div>
    {/each}
  </section>

  <details>
    <summary class="text-sm font-semibold text-gray-700 cursor-pointer">Log</summary>
    <pre
      class="h-64 min-h-24 mt-1 p-2 resize-y overflow-auto rounded-md bg-gray-900 text-gray-100 text-xs font-mono"
      {@attach followLog}
    >{log.value || "The log is empty"}</pre>
  </details>
</div>
