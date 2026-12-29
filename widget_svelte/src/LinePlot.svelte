<script lang="ts" module>
  export interface PlotSeries {
    name: string;
    color: string;
    /** Ascending. */
    steps: Int32Array;
    values: Float32Array;
  }
</script>

<script lang="ts">
  interface Props {
    /** All on the same scale. */
    series: PlotSeries[];
    /** How much to smooth the lines, from 0 (not at all) to 1. The original ones are shown faintly behind them. */
    smoothing?: number;
    logScale?: boolean;
    /** Fit the vertical axis to all the values, rather than to 98% of them. */
    showOutliers?: boolean;
    /** The visible range of steps, if zoomed in (by dragging). */
    zoom?: [number, number] | null;
    class?: string;
  };

  let {
    series,
    smoothing = 0,
    logScale = false,
    showOutliers = false,
    zoom = $bindable(null),
    class: extraClass = "",
  }: Props = $props();

  const MARGIN = { top: 8, right: 12, bottom: 22, left: 56 };
  const clipId = $props.id();

  let width = $state(0);
  let height = $state(0);
  const plotWidth = $derived(Math.max(width - MARGIN.left - MARGIN.right, 1));
  const plotHeight = $derived(Math.max(height - MARGIN.top - MARGIN.bottom, 1));

  /** An exponential moving average, without the bias towards the first value. */
  function smooth(values: Float32Array, amount: number): Float32Array {
    if (amount <= 0) return values;
    const result = new Float32Array(values.length);
    let sum = 0;
    let weight = 0;
    for (let i = 0; i < values.length; i++) {
      if (Number.isFinite(values[i])) {
        sum = sum * amount + values[i] * (1 - amount);
        weight = weight * amount + (1 - amount);
      }
      result[i] = weight > 0 ? sum / weight : NaN;
    }
    return result;
  }

  const lines = $derived(series.map(s => ({ ...s, smoothed: smooth(s.values, smoothing) })));

  const xDomain = $derived.by((): [number, number] => {
    if (zoom) return zoom;
    const nonEmpty = series.filter(s => s.steps.length > 0);
    if (nonEmpty.length == 0) return [0, 1];
    const min = Math.min(...nonEmpty.map(s => s.steps[0]));
    const max = Math.max(...nonEmpty.map(s => s.steps[s.steps.length - 1]));
    return [min, Math.max(max, min + 1)];
  });

  /** Whether the value can be shown on the current scale. */
  function isValid(value: number): boolean {
    return Number.isFinite(value) && (!logScale || value > 0);
  }

  const toScale = $derived(logScale ? Math.log10 : (value: number) => value);

  // On the scale, i.e. of the logarithms if `logScale` is set
  const yDomain = $derived.by((): [number, number] => {
    const raw: number[] = [];
    let min = Infinity;
    let max = -Infinity;
    for (const { steps, values, smoothed } of lines) {
      for (let i = 0; i < steps.length; i++) {
        if (steps[i] < xDomain[0] || steps[i] > xDomain[1]) continue;
        if (isValid(values[i])) raw.push(values[i]);
        if (isValid(smoothed[i])) {
          min = Math.min(min, smoothed[i]);
          max = Math.max(max, smoothed[i]);
        }
      }
    }
    if (raw.length == 0) return [0, 1];

    raw.sort((a, b) => a - b);
    const cut = showOutliers ? 0 : Math.floor(raw.length * 0.01);
    // Without smoothing, both are the same line, so its outliers have to be left out too
    if (smoothing <= 0) [min, max] = [Infinity, -Infinity];
    min = toScale(Math.min(min, raw[cut]));
    max = toScale(Math.max(max, raw[raw.length - 1 - cut]));

    const padding = (max - min) * 0.05 || Math.abs(max) * 0.05 || 1;
    return [min - padding, max + padding];
  });

  const xOf = $derived((step: number) => MARGIN.left + (step - xDomain[0]) / (xDomain[1] - xDomain[0]) * plotWidth);
  const yOf = $derived((value: number) =>
    MARGIN.top + (1 - (toScale(value) - yDomain[0]) / (yDomain[1] - yDomain[0])) * plotHeight);
  const stepAt = $derived((x: number) => {
    const fraction = Math.min(Math.max((x - MARGIN.left) / plotWidth, 0), 1);
    return xDomain[0] + fraction * (xDomain[1] - xDomain[0]);
  });

  /** The index of the first step that's not less than `step`. */
  function lowerBound(steps: Int32Array, step: number): number {
    let low = 0;
    let high = steps.length;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (steps[middle] < step) low = middle + 1; else high = middle;
    }
    return low;
  }

  function pathOf(steps: Int32Array, values: Float32Array): string {
    // One point beyond each edge, so that the line continues up to it
    const start = Math.max(lowerBound(steps, xDomain[0]) - 1, 0);
    const stop = Math.min(lowerBound(steps, xDomain[1] + 1) + 1, steps.length);
    const parts: string[] = [];
    let connected = false;
    for (let i = start; i < stop; i++) {
      if (!isValid(values[i])) {
        connected = false;
        continue;
      }
      parts.push(`${connected ? "L" : "M"}${xOf(steps[i]).toFixed(1)},${yOf(values[i]).toFixed(1)}`);
      connected = true;
    }
    return parts.join("");
  }

  function niceTicks([min, max]: [number, number], count: number): number[] {
    const rough = (max - min) / Math.max(count, 1);
    const power = 10 ** Math.floor(Math.log10(rough));
    const step = [1, 2, 5, 10].map(m => m * power).find(s => s >= rough) ?? rough;
    const ticks: number[] = [];
    for (let i = Math.ceil(min / step); i * step <= max; i++) ticks.push(i * step);
    return ticks;
  }

  const xTicks = $derived(niceTicks(xDomain, plotWidth / 90).filter(Number.isInteger));
  const yTicks = $derived.by(() => {
    if (!logScale) return niceTicks(yDomain, plotHeight / 40);
    // 1, 2 and 5 of each decade, unless the range is too narrow (or too wide) for that
    const ticks: number[] = [];
    for (let power = Math.floor(yDomain[0]); power <= yDomain[1]; power++) {
      ticks.push(...[1, 2, 5].map(m => m * 10 ** power));
    }
    const visible = ticks.filter(t => Math.log10(t) >= yDomain[0] && Math.log10(t) <= yDomain[1]);
    if (visible.length < 2) return niceTicks([10 ** yDomain[0], 10 ** yDomain[1]], plotHeight / 40).filter(t => t > 0);
    return visible.length > plotHeight / 20 ? visible.filter(t => Number.isInteger(Math.log10(t))) : visible;
  });

  function format(value: number): string {
    if (!Number.isFinite(value)) return "–";
    if (value == 0) return "0";
    const magnitude = Math.abs(value);
    return magnitude < 1e-3 || magnitude >= 1e5
      ? value.toExponential(2).replace(/\.?0+e/, "e")
      : String(Number(value.toPrecision(4)));
  }

  let pointerX: number | null = $state(null);
  let dragStart: number | null = $state(null);

  const hovered = $derived.by(() => {
    if (pointerX === null) return null;
    const target = stepAt(pointerX);

    // Snaps to the closest step of any of the series
    let step: number | null = null;
    for (const { steps } of lines) {
      const idx = lowerBound(steps, target);
      for (const candidate of [steps[idx - 1], steps[idx]]) {
        if (candidate === undefined || candidate < xDomain[0] || candidate > xDomain[1]) continue;
        if (step === null || Math.abs(candidate - target) < Math.abs(step - target)) step = candidate;
      }
    }
    if (step === null) return null;

    return {
      step,
      items: lines.flatMap(({ name, color, steps, values, smoothed }) => {
        const idx = lowerBound(steps, step);
        return steps[idx] === step ? [{ name, color, value: values[idx], smoothed: smoothed[idx] }] : [];
      }),
    };
  });

  function localX(event: PointerEvent): number {
    return event.clientX - (event.currentTarget as Element).getBoundingClientRect().left;
  }

  function onpointerdown(event: PointerEvent) {
    if (event.button != 0) return;
    (event.currentTarget as Element).setPointerCapture(event.pointerId);
    dragStart = localX(event);
  }

  function onpointerup(event: PointerEvent) {
    if (dragStart === null) return;
    const [from, to] = [dragStart, localX(event)].sort((a, b) => a - b).map(stepAt);
    // Not a click
    if (Math.abs(localX(event) - dragStart) > 5 && to - from >= 2) zoom = [from, to];
    dragStart = null;
  }
</script>

<div class={["relative select-none", extraClass]} bind:clientWidth={width} bind:clientHeight={height}>
  <!-- svelte-ignore a11y_no_static_element_interactions (everything is also available without the pointer) -->
  <svg
    {width}
    {height}
    class="absolute inset-0 cursor-crosshair touch-none"
    onpointermove={(event) => { pointerX = localX(event); }}
    onpointerleave={() => { pointerX = null; }}
    {onpointerdown}
    {onpointerup}
    onpointercancel={() => { dragStart = null; }}
    ondblclick={() => { zoom = null; }}
  >
    <clipPath id={clipId}>
      <rect x={MARGIN.left} y={MARGIN.top} width={plotWidth} height={plotHeight} />
    </clipPath>

    {#each yTicks as tick (tick)}
      <line x1={MARGIN.left} x2={MARGIN.left + plotWidth} y1={yOf(tick)} y2={yOf(tick)} class="stroke-gray-200" />
      <text x={MARGIN.left - 6} y={yOf(tick)} text-anchor="end" dominant-baseline="middle" class="tick">{format(tick)}</text>
    {/each}
    {#each xTicks as tick (tick)}
      <text x={xOf(tick)} y={MARGIN.top + plotHeight + 15} text-anchor="middle" class="tick">{tick}</text>
    {/each}
    <line
      x1={MARGIN.left} x2={MARGIN.left + plotWidth}
      y1={MARGIN.top + plotHeight} y2={MARGIN.top + plotHeight}
      class="stroke-gray-400"
    />

    <g clip-path="url(#{clipId})" fill="none" stroke-linejoin="round" stroke-linecap="round">
      {#if smoothing > 0}
        {#each lines as { name, color, steps, values } (name)}
          <path d={pathOf(steps, values)} stroke={color} stroke-width="1" opacity="0.25" />
        {/each}
      {/if}
      {#each lines as { name, color, steps, smoothed } (name)}
        <path d={pathOf(steps, smoothed)} stroke={color} stroke-width="2" />
      {/each}
      {#if hovered}
        <line
          x1={xOf(hovered.step)} x2={xOf(hovered.step)}
          y1={MARGIN.top} y2={MARGIN.top + plotHeight}
          class="stroke-gray-400"
        />
        {#each hovered.items as { name, color, smoothed } (name)}
          {#if isValid(smoothed)}
            <circle cx={xOf(hovered.step)} cy={yOf(smoothed)} r="4" fill={color} stroke="white" stroke-width="2" />
          {/if}
        {/each}
      {/if}
      {#if dragStart !== null && pointerX !== null}
        <rect
          x={Math.min(dragStart, pointerX)} width={Math.abs(pointerX - dragStart)}
          y={MARGIN.top} height={plotHeight}
          class="fill-blue-500/15"
        />
      {/if}
    </g>
  </svg>

  {#if hovered}
    {@const x = xOf(hovered.step)}
    <div
      class="absolute top-2 z-10 px-2 py-1 rounded-md border border-gray-300 bg-white/95 shadow-sm text-xs text-gray-600 pointer-events-none whitespace-nowrap"
      style:left={x < width / 2 ? `${x + 10}px` : undefined}
      style:right={x < width / 2 ? undefined : `${width - x + 10}px`}
    >
      <div>Step {hovered.step}</div>
      {#each hovered.items as { name, color, value, smoothed } (name)}
        <div class="flex items-center gap-1.5">
          <span class="w-3 h-0.5 rounded-full" style:background-color={color}></span>
          <strong class="text-gray-900 tabular-nums">{format(smoothed)}</strong>
          <span>{name}{#if smoothing > 0}&nbsp;(raw {format(value)}){/if}</span>
        </div>
      {/each}
    </div>
  {/if}
</div>

<style lang="postcss">
  @reference "./app.css";

  .tick {
    @apply fill-gray-500 tabular-nums;
    font-size: 11px;
  }
</style>
