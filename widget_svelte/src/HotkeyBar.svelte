<script lang="ts">
  import { onDestroy, onMount } from "svelte";
  import type { Snippet } from "svelte";

  import { enabledHotkeys, dispatchShortcut, type Shortcut, type ShortcutHelp } from "./hotkeys";
  import Toggle from "./Toggle.svelte";
  import { mountTargetOf } from "./anywidget.svelte";

  interface Props {
    shortcuts: Shortcut[];
    help: ShortcutHelp[];
    class?: string;
    /** Shown to the left of the shortcuts list. */
    children?: Snippet;
    /** The whole widget. While the shortcuts are enabled, plain key presses in it don't reach the notebook. */
    container?: HTMLElement;
  };

  let { shortcuts, help, class: extraClass = "", children, container }: Props = $props();

  // Identifies this widget in the global hotkeys state.
  const hotkeyScope = globalThis.crypto?.randomUUID?.()
    ?? `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;

  let hotkeysEnabled = $derived($enabledHotkeys === hotkeyScope);

  function releaseHotkeys() {
    enabledHotkeys.update(scope => scope === hotkeyScope ? null : scope);
  }

  function updateHotkeysEnabled(enabled: boolean) {
    if (enabled) {
      enabledHotkeys.set(hotkeyScope);
    } else {
      releaseHotkeys();
    }
  }

  // A newly rendered widget takes the shortcuts over, since it's most likely the one the user wants to use
  onMount(() => enabledHotkeys.set(hotkeyScope));
  onDestroy(releaseHotkeys);

  function onkeydown(event: KeyboardEvent) {
    if (!hotkeysEnabled) {
      return;
    }

    if (!dispatchShortcut(shortcuts, event) && isUnfocused(event.target)) {
      blockNotebookKey(event);
    }
  }

  // Note: Keys that aren't shortcuts would otherwise reach the notebook, whose own (unmodified) shortcuts are easy to
  // trigger by accident (e.g. X cuts the cell in VS Code).
  // That's done in the bubble phase on the widget's mount target, after the widget has handled the key: Svelte's own
  // handlers (e.g. `onkeydown` on an input) are delegated to that element (registered there at mount, so before this
  // listener), and stopping the key any lower would disable them. It can't be any higher either: JupyterLab handles
  // its shortcuts on the document, and VS Code forwards the keys to the editor from the bubble phase on the window
  // (without checking `defaultPrevented`).
  $effect(() => {
    if (!container || !hotkeysEnabled) return;
    const element = mountTargetOf(container);
    element.addEventListener("keydown", blockNotebookKey);
    element.addEventListener("keyup", blockNotebookKey);
    return () => {
      element.removeEventListener("keydown", blockNotebookKey);
      element.removeEventListener("keyup", blockNotebookKey);
    };
  });

  /**
   * Whether nothing in particular has the focus (e.g. after clicking the empty space of VS Code's output webview), in
   * which case the keys are meant for the widget too.
   */
  function isUnfocused(target: EventTarget | null): boolean {
    return target === document.body || target === document.documentElement;
  }

  /** Keys that keep working for the notebook: navigating out of the output, and those with modifiers (e.g. copying). */
  const PASSED_KEYS = new Set(["Escape", "Tab", "PageUp", "PageDown"]);

  function blockNotebookKey(event: KeyboardEvent) {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (PASSED_KEYS.has(event.key) || /^F\d+$/.test(event.key)) return;
    event.stopPropagation();
  }
</script>

<!-- Capture phase, so that the shortcuts take precedence over the notebook's own (e.g. JupyterLab's command mode ones). -->
<svelte:window onkeydowncapture={onkeydown} onkeyupcapture={(event) => { if (hotkeysEnabled && isUnfocused(event.target)) blockNotebookKey(event); }} />

<div class={[
  "w-full flex flex-row gap-2 justify-center text-sm text-slate-600",
  extraClass,
]}>
  {@render children?.()}
  <div class="min-w-48 flex-1 py-1 overflow-x-auto scrollbar-hidden">
    <div class="flex w-max gap-2 whitespace-nowrap">
      <span>Keyboard shortcuts:</span>
      {#each help as { keys, text }, i}
        <span>
          {#each keys as combo, j}
            {#if j > 0}/{/if}
            {#each combo as key, k}
              {#if k > 0}+{/if}<kbd>{key}</kbd>
            {/each}
          {/each}
          &ndash; {text}{i == help.length - 1 ? "." : ";"}
        </span>
      {/each}
    </div>
  </div>

  <Toggle class="ml-auto" checked={hotkeysEnabled} onchange={updateHotkeysEnabled}>
    Keyboard shortcuts
  </Toggle>
</div>

<style lang="postcss">
  @reference "./app.css";

  kbd {
    @apply align-baseline p-1 text-xs font-semibold text-slate-600 border-gray-400 bg-gray-200 border rounded-lg;
  }
</style>
