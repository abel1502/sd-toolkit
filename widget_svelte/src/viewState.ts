/**
 * The frontend-only state of a widget that should survive its view being rendered again (e.g. when the notebook
 * re-creates the output). Keyed by the widget's model.
 *
 * Stored on `globalThis` for the same reason as `enabledHotkeys` (see `hotkeys.ts`).
 */
export interface ViewState {
  /** The highlighted image in the grid view. */
  gridCursor: number | null;
  /** The scroll position of the grid view (`null` to center it on the cursor). */
  gridScroll: number | null;
  /** The height of the main area, if the user has resized it (as a CSS value). Shared by the image and grid views. */
  areaHeight: string | null;
}

const KEY = Symbol.for("sd_toolkit.view_states");

type StatesGlobal = typeof globalThis & Record<symbol, WeakMap<object, ViewState> | undefined>;

const states: WeakMap<object, ViewState> = ((globalThis as StatesGlobal)[KEY] ??= new WeakMap());

export function viewStateOf(model: object): ViewState {
  let state = states.get(model);
  if (!state) {
    state = { gridCursor: null, gridScroll: null, areaHeight: null };
    states.set(model, state);
  }
  return state;
}
