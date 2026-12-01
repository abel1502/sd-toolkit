import type { Component } from "svelte";
import type { ActionState } from "./notifier.svelte";

export interface TagGroupInfo {
  tags: TagInfo[];
  level: number;
  hotkey: string | null;
};

export interface TagInfo {
  tag: string;
  path: string[];
  path_str: string;
};

export interface TagDisplay {
  path: string[];
  path_str: string;
  tag: string;
  category: string;
  origin: string;
  confidence: number;
  is_trigger: boolean;
};

export interface InfoItem {
  key: string;
  value: string;
};

export interface MarkStyle {
  label: string;
  color: string;
  /** A tentative status: outlined dashed in the grid, not shown on the navigation bar or as the badge. */
  dashed: boolean;
};

export interface ImageButton {
  icon: Component<any>;
  title: string;
  onclick: () => unknown;
  /** The state of the button's action (see `ActionStatus`). */
  status?: ActionState;
};

export interface ToggleTagEvent {
  path: string[];
  present: boolean;
};

export interface ToggleGroupEvent {
  idx: number;
  present: boolean;
};

export interface SwitchImageEvent {
  idx: number;
};

/** The traits of `ImageViewerWidget`. */
export interface ViewerTraits {
  _component: string;
  image_idx: number;
  image_count: number;
  image_path: string;
  image_key: string;
  image_info: InfoItem[];
  image_marks: number[];
  mark_styles: (MarkStyle | null)[];
  has_done_screen: boolean;
  /** `null` if the widget doesn't have the switch. */
  save_unchanged: boolean | null;
  grid: boolean;
  grid_size: number;
  grid_version: number;
  /** Only synced by the widgets that show the tags (see `TagsSection`). */
  tags: TagDisplay[];
  tags_text: string;
};

/** An image in the grid view (see `GridItem` on the Python side). */
export interface GridItem {
  key: string;
  name: string;
  animated: boolean;
  error: string | null;
};

/** The image currently shown by the `Viewer`. */
export interface ViewerImage {
  idx: number;
  url: string | null;
  /** The key of the loaded version of the image (may lag behind the `image_key` trait while loading). */
  key: string;
};
