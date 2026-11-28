<script lang="ts">
  import { onDestroy, untrack } from "svelte";
  import type { WidgetProps } from "./anywidget.svelte";
  import { useTrait } from "./anywidget.svelte";
  import { ImageLoader } from "./imageLoader";
  import type { ViewerTraits } from "./types";
  import TagsSection from "./TagsSection.svelte";
  import Viewer from "./Viewer.svelte";

  // These mustn't ever change, so we get rid of reactivity here.
  let _props: WidgetProps<ViewerTraits> = $props();
  let { model, experimental } = untrack(() => _props);

  const loader = new ImageLoader(experimental);
  onDestroy(() => loader.dispose());

  const tags = useTrait(model, "tags");
  const tagsText = useTrait(model, "tags_text");
</script>

<Viewer {model} {experimental} {loader} showInfo={true}>
  {#snippet side()}
    <TagsSection tags={tags.value} tagsText={tagsText.value} />
  {/snippet}
</Viewer>
