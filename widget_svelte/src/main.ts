import { defineWidget } from "./anywidget.svelte";
import TagReviewWidget from "./TagReviewWidget.svelte";
import ConfidenceReviewWidget from "./ConfidenceReviewWidget.svelte";
import PreviewWidget from "./PreviewWidget.svelte";
import SelectionWidget from "./SelectionWidget.svelte";
import TagEditorWidget from "./TagEditorWidget.svelte";
import MaskWidget from "./MaskWidget.svelte";
import ImageEditWidget from "./ImageEditWidget.svelte";
import CropWidget from "./CropWidget.svelte";
import FrameExtractWidget from "./FrameExtractWidget.svelte";
import TagCorrectionWidget from "./TagCorrectionWidget.svelte";
import AITKTrainingWidget from "./AITKTrainingWidget.svelte";
import "./app.css";

export default defineWidget({
  tag_review: TagReviewWidget,
  confidence_review: ConfidenceReviewWidget,
  preview: PreviewWidget,
  selection: SelectionWidget,
  tag_editor: TagEditorWidget,
  mask: MaskWidget,
  image_edit: ImageEditWidget,
  crop: CropWidget,
  frames: FrameExtractWidget,
  tag_correction: TagCorrectionWidget,
  aitk_training: AITKTrainingWidget,
});
