# ArcFace model setup

The CCTV search pipeline uses the trained ResNet50 checkpoint and InsightFace ArcFace as two independent face-embedding models. The ArcFace model is intentionally not committed to Git because it is a large binary weight file and is excluded by the repository's `.gitignore`.

## Required model file

Place the InsightFace `w600k_r50.onnx` file at:

```
models/arcface/w600k_r50.onnx
```

To obtain it, download the `buffalo_l.zip` model pack from the [InsightFace model zoo release](https://github.com/deepinsight/insightface/releases/tag/model-zoo), extract it, and copy `w600k_r50.onnx` into the path above.

Install ONNX Runtime in the same Python environment used to run the search:

```powershell
python -m pip install onnxruntime
```

The model expects aligned BGR face crops normalized to [-1, 1], with shape `N x 3 x 112 x 112`, and returns 512-dimensional embeddings.

## Important

ResNet50 and ArcFace embeddings belong to different feature spaces. Their cosine scores are reported separately; they are not directly averaged or treated as identity probabilities. ResNet50 remains the primary candidate-ranking score, while ArcFace provides an independent comparison signal for human review.

Review InsightFace's model-pack license and usage restrictions before using the pretrained weights outside an academic/research demonstration.
