# CCTV candidate ranking and sighting de-duplication

The video search now prints the Reciprocal Rank Fusion (RRF) score alongside the independent ResNet50 and ArcFace cosine similarities. The API uses this RRF score to order candidates; it does not sort the fused results by ResNet50 cosine alone.

The API also suppresses candidates from the same camera when their timestamps are within 30 seconds, keeping the higher-ranked candidate. This is a presentation-level de-duplication heuristic. It is **not** person tracking, proof that two frames show the same individual, or cross-camera identity linking. Different camera IDs remain separate.

## Score interpretation

- ResNet50 cosine: similarity in the trained ResNet50 embedding space.
- ArcFace cosine: similarity in the ArcFace ONNX embedding space.
- Fused rank score: reciprocal-rank fusion of the two model rankings.
- None of these values is a calibrated probability or identity confirmation.
- Detection confidence measures face detector confidence, not identity confidence.

The top-five list contains distinct time-window candidates under the heuristic above, not five independently verified sightings. Thresholds and operational accuracy must be evaluated on a labelled, identity-disjoint validation set before deployment.

## Run backend unit tests

From the repository root:

```powershell
python -m unittest backend.tests.test_sighting_ranking
```
