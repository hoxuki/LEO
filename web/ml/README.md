# web/ml — LEO's three networks in plain JavaScript

Zero-dependency inference for the grader (EfficientNet-B0 + heads), the foam segmenter (B0 features[:8] + FPN) and the
inverse-pour CNN. Works in a browser page (`<script src>`), a Web Worker (the app's is `../analyze/worker.js`) and Node (`require`).

| file | what |
|---|---|
| `grader|segmenter|inverse.json` | op graph: tensor names, op types, shapes/strides/padding/groups/activation, weight offsets, `meta` (labels, score columns, families, weights) |
| `grader|segmenter|inverse.bin` | every weight and bias, BatchNorm folded into its conv, float16 little-endian, contiguous (offsets are in fp16 elements) |
| `calibration.json` | `elements_calibration.json` + `count_policy.json` (the real-photo count calibration) |
| `nn.js` | `LeoNN.load(manifest, bin)` / `LeoNN.fetchModel(base)` -> `model.run(Float32Array CHW)` -> `{output: Float32Array}` |
| `preprocess.js` | `LeoPre`: exact pre/post-processing (`grade`, `segment`, `inverseInput`, `inverse`) |
| `test_harness.js` | Node driver used by the `webml:` tests |

Ops: conv (grouped/depthwise, stride, padding, dilation, fused SiLU/ReLU/sigmoid), act, add, mul (squeeze-excite, broadcast),
gap, adaptive_avg, flatten, linear, upsample (bilinear/nearest, torch `align_corners` semantics), concat, softmax.
`.bin` for `file://` pages: pass any `ArrayBuffer`/`Uint8Array` to `LeoNN.load` (embed base64 or read it yourself).

```js
const m = await LeoNN.fetchModel("ml/grader");               // or LeoNN.load(manifestObj, arrayBuffer)
const cal = await (await fetch("ml/calibration.json")).json();
const result = LeoPre.grade(m, canvas /* or ImageData */, cal);   // {pattern_identified, contrast_score, ..., pattern_top2, overall}
const seg = LeoPre.segment(segModel, img);                   // seg.label: Uint8Array h*w (0 outside / 1 crema / 2 foam)
const inp = LeoPre.inverseInput(seg);                        // null when no cup
const inv = inp && LeoPre.inverse(invModel, inp.x);          // {family, count, count_range, wings, axis, slots, ...}
```
`LeoPre.imageData(canvas)` gets an ImageData from a canvas. `seg.ellipse` is in the 192-px letterboxed frame (what the inverse net needs).

## Re-export after retraining

```
python scripts/export_web_models.py          # reads latte_net.pt, foam_seg.pt, inverse_net.pt -> web/ml/
python scripts/build_web.py --no-mark        # new model version in sw.js, so installed apps fetch the new networks
python scripts/build_web_analyze.py          # the copy used when the app is opened from disk
python tests/run_tests.py                    # the webml: tests re-export automatically when a weights file is newer
```
The exporter walks each architecture explicitly (torch only, no ONNX). If you change an architecture, extend `walk()` there
and the matching kernel in `nn.js`.

## Parity (20 real photos from data/pours, fp16 weights)

| net | tensor level (same preprocessed input) | end to end (JS preprocessing vs Python) |
|---|---|---|
| grader | max abs diff / logit scale 2.1e-3, pattern argmax 100% | pattern agreement 100%, overall score mean abs diff 0.02 |
| segmenter | 1.9e-3, per-pixel class agreement 99.994% | label agreement vs `Segmenter.segment` 99.99% (TTA, cleaned) |
| inverse | 5.3e-4, family argmax 100% | rectified input mean abs diff 0.07/255, family agreement 20/20 |

Preprocessing: PIL bilinear+antialias resize reproduced to 0 grey levels (Pillow's 22-bit fixed point); cv2 letterbox
(INTER_AREA / INTER_LINEAR) to <= 1 level; `cv2.warpAffine` reproduced with OpenCV's 1/32-pixel fixed point.

## Speed (Core 7 240H laptop, single thread)

The convolutions and activations, and the slow image and simulator loops of `../analyze/`, run in a 15 KB WebAssembly SIMD
module: source `scripts/web_kernels.c`, embedded in `nn.js` by `scripts/build_web_kernels.py`. Browsers without it (before
Chrome 91, Firefox 89, Safari 16.4) run the plain JavaScript.

| net | input | JavaScript | SIMD (Node ms) |
|---|---|---|---|
| grader | 224x224 | 354 | 35 |
| segmenter | 192x192 (one pass; TTA = 2) | 324 | 28 |
| inverse | 112x112 (one pass; TTA = 2) | 191 | 7 |

Whole photo in the app's Chromium worker, mean of 12 photos (`scripts/bench_web_analyze.py`, median of four runs alternating
the two versions): 2481 ms in JavaScript, 570 ms with SIMD (565 to 604); the slowest photo 4.2 s and 1.2 s. Pattern, overall
score and fit are the same on all 12. A hot or busy laptop adds half as much again, so time both versions in one sitting.

## Approximations / notes

* BatchNorm is folded in float64 then rounded to fp16; no op is approximated.
* `cv2.fitEllipse` is replaced by its algebraic least-squares conic fit on the boundary pixels (same rectifier to ~0.1 grey level);
  `cv2.drawContours` hole fill by "not reachable from the border through 4-connected background".
* `seg.label` is rebuilt at photo size with cv2-style nearest neighbour; the ellipse/centre/radius are returned in the letterbox frame / photo pixels respectively.
* `grade()` reproduces `LearnedCoach.analyze_photo_direct` (incl. the calibrated element count); `HybridCoach`'s CV metrics are not ported.
* Rounding uses JS `Math.round` (half away from zero) where Python uses half-even: only visible on exact ties.
