# nhp 标志

<img src="figures/nhp-resonance.png" width="310" alt="蓝绿共振曲线与橙色峰值标记">

两条曲线对应不同参数下的受迫响应，向右弯折的峰形取自非线性共振，橙点标出待追踪的峰。图形用于识别项目，实算数据见[频响和峰值轨迹](figures/response_atlas.png)。

[透明 PNG](figures/nhp-resonance.png) 为 2172 × 724 像素。README 建议显示宽度 280–320 像素。[初版标志](figures/nhp.png) 保留用于旧文档。

## 设计记录

使用 Codex 内置 `image_gen`，透明背景，未提供参考图。生成提示词如下。

```text
Use case: logo-brand
Asset type: a single original horizontal logo for the GitHub README of nhp, a scientific nonlinear vibration and harmonic balance solver for PyTorch.
Text (verbatim): "nhp" only, three highly legible bold lowercase letters n, h, p in a clean, distinctive geometric sans with a tall h and a descending p. One color, saturated engineering blue #2466B8.
Design: A compact emblem at the left of the wordmark. Two offset, smooth, round-capped resonance profiles, one blue and one teal, sweep upward like a nonlinear frequency-response curve leaning right and folding back into a graceful hook. A single small solid orange circular marker just above the tip of the highest peak suggests a tracked resonance. The wave has a confident thick stroke and ample negative space. Keep the compact symbol clearly separate from the letters. Make an elegant, visually balanced scientific computing brand that reads at very small sizes.
Composition: super-wide landscape 3:1. Full emblem and lettering centered vertically on the same horizontal line. Optical height of the icon matches the wordmark. Fill about 90 percent of the width with tight, even, unclipped margins.
Color palette: flat medium blue #2466B8, deep teal #00958C, orange #E87738 only for the dot.
Background: genuine transparent alpha including counters. Strong legibility on white and near-black GitHub pages.
Avoid: any other words, capital letters, thin details, grid, axis, gradients, shadows, gloss, lighting effects, 3D, texture, backgrounds, outline boxes, mockups or watermark.
```
