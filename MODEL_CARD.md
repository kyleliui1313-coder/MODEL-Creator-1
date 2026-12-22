# Model Card: MODEL-Creator-1 (v1.1.0 & v1.0.0)

## Model Overview
- **Model Name**: `MODEL-Creator-1`
  - **v1.1.0 (Latest)**: `creator1-v1.1-9m.pt` + `creator1-v1.1-onnx-int8.zip` (`9.61 MB` INT8 ONNX bundle)
  - **v1.0.0 (Preserved)**: `creator1-v1-9m.pt`
- **Architecture**:
  - Level-1: **Multi-View 3.2 mm CVAE Surface Planner** (`1.80M` in v1.1 with 12-dim style latent; `1.72M` in v1.0)
  - Level-2: **Live-State Candidate Ranking Transformer** (`7.52M`, 6 layers, `d_model=320`, 8 heads, `max_hist_len=80` in v1.1 vs `48` in v1.0)
- **Total Parameters**: **9.32M** (v1.1.0) / **9.23M** (v1.0.0)
- **Vocabulary**: **94 tokens** (92 pure LDraw automotive parts with 100.0% coverage of all 151 master vehicles + `<BOS>` / `<EOS>`)
- **Target Output**: Pure LDraw 4-wheel vehicles verified step-by-step against ToyCreator / ToyCreatorStudio's real `0.05 mm` triangle-mesh & port-interface engine (`healed = 0`, `issues = 0`)

## Training Data & Evaluation Comparison

| Metric | v1.0.0 (Preserved) | **v1.1.0 (Latest)** |
|---|---:|---:|
| Verified Master Corpus (0.05 mm TCS L2) | 51 cars (46 train / 5 val) | **151 cars (136 train / 15 stratified val)** |
| Vocabulary (100% coverage) | 79 | **94** |
| History Window `max_hist_len` | 48 | **80** (+5%–8% prefix anti-drift noise) |
| Style Diversity (CVAE 12-dim latent) | Deterministic | **Multi-seed diff 65%–83%** |
| Level-1 Top / Side MAE (prior / recon) | 5.90 mm / 3.20 mm | **5.95 / 4.22 mm** (recon **2.84 / 1.60 mm**) |
| Level-2 Held-Out `val_Lrank` (11-way InfoNCE) | 0.886 | **0.343** (-61%) |
| Level-2 Held-Out `val_Top1` / `val_Top3` | 87.9% / 94.6% | **92.2% / 98.8%** |
| Peak Training VRAM (GTX 1060 3GB) | 315.3 MB | **418.8 MB** |
| INT8 ONNX Ranking Parity vs PyTorch | — | **corr = 0.9996 / top1_match = 100%** |

## Supported Capabilities & Known Limitations
- **Strengths**: 6-stud and 8-stud modern sports cars, GT supercars, rally cars, open-top Spyders, and seed-driven free designs with hollow sittable cockpits (seats `4079` + steering wheel `3829c01`), forward-sloping windshields with unobstructed sightline cones, dual-pylon GT wings, 6-direction SNOT fascia details, universal part-count range control (`90–250+` parts), and guaranteed `0.05 mm` physical buildability.
- **Limitations**:
  - Focused exclusively on 4-wheel automotive builds (not aircraft, mechs, or buildings).
  - Prompt conditioning uses a structured keyword-to-spec encoder + reference image dominant color extractor; open-vocabulary multimodal vision/text encoders are planned for Creator 2.
  - Physical stability is checked via real port-mate connectivity and `0.05 mm` mesh clearance, not full structural gravity/drop-test FEA.
