# Model Card: MODEL-Creator-1 (v1.0.0)

## Model Overview
- **Model Name**: `MODEL-Creator-1` (`creator1-v1-9m.pt`)
- **Architecture**: Two-Level Multi-View Surface Planner (`1.72M`) + Live-State Candidate Ranking Transformer (`7.51M`, 6 layers, `d_model=320`, 8 heads)
- **Total Parameters**: **9,233,xxx (~9.23M)**
- **Vocabulary**: 79 tokens (77 pure LDraw automotive parts with 100.0% coverage of the master training corpus + `<BOS>` / `<EOS>`)
- **Target Output**: Pure LDraw 4-wheel vehicles verified step-by-step against ToyCreatorStudio's real `0.05 mm` triangle-mesh & port-interface engine (`healed = 0`, `issues = 0`)

## Training Data & Evaluation
- **Corpus**: 51 TCS-L2-verified modern LDraw vehicle assemblies (`51/51` pass `0.05 mm` collision + interface check; `118–250` parts/car, median `189` parts, median `36` sideways SNOT parts/car).
- **Split**: Strict set-level holdout (`46` train / `5` unseen validation vehicles: `01-Ember-GTR`, `03-Saffron-Cab`, `06-Gelato-Van`, `08-Polar-Rescue`, `12-Night-Patrol`).
- **Held-Out Validation Metrics**:
  - Level-1 Multi-View 3.2 mm Top Heightmap MAE: **`5.90 mm`**
  - Level-1 Multi-View 3.2 mm Side Profile MAE: **`3.20 mm`**
  - Level-2 11-way Hard-Negative Full-Action Ranking Accuracy: **Top-1 = `87.9%`**, **Top-3 = `94.6%`**
- **Training Hardware**: Single GTX 1060 3GB (`peak_vram = 315.3 MB`, 16 epochs in ~7.6 minutes).

## Supported Capabilities & Known Limitations
- **Strengths**: 6-stud and 8-stud modern sports cars, GT supercars, rally cars, and open-top Spyders with embedded `18974` wheel arches, translucent canopies, horizontal SNOT lights/grilles, strict bilateral Z-symmetry, and guaranteed `0.05 mm` physical buildability.
- **Limitations**:
  - Focused exclusively on 4-wheel automotive builds (not aircraft, mechs, or buildings).
  - Natural-language prompts and reference images are currently mapped through an offline domain parser + dominant color extractor; open-vocabulary multimodal vision/text encoders are planned for Creator 2.
  - Physical stability is checked via real port-mate connectivity and `0.05 mm` mesh clearance, not full structural gravity/drop-test FEA.
