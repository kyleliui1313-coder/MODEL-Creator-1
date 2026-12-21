# MODEL-Creator-1

> **9.23M 参数纯 LDraw 车辆拼装决策模型 · ToyCreator (TC) & ToyCreatorStudio (TCS) 官方插件**

**MODEL-Creator-1** 是一个面向积木/CAD 离散装配的轻量级神经网络设计求解器（仅 **9.23M 参数**，普通 CPU / 入门显卡本地可运行）。它直接输出由纯 LDraw 官方标准零件构成的 4 轮现代跑车/拉力车/敞篷车（130~190 件，支持 `18974` 四轮眉、`41751`/`62360`/`4176`/`92583`/`3823` 座舱罩与 6 向 SNOT 横置格栅/车灯），每一步均经真实 **`0.05 mm` 网格级零碰撞校验与接口强合法检查**（`healed = 0, issues = 0`）。

---

## 核心特性

- **极致轻量**：总参数 **9.23M**（Level-1 多视图 3.2 mm 规划器 `1.72M` + Level-2 实时残差候选排序 Transformer `7.51M`），单卡训练峰值显存仅 `315 MB`，推理权重约 `37 MB`。
- **3.2 mm 多视图表面约束**：抛弃粗糙体素堆砌，在 1 层板（`3.2 mm`）精度预测 Top / Side / Front / Rear 多视图表面深度场，并结合冗余件消除，表面光滑件占比达 **49% ~ 60%**。
- **100% 物理零碰撞 & 双端原生兼容**：常驻增量 TCS L2 网格校验（单步 1.7~2.5 ms）+ 原子左右镜像提交；输出标准 **ToyCreator `.json`** 与 **LDraw `.ldr`**（可在 BrickLink Studio / LeoCAD 打开）。

---

## 快速安装与使用（TC 与 TCS 通用）

### 1. 在 ToyCreator (TC) 或 ToyCreatorStudio (TCS) 中安装插件
- **ToyCreator (TC ≥ 0.2.5)**：点击顶栏「**插件**」→ 输入仓库地址：
  ```text
  kyleliui1313-coder/MODEL-Creator-1
  ```
  点击「获取」后点「**使用**」打开 Creator 1 面板。
- **ToyCreatorStudio (TCS)**：进入「**设置 → 插件管理 → 添加外部插件**」→ 输入 `kyleliui1313-coder/MODEL-Creator-1` → 启用后，可在左侧「插件」栏或工作台顶栏「插件」菜单打开 **Creator 1 面板**。

### 2. 下载模型权重并启动本地推理服务
1. 从本仓库 [Releases](https://github.com/kyleliui1313-coder/MODEL-Creator-1/releases/latest) 下载权重文件 **`creator1-v1-9m.pt`**；
2. 启动本地推理服务（默认监听 `http://127.0.0.1:8765`）：
   ```bash
   python creator1_server.py --model D:\models\creator1-v1-9m.pt
   ```
3. 在 TC / TCS 的 **Creator 1 面板** 中：
   - 填写本地模型路径（如 `D:\models\creator1-v1-9m.pt`）并点「**检查连接**」；
   - 选择预设（`GT 超跑` / `拉力赛车` / `敞篷 Spyder` / `6 格复古`），在**对话框**输入描述（或上传参考图自动提取配色）；
   - 点击「**生成并载入画布 / 打开项目**」，即可直接在 3D 视口查看、换色、拆改、导出流道板与拼装教程视频！

### 3. 命令行直接生成（`.json` + `.ldr`）
```bash
python creator1_server.py --model creator1-v1-9m.pt --generate "橙白配色8格带尾翼超跑" --seed 300 --out my_gt.json --ldr my_gt.ldr
```

---

## 展示样例（全部 0 碰撞、0 删件实测通过）

| 车型 | 零件数 | 光滑件占比 | 顶面封光率 | 真实 TCS L2 | 预览 |
|---|---:|---:|---:|---|---|
| 6 格蓝经典跑车 | 139 | 48.9% | 81.4% | `0 issues / 0 healed` | ![6w coupe](assets/v3_coupe6_classic_blue_preview.png) |
| 8 格橙超跑 | 144 | 59.7% | 61.0% | `0 issues / 0 healed` | ![8w gt](assets/v3_gt8_orange_supercar_preview.png) |
| 8 格白拉力 | 186 | 59.7% | 68.9% | `0 issues / 0 healed` | ![8w rally](assets/v3_rally8_alpine_white_preview.png) |
| 8 格珊瑚敞篷 | 141 | 59.6% | 66.8% | `0 issues / 0 healed` | ![8w spyder](assets/v3_spyder8_coral_open_preview.png) |

详细训练数据、指标与局限请参见 [MODEL_CARD.md](MODEL_CARD.md)。
