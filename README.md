# MODEL-Creator-1

> **9.32M 参数纯 LDraw 车辆拼装决策模型 · ToyCreator (TC) & ToyCreatorStudio (TCS) 官方插件**

**MODEL-Creator-1** 是一个面向积木/CAD 离散装配的轻量级神经网络设计求解器（仅 **9.32M 参数**，普通 CPU / 浏览器 WASM / 入门显卡本地离线可运行）。它直接输出由纯 LDraw 官方标准零件构成的 4 轮现代跑车 / 拉力车 / 敞篷车 / 6 格经典跑车，支持 **自由盲盒生成、关键词编码与零件数区间控制（90～250+ 件）**，每一步均经真实 **`0.05 mm` 网格级零碰撞校验与接口强合法检查**（`healed = 0, issues = 0`）。

---

## 版本列表（v1.0.0 与 v1.1.0 均保留）

| 版本 | 权重文件 | 参数量 | 训练集 | 词表 | 上下文 `H` | 未见车 Top-1 / Top-3 | 未见车 `val_Lrank` | 下载 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **v1.1.0（推荐）** | `creator1-v1.1-9m.pt` + `creator1-v1.1-onnx-int8.zip` | **9.32M** | **151 辆**（Cars50 + GT8 + Apex50 + Vista50） | **94** | **80** | **92.2% / 98.8%** | **0.343** | [Releases v1.1.0](https://github.com/kyleliui1313-coder/MODEL-Creator-1/releases/tag/v1.1.0) |
| **v1.0.0（历史保留）** | `creator1-v1-9m.pt` | 9.23M | 51 辆（Cars50 + GT8） | 79 | 48 | 87.9% / 94.6% | 0.886 | [Releases v1.0.0](https://github.com/kyleliui1313-coder/MODEL-Creator-1/releases/tag/v1.0.0) |

---

## v1.1.0 核心升级

- **3× 数据扩展 & 泛化飞跃**：训练集从 51 辆扩充至 **151 辆 100% 真实 TCS L2 零碰撞精修车**（词表 94 件 100% 覆盖），验证集 `val_Lrank` 从 `0.886 → 0.343`（泛化 Gap 缩小 80%），11 选 1 困难负样本排序 Top-1 达 **92.2%**、Top-3 达 **98.8%**。
- **12 维 CVAE 风格隐变量（真正多 Seed 多样性）**：同一提示词换不同随机种子即可生成差异度 **65%～83%** 的不同造型，不再坍缩成均值车。
- **长程上下文与结构升级**：历史窗口 `max_hist_len` 从 `48 → 80` + 训练期 5%～8% 前缀抗漂移微扰；推理端支持**严格 3D 镂空座舱、紧贴风挡后方的座椅 `4079` 与方向盘 `3829c01`、GT 双立柱尾翼、全风挡前倾锁正、前向风挡视线净空约束、1～2 步局部回溯**。
- **INT8 ONNX 离线包（9.61 MB）**：已直接内置到 **ToyCreator (TC ≥ 0.2.6)** 桌面端（点击顶栏「AI 造车」即可免 Python 离线使用），同时提供独立 `.zip` 包供第三方集成。

---

## 快速安装与使用（TC 与 TCS 通用）

### 方式 A：ToyCreator (TC ≥ 0.2.6) 内置离线（推荐，免配置）
打开 ToyCreator 桌面版 → 点击顶栏「**AI 造车**」→ 直接选择 `自由生成` / `GT 超跑` / `拉力赛车` / `敞篷 Spyder` / `6 格复古`，可选设定零件数范围与种子，点「**离线生成并载入画布**」即可。

### 方式 B：作为外部插件接入 TC / TCS（PyTorch 本地推理服务）
1. 在 TC 顶栏「插件」或 TCS「设置 → 插件管理 → 添加外部插件」输入：
   ```text
   kyleliui1313-coder/MODEL-Creator-1
   ```
2. 从 [Releases](https://github.com/kyleliui1313-coder/MODEL-Creator-1/releases/latest) 下载 **`creator1-v1.1-9m.pt`**（或旧版 `creator1-v1-9m.pt`）；
3. 启动本地推理服务（默认监听 `http://127.0.0.1:8765`）：
   ```bash
   python creator1_server.py --model D:\models\creator1-v1.1-9m.pt
   ```
4. 命令行一键生成（`.json` + `.ldr`）：
   ```bash
   python creator1_server.py --model creator1-v1.1-9m.pt --generate "橙白配色8格带尾翼超跑" --seed 305 --out my_gt.json --ldr my_gt.ldr
   ```

---

## 展示样例（全部 0 碰撞、0 删件实测通过）

| 车型 | 零件数 | 光滑件占比 | 真实 TCS L2 | 预览 |
|---|---:|---:|---|---|
| 6 格蓝经典跑车 | 139 | 48.9% | `0 issues / 0 healed` | ![6w coupe](assets/v3_coupe6_classic_blue_preview.png) |
| 8 格橙超跑 | 144 | 59.7% | `0 issues / 0 healed` | ![8w gt](assets/v3_gt8_orange_supercar_preview.png) |
| 8 格白拉力 | 186 | 59.7% | `0 issues / 0 healed` | ![8w rally](assets/v3_rally8_alpine_white_preview.png) |
| 8 格珊瑚敞篷 | 141 | 59.6% | `0 issues / 0 healed` | ![8w spyder](assets/v3_spyder8_coral_open_preview.png) |

详细训练数据、指标与局限请参见 [MODEL_CARD.md](MODEL_CARD.md)。
