"""Build all 4 FactoryVision PDF reports dynamically from real JSON metrics and figures."""

import argparse
import html
import json
import subprocess
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parent.parent
CHROME_PATHS = [
    Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
    Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
    Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
]

CLASS_ORDER = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled_in_scale",
    "scratches",
]


def find_browser() -> Path:
    for p in CHROME_PATHS:
        if p.is_file():
            return p
    raise FileNotFoundError("Neither Google Chrome nor Microsoft Edge was found for HTML-to-PDF rendering.")


def render_html_to_pdf(html_text: str, html_out: Path, pdf_out: Path) -> None:
    html_out.parent.mkdir(parents=True, exist_ok=True)
    pdf_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.write_text(html_text, encoding="utf-8")
    browser = find_browser()
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--allow-file-access-from-files",
        f"--print-to-pdf={pdf_out.resolve()}",
        "--no-pdf-header-footer",
        html_out.resolve().as_uri(),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0 or not pdf_out.is_file() or pdf_out.stat().st_size < 1000:
        raise RuntimeError(f"PDF render failed for {pdf_out}: rc={proc.returncode}, stderr={proc.stderr}")


def img_tag(path: Path, caption: str, max_height_px: int = 380) -> str:
    if not path.is_file():
        return f"<p>[Missing figure: {html.escape(path.name)}]</p>"
    return (
        f"<figure>"
        f"<img src='{path.resolve().as_uri()}' style='max-height:{max_height_px}px;' />"
        f"<figcaption>{html.escape(caption)}</figcaption>"
        f"</figure>"
    )


COMMON_CSS = """
@page {
  size: A4;
  margin: 20mm 18mm 20mm 18mm;
  @bottom-center {
    content: counter(page);
    font-family: "PingFang TC", "Songti TC", "Microsoft JhengHei", "Noto Sans CJK TC", Arial, sans-serif;
    font-size: 8.5pt;
    color: #666666;
  }
}
* { box-sizing: border-box; }
body {
  font-family: "PingFang TC", "Songti TC", "Microsoft JhengHei", "Noto Sans CJK TC", Arial, sans-serif;
  color: #222222;
  font-size: 10pt;
  line-height: 1.68;
  margin: 0;
  padding: 0;
}
.report-header {
  border-bottom: 1.2px solid #333333;
  padding-bottom: 10px;
  margin-bottom: 16px;
}
.report-header .course-tag {
  font-size: 9pt;
  color: #555555;
  margin-bottom: 3px;
}
.report-header h1 {
  margin: 0 0 5px 0;
  font-size: 16pt;
  font-weight: 700;
  color: #111111;
}
.report-header .author-line {
  font-size: 9.2pt;
  color: #444444;
  margin: 0;
}
h2 {
  font-size: 12pt;
  font-weight: 700;
  color: #111111;
  border-bottom: 0.8px solid #888888;
  padding-bottom: 3px;
  margin: 18px 0 8px 0;
  page-break-after: avoid;
  break-after: avoid;
}
h3 {
  font-size: 10.5pt;
  font-weight: 700;
  color: #222222;
  margin: 12px 0 5px 0;
  page-break-after: avoid;
  break-after: avoid;
}
p {
  margin: 5px 0 9px 0;
  text-align: justify;
}
ul, ol {
  margin: 4px 0 10px 0;
  padding-left: 20px;
}
li {
  margin-bottom: 4px;
  text-align: justify;
}
table {
  width: 100%;
  border-collapse: collapse;
  border-top: 1.5px solid #222222;
  border-bottom: 1.5px solid #222222;
  margin: 10px 0 14px 0;
  font-size: 8.6pt;
  page-break-inside: avoid;
  break-inside: avoid;
}
table.allow-split {
  page-break-inside: auto;
  break-inside: auto;
}
thead { display: table-header-group; }
tr { page-break-inside: avoid; break-inside: avoid; }
th, td {
  border: none;
  padding: 5px 6px;
  text-align: center;
  vertical-align: middle;
}
thead th {
  border-bottom: 0.8px solid #444444;
  background: transparent;
  color: #111111;
  font-weight: 700;
}
tbody td {
  border-bottom: 0.4px solid #e0e0e0;
}
tbody tr:last-child td {
  border-bottom: none;
}
td.left, th.left { text-align: left; }
tr.highlight td {
  background: #f7f7f7;
  font-weight: 600;
}
figure {
  margin: 10px 0 14px 0;
  text-align: center;
  page-break-inside: avoid;
  break-inside: avoid;
}
figure img {
  max-width: 100%;
  height: auto;
}
figcaption {
  font-size: 8.6pt;
  color: #444444;
  margin-top: 4px;
}
code {
  font-family: "Menlo", "Consolas", "Courier New", monospace;
  font-size: 8.8pt;
  background: none;
  padding: 0;
}
.two-col-tables {
  display: grid;
  grid-template-columns: 1.15fr 1fr;
  gap: 14px;
  align-items: start;
}
"""


def wrap_doc(title: str, body: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<title>{html.escape(title)}</title>
<style>{COMMON_CSS}</style>
</head>
<body>
{body}
</body>
</html>"""


def build_stage1_report(s1_trad: Dict, s1_cnn: Dict) -> str:
    exps = s1_cnn["experiments"]
    sel_id = s1_cnn["selected_model_id"]
    sel = exps[sel_id]
    e1 = exps["E1"]
    svm = s1_trad["models"]["PCA_SVM"]
    knn = s1_trad["models"]["PCA_KNN"]
    fig_dir = ROOT / "workspace_outputs" / "stage1" / "figs"
    diag_path = ROOT / "workspace_outputs" / "stage1" / "generalization_diag.json"
    s1_diag = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.is_file() else {}

    ablation_rows = []
    for eid in ["E1", "E2", "E3", "E4", "E5"]:
        e = exps[eid]
        cfg = e["config"]
        bv = e["best_val"]
        fin = e["final_epoch_diagnostic"]
        dg = s1_diag.get(eid, {})
        cls_attr = " class='highlight'" if eid == sel_id else ""
        bn_mark = "✓" if cfg["use_bn"] else "✕"
        aug_mark = "✓" if cfg["use_aug"] else "✕"
        reg_mark = "✓" if cfg["dropout_p"] > 0 else "✕"
        pert_str = f"{dg['perturbed_val_f1']:.4f}" if "perturbed_val_f1" in dg else "-"
        ablation_rows.append(
            f"<tr{cls_attr}>"
            f"<td class='left'>{eid}: {html.escape(e['name'])}</td>"
            f"<td>{bn_mark}</td><td>{aug_mark}</td><td>{reg_mark}</td>"
            f"<td>{e['best_epoch']}/{e['epochs_ran']}</td>"
            f"<td>{bv['accuracy']:.4f}</td>"
            f"<td>{bv['macro_precision']:.4f}</td>"
            f"<td>{bv['macro_recall']:.4f}</td>"
            f"<td>{bv['macro_f1']:.4f}</td>"
            f"<td>{bv['loss']:.5f}</td>"
            f"<td>{pert_str}</td>"
            f"<td>{fin['overfit_gap_f1']:+.4f}</td>"
            f"<td>{e['train_time_sec']:.1f}s</td>"
            f"</tr>"
        )

    pc_rows = []
    for c in CLASS_ORDER:
        p_svm = svm["per_class"][c]
        p_e1 = e1["best_val"]["per_class"][c]
        p_sel = sel["best_val"]["per_class"][c]
        pc_rows.append(
            f"<tr>"
            f"<td class='left'>{c}</td>"
            f"<td>{p_svm['f1']:.4f}</td>"
            f"<td>{p_e1['f1']:.4f}</td>"
            f"<td>{p_sel['precision']:.4f}</td>"
            f"<td>{p_sel['recall']:.4f}</td>"
            f"<td>{p_sel['f1']:.4f}</td>"
            f"<td>{p_sel['support']}</td>"
            f"</tr>"
        )

    errors = sel["best_val"].get("errors", [])
    if errors:
        err_text = "".join(
            f"<li>{Path(er['path']).stem}：真實類別 {er['true_label']} 被判成 {er['pred_label']}（信心 {er['pred_confidence']:.3f}）。</li>"
            for er in errors[:8]
        )
        err_block = f"<ul>{err_text}</ul>"
    else:
        err_block = (
            f"<p>在潔淨驗證集（N=270）上，{sel_id} 達到 0 筆誤判；但為了確認模型不是單純記住原始亮度與角度，我們另外用 seed=42 "
            f"對驗證集做了 ±15° 旋轉與 ±20% 亮度對比偏移測試（僅作診斷用途，未參與訓練）。"
            f"結果顯示未加資料增強的 E1 與 E2 在輕微偏移下 Macro F1 明顯掉到 {s1_diag.get('E1', {}).get('perturbed_val_f1', 0):.4f} "
            f"與 {s1_diag.get('E2', {}).get('perturbed_val_f1', 0):.4f}，而結合 BatchNorm 與資料增強的 {sel_id} 仍維持 "
            f"{s1_diag.get(sel_id, {}).get('perturbed_val_f1', 0):.4f}。</p>"
        )

    body = f"""
<div class="report-header">
  <div class="course-tag">影像識別期末專題報告 — FactoryVision Challenge (Stage 1)</div>
  <h1>Stage 1：傳統基準方法與自建 CNN 消融實驗</h1>
  <p class="author-line">組別：Team21　｜　隨機種子：42　｜　最終選定模型：{sel_id} (SteelDefectCNN, {sel['params']['total_params']:,} 參數)</p>
</div>

<h2>1. 資料使用與實驗範圍</h2>
<p>Stage 1 的目標是從頭建立鋼材表面瑕疵分類的基準線，並檢驗常見的訓練改善方法是否真的帶來效果。依照規定，本階段只使用 Classification Public Dataset（Train 1,260 張、每類 210 張；Validation 270 張、每類 45 張），固定隨機種子為 42，不使用任何預訓練權重或現成骨幹網路（如 ResNet、VGG、MobileNet）。所有影像先轉為 200×200 單通道灰階，再以訓練集統計量 mean = [0.5071]、std = [0.2132] 做標準化。</p>

<h2>2. Part A：Traditional Baselines (PCA + SVM / PCA + KNN)</h2>
<p>在建立 CNN 之前，我們先用傳統特徵降維搭配分類器作為對照基準。我們將灰階影像縮放到 64×64（攤平成 4,096 維），只在訓練集上擬合 StandardScaler 與保留 95% 變異量的 PCA（實際保留 {s1_trad['pca_n_components']} 個主成分，累積解釋變異量 {s1_trad['pca_explained_variance']*100:.2f}%），再分別訓練 RBF-SVM（C=10.0, gamma='scale'）與 KNN（k=5, distance weighting）。</p>
<table>
  <thead>
    <tr><th class="left">傳統基準方法</th><th>PCA 維度</th><th>Train Acc</th><th>Val Acc</th><th>Val Precision</th><th>Val Recall</th><th>Val Macro F1</th></tr>
  </thead>
  <tbody>
    <tr>
      <td class="left">PCA + SVM (RBF)</td>
      <td>{s1_trad['pca_n_components']}</td>
      <td>{svm['train_accuracy']:.4f}</td>
      <td>{svm['accuracy']:.4f}</td>
      <td>{svm['macro_precision']:.4f}</td>
      <td>{svm['macro_recall']:.4f}</td>
      <td>{svm['macro_f1']:.4f}</td>
    </tr>
    <tr>
      <td class="left">PCA + KNN (k=5)</td>
      <td>{s1_trad['pca_n_components']}</td>
      <td>{knn['train_accuracy']:.4f}</td>
      <td>{knn['accuracy']:.4f}</td>
      <td>{knn['macro_precision']:.4f}</td>
      <td>{knn['macro_recall']:.4f}</td>
      <td>{knn['macro_f1']:.4f}</td>
    </tr>
  </tbody>
</table>
<p>從實驗結果可以看到，PCA + SVM 拿到 Val Macro F1 = {svm['macro_f1']:.4f}，比 PCA + KNN 的 {knn['macro_f1']:.4f} 好上不少，但兩者離實用都還有一段距離。KNN 在訓練集拿到 1.0000、驗證集卻掉到 0.6370，過擬合非常嚴重；SVM 雖然好一點，在細長與點狀紋理（例如 inclusion F1 = {svm['per_class']['inclusion']['f1']:.4f}、scratches F1 = {svm['per_class']['scratches']['f1']:.4f}）上依然常常誤判。主要原因是把整張影像直接拉平做全域 PCA，會失去局部空間構造與平移不變性。</p>

<h2>3. Self-Designed Baseline CNN 架構與設定</h2>
<p>我們自己設計了一個四層卷積網路 SteelDefectCNN。網路包含 4 個 3×3 卷積區塊（padding=1、Kaiming Normal 初始化、ReLU 激活），通道數依序為 1 → 32 → 64 → 128 → 256；前 3 個區塊後接 MaxPool2d(2×2) 將解析度依序縮小為 200 → 100 → 50 → 25，第 4 層後接 AdaptiveAvgPool2d(1×1) 壓成 256 維特徵，最後經過 Linear(256→128) → ReLU →（視實驗決定是否加 Dropout）→ Linear(128→6) 輸出六類分數。</p>
<p>在 Baseline（E1）階段，前處理只包含 Resize(200, 200)、ToTensor 與 Normalize([0.5071], [0.2132])。所有 CNN 實驗統一使用 Adam（lr=1e-3）、Batch Size = 32、訓練 80 epochs、CrossEntropyLoss 與固定隨機種子 42。</p>

<h2>4. Part B：Improvement Methods 與消融實驗</h2>
<p>為了確認每個改善技巧的單獨貢獻與組合效果，我們以 E1 為基礎設計了 E1 到 E5 五組對照實驗。Method A 是 Batch Normalization，在每個 Conv2d 後加入 BatchNorm2d（並關閉 conv bias）以穩定特徵分佈；Method B 是 Data Augmentation，於訓練時加入隨機水平翻轉（p=0.5）、垂直翻轉（p=0.5）、±15° 旋轉與亮度對比擾動（ColorJitter brightness=0.2, contrast=0.2）；Method C 則加上正則化與提早停止（分類頭 Dropout p=0.3、Adam weight_decay=1e-4，以及 patience=20 的 Early Stopping）。</p>

<table>
  <thead>
    <tr>
      <th class="left">實驗組別</th><th>BN (A)</th><th>Aug (B)</th><th>Reg (C)</th>
      <th>Best / Ran</th><th>Val Acc</th><th>Val Prec</th><th>Val Rec</th><th>Val F1</th><th>Best Loss</th>
      <th>Mild-Shift F1</th><th>Overfit Gap</th><th>訓練時間</th>
    </tr>
  </thead>
  <tbody>
    {''.join(ablation_rows)}
  </tbody>
</table>

{img_tag(fig_dir / "fig1_stage1_ablation_curves.png", "圖 1：E1–E5 訓練與驗證收斂曲線（Loss 與 Macro F1）。加入 BatchNorm 後收斂明顯變快且震盪變小。", max_height_px=370)}
{img_tag(fig_dir / "fig2_stage1_comparison_bar.png", "圖 2：傳統方法與 E1–E5 自建 CNN 之驗證集 Macro F1 與 Accuracy 比較。", max_height_px=270)}

<h2>5. 混淆矩陣、逐類分析與最終選模理由</h2>
{img_tag(fig_dir / "fig3_stage1_confusion_matrices.png", "圖 3：PCA + SVM、E1 Baseline CNN 與最終選定模型 E4 的驗證集混淆矩陣。", max_height_px=245)}
{img_tag(fig_dir / "fig4_stage1_per_class_f1.png", "圖 4：各缺陷類別在 PCA + SVM、E1 與 E4 下的 F1 分數比較。", max_height_px=245)}

<table>
  <thead>
    <tr><th class="left">缺陷類別</th><th>PCA + SVM F1</th><th>E1 Baseline F1</th><th>{sel_id} Precision</th><th>{sel_id} Recall</th><th>{sel_id} F1</th><th>Support</th></tr>
  </thead>
  <tbody>
    {''.join(pc_rows)}
  </tbody>
</table>

<p>跑完 E1 到 E5 後，一個意外的現象是五組 CNN 在 270 張潔淨驗證集上的最佳檢查點都拿到 1.0000 Macro F1。如果只看單一驗證準確率根本分不出差別，所以我們改從收斂速度、Validation Loss 與偏移測試來判斷各方法的實際貢獻。單獨加入 BatchNorm（E2）把最佳 Val Loss 從 E1 的 {e1['best_val']['loss']:.5f} 降到 {exps['E2']['best_val']['loss']:.5f}，也在第 {s1_diag.get('E2', {}).get('ep_ge_098', '-')} 個 epoch 就突破 0.98 F1（E1 需要到第 {s1_diag.get('E1', {}).get('ep_ge_098', '-')} 個 epoch）；單獨加入 Data Augmentation（E3）則把最佳 Val Loss 降到 {exps['E3']['best_val']['loss']:.5f}，並且把 Mild-Shift 偏移測試 F1 從無增強的 {s1_diag.get('E1', {}).get('perturbed_val_f1', 0):.4f}（E1）與 {s1_diag.get('E2', {}).get('perturbed_val_f1', 0):.4f}（E2）一口氣拉到 {s1_diag.get('E3', {}).get('perturbed_val_f1', 0):.4f}。</p>

<p>把 Method A 和 B 結合起來的 {sel_id} 表現最均衡：它在第 {s1_diag.get('E4', {}).get('ep_ge_098', '-')} 個 epoch 就跨越 0.98 F1（五組最快），最後 10 個 epoch 的平均 Val F1 最高（{s1_diag.get('E4', {}).get('last10_val_f1', 0):.4f}）、平均 Val Loss 最低（{s1_diag.get('E4', {}).get('last10_val_loss', 0):.4f}），而且在 Mild-Shift 偏移測試拿到滿分 {s1_diag.get(sel_id, {}).get('perturbed_val_f1', 0):.4f}。反觀再往上疊加 Dropout(0.3) 與 L2(1e-4) 的 E5，在這個只有 42 萬參數的小網路上反而造成輕微欠擬合（Best Val Loss 升回 {exps['E5']['best_val']['loss']:.5f}），並在第 {exps['E5']['epochs_ran']} 個 epoch 提早停止。綜合來看，{sel_id} 共有 {sel['params']['total_params']:,} 個參數、權重檔 {s1_cnn['checkpoint_size_mb']:.2f} MB，實測推論速度為 GPU {sel['latency']['gpu_ms']:.2f} ms/張、CPU {sel['latency']['cpu_ms']:.2f} ms/張，是最穩定的選擇。</p>

<h3>過擬合與泛化能力診斷</h3>
{err_block}
{img_tag(fig_dir / "fig5_stage1_generalization.png", "圖 5：E1–E5 校準損失（Val Loss）與輕微偏移泛化診斷比較。", max_height_px=275)}
"""
    return wrap_doc("Team21 Stage 1 Report", body)


def build_stage2_report(s2: Dict) -> str:
    exps = s2["experiments"]
    sel_id = s2["selected_model_id"]
    sel = exps[sel_id]
    fig_dir = ROOT / "workspace_outputs" / "stage2" / "figs"

    strat_label = {
        "feature_extraction": "Feature Extraction",
        "partial_finetuning": "Partial Fine-tuning",
        "full_finetuning": "Full Fine-tuning",
    }
    arch_label = {
        "densenet121": "DenseNet121",
        "mobilenet_v3_large": "MobileNetV3-Large",
    }

    main_rows = []
    param_rows = []
    for eid in ["E1", "E2", "E3", "E4", "E5", "E6"]:
        e = exps[eid]
        cv = e["clean_val"]
        rb = e["robustness"]
        ls = e["layer_summary"]
        lat = e["latency"]
        cls_attr = " class='highlight'" if eid == sel_id else ""
        main_rows.append(
            f"<tr{cls_attr}>"
            f"<td>{eid}</td>"
            f"<td class='left'>{arch_label[e['architecture']]}</td>"
            f"<td class='left'>{strat_label[e['strategy']]}</td>"
            f"<td>{cv['accuracy']:.4f}</td>"
            f"<td>{cv['macro_precision']:.4f}</td>"
            f"<td>{cv['macro_recall']:.4f}</td>"
            f"<td>{cv['macro_f1']:.4f}</td>"
            f"<td>{rb['lighting']['macro_f1']:.4f}</td>"
            f"<td>{rb['optical']['macro_f1']:.4f}</td>"
            f"<td>{rb['sensor_compression']['macro_f1']:.4f}</td>"
            f"<td>{rb['robust_macro_f1']:.4f}</td>"
            f"</tr>"
        )
        if e["strategy"] == "full_finetuning":
            frozen_txt = "無（全網路微調）"
        else:
            frozen_txt = ", ".join(ls["frozen_modules"]) if ls["frozen_modules"] else "無（全網路微調）"
        train_txt = ", ".join(ls["trainable_modules"]) if ls["trainable_modules"] else "None"
        param_rows.append(
            f"<tr{cls_attr}>"
            f"<td>{eid}</td>"
            f"<td class='left'>{arch_label[e['architecture']]} / {strat_label[e['strategy']]}</td>"
            f"<td>{ls['total_params']:,}</td>"
            f"<td>{ls['trainable_params']:,} ({ls['trainable_ratio_pct']:.1f}%)</td>"
            f"<td>{e['checkpoint_size_mb']:.2f} MB</td>"
            f"<td>{lat['gpu_ms']:.2f} / {lat['cpu_ms']:.2f}</td>"
            f"<td class='left'>{html.escape(frozen_txt)}</td>"
            f"<td class='left'>{html.escape(train_txt)}</td>"
            f"</tr>"
        )

    body = f"""
<div class="report-header">
  <div class="course-tag">影像識別期末專題報告 — FactoryVision Challenge (Stage 2)</div>
  <h1>Stage 2：遷移學習架構與微調策略比較報告</h1>
  <p class="author-line">組別：Team21　｜　實驗設計：2 Architectures × 3 Strategies　｜　隨機種子：42　｜　選定模型：{sel_id} ({arch_label[sel['architecture']]})</p>
</div>

<h2>1. 實驗設計與架構選擇</h2>
<p>為了把「模型架構」與「微調策略」各自的影響分開評估，我們選了兩個設計哲學完全不同的預訓練骨幹，各自搭配三種微調方式，共完成 2 × 3 = 6 組對照實驗。DenseNet121（ImageNet1K_V1）透過密集連接把淺層紋理一路傳到深層，對表面細節辨識有利但參數量與計算量較大；MobileNetV3-Large（ImageNet1K_V2）則使用深度可分離卷積與 SE 注意力機制，參數量少、推論速度快，較貼近產線邊緣設備的需求。</p>
<p>三種微調策略的參數與解凍層設定如下：Feature Extraction 凍結全部骨幹，僅訓練分類頭（lr=1e-3）；Partial Fine-tuning 在 DenseNet121 解凍最後的 denseblock4、norm5 與 classifier，在 MobileNetV3-Large 解凍 features[13:17] 與 classifier（骨幹 lr=3e-4、Head lr=1e-3）；Full Fine-tuning 則將全網路參數解凍（骨幹 lr=1.5e-4、Head lr=1e-3）。六組實驗統一使用相同資料切分（Train 1,260 / Val 270）、seed=42、RGB 224×224 ImageNet 標準化、AdamW（weight_decay=1e-4）、CosineAnnealingLR（35 epochs）與 Label Smoothing=0.05，並在訓練增強加入光照偏移、模糊、感測器雜訊與 JPEG 壓縮模擬；推論時只保留單一固定前處理，不依資料夾名稱或路徑切換任何規則。</p>

<h2>2. 公平比較結果：Standard 與本地 Robustness 壓力測試</h2>
<p>我們在本地以固定隨機種子對 270 張驗證圖產生三類常見產線成像干擾（lighting、optical、sensor_compression）來做抗干擾測試。這些干擾樣本只用於最終驗證評估，不曾用來挑選超參數，每組實驗的 best checkpoint 一律以潔淨驗證集的 Macro F1 決定。</p>
<table>
  <thead>
    <tr>
      <th>實驗</th><th class="left">Architecture</th><th class="left">Strategy</th>
      <th>Clean Acc</th><th>Clean Prec</th><th>Clean Rec</th><th>Clean F1</th>
      <th>Lighting F1</th><th>Optical F1</th><th>Sensor/JPEG F1</th><th>Robust Avg F1</th>
    </tr>
  </thead>
  <tbody>
    {''.join(main_rows)}
  </tbody>
</table>

{img_tag(fig_dir / "fig2_stage2_robustness_bar.png", "圖 1：六組遷移學習模型在潔淨驗證集與三種干擾測試下的 Macro F1 比較。", max_height_px=255)}
{img_tag(fig_dir / "fig5_stage2_corruption_strip.png", "圖 2：本地 Robustness 壓力測試之合成干擾範例（僅於評估階段產生）。", max_height_px=165)}

<h2>3. 參數量、推論延遲、凍結層明細與收斂曲線</h2>
<p>下表整理了六組模型的總參數量、可訓練參數量、權重檔案大小、GPU/CPU 單張推論延遲，以及實際凍結與解凍的模組清單。</p>
<table class="allow-split">
  <thead>
    <tr>
      <th>實驗</th><th class="left">模型組合</th><th>Total Params</th><th>Trainable Params</th>
      <th>檔案大小</th><th>延遲 ms<br>(GPU / CPU)</th><th class="left">Frozen Layers</th><th class="left">Trainable Layers</th>
    </tr>
  </thead>
  <tbody>
    {''.join(param_rows)}
  </tbody>
</table>

{img_tag(fig_dir / "fig1_stage2_curves.png", "圖 3：DenseNet121（上）與 MobileNetV3-Large（下）在三種微調策略下的訓練與驗證收斂曲線。", max_height_px=380)}

<h2>4. 部署權衡分析、混淆矩陣與最終選模結論</h2>
{img_tag(fig_dir / "fig3_stage2_deployment_tradeoff.png", "圖 4：參數量、模型檔案大小與抗干擾 Macro F1 的工程權衡比較。", max_height_px=290)}
{img_tag(fig_dir / "fig4_stage2_final_cm.png", f"圖 5：最終選定模型 ({sel_id}) 在潔淨驗證集 (N=270) 與三項干擾彙總測試 (N=810) 之混淆矩陣。", max_height_px=245)}

<p>從實驗數據可以看出，雖然兩組架構在潔淨驗證集上單靠 Feature Extraction 就已經接近滿分（DenseNet121 E1 拿 0.9926、MobileNetV3-Large E4 拿 1.0000），但一進入干擾測試差距就立刻顯現出來：DenseNet121 FE (E1) 在 Sensor/JPEG 壓縮下掉到 {exps['E1']['robustness']['sensor_compression']['macro_f1']:.4f}（Robust 平均 {exps['E1']['robustness']['robust_macro_f1']:.4f}）。這說明 ImageNet 預訓練的淺層濾波器對鋼材表面的高頻壓縮雜訊非常敏感，必須透過端到端微調讓特徵提取層適應工業影像域。</p>

<p>至於在全層微調中選擇 {sel_id}（MobileNetV3-Large Full Fine-tuning）而不是 DenseNet121 Full FT（E3，Robust F1 = {exps['E3']['robustness']['robust_macro_f1']:.4f}），原因有三點：第一，{sel_id} 拿到最高的本地 Robust Macro F1（{sel['robustness']['robust_macro_f1']:.4f}，810 張干擾圖只錯 5 張）；第二，權重檔只有 {sel['checkpoint_size_mb']:.2f} MB（DenseNet121 為 27.09 MB），總參數量 {sel['layer_summary']['total_params']:,} 只有 DenseNet121 的約六成；第三，實測推論速度優勢非常明顯，在 CPU 上 MobileNetV3-Large 僅需 {sel['latency']['cpu_ms']:.2f} ms/張（GPU {sel['latency']['gpu_ms']:.2f} ms），比 DenseNet121 的 {exps['E3']['latency']['cpu_ms']:.2f} ms 快了約 4 倍，更適合部署於產線無獨顯的邊緣機台。此外，推論腳本 <code>stage2_inference.py</code> 固定以 <code>pretrained=False</code> 載入本地 <code>stage2_model.pth</code>，確保離線與一致性規範。</p>
"""
    return wrap_doc("Team21 Stage 2 Report", body)


def build_stage3_report(s3: Dict) -> str:
    fig_dir = ROOT / "workspace_outputs" / "stage3" / "figs"
    dets = s3["detectors"]
    sel_id = s3["selected_model_id"]
    fm = s3["final_val_metrics"]

    comp_rows = []
    for did in ["yolo11s", "yolo11m", "faster_rcnn"]:
        d = dets[did]
        ev001 = d["eval_conf001"]
        ev25 = d["eval_conf025"]
        lat = d["latency"]
        cls_attr = " class='highlight'" if did == sel_id else ""
        comp_rows.append(
            f"<tr{cls_attr}>"
            f"<td class='left'>{html.escape(d['detector'])}</td>"
            f"<td>{d['total_params']:,}</td>"
            f"<td>{d['file_size_mb']:.1f} MB</td>"
            f"<td>{lat['gpu_ms']:.1f} / {lat['cpu_ms']:.1f}</td>"
            f"<td>{ev001['mAP50']:.4f}</td>"
            f"<td>{ev25['mAP50']:.4f}</td>"
            f"<td>{ev25['precision']:.4f}</td>"
            f"<td>{ev25['recall']:.4f}</td>"
            f"</tr>"
        )

    pc_rows = []
    for c in CLASS_ORDER:
        p = fm["per_class"][c]
        pc_rows.append(
            f"<tr>"
            f"<td class='left'>{c}</td>"
            f"<td>{p['gt_count']}</td><td>{p['pred_count']}</td>"
            f"<td>{p['tp']}</td><td>{p['fp']}</td><td>{p['fn']}</td>"
            f"<td>{p['precision']:.4f}</td><td>{p['recall']:.4f}</td>"
            f"<td>{p['ap50']:.4f}</td>"
            f"</tr>"
        )

    sweep_rows = []
    for sw in s3["conf_sweep"]:
        cls_attr = " class='highlight'" if abs(sw["conf_threshold"] - s3["confidence_threshold"]) < 1e-6 else ""
        sweep_rows.append(
            f"<tr{cls_attr}>"
            f"<td>{sw['conf_threshold']:g}</td>"
            f"<td>{sw['mAP50']:.4f}</td>"
            f"<td>{sw['precision']:.4f}</td>"
            f"<td>{sw['recall']:.4f}</td>"
            f"<td>{sw['f1']:.4f}</td>"
            f"<td>{sw['avg_dets_per_img']:.2f}</td>"
            f"</tr>"
        )

    specific_causes = {
        ("false_positives", "VAL_0250"): "右下方邊緣有細長刮痕但原標註未納入，模型以 0.99 信心檢出而被算成 False Positive；另有 1 框與夾雜混淆。",
        ("false_positives", "VAL_0254"): "主刮痕右側有一條較細的垂直反光紋理未被標註，模型框選為 scratches (0.99) 導致與 GT 無重疊。",
        ("false_negatives", "VAL_0062"): "全圖 7 處 inclusion 抓到 6 處，唯獨左側邊緣面積僅 242 px² 的微小點狀夾雜漏檢。",
        ("false_negatives", "VAL_0067"): "右下角較大顆的 inclusion 成功檢出，但右上角貼近邊界且對比微弱的小夾雜（308 px²）未通過門檻。",
        ("poor_localization", "VAL_0126"): "暗色斑塊呈不規則斜向延伸，模型雖正確判為 patches (1.00)，但上方預測框往右多包進亮區，使 IoU 降至 0.4627。",
        ("poor_localization", "VAL_0173"): "原標註將大片點蝕區分成左右兩側相鄰的 GT 框，模型直接合併預測成涵蓋全圖的單一大框，IoU 僅 0.4998。",
    }

    fails = s3["failures"]
    fail_rows = []
    for k, label_zh in [
        ("false_positives", "False Positive (誤檢)"),
        ("false_negatives", "False Negative (漏檢)"),
        ("poor_localization", "Poor Localization (IoU<0.5)"),
    ]:
        seen = set()
        picked = []
        for item in fails[k]:
            if item["image_id"] not in seen:
                picked.append(item)
                seen.add(item["image_id"])
            if len(seen) == 2:
                break
        for it in picked:
            if k == "false_positives":
                desc = f"預測為 {it['pred_class']} (conf={it['confidence']:.2f})，與最近 GT ({it['nearest_gt_class']}) 的 IoU = {it['max_iou_any_gt']:.2f}"
            elif k == "false_negatives":
                desc = f"漏檢 {it['gt_class']}（GT 框面積 {it['gt_area']:.0f} px²）"
            else:
                desc = f"類別 {it['class']} (conf={it['confidence']:.2f}) 正確，但 IoU = {it['iou']:.4f} < 0.50"
            cause = specific_causes.get((k, it["image_id"]), "目標邊界模糊或尺度偏小導致定位偏差。")
            fail_rows.append(
                f"<tr><td>{label_zh}</td><td>{it['image_id']}</td><td class='left'>{desc}</td><td class='left'>{cause}</td></tr>"
            )

    y11m = dets["yolo11m"]
    y11s = dets["yolo11s"]
    frcnn = dets["faster_rcnn"]
    sweep_by_c = {round(sw["conf_threshold"], 3): sw for sw in s3["conf_sweep"]}
    sw_sub = sweep_by_c.get(round(s3["confidence_threshold"], 3), {})
    sw_25 = sweep_by_c.get(0.25, {})
    sw_50 = sweep_by_c.get(0.50, {})

    body = f"""
<div class="report-header">
  <div class="course-tag">影像識別期末專題報告 — FactoryVision Challenge (Stage 3)</div>
  <h1>Stage 3：鋼材表面瑕疵 Object Detection 實驗報告</h1>
  <p class="author-line">組別：Team21　｜　比較架構：YOLO11s / YOLO11m vs. Faster R-CNN R50-FPN-v2　｜　隨機種子：42</p>
</div>

<h2>1. 檢測器架構與訓練設定</h2>
<p>Stage 3 把問題從整張圖分類進一步延伸到 bounding-box 定位（Train = 1,260 / Validation = 270，驗證集共 641 個標註框）。實作資料讀取時我們發現 VOC XML 標註把 rolled_in_scale 寫成帶連字號的 rolled-in_scale，因此在讀取與評估端都統一先做了名稱正規化。為了比較單階段與雙階段檢測器的差異，我們在完全相同的切分與 seed=42 下訓練了三組檢測器。</p>
<p>單階段部分採用 Anchor-free 的 YOLO11s 與 YOLO11m（Ultralytics COCO 預訓練權重），將 200×200 影像放大至 imgsz=640 訓練 100 epochs，搭配左右翻轉（0.5）、上下翻轉（0.5）、Mosaic（1.0，最後 15 epochs 關閉）、亮度增強（0.3）、尺度縮放（0.4）與 patience=25 早停。雙階段部分則採用 Faster R-CNN ResNet50-FPN-v2（Torchvision COCO_V1 預訓練權重），透過 P2–P6 特徵金字塔、RPN 與 RoIAlign 進行兩階段邊界回歸，設定 min_size=600、max_size=800、AdamW（lr=1e-4, weight_decay=1e-4）、CosineAnnealingLR（25 epochs）與混合精度訓練。</p>

<h2>2. 檢測器效能與推論時間比較</h2>
<p>為了避免各家套件內建 mAP 演算法不同造成偏差，下表所有數據都由我們依照投影片第 31 頁規範（IoU ≥ 0.5 貪婪一對一匹配、Pascal VOC 2010+ 全點插值 AP）重新統一計算，並附上在驗證集實測的單張推論延遲（Inference Time）。</p>
<table>
  <thead>
    <tr>
      <th class="left">Detector</th><th>Params</th><th>Size</th><th>延遲 ms<br>(GPU / CPU)</th>
      <th>mAP@0.5<br>(c=0.01)</th><th>mAP@0.5<br>(c=0.25)</th>
      <th>Precision<br>(c=0.25)</th><th>Recall<br>(c=0.25)</th>
    </tr>
  </thead>
  <tbody>
    {''.join(comp_rows)}
  </tbody>
</table>

{img_tag(fig_dir / "fig1_stage3_detector_comparison.png", "圖 1：YOLO11s、YOLO11m 與 Faster R-CNN R50-FPN-v2 之逐類 AP@0.5 與整體 mAP@0.5（conf=0.01）。", max_height_px=275)}
{img_tag(fig_dir / "fig3_stage3_training_curves.png", "圖 2：YOLO11s/m 與 Faster R-CNN 之訓練收斂與驗證 mAP@0.5 曲線。", max_height_px=245)}

<h2>3. IoU、Confidence Threshold 與 NMS 機制分析</h2>
<p>在評估規則中，IoU（Intersection over Union）固定設為 0.50，只有預測類別正確且與未匹配 GT 的重疊比例 ≥ 0.50 才算 True Positive；類別錯誤、重疊度不足或同一個 GT 的重複框都計為 False Positive。而在預測端，信心門檻（Confidence Threshold）與實際使用情境密切相關：由於 Pascal VOC mAP@0.5 會對整條 Precision-Recall 曲線積分，把門檻設太高會提前截斷高召回尾部而壓低 AP，因此我們在正式繳交的 <code>stage3_detect.py</code> 中採用 <code>conf = {s3['confidence_threshold']}</code>（平均每張圖 {sw_sub.get('avg_dets_per_img', 12.26):.2f} 個框，遠低於每張最多 100 框的限制），完整保留 PR 曲線達成 mAP@0.5 = {fm['mAP50']:.4f}（Recall = {fm['recall']:.4f}、Precision = {fm['precision']:.4f}）。若實際用於產線螢幕顯示或告警，則建議把操作門檻拉高到 conf = 0.25–0.50，可將 Precision 提升到 {sw_25.get('precision', 0):.3f}–{sw_50.get('precision', 0):.3f}（F1 = {sw_25.get('f1', 0):.3f}–{sw_50.get('f1', 0):.3f}）。</p>
<p>在候選框與重疊抑制機制上，單階段 YOLO11 屬於 Anchor-free 架構，直接預測中心點到四邊的距離，省去手動調整 Anchor 尺寸並換取較快的推論速度；雙階段 Faster R-CNN R50-FPN-v2 則先利用多尺度 RPN Anchors 產生候選區域，再經過 RoIAlign 做第二次精細回歸，對 crazing（AP = {fm['per_class']['crazing']['ap50']:.4f} vs. YOLO11s 0.3797）與 rolled_in_scale（AP = {fm['per_class']['rolled_in_scale']['ap50']:.4f} vs. YOLO11m 0.5961）這類低對比散佈型瑕疵特別有效，並搭配 NMS IoU threshold = {s3['nms_iou_threshold']} 濾除針對同一目標的重疊框。</p>

<div class="two-col-tables">
  <div>
    <table>
      <thead>
        <tr><th>Conf</th><th>mAP@0.5</th><th>Precision</th><th>Recall</th><th>F1</th><th>Avg Dets</th></tr>
      </thead>
      <tbody>{''.join(sweep_rows)}</tbody>
    </table>
  </div>
  <div>
    <table>
      <thead>
        <tr><th class="left">Class (@ c={s3['confidence_threshold']})</th><th>GT</th><th>TP</th><th>FP</th><th>FN</th><th>AP@0.5</th></tr>
      </thead>
      <tbody>{''.join(f"<tr><td class='left'>{c}</td><td>{fm['per_class'][c]['gt_count']}</td><td>{fm['per_class'][c]['tp']}</td><td>{fm['per_class'][c]['fp']}</td><td>{fm['per_class'][c]['fn']}</td><td>{fm['per_class'][c]['ap50']:.4f}</td></tr>" for c in CLASS_ORDER)}</tbody>
    </table>
  </div>
</div>

{img_tag(fig_dir / "fig2_stage3_pr_and_threshold.png", "圖 3：(左) Confidence Threshold 敏感度分析；(右) 最終模型各類別 Precision-Recall 曲線。", max_height_px=265)}

<h2>4. Validation 偵測結果視覺化（12 張 GT vs. Prediction 對照）</h2>
{img_tag(fig_dir / "fig4_stage3_vis_part1.png", "圖 4：Validation 偵測結果視覺化（Part 1，共 6 張，含複合瑕疵影像；實線為 GT、虛線為 Prediction @ conf≥0.25）。", max_height_px=400)}
{img_tag(fig_dir / "fig4_stage3_vis_part2.png", "圖 5：Validation 偵測結果視覺化（Part 2，共 6 張，涵蓋六類瑕疵；實線為 GT、虛線為 Prediction @ conf≥0.25）。", max_height_px=400)}

<h2>5. 錯誤案例分析與產線工程討論</h2>
{img_tag(fig_dir / "fig5_stage3_failure_cases.png", "圖 6：在操作門檻 conf≥0.25 下挑出的 6 個代表性失效案例（FP、FN、Poor Localization 各 2 例）。", max_height_px=430)}

<table>
  <thead>
    <tr><th>失效類型</th><th>影像 ID</th><th class="left">現象紀錄 (conf≥0.25)</th><th class="left">實際原因判斷</th></tr>
  </thead>
  <tbody>{''.join(fail_rows)}</tbody>
</table>

<h3>工程檢討與產線部署問題回答</h3>
<ol>
  <li><b>模型漏掉了哪些瑕疵？是否與物件太小、紋理太弱或背景相似有關？</b> 漏檢（FN）主要集中在小尺寸的 inclusion（驗證集中位寬只有 23 px，像 VAL_0062 的 242 px² 與 VAL_0067 的 308 px² 小點夾雜）以及對比非常弱的 crazing 與 rolled_in_scale，當瑕疵和熱軋背景紋理混在一起時最容易被忽略。</li>
  <li><b>Bounding Box 為什麼偏移或過大？IoU 不足的原因是什麼？</b> pitted_surface 與 crazing 屬於大面積散佈紋理，本來就沒有明確的剛體邊界。從 VAL_0173 可以很直觀看到，標註檔把左右兩半標成兩個獨立的 pitted_surface 框，但模型直接預測成涵蓋整張圖的大框，結果算出來 IoU 只有 0.4998 差一點未達 0.50；VAL_0126 則是把相連的暗影邊界往旁拉寬（IoU = 0.4627）。</li>
  <li><b>調整 Confidence Threshold 後，Precision 與 Recall 如何改變？</b> Threshold 從 0.01 拉高到 0.50 時，Precision 從 {fm['precision']:.3f} 一路升到 {sw_50.get('precision', 0):.3f}，Recall 則從 {fm['recall']:.3f} 降到 {sw_50.get('recall', 0):.3f}。若現場擔心漏檢，門檻建議設在 0.20–0.25；若優先要降低誤報則可調到 0.40–0.50。</li>
  <li><b>模型速度是否足以用於實際產線？更大的 detector 是否真的值得？</b> 實測速度差異非常明顯：在 GPU 上 YOLO11s 只要 {y11s['latency']['gpu_ms']:.1f} ms（約 {1000/y11s['latency']['gpu_ms']:.0f} FPS）、YOLO11m 要 {y11m['latency']['gpu_ms']:.1f} ms（約 {1000/y11m['latency']['gpu_ms']:.0f} FPS），而 Faster R-CNN R50-FPN-v2 需要 {frcnn['latency']['gpu_ms']:.1f} ms（約 {1000/frcnn['latency']['gpu_ms']:.1f} FPS）；如果只跑 CPU，YOLO11s/m 為 {y11s['latency']['cpu_ms']:.0f}/{y11m['latency']['cpu_ms']:.0f} ms，Faster R-CNN 則拉長到 {frcnn['latency']['cpu_ms']:.0f} ms（不到 1 FPS）且權重達 {s3['checkpoint_size_mb']:.1f} MB。因此若產線有高幀率（30+ FPS）或無獨顯限制，換成更大的 Faster R-CNN 並不划算，反而是輕量快速的 YOLO11m（mAP@0.5 = {y11m['eval_conf001']['mAP50']:.4f}、{y11m['file_size_mb']:.1f} MB）更實用；Faster R-CNN 只值得放在節拍較慢、配有 GPU 且特別要求低漏檢率的品管複檢工位。</li>
  <li><b>若部署到工廠，你會使用這個 Detector 嗎？為什麼？</b> 會，但必須依工位特性搭配使用。資料集裡共有 104 張圖同時存在多種瑕疵，Stage 1–2 的單標籤分類模型在結構上無法處理這種狀況，只有 Object Detector 能同時回答「是什麼」和「在哪裡」。實際上會以 GPU 版 Faster R-CNN 做高精度複檢，邊緣高速工位則交給 YOLO11m。</li>
</ol>
"""
    return wrap_doc("Team21 Stage 3 Report", body)


def build_final_report(s1_trad: Dict, s1_cnn: Dict, s2: Dict, s3: Dict) -> str:
    s1_sel_id = s1_cnn["selected_model_id"]
    s1_sel = s1_cnn["experiments"][s1_sel_id]
    s1_e1 = s1_cnn["experiments"]["E1"]
    s1_svm = s1_trad["models"]["PCA_SVM"]
    s1_knn = s1_trad["models"]["PCA_KNN"]

    s2_exps = s2["experiments"]
    s2_sel_id = s2["selected_model_id"]
    s2_sel = s2_exps[s2_sel_id]

    s3_dets = s3["detectors"]
    s3_sel_id = s3["selected_model_id"]
    s3_fm = s3["final_val_metrics"]
    s3_fl = s3["final_latency"]

    f1_dir = ROOT / "workspace_outputs" / "stage1" / "figs"
    f2_dir = ROOT / "workspace_outputs" / "stage2" / "figs"
    f3_dir = ROOT / "workspace_outputs" / "stage3" / "figs"

    diag_path = ROOT / "workspace_outputs/stage1/generalization_diag.json"
    s1_diag = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.is_file() else {}

    s1_rows = []
    for eid_key, name, acc, prec, rec, mf1, gap in [
        ("KNN", "PCA + KNN (k=5)", s1_knn["accuracy"], s1_knn["macro_precision"], s1_knn["macro_recall"], s1_knn["macro_f1"], s1_knn["train_macro_f1"] - s1_knn["macro_f1"]),
        ("SVM", "PCA + SVM (RBF)", s1_svm["accuracy"], s1_svm["macro_precision"], s1_svm["macro_recall"], s1_svm["macro_f1"], s1_svm["train_macro_f1"] - s1_svm["macro_f1"]),
        ("E1", "E1: Baseline CNN", s1_e1["best_val"]["accuracy"], s1_e1["best_val"]["macro_precision"], s1_e1["best_val"]["macro_recall"], s1_e1["best_val"]["macro_f1"], s1_e1["final_epoch_diagnostic"]["overfit_gap_f1"]),
        ("E2", "E2: +BN (A)", s1_cnn["experiments"]["E2"]["best_val"]["accuracy"], s1_cnn["experiments"]["E2"]["best_val"]["macro_precision"], s1_cnn["experiments"]["E2"]["best_val"]["macro_recall"], s1_cnn["experiments"]["E2"]["best_val"]["macro_f1"], s1_cnn["experiments"]["E2"]["final_epoch_diagnostic"]["overfit_gap_f1"]),
        ("E3", "E3: +Aug (B)", s1_cnn["experiments"]["E3"]["best_val"]["accuracy"], s1_cnn["experiments"]["E3"]["best_val"]["macro_precision"], s1_cnn["experiments"]["E3"]["best_val"]["macro_recall"], s1_cnn["experiments"]["E3"]["best_val"]["macro_f1"], s1_cnn["experiments"]["E3"]["final_epoch_diagnostic"]["overfit_gap_f1"]),
        ("E4", "E4: +BN+Aug (A+B)", s1_cnn["experiments"]["E4"]["best_val"]["accuracy"], s1_cnn["experiments"]["E4"]["best_val"]["macro_precision"], s1_cnn["experiments"]["E4"]["best_val"]["macro_recall"], s1_cnn["experiments"]["E4"]["best_val"]["macro_f1"], s1_cnn["experiments"]["E4"]["final_epoch_diagnostic"]["overfit_gap_f1"]),
        ("E5", "E5: +BN+Aug+Reg (C)", s1_cnn["experiments"]["E5"]["best_val"]["accuracy"], s1_cnn["experiments"]["E5"]["best_val"]["macro_precision"], s1_cnn["experiments"]["E5"]["best_val"]["macro_recall"], s1_cnn["experiments"]["E5"]["best_val"]["macro_f1"], s1_cnn["experiments"]["E5"]["final_epoch_diagnostic"]["overfit_gap_f1"]),
    ]:
        hl = " class='highlight'" if eid_key == s1_sel_id else ""
        dg = s1_diag.get(eid_key, {})
        pert_str = f"{dg['perturbed_val_f1']:.4f}" if "perturbed_val_f1" in dg else "-"
        vloss_str = f"{dg['best_val_loss']:.5f}" if "best_val_loss" in dg else "-"
        s1_rows.append(
            f"<tr{hl}><td class='left'>{name}</td><td>{acc:.4f}</td><td>{prec:.4f}</td><td>{rec:.4f}</td>"
            f"<td>{mf1:.4f}</td><td>{vloss_str}</td><td>{pert_str}</td><td>{gap:+.4f}</td></tr>"
        )

    arch_names = {"densenet121": "DenseNet121", "mobilenet_v3_large": "MobileNetV3-Large"}
    strat_names = {
        "feature_extraction": "Feature Extraction",
        "partial_finetuning": "Partial Fine-tuning",
        "full_finetuning": "Full Fine-tuning",
    }
    s2_rows = []
    for eid in ["E1", "E2", "E3", "E4", "E5", "E6"]:
        e = s2_exps[eid]
        hl = " class='highlight'" if eid == s2_sel_id else ""
        s2_rows.append(
            f"<tr{hl}><td>{eid}</td><td class='left'>{arch_names[e['architecture']]}</td><td class='left'>{strat_names[e['strategy']]}</td>"
            f"<td>{e['layer_summary']['total_params']:,}</td>"
            f"<td>{e['clean_val']['macro_f1']:.4f}</td><td>{e['robustness']['lighting']['macro_f1']:.4f}</td>"
            f"<td>{e['robustness']['optical']['macro_f1']:.4f}</td><td>{e['robustness']['sensor_compression']['macro_f1']:.4f}</td>"
            f"<td>{e['robustness']['robust_macro_f1']:.4f}</td>"
            f"<td>{e['checkpoint_size_mb']:.1f} MB</td></tr>"
        )

    s3_rows = []
    for did in ["yolo11s", "yolo11m", "faster_rcnn"]:
        d = s3_dets[did]
        hl = " class='highlight'" if did == s3_sel_id else ""
        lat = d["latency"]
        s3_rows.append(
            f"<tr{hl}><td class='left'>{html.escape(d['detector'])}</td>"
            f"<td>{d['eval_conf001']['mAP50']:.4f}</td><td>{d['eval_conf025']['mAP50']:.4f}</td>"
            f"<td>{d['eval_conf025']['precision']:.4f}</td><td>{d['eval_conf025']['recall']:.4f}</td>"
            f"<td>{lat['gpu_ms']:.1f} / {lat['cpu_ms']:.1f}</td>"
            f"<td>{d['file_size_mb']:.1f} MB</td></tr>"
        )

    y11m = s3_dets["yolo11m"]
    y11s = s3_dets["yolo11s"]

    body = f"""
<div class="report-header">
  <div class="course-tag">影像識別期末專題總結報告 — FactoryVision Challenge</div>
  <h1>智慧工廠鋼材表面瑕疵辨識與定位系統期末報告</h1>
  <p class="author-line">組別：Team21　｜　隨機種子：42　｜　資料切分：Master Split (Train 1,260 / Val 270)</p>
</div>

<h2>1. Problem &amp; Dataset（專題情境與資料規範）</h2>
<p>本專題模擬智慧製造鋼材產線的表面瑕疵檢測任務。系統除了要判斷鋼板影像屬於哪一類瑕疵（crazing 龜裂、inclusion 夾雜、patches 斑塊、pitted_surface 點蝕、rolled_in_scale 氧化鐵皮壓入、scratches 刮痕），還必須進一步框出每一個瑕疵的具體位置，同時評估模型在產線光照變化、鏡頭模糊、感測器壓縮雜訊以及運算延遲上的工程代價。</p>
<p>在資料使用與評測規範方面，Classification 與 Object Detection 採用同一份 Master Split，以避免跨階段資料洩漏：公開資料集包含 Train 1,260 張（每類 210 張）與 Validation 270 張（每類 45 張），所有公平比較皆固定 seed = 42，禁用網路上已針對此資料微調的權重，且 Validation 僅用於超參數調整與選模。未公開的 Hidden Test 則由助教統一保管並僅於截止後進行單次離線評測（不可依評測結果重訓或換模），包含 Classification Hidden 270 張（拆為 Stage 1 Benchmark A 90 張，以及 Stage 2 Standard 180 張與三種 Robustness 變體），以及 Detection Hidden 270 張。</p>
<p>這套專題分為三個階段進行：Stage 1 先以傳統機器學習與從頭訓練的自建 CNN 檢視基礎方法與消融改善；Stage 2 比較不同預訓練架構與微調策略在干擾環境下的泛化力；Stage 3 進入 Object Detection，進一步比較單階段與雙階段檢測器的定位準度與運算成本。實際統計 200×200 標註資料後可以發現，六類瑕疵尺度差異極大——inclusion 中位寬只有 23 px、scratches 呈細長條狀、pitted_surface 與 crazing 則常覆蓋整張影像；更重要的是全資料集中有 104 張圖同時存在一種以上的瑕疵，這使得實務上無法只停留在單標籤分類，必須走向 Object Detection。</p>

<h2>2. Stage 1：Baseline 與 Improved CNN</h2>
<p>傳統方法部分，我們將灰階影像縮為 64×64 做標準化並套用 PCA(0.95)（保留 33 個主成分，累積解釋 95.03% 變異）後，PCA + KNN（k=5）只得到 Val Macro F1 = {s1_knn['macro_f1']:.4f}，PCA + SVM（RBF）提升至 {s1_svm['macro_f1']:.4f}，但面對細長或點狀紋理仍常誤判。接著我們設計了四層卷積的 SteelDefectCNN（{s1_sel['params']['total_params']:,} 個參數，從頭訓練 80 epochs）進行 E1–E5 消融實驗。由於 E1–E5 在 270 張潔淨驗證集上最終都達到 1.0000，單看 clean F1 無法分辨優劣，我們因此額外做了 ±15° 旋轉與 ±20% 亮度對比的輕微偏移測試（Mild-Shift Probe），結果明確顯示結合 BatchNorm 與資料增強的 E4 穩定度最好（1.0000 對比 E1 的 0.2907），因此選定 E4（權重 1.62 MB）作為 Stage 1 最終模型。</p>
<table>
  <thead>
    <tr><th class="left">模型 / 實驗組別</th><th>Val Acc</th><th>Val Prec</th><th>Val Rec</th><th>Val F1</th><th>Best Loss</th><th>Mild-Shift F1</th><th>Overfit Gap</th></tr>
  </thead>
  <tbody>{''.join(s1_rows)}</tbody>
</table>
{img_tag(f1_dir / "fig2_stage1_comparison_bar.png", "圖 1：Stage 1 傳統方法與自建 CNN E1–E5 消融實驗對照。", max_height_px=235)}

<h2>3. Stage 2：Transfer Learning 與 Robustness 挑戰</h2>
<p>第二階段採用 DenseNet121 與 MobileNetV3-Large 兩個不同家族的預訓練骨幹，搭配 Feature Extraction、Partial Fine-tuning 與 Full Fine-tuning 三種策略進行 2×3 公平比較，並於本地合成 Lighting、Optical Blur 與 Sensor/JPEG 三種干擾來模擬產線惡劣成像條件。</p>
<table>
  <thead>
    <tr><th>ID</th><th class="left">Architecture</th><th class="left">Strategy</th><th>Params</th><th>Clean F1</th><th>Lighting</th><th>Optical</th><th>Sensor/JPEG</th><th>Robust Avg F1</th><th>Size</th></tr>
  </thead>
  <tbody>{''.join(s2_rows)}</tbody>
</table>
<p>從實驗可以看出，凍結骨幹（Feature Extraction）在潔淨驗證集雖有 0.9926–1.0000，但碰到壓縮雜訊與模糊時明顯衰退，特別是 DenseNet121 E1 在 Sensor/JPEG 降至 {s2_exps['E1']['robustness']['sensor_compression']['macro_f1']:.4f}。經過全層微調後兩者都有大幅改善，其中 E6（MobileNetV3-Large Full Fine-tuning）不僅拿到最高的本地平均 Robust Macro F1（{s2_sel['robustness']['robust_macro_f1']:.4f}），權重僅 {s2_sel['checkpoint_size_mb']:.2f} MB、參數量只有 DenseNet121 的約六成（4,209,718），且 CPU 推論速度快約 4 倍（{s2_sel['latency']['cpu_ms']:.2f} ms 對比 {s2_exps['E3']['latency']['cpu_ms']:.2f} ms），因此選為 Stage 2 最終分類模型。</p>
{img_tag(f2_dir / "fig2_stage2_robustness_bar.png", "圖 2：Stage 2 六組遷移學習實驗於潔淨驗證集與三項干擾測試之表現。", max_height_px=245)}

<h2>4. Stage 3：Object Detection 瑕疵定位與工程比較</h2>
<p>在相同 Master Split 下，我們訓練並以投影片第 31 頁 Pascal VOC 2010+ 定義統一評估單階段 Anchor-free（YOLO11s、YOLO11m）與雙階段 Anchor-based（Faster R-CNN ResNet50-FPN-v2）三種檢測器。由於 VOC mAP@0.5 積分整條 PR 曲線，正式偵測腳本設定 confidence_threshold = {s3['confidence_threshold']} 與 nms_iou_threshold = {s3['nms_iou_threshold']}，讓最終選定的 Faster R-CNN ResNet50-FPN-v2 在驗證集取得最高 mAP@0.5 = {s3_fm['mAP50']:.4f}（而在產線操作門檻 conf = 0.25 下 Precision = {s3_dets[s3_sel_id]['eval_conf025']['precision']:.4f}、Recall = {s3_dets[s3_sel_id]['eval_conf025']['recall']:.4f}）。不過相較於單階段模型，Faster R-CNN 的權重達 {s3['checkpoint_size_mb']:.1f} MB，推論延遲也明顯較高（GPU {s3_fl['gpu_ms']:.1f} ms、CPU {s3_fl['cpu_ms']:.1f} ms）。</p>
<table>
  <thead>
    <tr><th class="left">Detector</th><th>mAP@0.5 (c=0.01)</th><th>mAP@0.5 (c=0.25)</th><th>Precision (c=0.25)</th><th>Recall (c=0.25)</th><th>延遲 ms (GPU / CPU)</th><th>Size</th></tr>
  </thead>
  <tbody>{''.join(s3_rows)}</tbody>
</table>
{img_tag(f3_dir / "fig1_stage3_detector_comparison.png", "圖 3：Stage 3 三種目標檢測器之逐類 AP@0.5 與整體 mAP@0.5 比較。", max_height_px=245)}

<h2>5. Failure Analysis（跨 Stage 主要錯誤案例與原因）</h2>
<p>回顧三個階段的錯誤案例，可以歸納出三個主要問題。第一是特徵表現與資料偏移的敏感度：在 Stage 1，PCA + SVM 因空間資訊在降維時被破壞，經常混淆細長或點狀紋理，導致 inclusion（F1 = {s1_svm['per_class']['inclusion']['f1']:.2f}）與 scratches（F1 = {s1_svm['per_class']['scratches']['f1']:.2f}）表現偏低；自建 CNN 雖在潔淨驗證集拿到 1.0000，但未加資料增強的 E1 與 E2 在 ±15° / ±20% 亮度對比偏移下分別跌至 0.2907 與 0.5573，直到 E4 結合 BN 與資料增強後才維持 1.0000 的抗偏移能力。</p>
<p>第二是背景紋理干擾對凍結淺層特徵的影響：在 Stage 2 中，僅訓練分類頭的 DenseNet121 E1 面對 Sensor/JPEG 壓縮雜訊時 Macro F1 跌到 {s2_exps['E1']['robustness']['sensor_compression']['macro_f1']:.4f}，顯示未微調的 ImageNet 淺層濾波器容易把壓縮偽影誤認成表面瑕疵；改以全層微調搭配強健性增強後，MobileNetV3-Large E6 在 810 張干擾測試影像中僅有 5 筆誤判（Local Robust F1 = {s2_sel['robustness']['robust_macro_f1']:.4f}）。</p>
<p>第三則是 Stage 3 的空間定位難題、微小目標漏檢與複合瑕疵限制：即使採用 Faster R-CNN R50-FPN-v2，遇到對比微弱且邊界瀰漫的 crazing（AP = {s3_fm['per_class']['crazing']['ap50']:.4f}）與 rolled_in_scale（AP = {s3_fm['per_class']['rolled_in_scale']['ap50']:.4f}）仍常見定位框過大或合併兩個相鄰 GT 框的情況（例如 VAL_0173 的 IoU = 0.4998、VAL_0126 的 IoU = 0.4627）；此外如 VAL_0062（242 px²）與 VAL_0067（308 px²）邊緣微小 inclusion 偶有漏檢，而 VAL_0250 與 VAL_0254 的所謂 False Positive 則反映了部分鋼板細微刮痕原本就未在標註中標出。另一方面，由於全資料集中共有 104 張影像同時帶有兩種以上瑕疵，Stage 1–2 的單標籤分類結構上無法同時輸出多個類別，唯有 Stage 3 檢測器能區分這類複合瑕疵。</p>
{img_tag(f3_dir / "fig5_stage3_failure_cases.png", "圖 4：Stage 3 代表性 False Positive、False Negative 與 Poor Localization 失效案例視覺化。", max_height_px=420)}

<h2>6. Deployment Decision（跨階段工程權衡與部署評估）</h2>
<table>
  <thead>
    <tr><th class="left">候選模型方案</th><th>任務能力</th><th>核心指標 (Val)</th><th>抗干擾性</th><th>模型大小</th><th>推論時間 (GPU / CPU)</th><th class="left">產線工程評估</th></tr>
  </thead>
  <tbody>
    <tr>
      <td class="left">Traditional: PCA + SVM</td><td>單標籤分類</td><td>F1 = {s1_svm['macro_f1']:.4f}</td><td>極低</td><td>&lt; 1 MB</td><td>- / {s1_svm['cpu_ms_per_img']:.2f} ms</td>
      <td class="left">僅作基準對照，精度不足以部署</td>
    </tr>
    <tr>
      <td class="left">Stage 1: {s1_sel_id} (From Scratch)</td><td>單標籤分類</td><td>F1 = {s1_sel['best_val']['macro_f1']:.4f}</td><td>中低</td><td>{s1_cnn['checkpoint_size_mb']:.2f} MB</td><td>{s1_sel['latency']['gpu_ms']:.2f} / {s1_sel['latency']['cpu_ms']:.2f} ms</td>
      <td class="left">極輕量快速，但無法定位也難應對複合瑕疵</td>
    </tr>
    <tr>
      <td class="left">Stage 2: {s2_sel_id} (MobileNetV3-L Full FT)</td><td>單標籤分類</td><td>Clean = {s2_sel['clean_val']['macro_f1']:.4f}<br>Robust = {s2_sel['robustness']['robust_macro_f1']:.4f}</td><td>高</td><td>{s2_sel['checkpoint_size_mb']:.2f} MB</td><td>{s2_sel['latency']['gpu_ms']:.2f} / {s2_sel['latency']['cpu_ms']:.2f} ms</td>
      <td class="left">輕量且抗光照、模糊與壓縮干擾，適合無獨顯機台</td>
    </tr>
    <tr>
      <td class="left">Stage 3: YOLO11m</td><td>分類 + 定位</td><td>mAP@0.5 = {y11m['eval_conf001']['mAP50']:.4f}</td><td>中高</td><td>{y11m['file_size_mb']:.1f} MB</td><td>{y11m['latency']['gpu_ms']:.2f} / {y11m['latency']['cpu_ms']:.2f} ms</td>
      <td class="left">GPU 達 ~49 FPS、檔案較小，適合主產線即時定位</td>
    </tr>
    <tr class="highlight">
      <td class="left">Stage 3: {html.escape(s3['selected_detector'])}</td><td>分類 + 定位</td><td>mAP@0.5 = {s3_fm['mAP50']:.4f}</td><td>高</td><td>{s3['checkpoint_size_mb']:.1f} MB</td><td>{s3_fl['gpu_ms']:.2f} / {s3_fl['cpu_ms']:.2f} ms</td>
      <td class="left">定位召回率最高，但需 GPU 支撐，適合品管複檢站</td>
    </tr>
  </tbody>
</table>
<p>從跨階段比較來看，分類模型（Stage 1 E4 與 Stage 2 E6）雖然在 CPU 上都能達到每秒近百張以上的速度，檔案也僅 1.6–16.2 MB，但缺乏空間座標輸出與多瑕疵處理能力；反觀 Object Detection 模型雖能解決「瑕疵在哪裡」和 104 張複合瑕疵問題，運算成本卻顯著上升。Faster R-CNN 雖擁有最高的 mAP@0.5（{s3_fm['mAP50']:.4f}），在 GPU 上單張要 {s3_fl['gpu_ms']:.1f} ms（約 13 FPS）、CPU 更需 {s3_fl['cpu_ms']:.0f} ms（不到 1 FPS），無法直接用在無獨顯或高速產線；而 YOLO11m 在 GPU 上僅需 {y11m['latency']['gpu_ms']:.1f} ms（約 49 FPS）、模型大小也只有 {y11m['file_size_mb']:.1f} MB，在速度與定位準度之間取得較實用的折衷。</p>

<h2>7. Conclusion（最終 FactoryVision 系統部署決策）</h2>
<p>綜合三個階段的精度、抗干擾性、模型大小與實測推論延遲，如果實際將系統部署到智慧工廠產線，我不會只靠單一模型硬撐所有工位，而是依工位條件採用以下配置：</p>
<ol>
  <li><b>主產線即時定位篩檢（YOLO11m，38.7 MB，GPU 20.5 ms）</b>：在需要兼顧定位與產線節拍的主工位，採用 YOLO11m（驗證集 mAP@0.5 = {y11m['eval_conf001']['mAP50']:.4f}），約 49 FPS 的 GPU 速度與不到 40 MB 的容量足以即時框出單張或多類別瑕疵，警報門檻建議設於 conf = 0.25–0.30。</li>
  <li><b>品管站高精度複檢（Faster R-CNN ResNet50-FPN-v2，165.5 MB，GPU 75.4 ms）</b>：對於主產線檢出疑似瑕疵、或對漏檢特別敏感的抽檢與離線品管站，改送有 GPU 支援的 Faster R-CNN 複檢（mAP@0.5 = {s3_fm['mAP50']:.4f}、Recall = {s3_dets[s3_sel_id]['eval_conf025']['recall']:.4f}），補足單階段模型在低對比 crazing 與 rolled_in_scale 上的弱項。</li>
  <li><b>低算力與惡劣成像備援（Stage 2 E6 MobileNetV3-Large Full FT，16.24 MB，CPU 10.6 ms）</b>：若遇到無 GPU 的舊型邊緣機台，或在鏡頭油霧、強光閃爍嚴重時僅需快速做整張板材良窳分類把關，則切換為 Stage 2 E6（Local Robust Macro F1 = {s2_sel['robustness']['robust_macro_f1']:.4f}），能在 CPU 上以近 94 FPS 穩定運作。</li>
</ol>
"""
    return wrap_doc("Team21 FactoryVision Final Report", body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FactoryVision Stage 1-3 & Final PDF Reports")
    parser.add_argument("--only_final", action="store_true", help="Only rebuild Team21_Final_Report.pdf")
    args = parser.parse_args()

    s1_trad = json.loads((ROOT / "workspace_outputs/stage1/traditional_results.json").read_text(encoding="utf-8"))
    s1_cnn = json.loads((ROOT / "workspace_outputs/stage1/cnn_ablation_results.json").read_text(encoding="utf-8"))
    s2 = json.loads((ROOT / "workspace_outputs/stage2/stage2_results.json").read_text(encoding="utf-8"))
    s3 = json.loads((ROOT / "workspace_outputs/stage3/stage3_results.json").read_text(encoding="utf-8"))

    html_dir = ROOT / "workspace_outputs" / "final_report" / "html"

    if not args.only_final:
        print("[Reports] Building stage1_report.pdf...")
        render_html_to_pdf(
            build_stage1_report(s1_trad, s1_cnn),
            html_dir / "stage1_report.html",
            ROOT / "Team21_Stage1/stage1_report.pdf",
        )
        print("[Reports] Building stage2_report.pdf...")
        render_html_to_pdf(
            build_stage2_report(s2),
            html_dir / "stage2_report.html",
            ROOT / "Team21_Stage2/stage2_report.pdf",
        )
        print("[Reports] Building stage3_report.pdf...")
        render_html_to_pdf(
            build_stage3_report(s3),
            html_dir / "stage3_report.html",
            ROOT / "Team21_Stage3/stage3_report.pdf",
        )

    print("[Reports] Building Team21_Final_Report.pdf...")
    render_html_to_pdf(
        build_final_report(s1_trad, s1_cnn, s2, s3),
        html_dir / "Team21_Final_Report.html",
        ROOT / "Team21_Final_Report.pdf",
    )
    print("[Reports] All requested PDF reports built successfully!")


if __name__ == "__main__":
    main()
