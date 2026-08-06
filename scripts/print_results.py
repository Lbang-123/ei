#!/usr/bin/env python3
"""训练完成后运行此脚本，自动汇总所有实验结果，直接粘贴进论文。"""
import csv, json
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]

def best(csv_path):
    rows = [{k.strip(): v.strip() for k,v in r.items()}
            for r in csv.DictReader(csv_path.open(encoding='utf-8'))]
    if not rows: return None
    b = max(rows, key=lambda r: float(r['metrics/mAP_0.5:0.95']))
    return dict(ep=int(b['epoch'])+1,
                P=float(b['metrics/precision']),
                R=float(b['metrics/recall']),
                mAP50=float(b['metrics/mAP_0.5']),
                mAP5095=float(b['metrics/mAP_0.5:0.95']),
                total=len(rows))

# ── 对比实验 ──────────────────────────────────────────────
print('\n========== 对比实验结果（clean数据集）==========')
print(f"{'模型':<22} {'seed':<5} {'P':>7} {'R':>7} {'mAP50':>8} {'mAP50:95':>10} {'ep':>5}")
print('-'*65)

comp = defaultdict(list)
for d in sorted((ROOT/'runs'/'train_clean').glob('*/results.csv')):
    name = d.parent.name   # e.g. batnet_ota_eiou_seed0
    parts = name.rsplit('_seed', 1)
    if len(parts) != 2: continue
    model, seed = parts[0].replace('_ota_eiou',''), int(parts[1])
    m = best(d)
    if not m: continue
    print(f"  {model:<20} {seed:<5} {m['P']:>7.4f} {m['R']:>7.4f} {m['mAP50']:>8.4f} {m['mAP5095']:>10.4f} {m['ep']:>5}/{m['total']}")
    comp[model].append(m)

print()
print(f"{'模型（均值±std）':<22} {'P':>10} {'R':>10} {'mAP50':>10} {'mAP50:95':>12}")
print('-'*65)
import statistics as st
for model, ms in sorted(comp.items()):
    if len(ms) < 2:
        print(f"  {model:<20}  (只有{len(ms)}次seed，等待更多)")
        continue
    for key, label in [('mAP50','mAP50'),('mAP5095','mAP50:95'),('P','P'),('R','R')]:
        pass
    row = {}
    for key in ('P','R','mAP50','mAP5095'):
        vals = [m[key] for m in ms]
        row[key] = f"{st.mean(vals):.4f}±{st.stdev(vals):.4f}"
    print(f"  {model:<20}  {row['P']:>10} {row['R']:>10} {row['mAP50']:>10} {row['mAP5095']:>12}")

# ── 消融实验 ──────────────────────────────────────────────
print('\n========== 消融实验结果 ==========')
abl_dir = ROOT/'runs'/'ablation'
if not abl_dir.exists():
    print('  (runs/ablation/ 还不存在，实验未完成)')
else:
    print(f"{'变体':<30} {'P':>7} {'R':>7} {'mAP50':>8} {'mAP50:95':>10}")
    print('-'*65)
    label_map = {
        'ablation_full':         'BATNet（完整）',
        'ablation_no_cam':       '-CAM',
        'ablation_no_bifpn':     '-BiFPN',
        'ablation_no_bifpn_cam': '-BiFPN -CAM（基线）',
    }
    for d in sorted(abl_dir.glob('*/results.csv')):
        name = d.parent.name.rsplit('_seed',1)[0]
        m = best(d)
        if not m: continue
        lbl = label_map.get(name, name)
        print(f"  {lbl:<28} {m['P']:>7.4f} {m['R']:>7.4f} {m['mAP50']:>8.4f} {m['mAP5095']:>10.4f}")
