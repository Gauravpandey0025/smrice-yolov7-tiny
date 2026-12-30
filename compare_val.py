"""Compare predicted vs actual labels on every val image.
Usage: python compare_val.py <gt_labels_dir> <pred_labels_dir> <images_dir> <out_dir>
Outputs: per_image.csv, errors.csv, and comparison images for images with errors
(green = actual box, solid colour = correct prediction, red = false alarm, yellow = missed)."""
import os, sys, csv, warnings, numpy as np, cv2
warnings.filterwarnings('ignore')
names = ['OT', 'MFM', 'IFM', 'AO', 'OFG', 'OFM']; nc = len(names)
gt_dir, pr_dir, img_dir, out = sys.argv[1:5]
os.makedirs(f'{out}/error_images', exist_ok=True)

def load(p, n):
    if not os.path.exists(p): return np.zeros((0, n))
    a = np.loadtxt(p, ndmin=2); return a if a.size else np.zeros((0, n))
def xyxy(b): return np.stack([b[:,0]-b[:,2]/2, b[:,1]-b[:,3]/2, b[:,0]+b[:,2]/2, b[:,1]+b[:,3]/2], 1)
def iou(a, b):
    lt = np.maximum(a[:,None,:2], b[None,:,:2]); rb = np.minimum(a[:,None,2:], b[None,:,2:])
    inter = np.clip(rb-lt, 0, None).prod(2); ar = lambda x: (x[:,2]-x[:,0])*(x[:,3]-x[:,1])
    return inter / (ar(a)[:,None] + ar(b)[None] - inter)

rows, errs = [], []
for f in sorted(os.listdir(img_dir)):
    k = os.path.splitext(f)[0]
    g = load(f'{gt_dir}/{k}.txt', 5); p = load(f'{pr_dir}/{k}.txt', 6)
    gm = -np.ones(len(g), int); pm = -np.ones(len(p), int)
    if len(g) and len(p):
        M = iou(xyxy(g[:,1:5]), xyxy(p[:,1:5]))
        for v, i, j in sorted(((M[i,j], i, j) for i in range(len(g)) for j in range(len(p)) if M[i,j] >= 0.5), reverse=True):
            if gm[i] < 0 and pm[j] < 0: gm[i], pm[j] = j, i
    ev = []  # (kind, true_cls, pred_cls, conf, box)
    for i in range(len(g)):
        if gm[i] < 0: ev.append(('MISSED', names[int(g[i,0])], '', '', g[i,1:5]))
        elif int(p[gm[i],0]) != int(g[i,0]): ev.append(('WRONG_CLASS', names[int(g[i,0])], names[int(p[gm[i],0])], f'{p[gm[i],5]:.2f}', g[i,1:5]))
    for j in range(len(p)):
        if pm[j] < 0: ev.append(('FALSE_ALARM', '', names[int(p[j,0])], f'{p[j,5]:.2f}', p[j,1:5]))
    tp = sum(1 for i in range(len(g)) if gm[i] >= 0 and int(p[gm[i],0]) == int(g[i,0]))
    gc = np.bincount(g[:,0].astype(int), minlength=nc); pc = np.bincount(p[:,0].astype(int), minlength=nc)
    row = {'image': f, 'actual_total': len(g), 'pred_total': len(p), 'correct': tp,
           'missed': sum(e[0]=='MISSED' for e in ev), 'false_alarm': sum(e[0]=='FALSE_ALARM' for e in ev),
           'wrong_class': sum(e[0]=='WRONG_CLASS' for e in ev), 'counts_match': 'YES' if (gc==pc).all() else 'NO',
           'all_boxes_correct': 'YES' if not ev else 'NO'}
    for c in range(nc): row[f'{names[c]}_actual'] = int(gc[c]); row[f'{names[c]}_pred'] = int(pc[c])
    rows.append(row)
    for e in ev: errs.append({'image': f, 'error': e[0], 'actual_class': e[1], 'predicted_class': e[2], 'confidence': e[3],
                              'x_center': f'{e[4][0]:.4f}', 'y_center': f'{e[4][1]:.4f}', 'width': f'{e[4][2]:.4f}', 'height': f'{e[4][3]:.4f}'})
    if ev:  # draw comparison image
        im = cv2.imread(f'{img_dir}/{f}'); H, W = im.shape[:2]
        px = lambda b: tuple(int(v) for v in (xyxy(b[None])[0] * [W, H, W, H]))
        for i in range(len(g)):
            x1, y1, x2, y2 = px(g[i,1:5]); cv2.rectangle(im, (x1-4, y1-4), (x2+4, y2+4), (0,255,0), 2)
        for kind, tc, pcn, cf, b in ev:
            x1, y1, x2, y2 = px(b); col = {'MISSED': (0,255,255), 'FALSE_ALARM': (0,0,255), 'WRONG_CLASS': (255,0,255)}[kind]
            cv2.rectangle(im, (x1-10, y1-10), (x2+10, y2+10), col, 3)
            txt = {'MISSED': f'MISSED {tc}', 'FALSE_ALARM': f'FALSE {pcn} {cf}', 'WRONG_CLASS': f'{tc} -> {pcn} {cf}'}[kind]
            cv2.putText(im, txt, (x1-10, max(y1-16, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
        cv2.putText(im, 'green=actual  yellow=MISSED  red=FALSE ALARM  magenta=WRONG CLASS', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        cv2.imwrite(f'{out}/error_images/{k}.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 85])

with open(f'{out}/per_image.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
with open(f'{out}/errors.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=['image','error','actual_class','predicted_class','confidence','x_center','y_center','width','height']); w.writeheader(); w.writerows(errs)

N = len(rows); perfect = sum(r['all_boxes_correct']=='YES' for r in rows); cm_ = sum(r['counts_match']=='YES' for r in rows)
print(f'Images: {N} | all boxes correct: {perfect} ({perfect/N:.1%}) | class counts match: {cm_} ({cm_/N:.1%}) | with errors: {N-perfect}')
print(f'Objects: actual {sum(r["actual_total"] for r in rows)} | predicted {sum(r["pred_total"] for r in rows)} | correct {sum(r["correct"] for r in rows)}'
      f' | missed {sum(r["missed"] for r in rows)} | false alarms {sum(r["false_alarm"] for r in rows)} | wrong class {sum(r["wrong_class"] for r in rows)}')
ne = np.bincount([r['missed']+r['false_alarm']+r['wrong_class'] for r in rows])
print('Errors per image: ' + ', '.join(f'{i} err: {n} imgs' for i, n in enumerate(ne) if n))
print('\nActual vs predicted totals per class:')
for c in names:
    a = sum(r[f'{c}_actual'] for r in rows); b = sum(r[f'{c}_pred'] for r in rows); print(f'  {c:4} actual {a:4d}  predicted {b:4d}  diff {b-a:+d}')
from collections import Counter
print('\nError types:'); [print(f'  {k}: {v}') for k, v in Counter((e['error'], e['actual_class'] or e['predicted_class'] if e['error']!='WRONG_CLASS' else e['actual_class']+'->'+e['predicted_class']) for e in errs).most_common(12)]
print('\nWorst images:'); [print(f"  {r['image']}: missed {r['missed']}, false {r['false_alarm']}, wrong {r['wrong_class']}") for r in sorted(rows, key=lambda r: -(r['missed']+r['false_alarm']+r['wrong_class']))[:5]]
