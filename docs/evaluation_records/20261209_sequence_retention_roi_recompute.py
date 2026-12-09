# Received-data analysis; read-only source files; generated outputs go to /tmp.
import csv,json,subprocess,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
root=Path('/Users/at/Downloads/sequence_retention_review_20261209/runs/m3ed_semantic_ucity_small_loop_sequence_retention/render-53ab4f2acba442ae807a5fbaefe5af81')
h5=root/'predictions.h5'; outdir=Path('/tmp/retention_roi_20261209_raw');outdir.mkdir(exist_ok=True)
keys={f'E1_b12_skip_seq{seq}_{mode}':f'/predictions/E1_b12_skip_seq{seq}/{mode}' for seq in (16,32) for mode in ('z','h_keep','h_onset_reset')}; keys={'target':'/target',**keys}
def extract(item):
 name,path=item;output=outdir/f'{name}.bin'
 args=['/opt/homebrew/bin/h5dump','-b','LE','-o',str(output),'-d',path,'-s','0,245,330','-c','1516,60,60',str(h5)]
 done=subprocess.run(args,check=True,capture_output=True,text=True)
 assert output.stat().st_size==1516*3600,(output,output.stat().st_size)
 return name,output
with ThreadPoolExecutor(max_workers=3) as pool:paths=dict(pool.map(extract,keys.items()))
with (root/'frames.csv').open() as f: rows=list(csv.DictReader(f))
assert len(rows)==1516
intervals={'all':lambda t:True,'prefix':lambda t:t<=0,'q1':lambda t:0<t<=50.64,'recovery':lambda t:t>50.64}
for lo,hi in ((0,1),(1,5),(5,10),(10,20),(20,30),(30,40),(40,50.64)):
 intervals[f'{lo:g}-{hi:g}']=lambda t,lo=lo,hi=hi:lo<t<=hi
size=3600;target=paths['target'].read_bytes();pred={k:p.read_bytes() for k,p in paths.items() if k!='target'}
output={'episode_id':root.parent.name,'source':str(h5),'roi':{'x0':330,'y0':245,'x1':390,'y1':305,'coordinates':'half-open image-fixed original 640x352 pixels; no object tracking'},'classes':{'car':8,'road':5,'ignore':255},'aggregation':'sum per-pixel confusion counts then compute ratios, never mean frame IoU','interpretation':'Fixed image area, not automatic same-object tracking. At late time car may move/exit; check GT support and RGB. Labels are InternImage pseudo labels, not human instance GT.','groups':{}}
for group,include in intervals.items():
 frames=[i for i,r in enumerate(rows) if include(float(r['elapsed_since_onset_s']))]
 sums={k:[[0]*11 for _ in range(11)] for k in pred}
 invalid=0; car_support_frames=0
 for i in frames:
  a=i*size;b=a+size; gt=target[a:b]
  car_support_frames+=8 in gt
  valid=[(j,v) for j,v in enumerate(gt) if v!=255]
  invalid+=size-len(valid)
  for key,values in pred.items():
   block=values[a:b];c=sums[key]
   for j,v in valid:c[v][block[j]]+=1
 metrics={}
 for key,c in sums.items():
  gt=sum(c[8]); predicted=sum(row[8] for row in c);tp=c[8][8];carroad=c[8][5];union=gt+predicted-tp
  metrics[key]={'car_gt_pixels':gt,'car_predicted_pixels':predicted,'car_tp_pixels':tp,'car_to_road_pixels':carroad,'car_union_pixels':union,'car_recall':tp/gt if gt else None,'car_to_road_fraction':carroad/gt if gt else None,'car_IoU':tp/union if union else None,'confusion':c}
 output['groups'][group]={'frames':len(frames),'car_gt_present_frames':car_support_frames,'valid_pixels':len(frames)*size-invalid,'ignore_pixels':invalid,'metrics':metrics}
 print('\nGROUP',group,'frames',len(frames),'car GT/ROI %',round(100*next(iter(metrics.values()))['car_gt_pixels']/(len(frames)*size),3),'carGTframes',car_support_frames)
 for key,m in metrics.items():
  print(key.replace('E1_b12_skip_seq',''),*[None if m[k] is None else round(100*m[k],4) for k in ('car_IoU','car_recall','car_to_road_fraction')])
output['roi']['selection']='posthoc fixed ROI selected after qualitative inspection of error location; not an independently pre-registered region'
output['keep_onset_reset_exact_roi_agreement']={}
for seq in (16,32):
 a=pred[f'E1_b12_skip_seq{seq}_h_keep'];b=pred[f'E1_b12_skip_seq{seq}_h_onset_reset']
 per=[(float(r['elapsed_since_onset_s']),sum(x!=y for x,y in zip(a[i*size:(i+1)*size],b[i*size:(i+1)*size]))) for i,r in enumerate(rows)]
 changes=[(t,n) for t,n in per if t>0 and n]
 output['keep_onset_reset_exact_roi_agreement'][str(seq)]={'last_differing_elapsed_s':changes[-1][0] if changes else None,'roi_different_pixels_after_1s':sum(n for t,n in per if t>1),'roi_pixels_per_frame':size,'scope':'exact per-frame per-pixel class-mask comparison within fixed ROI, not equality of internal hidden/cell states'}
selected=[i for i,r in enumerate(rows) if 5<float(r['elapsed_since_onset_s'])<=40]
noncar=sum(x!=8 for i in selected for x in target[i*size:(i+1)*size]);assert noncar==0
output['gt_car_full_support_5_to_40s']={'interval':'(5,40] seconds','frames':len(selected),'pixels':len(selected)*size,'noncar_pixels':noncar,'check':'all selected native frames and all 3600 pixels per frame checked'}
output['extraction_verification']={'script':'/tmp/analyze_retention_roi_20261209.py','raw_dir':str(outdir),'dtype':'uint8','shape':[1516,60,60],'expected_bytes_per_dataset':1516*size,'all_seven_datasets_byte_counts_verified':all(p.stat().st_size==1516*size for p in paths.values()),'original_hdf5_dimensions_verified_header':[1516,352,640]}
Path('/tmp/retention_roi_20261209.json').write_text(json.dumps(output,indent=2))
print('\nSAVED /tmp/retention_roi_20261209.json')
