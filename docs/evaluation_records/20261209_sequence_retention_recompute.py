# Received-data analysis; read-only source files; generated outputs go to /tmp.
import json,csv,statistics
from pathlib import Path
ROOT=Path('/Users/at/Downloads/sequence_retention_review_20261209')
OUT={}

def metrics(c):
 gt=[sum(x) for x in c];pred=[sum(c[i][j] for i in range(11)) for j in range(11)]
 union=[gt[i]+pred[i]-c[i][i] for i in range(11)]
 iou=[c[i][i]/union[i] if union[i] else None for i in range(11)]
 car=8; road=5
 return dict(mIoU=sum(x for x in iou if x is not None)/sum(x is not None for x in iou),car_IoU=iou[car],car_recall=c[car][car]/gt[car] if gt[car] else None,car_to_road_fraction=c[car][road]/gt[car] if gt[car] else None,car_gt=gt[car],evaluated_pixels=sum(gt))

def merged(bins,keys):
 return {key:metrics([[sum(b['metrics'][key]['confusion'][i][j] for b in bins) for j in range(11)] for i in range(11)]) for key in keys}

for path in sorted(ROOT.glob('runs/*/render-*/metrics.json')):
 d=json.loads(path.read_text());name=d['episode_id'];keys=list(d['groups']['q1']['metrics']); result={"path":str(path),"groups":{},"time_ranges":{},"prediction_disagreement":{}}
 print('\nSCENE',name, 'duration', (d['q1_end_us']-d['q1_start_us'])/1e6)
 print('columns: mIoU carIoU recall car2road, percent')
 for group,g in d['groups'].items():
  result['groups'][group]={"frames":g['frames'],"evaluated_frames":g['evaluated_frames'],"metrics":{key:metrics(g['metrics'][key]['confusion']) for key in keys}}
  print('GROUP',group,g['frames'], 'gt',g['evaluated_frames'])
  for key in keys:
   m=result['groups'][group]['metrics'][key]
   print(key.replace('E1_b12_skip_seq',''),*[round(m[k]*100,4) for k in ('mIoU','car_IoU','car_recall','car_to_road_fraction')])
  # numerical self-check saved metrics
  for key in keys:
   for k,v in result['groups'][group]['metrics'][key].items():
    if k in ('car_gt','evaluated_pixels'):continue
    assert abs(v-g['metrics'][key][k])<1e-12, (key,k)
 for lo,hi in ((0,1),(1,5),(5,10),(10,20),(20,100),(0,5),(20,30),(30,40),(40,100)):
  bins=[b for b in d['elapsed_bins'] if b['start_s']>=lo and b['start_s']<hi]
  if not bins:continue
  label=f'{lo}-{min(hi,(d["q1_end_us"]-d["q1_start_us"])/1e6):g}'
  result['time_ranges'][label]={"frames":sum(b['frames'] for b in bins),"metrics":merged(bins,keys)}
  print('TIME',label,result['time_ranges'][label]['frames'])
  for key,m in result['time_ranges'][label]['metrics'].items():
   print(key.replace('E1_b12_skip_seq',''),*[round(m[k]*100,4) for k in ('mIoU','car_IoU','car_recall','car_to_road_fraction')])
 with path.with_name('frames.csv').open() as f:rows=list(csv.DictReader(f))
 qrows=[r for r in rows if 0<float(r['elapsed_since_onset_s'])<=(d['q1_end_us']-d['q1_start_us'])/1e6+1e-8]
 print('DISAGREEMENT')
 for seq in ('16','32'):
  field=f'E1_b12_skip_seq{seq}_keep_reset_disagreement_all_pixels'
  vals=[float(r[field]) for r in qrows]
  times=[float(r['elapsed_since_onset_s']) for r in qrows]
  dis={'max_fraction':max(vals),'max_at_s':times[vals.index(max(vals))],'last_nonzero_s':max((t for t,v in zip(times,vals) if v>0),default=None),'fraction_at_1s':vals[min(range(len(times)),key=lambda i:abs(times[i]-1))],'fraction_at_5s':vals[min(range(len(times)),key=lambda i:abs(times[i]-5))],'tail_stays_below':{}}
  for threshold in (.01,.001,.0001,.00001):
   bad=[i for i,v in enumerate(vals) if v>threshold]
   nextindex=(bad[-1]+1) if bad else 0
   dis['tail_stays_below'][str(threshold)]=times[nextindex] if nextindex<len(times) else None
  result['prediction_disagreement'][seq]=dis
  print(seq,dis)
 # activity stats
 result['activity']={group: {'median_event_rate_hz':statistics.median(float(r['event_rate_hz']) for r in rows if (group=='all' or (group=='q1' and 0<float(r['elapsed_since_onset_s'])<=(d['q1_end_us']-d['q1_start_us'])/1e6+1e-8) or (group=='prefix' and float(r['elapsed_since_onset_s'])<=0) or (group=='recovery' and float(r['elapsed_since_onset_s'])>(d['q1_end_us']-d['q1_start_us'])/1e6+1e-8))),'min_event_count':min(int(r['event_count']) for r in rows if group=='all' or (group=='q1' and 0<float(r['elapsed_since_onset_s'])<=(d['q1_end_us']-d['q1_start_us'])/1e6+1e-8))} for group in ('all','q1')}
 OUT[name]=result
Path('/tmp/retention_numbers_20261209.json').write_text(json.dumps(OUT,indent=2))
