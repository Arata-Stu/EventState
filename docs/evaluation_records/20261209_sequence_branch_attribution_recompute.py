import csv,json,math
from pathlib import Path
ROOT=Path('/Users/at/Downloads/sequence_branch_attribution_20261209')
TERMS=('z','memory','bias','total_fp32','rounding','amp','actual')
REGIONS=('all_valid','gt_car','roi_valid','roi_car')
OUT={}
def merged(groups):
 out={'frames':sum(g['frames'] for g in groups),'regions':{}}
 for region in REGIONS:
  keys=list(groups[0]['regions'][region]['series'])
  target=out['regions'][region]={'series':{}}
  for key in keys:
   rows=[g['regions'][region]['series'][key] for g in groups]
   support=sum(r['support'] for r in rows)
   sums={t:sum(r['sums'][t] for r in rows) for t in TERMS}
   gt=sum(r['car_gt'] for r in rows);tp=sum(r['car_tp'] for r in rows);road=sum(r['car_to_road'] for r in rows)
   target['series'][key]=dict(support=support,sums=sums,means={t:sums[t]/support if support else None for t in TERMS},car_gt=gt,car_tp=tp,car_to_road=road,car_recall=tp/gt if gt else None,car_to_road_fraction=road/gt if gt else None)
 return out
for p in sorted(ROOT.glob('runs/*/render-*/metrics.json')):
 d=json.loads(p.read_text());out={'path':str(p),'groups':d['groups'],'intervals':{},'validation':d['numerical_validation']}
 for name,g in d['groups'].items():
  for region in REGIONS:
   for key,r in g['regions'][region]['series'].items():
    for t in TERMS:
     expect=r['sums'][t]/r['support'] if r['support'] else None
     assert expect==r['means'][t],(name,region,key,t)
    if r['support']:
     m=r['means'];assert abs(m['z']+m['memory']+m['bias']-m['total_fp32'])<1e-4
     assert abs(m['total_fp32']+m['rounding']+m['amp']-m['actual'])<1e-4
 for lo,hi in ((0,1),(1,5),(5,10),(10,20),(20,30),(30,40),(40,100),(0,5),(5,40)):
  bins=[b for b in d['elapsed_bins'] if lo<=b['start_s']<hi]
  if bins:out['intervals'][f'{lo}-{bins[-1]["end_s"]:g}']=merged(bins)
 rows=list(csv.DictReader(p.with_name('frames.csv').open()))
 out['csv_count']=len(rows);assert len(rows)==d['processed_frames']
 onset=next(float(r['source_timestamp_us'])-float(r['elapsed_since_onset_s'])*1e6 for r in rows)
 last_q_end=max(b['end_s'] for b in d['elapsed_bins'])
 qrows=[r for r in rows if 0<float(r['elapsed_since_onset_s'])<=last_q_end+1e-9]
 out['memory_keep_reset_diff']={}
 for seq in ('16','32'):
  condition=f'E1_b12_skip_seq{seq}';result={}
  for region in REGIONS:
   kk=f'{condition}_keep_{region}_memory_mean';rr=f'{condition}_onset_reset_{region}_memory_mean'
   diffs=[(float(r['elapsed_since_onset_s']),float(r[kk])-float(r[rr])) for r in qrows if r[kk] and r[rr]]
   if not diffs:result[region]=None;continue
   vals=[abs(v) for t,v in diffs]
   item={'max_abs':max(vals),'max_at_s':diffs[vals.index(max(vals))][0], 'last_nonzero_s':max((t for t,v in diffs if v!=0),default=None),'tail_always_below':{}}
   for threshold in (1.,.1,.01,.001,.0001,1e-5,1e-6):
    bad=[i for i,(t,v) in enumerate(diffs) if abs(v)>threshold];index=bad[-1]+1 if bad else 0
    item['tail_always_below'][str(threshold)]=diffs[index][0] if index<len(diffs) else None
   result[region]=item
  out['memory_keep_reset_diff'][seq]=result
 OUT[d['episode_id']]=out
print('Wrote',len(OUT),'scenes')
Path('/tmp/branch_results_numbers_20261209.json').write_text(json.dumps(OUT,ensure_ascii=False,indent=2)+'\n')
for name,o in OUT.items():
 print('\nSCENE',name)
 for region in ('gt_car','roi_car'):
  print('REGION',region)
  for group,g in [('prefix',o['groups']['prefix']),*o['intervals'].items(),('q1',o['groups']['q1']),('recovery',o['groups']['recovery'])]:
   if group=='0-5' or group=='5-40':continue
   for seq in ('16','32'):
    key=f'E1_b12_skip_seq{seq}_keep';r=g['regions'][region]['series'][key];m=r['means']
    if not r['support']:continue
    print(group,seq,'N',r['support'],' '.join(f'{t}:{m[t]:+.6f}' for t in TERMS),'recall',f'{100*r["car_recall"]:.3f}','road',f'{100*r["car_to_road_fraction"]:.3f}')
 print('KEEP-RESET MEMORY',json.dumps(o['memory_keep_reset_diff'],ensure_ascii=False))
# Extra interpreted contrasts are diagnostic arithmetic, not causal percentages.
for episode,out in OUT.items():
 out['derived']={}
 for region in REGIONS:
  out['derived'][region]={}
  for group,g in [('prefix',out['groups']['prefix']),('q1',out['groups']['q1']),('recovery',out['groups']['recovery']),*out['intervals'].items()]:
   rr=g['regions'][region]['series'];res={}
   for s in ('16','32'):
    c=f'E1_b12_skip_seq{s}';a=rr[c+'_keep'];b=rr[c+'_onset_reset'];m=a['means']
    res[s]=dict(memory_plus_bias=m['memory']+m['bias'] if a['support'] else None,
       keep_minus_reset_memory=m['memory']-b['means']['memory'] if a['support'] else None,
       keep_minus_reset_actual=m['actual']-b['means']['actual'] if a['support'] else None)
   out['derived'][region][group]=res
Path('/tmp/branch_results_numbers_20261209.json').write_text(json.dumps(OUT,ensure_ascii=False,indent=2)+'\n')
