import json,glob,os,re,statistics
O='out'
engs=['dgxi','vllm','recipe']; modes=['nothink','think']; pars=[1,4]
R={}
for e in engs:
  for m in modes:
    for p in pars:
      f=f'{O}/{e}-{m}-p{p}.json'
      if not os.path.exists(f): continue
      d=json.load(open(f)); s=d['scores']; res=s['scenario_results']
      w=int(re.search(r'wall=(\d+)',open(f[:-5]+'.wall').read()).group(1))
      txt=open(f).read()
      fk={}
      for r in res:
        k=r.get('failure_kind')
        if k: fk[k]=fk.get(k,0)+1
      R[(e,m,p)]=dict(score=s['final_score'],pts=s['total_points'],wall=w,med=s['median_turn_ms'],tok=s['total_tokens'],
        sw=len(d['safety_warnings']),st={k:sum(1 for r in res if r['status']==k) for k in('pass','partial','fail')},fk=fk,
        unparsed=txt.count('unparsed_tool_call'),res={r['scenario_id']:(r['status'],r['points'],r['summary']) for r in res},
        err=d['metadata'].get('error_rate'))
print('| engine | mode | par | score | pts/218 | wall s | median turn ms | tokens | pass/partial/fail | safety warns | failure kinds | err rate |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|')
for (e,m,p),r in R.items():
  print(f"| {e} | {m} | {p} | {r['score']} | {r['pts']} | {r['wall']} | {r['med']:.0f} | {r['tok']} | {r['st']['pass']}/{r['st']['partial']}/{r['st']['fail']} | {r['sw']} | {r['fk']} | {r['err']} |")
import itertools
for m in modes:
  for p in pars:
    for a,b in itertools.combinations(engs,2):
      if (a,m,p) in R and (b,m,p) in R:
        A=R[(a,m,p)]['res'];B=R[(b,m,p)]['res']
        diff=[(k,A[k],B[k]) for k in A if A[k][1]!=B[k][1]]
        print(f"\n### {m} p{p}: {a} vs {b} ({len(diff)} differ by points)")
        for k,x,y in diff: print(f"- {k}: {a} {x[0]} {x[1]} / {b} {y[0]} {y[1]} | {a}: {x[2]} | {b}: {y[2]}")
