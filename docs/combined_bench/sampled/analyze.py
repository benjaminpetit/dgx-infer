import json,re,sys,math,statistics as st,datetime as dt
from collections import defaultdict
R='/Users/user/src/dgx-infer/docs/combined_bench/sampled'
reps=[1,2,3]
T975={1:12.706,2:4.303}
def load(L):
    return {k:json.load(open(f'{R}/{L}/{k}.json')) for k in('realistic','matrix','quick')}
D={f'{c}{i}':load(f'{c}{i}') for c in 'AC' for i in reps}
M={}  # metric -> {A:[..],C:[..]}
def put(name,c,v): M.setdefault(name,{'A':[],'C':[]})[c].append(v)
for c in 'AC':
    for i in reps:
        d=D[f'{c}{i}']; r=d['realistic']; tr=r['trajectories']
        put('agent trajectories: median weighted tok/s',c,r['summary']['median_tok_s'])
        put('agent trajectories: mean weighted tok/s',c,r['summary']['mean_tok_s'])
        put('agent turn1 mean tok/s',c,st.mean(t['turn1']['decode_tok_s'] for t in tr))
        put('agent turn2 mean tok/s',c,st.mean(t['turn2']['decode_tok_s'] for t in tr))
        put('agent turn2 median tok/s (summary)',c,r['summary']['turn2_median_tok_s'])
        put('agent token-weighted tok/s (sum tok / sum time)',c,sum(t['total_completion_tokens'] for t in tr)/sum(t['total_completion_tokens']/t['weighted_decode_tok_s'] for t in tr))
        put('agent tools ok (of 8)',c,int(r['summary']['tool_call_rate'].split('/')[0]))
        m=d['matrix']
        for k,n in(('ctx_1k','matrix sampled 4K'),('ctx_14k','matrix sampled 32K'),('ctx_44k','matrix sampled 100K')):
            put(n+' decode tok/s',c,m['context'][k]['decode_tok_s'])
        put('matrix c4 aggregate tok/s',c,m['concurrency']['conc_4']['median_agg_tok_s'])
        q=d['quick']['cells']
        for k,n in(('prose_t1','quick sampled prose'),('code_t1','quick sampled code'),('image_t1','quick sampled image'),('prose_t0','quick t0 prose'),('code_t0','quick t0 code'),('image_t0','quick t0 image')):
            put(n+' mean tok/s',c,q[k]['mean_tok_s'])
def tcdf_p(t,df):
    # two-sided p via numeric integration of student t pdf
    f=lambda x:math.gamma((df+1)/2)/(math.sqrt(df*math.pi)*math.gamma(df/2))*(1+x*x/df)**(-(df+1)/2)
    n=20000;a=0;b=abs(t);h=(b-a)/n
    s=f(a)+f(b)+sum((4 if k%2 else 2)*f(a+k*h) for k in range(1,n))
    return 1-2*(s*h/3)

def stats(a,b):
    d=[y-x for x,y in zip(a,b)]
    n=len(d);m=st.mean(d);sd=st.stdev(d);se=sd/math.sqrt(n);t=m/se if se>0 else float('inf')
    h=T975[n-1]*se
    return m,sd,m-h,m+h,t,tcdf_p(t,n-1) if se>0 else 0
# ---- server log
LOC=dt.timedelta(hours=1)
def steps(L):
    ev={}
    for line in open(f'{R}/chain_s.log'):
        m=re.match(r'(\S+) === (\w+)$',line.strip())
        if m: ev.setdefault('_',[]).append((m.group(1),m.group(2)))
    return ev
def parse_log(L):
    rows=[]
    for line in open(f'{R}/{L}/server.log'):
        if 'dgxi: chat' not in line: continue
        ts=dt.datetime.strptime(line[:19],'%Y-%m-%d %H:%M:%S')
        g=lambda p:re.search(p,line)
        P=int(g(r'P=(\d+)').group(1)); c=int(g(r'completion=(\d+)').group(1))
        dec=float(g(r'decode=([\d.]+) tok').group(1)); tpc=float(g(r'tok/cycle=([\d.]+)').group(1))
        dr=g(r'drafter=(\S+)'); acc=g(r'acc_pos=(\S+)')
        rows.append(dict(ts=ts,P=P,c=c,dec=dec,tpc=tpc,dr=dr.group(1) if dr else 'none',acc=[float(x) for x in acc.group(1).split('/')] if acc else [],cached=g(r'cached=(\d+)').group(1)))
    return rows
def phases(L):
    evs=[];on=False
    for line in open(f'{R}/chain_s.log'):
        l=line.strip()
        if l.startswith('=== '): on=l.split()[1]==L[0:1] or False; on=(l.split()[1]==L)
        m=re.match(r'(\S+) === (\w+)$',l)
        if on and m and m.group(2) in('realistic','matrix','quick'):
            evs.append((dt.datetime.fromisoformat(m.group(1)).replace(tzinfo=None)-LOC,m.group(2)))
    return evs
def classify(L):
    rows=parse_log(L)
    out=defaultdict(list);ph=0
    for r in rows:
        if r['c']<=2 and r['P']<30: ph+=1; continue
        if ph==1: out['agent'].append(r)
        elif ph==2: out['c4' if r['P']<1000 else 'ctx'].append(r)
        elif ph==3: out['quick'].append(r)
    return out
def summ(rs):
    if not rs: return None
    n=len(rs);toks=sum(r['c'] for r in rs)
    tpc=sum(r['c'] for r in rs)/sum(r['c']/r['tpc'] for r in rs)  # token-weighted tok/cycle
    cyc=st.mean(1000*r['tpc']/r['dec'] for r in rs)
    pos=[st.mean(r['acc'][k] for r in rs if len(r['acc'])>k) for k in range(3) if any(len(r['acc'])>k for r in rs)]
    dd=defaultdict(int)
    for r in rs: dd[r['dr']]+=1
    return dict(n=n,toks=toks,tpc=tpc,cyc=cyc,dec=toks/sum(r['c']/r['dec'] for r in rs),pos=pos,drafters=dict(dd))
if __name__=='__main__':
    pass
