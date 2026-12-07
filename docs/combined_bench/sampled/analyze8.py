import json,math,statistics as st,random,glob,os
R=os.path.dirname(os.path.abspath(__file__))
def load(L):
    d=json.load(open(f'{R}/r8_{L}/realistic.json'));return d['trajectories']
def per(L):
    tr=load(L)
    return dict(w=[t['weighted_decode_tok_s'] for t in tr],tok=[t['total_completion_tokens'] for t in tr],
      t1=[t['turn1']['decode_tok_s'] for t in tr],t2=[t['turn2']['decode_tok_s'] for t in tr],
      t1n=[t['turn1']['completion_tokens'] for t in tr],t2n=[t['turn2']['completion_tokens'] for t in tr])
cfg={'A':[l for l in('A4','A5') if os.path.isdir(f'{R}/r8_{l}')],'C':[l for l in('C4','C5') if os.path.isdir(f'{R}/r8_{l}')]}
print(cfg)
def tw(p): return sum(p['tok'])/sum(n/w for n,w in zip(p['tok'],p['w']))
def tw12(p,k): return sum(p[k+'n'])/sum(n/w for n,w in zip(p[k+'n'],p[k]))
for c,ls in cfg.items():
    for l in ls:
        p=per(l);print(l,'n=',len(p['w']),'mean w %.1f median %.1f token-weighted %.1f total tok %d turn1 mean %.1f (tok-w %.1f, mean toks %.0f) turn2 mean %.1f (tok-w %.1f, mean toks %.0f)'%(st.mean(p['w']),st.median(p['w']),tw(p),sum(p['tok']),st.mean(p['t1']),tw12(p,'t1'),st.mean(p['t1n']),st.mean(p['t2']),tw12(p,'t2'),st.mean(p['t2n'])))
# trajectory-level (unpaired) comparison pooled over windows; one window per config used for independent samples (first of each), second window = timing replicate
random.seed(1)
def boot(a,b,f,n=5000):
    ds=[]
    for _ in range(n):
        ia=[random.randrange(len(a['w'])) for _ in a['w']];ib=[random.randrange(len(b['w'])) for _ in b['w']]
        ds.append(f({k:[v[i] for i in ia] for k,v in a.items()})-f({k:[v[i] for i in ib] for k,v in b.items()}))
    return sorted(ds)
A=per(cfg['A'][0]);C=per(cfg['C'][0])
for name,f in(('mean per-trajectory tok/s',lambda p:st.mean(p['w'])),('median per-trajectory tok/s',lambda p:st.median(p['w'])),('token-weighted tok/s',tw),('turn1 mean tok/s',lambda p:st.mean(p['t1'])),('turn2 mean tok/s',lambda p:st.mean(p['t2']))):
    # C - A
    ds=boot(C,A,f);print('%-30s A=%.1f C=%.1f diff=%+.1f  bootstrap 95%% CI [%+.1f, %+.1f]'%(name,f(A),f(C),f(C)-f(A),ds[int(.025*len(ds))],ds[int(.975*len(ds))]))
