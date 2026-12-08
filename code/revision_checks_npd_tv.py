import glob, os, re, itertools, json
import numpy as np
from scipy.stats import binomtest, kendalltau
def load(ds):
    P={}
    for f in glob.glob(f'{ds}*/results/*_test_preds.npz'):
        m=re.match(r'(.+)_(off|grp)_seed(\d+)_test_preds\.npz',os.path.basename(f))
        d=np.load(f,allow_pickle=True); ids=np.asarray(d['paths']).astype(str); o=np.argsort(ids)
        P[(m[1],m[2],int(m[3]))]=(ids[o],d['y'][o],d['prob'].argmax(1)[o],list(d['classes']))
    return P
def holm(ps):
    o=np.argsort(ps); k=len(ps); adj=[0]*k; run=0
    for r,i in enumerate(o): run=max(run,min(1,(k-r)*ps[i])); adj[i]=run
    return adj
def mcn(P,split,exclude=()):
    rows=[]
    for s in (42,43,44):
        ms=sorted({k[0] for k in P})
        for a,b in itertools.combinations(ms,2):
            if (a,split,s) in exclude or (b,split,s) in exclude: continue
            ia,ya,pa,_=P[(a,split,s)]; ib,yb,pb,_=P[(b,split,s)]; assert (ia==ib).all()
            ra,rb=pa==ya,pb==yb; n01,n10=int((ra&~rb).sum()),int((~ra&rb).sum())
            rows.append((s,a,b,n01,n10,binomtest(n01,n01+n10,.5).pvalue if n01+n10 else 1.0))
    adj=holm([r[5] for r in rows])
    return rows,adj
out={}
for ds,name in (('N','NPD'),('V','TV')):
    P=load(ds); ms=sorted({k[0] for k in P})
    acc=lambda k:(P[k][2]==P[k][1]).mean()*100
    print(f'\n===== {name}')
    for m in ms:
        L=[acc((m,'off',s)) for s in (42,43,44)]; C=[acc((m,'grp',s)) for s in (42,43,44)]
        E=[int((P[(m,sp,s)][2]!=P[(m,sp,s)][1]).sum()) for sp in ('off','grp') for s in (42,43,44)]
        print(f'{m:11s} leaky {np.round(L,2)} clean {np.round(C,2)} errors off/grp {E[:3]} {E[3:]} n={len(P[(m,"grp",42)][1])}')
    for split in ('off','grp'):
        for excl,lab in (((),'all'),((('convnext','off',43),),'excl convnext off s43')):
            if split=='grp' and excl: continue
            rows,adj=mcn(P,split,excl)
            print(f'{split} [{lab}]: uncorrected p<.05: {sum(r[5]<.05 for r in rows)}/{len(rows)}; Holm: {sum(a<.05 for a in adj)}/{len(rows)}')
            for r,a in zip(rows,adj):
                if r[5]<.05: print('   ',r[0],r[1],'vs',r[2],'n01',r[3],'n10',r[4],'p',f'{r[5]:.3g}','holm',f'{a:.3g}')
    # tau on seed means
    for excl in (False,True):
        L=[np.mean([acc((m,'off',s)) for s in (42,43,44) if not (excl and m=='convnext' and s==43)]) for m in ms]
        C=[np.mean([acc((m,'grp',s)) for s in (42,43,44)]) for m in ms]
        t=kendalltau(L,C); print(f'tau (seed means{", excl bad run" if excl else ""}): {t.statistic:.2f} p={t.pvalue:.2f}', dict(zip(ms,np.round(L,2))), dict(zip(ms,np.round(C,2))))
    # per-seed tau
    print('per-seed tau:', [round(kendalltau([acc((m,'off',s)) for m in ms],[acc((m,'grp',s)) for m in ms]).statistic,2) for s in (42,43,44)])
    if name=='TV':
        for m in ms:
          for s in (42,43,44):
            _,y,p,cl=P[(m,'grp',s)]; _,yo,po,_=P[(m,'off',s)]
            for c in ('Potassium Deficiency','Nitrogen Deficiency','Spotted Wilt Virus'):
                ci=[i for i,x in enumerate(cl) if x.lower().startswith(c.lower()[:8])]
                if not ci: continue
                ci=ci[0]; k=int(((y==ci)&(p==ci)).sum()); n=int((y==ci).sum()); ko=int(((yo==ci)&(po==ci)).sum()); no=int((yo==ci).sum())
                if m=='convnext' and s==42: print(f'   {m} s{s} {cl[ci]}: leaky {ko}/{no}, clean {k}/{n}')
        print('classes',cl, 'clean test per class', np.bincount(P[(ms[0],'grp',42)][1]).tolist(), 'leaky test', np.bincount(P[(ms[0],'off',42)][1]).tolist())
