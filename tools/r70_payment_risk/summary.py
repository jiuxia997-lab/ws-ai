from pathlib import Path
import sys,json,statistics
x=Path(sys.argv[1])
rows=json.loads((x/'scores.json').read_bytes())
out={}
def report(key,z):
    out[key]=dict(n=len(z),seeds=len(set(r['seed'] for r in z)),
        **{k:statistics.mean(r[k] for r in z) for k in ('base','clock_only','risk')},
        max_change=max(abs(r['risk']-r['base']) for r in z))
    print(key,len(z),*[round(100*out[key][k],4) for k in ('base','clock_only','risk','max_change')])
for group in ('train','eval','fixed'):
    sub=[r for r in rows if r['group']==group]
    for key,cond in [('danger',lambda r:r['lethal']),('safe',lambda r:r['clock'] and not r['lethal']),('other',lambda r:not r['clock'])]:
        z=[r for r in sub if cond(r)]
        report(group+'_'+key,z)
        if group=='eval' and key!='other':
            for deck in ('tuizi','xingta'):
                report(deck+'_'+key,[r for r in z if r['deck']==deck])
            report('paid_'+key,[r for r in z if r['tag']!='declined'])
fixed=[r for r in rows if r['group']=='fixed' and not r['lethal']]
assert len(fixed)==93
for k in ('win','hand'):
    for sign in (1,0,-1):
        report(k+str(sign),[r for r in fixed if r[k]==sign])
    decisive=[r for r in fixed if r[k]!=0]
    for m in ('base','risk'):
        a=[r[m] for r in decisive if r[k]>0]
        b=[r[m] for r in decisive if r[k]<0]
        out[k+'_'+m+'_auc']=sum((i>j)+.5*(i==j) for i in a for j in b)/len(a)/len(b)
        print(k,m,out[k+'_'+m+'_auc'])
with (x/'summary.json').open('x') as f:json.dump(out,f,indent=2)
