"""確信の無い図郭の候補を、点数の付け方を変えて選び直す。analyze を済ませた作業ディレクトリで動かす: python score.py <pipelines/georef の場所>"""
import os,sys,pickle,numpy as np,duckdb,shapely
sys.path.insert(0,sys.argv[1])
from core import *; from shapely import wkb; from align4 import W_ISJ,isj_gap
q=lambda s:duckdb.sql(s).fetchall()
res=pickle.load(open('p4.parquet.chk.pkl','rb'))['res']; m={(f,i):np.array(TO_XY.transform(x,y)) for f,i,x,y in q("select file,fude_id,lng,lat from 'truth.parquet'")}
geo={(f,i):wkb.loads(bytes(g)) for f,i,g in q("select file,fude_id,lg from 'p.parquet' where lg is not null")}
pl=lambda p,g: shapely.transform(np.array(g,dtype=object),lambda a:apply(p,a))
occ=[proj(wkb.loads(bytes(g))) for (g,) in q("select g from 'p.parquet' where g is not null")]; U=[]
for r in res:
    gs=np.array([geo[(r['file'],i)] for i in r['ids']],dtype=object)
    for g,p in ([(gs,r['p'])] if r['conf'] else [(gs[b['mask']],b['p']) for b in r['blocks'] if b['conf']]):
        occ+=list(pl(p,g)); c=shapely.get_coordinates(shapely.centroid(g)).mean(0); U.append((r['file'],c,apply(p,c[None])[0]))
D=shapely.make_valid(np.array(occ,dtype=object)); T=shapely.STRtree(D); rows=[]
for r in res:
    if r['conf'] or any(b['conf'] for b in r['blocks']): continue
    gs=np.array([geo[(r['file'],i)] for i in r['ids']],dtype=object); uv=shapely.get_coordinates(shapely.centroid(gs)); ar=shapely.area(gs).sum(); c=uv.mean(0)
    k=[j for j,i in enumerate(r['ids']) if (r['file'],i) in m]
    if len(k)<5: continue
    X=np.array([m[(r['file'],r['ids'][j])] for j in k]); u=sorted([(np.hypot(*(a[1]-c)),a) for a in U if a[0]==r['file']],key=lambda x:x[0])[:8]
    at=apply(fit_similarity(np.array([a[1] for _,a in u]),np.array([a[2] for _,a in u])),c[None])[0] if len(u)>=3 else None
    C=[]
    for v,p,_ in r['cands']:
        g=shapely.buffer(shapely.make_valid(pl(p,gs)),-1); a,b=T.query(g,predicate='intersects'); pos=apply(p,uv)
        C.append((v,isj_gap(p,r['pts']),shapely.area(shapely.intersection(g[a],D[b])).sum()/ar,min(np.hypot(*(apply(p,c[None])[0]-at)),150) if at is not None else 0,pos,float(np.median(np.linalg.norm(pos[k]-X,axis=1)))))
    rows.append((len(r['ids']),r['nbuild'],at is not None,C))
S=[('now',0,0,0)]+[(f'occ{a} near{b}',a,b,c) for a in (0,.5,1) for b in (0,.001,.003,.006) for c in (0,) if a or b]
has=[min(c[5] for c in R[3])<=5 for R in rows]; print('#',os.getcwd().split('/')[-1],'sheets',len(rows),'with >=3 placed around',sum(R[2] for R in rows),'truth among candidates',sum(has))
for name,wo,wn,_ in S:
    out=[]
    for n,nb,_,C in rows:
        Z=sorted([(v-W_ISJ*i-wo*o-wn*d,j) for j,(v,i,o,d,_,_) in enumerate(C)],key=lambda x:-x[0]); b=C[Z[0][1]]
        o=[s for s,j in Z[1:] if np.median(np.linalg.norm(C[j][4]-b[4],axis=1))>5]; out.append((n,nb,b[5]<=5,Z[0][0]-(o[0] if o else 0)))
    A=np.array(out,float); f=lambda t,B=25: (lambda s:'%d/%d %dp'%(A[s,2].sum(),s.sum(),A[s,0].sum()))((A[:,3]>=t)&(A[:,1]>=B))
    print('%-15s top1 %3d |'%(name,A[:,2].sum()),' | '.join('m>=%.2f %s'%(t,f(t)) for t in (.05,.1,.15,.2)),'| b>=10 m>=.1',f(.1,10),flush=True)
