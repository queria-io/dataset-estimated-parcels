import sys,shapely,pickle,numpy as np,duckdb
import os; S=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,S)
from shapely import wkb
from core import *; import adjacent
for w in sys.argv[1:]:
    q=lambda s:duckdb.sql(s).fetchall()
    geo={(f,i):wkb.loads(bytes(g)) for f,i,g in q(f"select file,fude_id,lg from '{w}/p.parquet' where lg is not null")}
    ans={(f,i):TO_XY.transform(x,y) for f,i,x,y in q(f"select file,fude_id,lng,lat from '{w}/truth.parquet'")}
    res=pickle.load(open(f'{w}/p4.parquet.chk.pkl','rb'))['res']; adjacent.join(res,lambda r:[geo[(r['file'],i)] for i in r['ids']])
    B=np.array([proj(wkb.loads(bytes(g))) for (g,) in q(f"select g from '{w}/b.parquet'")],dtype=object); BX,BO=building_samples(B)
    from align2 import SheetField; import align3; align3.transform_local=__import__('align2').transform_local
    def spr(gs,p):
        gs=np.array(gs,dtype=object); dom=shapely.convex_hull(shapely.union_all(gs)).buffer(5); F=SheetField(gs,dom); uv=inverse(p,BX); b=dom.bounds; m=(uv[:,0]>b[0])&(uv[:,0]<b[2])&(uv[:,1]>b[1])&(uv[:,1]<b[3])
        if not m.any(): return 0,0
        return align3.single_parcel_rate(F,uv[m],np.unique(BO[m],return_inverse=True)[1],0)
    def fit(gs,p,polish):
        gs=np.array(gs,dtype=object); u=shapely.union_all(gs); dom=shapely.convex_hull(u).buffer(5); F=SheetField(gs,dom); uv=inverse(p,BX); b=dom.bounds; m=(uv[:,0]>b[0]-10)&(uv[:,0]<b[2]+10)&(uv[:,1]>b[1]-10)&(uv[:,1]<b[3]+10)
        if m.sum()<5: return 0,0,0,p
        own=np.unique(BO[m],return_inverse=True)[1]; land=shapely.contains_xy(u.buffer(1),*uv[m].T); nin=len(np.unique(own[land]))
        cen=np.array(dom.centroid.coords[0]); q=np.array([1,0,0,0.]); v0=align3.SPR(own)(F,uv[m])
        if not polish: return v0,v0,nin,p
        v,q=align3.polish(F,uv[m],uv[m],own,cen,q,r_t=4.5,r_th=.01,r_s=.008); return v0,v,nin,fit_similarity(align3.transform_local(uv[m],cen,*q),BX[m])
    print('#',w.split('/')[-1],'joined',sum(1 for r in res if r.get('join_step')),'parcels',sum(len(r['ids']) for r in res if r.get('join_step')),'step n err0 err1 spr0 spr1 nbuild contact contact/perimeter move top1spr top1margin seedsame')
    for r in res:
        if not r.get('join_step'): continue
        gs=[geo[(r['file'],i)] for i in r['ids']]; v0,v1,nb,p1=fit(gs,r['join'],True)
        ks=[(r['file'],i) for i in r['ids'] if (r['file'],i) in ans]; uv=np.array([geo[k].centroid.coords[0] for k in ks]) if ks else None
        e=lambda p: float(np.median(np.linalg.norm(apply(p,uv)-np.array([ans[k] for k in ks]),axis=1))) if len(ks)>=5 else -1
        c=np.array(shapely.union_all(gs).centroid.coords); mv=float(np.linalg.norm(apply(r['join'],c)-apply(p1,c)))
        if len(ks)>=5: print(r['join_step'],len(gs),'%.1f %.1f %.2f %.2f %d %.0f %.2f %.1f %.2f %.2f'%(e(r['join']),e(p1),v0,v1,nb,r['join_contact'],r['join_contact']/shapely.union_all(gs).length,mv,r['spr'],r['margin']))
