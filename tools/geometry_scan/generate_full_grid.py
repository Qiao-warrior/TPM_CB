#!/usr/bin/env python3
"""Generate the 4-D geometry grid used by the contact-binary scan.

q      = 0.4, 0.6, 0.8, 1.0
eta    = 0.6, 0.7, 0.8, 0.9
b/a    = 0.4, 0.6, 0.8, 1.0
c/a    = 0.4, 0.6, 0.8, 1.0

The full factorial grid contains 4 x 4 x 4 x 4 = 256 models.  Use --root to
choose the output directory for the generated inputs and manifest.
"""
import argparse, json, math, csv
from pathlib import Path
import numpy as np, trimesh
from shapely.geometry import Polygon
from shapely.ops import unary_union
from scipy.optimize import minimize_scalar

ROOT = None
TARGET_REQ=0.70  # km
BASE_A=1.5
Q=[0.4,0.6,0.8,1.0]
ETA=[0.6,0.7,0.8,0.9]
BA=[0.4,0.6,0.8,1.0]
CA=[0.4,0.6,0.8,1.0]

def ellipsoid_mesh(a,b,c,center,subdiv):
    m=trimesh.creation.icosphere(subdivisions=subdiv,radius=1.0)
    m.vertices*=np.array([a,b,c]); m.vertices+=np.array(center)
    m.fix_normals(); return m

def ellipse_area(e1,e2,x):
    polys=[]
    for (a,b,c,cx,cy,cz) in (e1,e2):
        dx=x-cx
        if abs(dx)>=a: continue
        f=math.sqrt(max(0,1-(dx/a)**2)); ry=b*f; rz=c*f
        if ry<=0 or rz<=0: continue
        t=np.linspace(0,2*np.pi,256,endpoint=False)
        polys.append(Polygon(np.c_[cy+ry*np.cos(t),cz+rz*np.sin(t)]))
    return unary_union(polys).area if polys else 0.0

def neck_analytic(e1,e2):
    x1=e1[3]; x2=e2[3]
    grid=np.linspace(x1,x2,257); vals=np.array([ellipse_area(e1,e2,x) for x in grid]); k=int(np.argmin(vals))
    lo=grid[max(0,k-2)]; hi=grid[min(len(grid)-1,k+2)]
    if hi<=lo: x=float(grid[k]); area=float(vals[k])
    else:
        r=minimize_scalar(lambda z: ellipse_area(e1,e2,z),bounds=(lo,hi),method='bounded',options={'xatol':1e-6})
        x=float(r.x); area=float(r.fun)
        if not (0<=area<=vals[k]*1.01+1e-15): x=float(grid[k]); area=float(vals[k])
    return x,area,math.sqrt(max(area,0)/math.pi)

def build(q,eta,ba,ca,subdiv,purpose):
    a1,b1,c1=BASE_A,BASE_A*ba,BASE_A*ca
    a2,b2,c2=a1*q,b1*q,c1*q
    R1=(a1*b1*c1)**(1/3); R2=(a2*b2*c2)**(1/3); d=eta*(R1+R2)
    e1=(a1,b1,c1,-d/2,0,0); e2=(a2,b2,c2,d/2,0,0)
    m1=ellipsoid_mesh(a1,b1,c1,(-d/2,0,0),subdiv)
    m2=ellipsoid_mesh(a2,b2,c2,(d/2,0,0),subdiv)
    raw=trimesh.boolean.union([m1,m2],engine='manifold')
    if isinstance(raw,trimesh.Scene):
        raw=trimesh.util.concatenate(list(raw.geometry.values()))
    keep=raw.nondegenerate_faces()
    m=raw.copy(); m.update_faces(keep); m.remove_unreferenced_vertices()
    m.merge_vertices(); m.fix_normals()
    if not m.is_watertight:
        raise RuntimeError('not watertight after cleanup')
    tri=m.vertices[m.faces]
    area=.5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    if (area<1e-9).any():
        m.update_faces(area>=1e-9); m.remove_unreferenced_vertices(); m.merge_vertices()
        try: trimesh.repair.fill_holes(m)
        except Exception: pass
        m.fix_normals()
    if not m.is_watertight:
        raise RuntimeError('not watertight after sliver repair')
    V0=float(m.volume); s=(4/3*math.pi*TARGET_REQ**3/V0)**(1/3)
    m.vertices*=s; m.fix_normals()
    shift=np.asarray(m.center_mass,float); m.vertices-=shift
    xneck,area_n,rn=neck_analytic(e1,e2)
    xneck=xneck*s-float(shift[0]); area_n*=s*s; rn*=s
    half=0.10*(R1+R2)*s
    c=m.triangles_center; x=c[:,0]; rr=np.hypot(c[:,1],c[:,2])
    mask=(np.abs(x-xneck)<=half)&(rr<=2*rn)
    if mask.sum()<20:
        raise RuntimeError(f'too few neck faces {mask.sum()}')
    mid=f'{purpose}_q{q:.2f}_eta{eta:.2f}_ba{ba:.2f}_ca{ca:.2f}_s{subdiv}'
    ddir=ROOT/'inputs'/mid; ddir.mkdir(parents=True,exist_ok=True)
    m.export(ddir/'contact_binary.obj')
    ids=np.where(mask)[0]+1
    with open(ddir/'neck_faces.csv','w') as f:
        f.write('FaceID\n'); f.write('\n'.join(map(str,ids.tolist()))+'\n')
    meta=dict(model_id=mid,purpose=purpose,q=q,eta=eta,ba=ba,ca=ca,subdiv=subdiv,R_eq=TARGET_REQ,
              a1=a1*s,b1=b1*s,c1=c1*s,a2=a2*s,b2=b2*s,c2=c2*s,d=d*s,
              kappa=rn/TARGET_REQ,neck_x=xneck,neck_area=area_n,neck_radius=rn,
              neck_half_width=half,n_face=len(m.faces),n_neck=int(mask.sum()),
              obj=str(ddir/'contact_binary.obj'),neck=str(ddir/'neck_faces.csv'),
              outdir=str(ROOT/'runs'/mid))
    (ddir/'metadata.json').write_text(json.dumps(meta,indent=2))
    return meta

def main():
    global ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path.cwd()))
    args = parser.parse_args()
    ROOT = Path(args.root).resolve()
    if not ROOT.exists():
        raise SystemExit(f"output root does not exist: {ROOT}")

    specs=[]
    for q in Q:
        for eta in ETA:
            for ba in BA:
                for ca in CA:
                    specs.append(('full',q,eta,ba,ca,3))

    seen=set(); manifest=[]
    for purpose,q,eta,ba,ca,sub in specs:
        key=(round(q,6),round(eta,6),round(ba,6),round(ca,6),sub)
        if key in seen: continue
        seen.add(key)
        try:
            meta=build(q,eta,ba,ca,sub,purpose)
            manifest.append(meta); print('ok',meta['model_id'],meta['n_face'],meta['n_neck'])
        except Exception as e:
            print('FAIL',purpose,q,eta,ba,ca,sub,type(e).__name__,e)
    with open(ROOT/'model_manifest.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(manifest[0].keys())); w.writeheader(); w.writerows(manifest)
    print('models',len(manifest))

if __name__ == "__main__":
    main()
