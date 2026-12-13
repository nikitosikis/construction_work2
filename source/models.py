"""Export nominal, hollow 20x20x2 tube reference models to STEP and STL.
The bodies meet at centreline nodes: welds, mitres, holes and purchased fasteners
are not modelled. Units: mm. STEP uses checked Open CASCADE solid B-reps.
"""
from pathlib import Path
from collections import Counter
import json, struct, math
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from calculate import OUT
MODELS=OUT/'models';MODELS.mkdir(exist_ok=True)

def frame(a,b):
    a,b=np.array(a,dtype=float),np.array(b,dtype=float)
    d=(b-a)/np.linalg.norm(b-a)
    v=np.array([0.,1.,0.]);v-=np.dot(v,d)*d
    if np.linalg.norm(v)<1e-8:
        v=np.array([1.,0.,0.]);v-=np.dot(v,d)*d
    v/=np.linalg.norm(v); u=np.cross(v,d)
    return a,b,u,v

def tubes(r):
    pp=np.array(r['nodes']); raw=[]
    if r['kind']=='beam':
        for z in [-100,100]: raw.append(([0,0,z],[2250,0,z],r['n'],'продольная труба'))
    else:
        for z in [-100,100]:
            for a,b,n,label in r['edges']:
                raw.append(([*pp[a],z],[*pp[b],z],n,label))
    raw+=r['extra']
    result=[]
    for a,b,n,label in raw:
        a,b,u,v=frame(a,b)
        for k in range(n):
            offset=20*(k-(n-1)/2)*v
            result.append((a+offset,b+offset,label))
    return result

def vertices(a,b):
    a,b,u,v=frame(a,b)
    corners=[(1,1),(-1,1),(-1,-1),(1,-1)]
    return np.array([p+rad*(i*u+j*v) for p in [a,b] for rad in [10,8] for i,j in corners])

def faces():
    # Loops are oriented so that all surface normals point out of the material.
    ff=[]
    for i in range(4):
        j=(i+1)%4
        ff.append(([i,j,8+j,8+i],[]))
        ff.append(([4+j,4+i,12+i,12+j],[]))
    ff.extend([([3,2,1,0],[[4,5,6,7]]),([8,9,10,11],[[15,14,13,12]])])
    return ff

def triangles(v):
    tri=[]
    for i in range(4):
        j=(i+1)%4
        quads=[[i,j,8+j,8+i],[4+j,4+i,12+i,12+j],
               [j,i,4+i,4+j],[8+i,8+j,12+j,12+i]]
        for a,b,c,d in quads: tri.extend([v[[a,b,c]],v[[a,c,d]]])
    return tri

def save_step(path,tt):
    try:
        import OCP
    except ImportError:
        # Only the build workspace uses this optional local dependency folder.
        sys.path.insert(0,str(Path(__file__).resolve().parent/'cad_deps'))
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    from OCP.gp import gp_Pnt,gp_Trsf
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.STEPControl import STEPControl_Writer,STEPControl_Reader,STEPControl_AsIs
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.GProp import GProp_GProps
    from OCP.BRepGProp import BRepGProp
    builder=BRep_Builder();compound=TopoDS_Compound();builder.MakeCompound(compound)
    for a,b,_ in tt:
        a,b,u,v=frame(a,b);le=float(np.linalg.norm(b-a));dv=(b-a)/le
        outer=BRepPrimAPI_MakeBox(20.,20.,le).Shape()
        inner=BRepPrimAPI_MakeBox(gp_Pnt(2,2,-1),16.,16.,le+2).Shape()
        hollow=BRepAlgoAPI_Cut(outer,inner).Shape()
        origin=a-10*u-10*v
        tr=gp_Trsf();tr.SetValues(float(u[0]),float(v[0]),float(dv[0]),float(origin[0]),
                                float(u[1]),float(v[1]),float(dv[1]),float(origin[1]),
                                float(u[2]),float(v[2]),float(dv[2]),float(origin[2]))
        solid=BRepBuilderAPI_Transform(hollow,tr,True).Shape()
        assert BRepCheck_Analyzer(solid).IsValid()
        builder.Add(compound,solid)
    wr=STEPControl_Writer();wr.Transfer(compound,STEPControl_AsIs)
    assert wr.Write(str(path))==IFSelect_RetDone
    rd=STEPControl_Reader();assert rd.ReadFile(str(path))==IFSelect_RetDone
    assert rd.TransferRoots()>0
    imported=rd.OneShape();assert BRepCheck_Analyzer(imported).IsValid()
    exp=TopExp_Explorer(imported,TopAbs_SOLID);count=0
    while exp.More(): count+=1;exp.Next()
    assert count==len(tt),(count,len(tt))
    props=GProp_GProps();BRepGProp.VolumeProperties_s(imported,props)
    expected=sum(144*np.linalg.norm(b-a) for a,b,_ in tt)
    assert abs(props.Mass()-expected)<expected*1e-7
    return {'imported_solid_count':count,'valid_after_STEP_roundtrip':True,'volume_mm3':props.Mass(),'kernel':'Open CASCADE 8.0.1 (OCP)'}

def save_stl(path,tt):
    tri=[t for a,b,_ in tt for t in triangles(vertices(a,b))]
    with path.open('wb') as f:
        f.write(b'Nominal 20x20x2 tubes, millimetres'.ljust(80,b' '));f.write(struct.pack('<I',len(tri)))
        for t in tri:
            n=np.cross(t[1]-t[0],t[2]-t[0]);n/=np.linalg.norm(n)
            f.write(struct.pack('<12fH',*n,*t.flatten(),0))
    # Verify oriented watertight topology for each independent tube mesh.
    for a,b,_ in tt:
        vv=vertices(a,b); t=triangles(vv); cc=Counter()
        volume=0.
        for z in t:
            keys=[tuple(np.round(p,6)) for p in z]
            for i in range(3): cc[tuple(sorted((keys[i],keys[(i+1)%3])))]+=1
            volume+=np.dot(z[0],np.cross(z[1],z[2]))/6
        assert all(c==2 for c in cc.values())
        expected=144*np.linalg.norm(np.array(b)-a)
        assert abs(volume-expected)<expected*1e-8,(volume,expected)

def preview(r,tt):
    fig=plt.figure(figsize=(11,4.3));ax=fig.add_subplot(111,projection='3d')
    allp=[]
    for a,b,label in tt:
        vv=vertices(a,b); allp.extend(vv)
        # Display coordinates x,z,y, retaining y as the vertical axis.
        vv=vv[:,[0,2,1]]
        polys=[vv[o] for o,h in faces()[:8]]
        col='#9aa2aa' if label in ['продольная труба','балка','нижний пояс','верхний пояс'] else '#c4c8cc'
        ax.add_collection3d(Poly3DCollection(polys,facecolor=col,edgecolor='#50555b',linewidth=.22,alpha=1))
    pp=np.array(allp);mins=pp.min(0);maxs=pp.max(0)
    ax.set_xlim(mins[0]-30,maxs[0]+30);ax.set_ylim(-125,125);ax.set_zlim(mins[1]-20,maxs[1]+20)
    ax.set_box_aspect((2250,400,max(250,maxs[1]-mins[1]+50)))
    ax.view_init(elev=24,azim=-63)
    ax.set_axis_off()
    fig.tight_layout()
    target=OUT/'figures'/f"model_{r['name']}.png"
    fig.savefig(target,dpi=300);plt.close(fig)
    from PIL import Image, ImageChops, ImageOps
    im=Image.open(target).convert('RGB')
    box=ImageChops.difference(im,Image.new('RGB',im.size,'white')).getbbox()
    im=ImageOps.expand(im.crop(box),border=24,fill='white');im.save(target)

def main():
    d=json.loads((OUT/'results.json').read_text(encoding='utf-8'));audit={}
    for name in d['best']:
        r=next(z for z in d['results'] if z['name']==name);tt=tubes(r)
        cad_check=save_step(MODELS/f'{name}.step',tt)
        save_stl(MODELS/f'{name}.stl',tt);preview(r,tt)
        length=sum(np.linalg.norm(b-a) for a,b,_ in tt)
        nominal_mass=length*144*7.85e-6
        assert abs(nominal_mass-r['tube_mass'])<1e-8
        cut=Counter((label,round(np.linalg.norm(b-a),3)) for a,b,label in tt)
        audit[name]={'tube_count':len(tt),'cad_check':cad_check,'total_centreline_length_mm':length,
                     'nominal_tube_mass_kg':nominal_mass,'mesh_volume_mm3':length*144,
                     'cut_list':[{'label':lab,'length_mm':le,'quantity':q} for (lab,le),q in cut.items()],
                     'watertight_individual_bodies':True,'units':'mm',
                     'joints':'centreline reference; intersecting tubes are not mitred or fused'}
    (OUT/'model_validation.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
