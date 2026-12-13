"""Lab 2, variant 16. Units: N, mm, MPa, kg. Python 3 + NumPy.

Two identical vertical planes share symmetric loads. All transverse ties,
plan bracing, load spreaders and 10% connection allowance enter self weight.
This is an educational elastic member model, not a joint/shell FE analysis.
"""
from pathlib import Path
import json, csv, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent if ROOT.name == 'source' else ROOT.parent / 'Лабораторная_2'
FIG = OUT / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
E, RHO, G, FY, GAMMA = 210000., 7.85e-6, 9.81, 235., 1.5
A0, I0, W0 = 144., 7872., 787.2
AR, IR = .90*A0, .80*I0  # adopted conservative properties; weight uses full nominal area
L, WIDTH, LIMIT = 2250., 200., 7.5
XS = np.array([0.,395.,790.,1170.,1550.,1900.,2250.])
LOADS = {790.:2050.,1550.:-2950.}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                     'axes.grid':True,'grid.alpha':.25,'savefig.dpi':180})

def section(n):
    return n*AR, n*IR + AR*20**2*n*(n*n-1)/12, 20*n

def chi(length, area=AR, inertia=IR):
    ncr=math.pi**2*E*inertia/length**2
    lam=math.sqrt(area*FY/ncr)
    phi=.5*(1+.49*(lam-.2)+lam*lam)
    return min(1.,1/(phi+math.sqrt(max(0.,phi*phi-lam*lam)))), ncr, lam

def transverse(nodes, beam=False):
    """3D tubes additional to two side planes, (end1,end2,n,label)."""
    members=[]
    levels = sorted(set([np.min(nodes[:,1]),np.max(nodes[:,1])]))
    for y in levels:
        for x in XS:
            # Doubled vertical packs at the two load and two support stations.
            n=2 if y==levels[0] and x in [0.,790.,1550.,2250.] else 1
            members.append(([x,y,-WIDTH/2],[x,y,WIDTH/2],n,'поперечина'))
        for k in range(len(XS)-1):
            z1,z2=(-WIDTH/2,WIDTH/2) if k%2==0 else (WIDTH/2,-WIDTH/2)
            members.append(([XS[k],y,z1],[XS[k+1],y,z2],1,'связь'))
    # End faces are triangulated as well.
    if len(levels)>1:
        for x in [0.,L]:
            members.append(([x,levels[0],-WIDTH/2],[x,levels[1],WIDTH/2],1,'торцевая связь'))
    return members

def build(kind, h=0., n=1, pattern='symmetric'):
    if kind=='beam':
        # Calculation reference line is at the lower attachment level.
        nodes=np.column_stack((XS,np.zeros(len(XS))))
        edges=[(i,i+1,n,'балка') for i in range(6)]
        display_nodes=np.vstack((np.column_stack((XS,np.full(7,-10*n+10))),
                                np.column_stack((XS,np.full(7,10*n-10)))))
        extra=transverse(display_nodes,True)
    else:
        nodes=np.vstack((np.column_stack((XS,np.zeros(7))),
                         np.column_stack((XS,np.full(7,h)))))
        edges=[(i,i+1,n,'нижний пояс') for i in range(6)]
        edges += [(7+i,8+i,n,'верхний пояс') for i in range(6)]
        edges += [(i,7+i,n,'стойка') for i in range(7)]
        if kind=='truss':
            for i in range(6):
                ascending=(i<3) if pattern=='symmetric' else (i%2==0)
                edges.append((i,8+i,1,'раскос') if ascending else (7+i,i+1,1,'раскос'))
        extra=transverse(nodes)
    return nodes,edges,extra

def solve(kind,h=0.,n=1,pattern='symmetric',weight=True,mesh=1,stiffness=1.):
    nodes,edges,extra=build(kind,h,n,pattern)
    original_nodes=nodes.copy()
    original_edges=edges.copy()
    # Exact frame integration is checked independently by mesh refinement.
    if mesh>1 and kind!='truss':
        nn=nodes.tolist(); ee=[]
        for a,b,nnn,label in edges:
            chain=[a]
            for j in range(1,mesh):
                chain.append(len(nn)); nn.append((nodes[a]+(nodes[b]-nodes[a])*j/mesh).tolist())
            chain.append(b)
            ee.extend((a,b,nnn,label) for a,b in zip(chain[:-1],chain[1:]))
        nodes=np.array(nn); edges=ee
    nd=2 if kind=='truss' else 3
    size=nd*len(nodes); K=np.zeros((size,size)); f=np.zeros(size)
    lengths=[]; cache=[]
    side_mass=0.
    for a,b,nnn,label in edges:
        dx,dy=nodes[b]-nodes[a]; le=math.hypot(dx,dy); c,s=dx/le,dy/le
        area,iner,depth=section(nnn); area*=stiffness; iner*=stiffness
        mass=nnn*A0*le*RHO
        side_mass+=mass; lengths.append(le)
        dof=np.r_[np.arange(nd*a,nd*a+nd),np.arange(nd*b,nd*b+nd)]
        if kind=='truss':
            B=np.array([-c,-s,c,s]); ke=E*area/le*np.outer(B,B)
            fe=np.array([0.,-mass*G/2,0.,-mass*G/2]) if weight else np.zeros(4)
            T=None; kl=None
        else:
            ea=E*area/le; ei=E*iner
            kl=np.array([[ea,0,0,-ea,0,0],
                [0,12*ei/le**3,6*ei/le**2,0,-12*ei/le**3,6*ei/le**2],
                [0,6*ei/le**2,4*ei/le,0,-6*ei/le**2,2*ei/le],
                [-ea,0,0,ea,0,0],
                [0,-12*ei/le**3,-6*ei/le**2,0,12*ei/le**3,-6*ei/le**2],
                [0,6*ei/le**2,2*ei/le,0,-6*ei/le**2,4*ei/le]])
            T=np.array([[c,s,0,0,0,0],[-s,c,0,0,0,0],[0,0,1,0,0,0],
                        [0,0,0,c,s,0],[0,0,0,-s,c,0],[0,0,0,0,0,1]])
            ke=T.T@kl@T
            qx=-mass*G/le*s if weight else 0.
            qy=-mass*G/le*c if weight else 0.
            fl=np.array([qx*le/2,qy*le/2,qy*le**2/12,qx*le/2,qy*le/2,-qy*le**2/12])
            fe=T.T@fl
        K[np.ix_(dof,dof)]+=ke; f[dof]+=fe
        cache.append((dof,T,kl,fe,area,iner,depth,le,c,s))
    extra_mass=sum(np.linalg.norm(np.array(b)-a)*nnn*A0*RHO for a,b,nnn,_ in extra)
    # Connections allowance distributed equally over the original panel joints.
    tubes_mass=2*side_mass+extra_mass
    connections=.10*tubes_mass
    mass_total=tubes_mass+connections
    if weight:
        for a,b,nnn,label in extra:
            mass=np.linalg.norm(np.array(b)-a)*nnn*A0*RHO
            # Each transverse member has one end in each side plane.
            for p in [a,b]:
                xy=np.array(p[:2])
                if kind=='beam': idx=int(np.argmin(np.abs(original_nodes[:,0]-xy[0])))
                else: idx=int(np.argmin(np.linalg.norm(original_nodes-xy,axis=1)))
                f[nd*idx+1]-=mass*G/4
        for idx in range(len(original_nodes)):
            f[nd*idx+1]-=connections*G/(2*len(original_nodes))
    for x,force in LOADS.items():
        idx=int(np.flatnonzero(np.all(original_nodes==[x,0],axis=1))[0])
        f[nd*idx+1]+=force/2
    fixed=[0,1,nd*6+1]
    free=np.setdiff1d(np.arange(size),fixed)
    u=np.zeros(size); u[free]=np.linalg.solve(K[np.ix_(free,free)],f[free])
    reactions=K@u-f
    records=[]; sample=[]
    for e,((a,b,nnn,label),cc) in enumerate(zip(edges,cache)):
        dof,T,kl,fe,area,iner,depth,le,c,s=cc
        if kind=='truss':
            N=E*area/le*np.array([-c,-s,c,s])@u[dof]
            # Conservative local bending by self weight, perpendicular component.
            ms=nnn*A0*RHO*G*abs(c)*le**2/8 if weight else 0.
            sig=abs(N)/area+ms/(iner/(depth/2))
            ccchi,ncr,lam=chi(le,area,iner)
            util=GAMMA*max(-N,0)/(ccchi*area*FY)+GAMMA*ms/((iner/(depth/2))*FY)
            M=ms; V=0.
            vals=[(nodes[a,0],u[nd*a+1]),(nodes[b,0],u[nd*b+1])]
        else:
            ul=T@u[dof]; fl=T@fe; end=kl@ul-fl
            N=max(abs(end[0]),abs(end[3]))
            qy=-nnn*A0*RHO*G*c if weight else 0.
            xx=np.linspace(0,le,81)
            moments=-end[2]+end[1]*xx+qy*xx**2/2
            M=float(np.max(np.abs(moments))); V=max(abs(end[1]),abs(end[4]))
            sig=N/area+M/(iner/(depth/2))
            # Nominal shear carried by two vertical webs in each tube.
            tau=1.5*V/(2*2*16*nnn*stiffness)
            sig=max(sig,math.sqrt((N/area)**2+3*tau*tau))
            comp=max(end[0],-end[3],0.)
            ccchi,ncr,lam=chi(le,area,nnn*IR*stiffness)
            # Conservative linear screening for axial compression + bending.
            util=GAMMA*comp/(ccchi*area*FY)+GAMMA*M/((iner/(depth/2))*FY)
            xi=xx/le
            v=(1-3*xi**2+2*xi**3)*ul[1]+le*(xi-2*xi**2+xi**3)*ul[2]+(3*xi**2-2*xi**3)*ul[4]+le*(-xi**2+xi**3)*ul[5]
            # Exact quartic particular solution for constant transverse weight.
            v+=qy/(24*E*iner)*xx**2*(le-xx)**2
            ux=(1-xi)*ul[0]+xi*ul[3]
            vals=list(zip(nodes[a,0]+c*xx,s*ux+c*v))
        sample.extend(vals)
        records.append({'id':e+1,'a':a+1,'b':b+1,'label':label,'n':nnn,'length':le,
                        'N':float(N),'M':float(M),'V':float(V),'sigma':float(sig),
                        'chi':ccchi,'Ncr':ncr,'lambda_bar':lam,'util':float(util)})
    sigma=max(z['sigma'] for z in records)
    util=max(z['util'] for z in records)
    defl=max(abs(v) for _,v in sample)
    # Beam lateral restraint: compressed extreme tube between plan-braced stations.
    if kind=='beam':
        mmax=max(z['M'] for z in records)
        _,iner,depth=section(n)
        nc=mmax*(depth/2-10)*AR/iner if n>1 else mmax/(2*10)
        ch,_,_=chi(float(max(np.diff(XS))))
        util=max(util,GAMMA*nc/(ch*AR*FY))
    name=(f'B{n}' if kind=='beam' else f'T{int(h)}-'+('S' if pattern=='symmetric' else 'Z') if kind=='truss' else f'R{int(h)}-{n}')
    return {'name':name,'kind':kind,'h':h,'n':n,'pattern':pattern,'nodes':nodes.tolist(),
            'edges':edges,'extra':extra,'mass':mass_total,'tube_mass':tubes_mass,
            'connection_mass':connections,'sigma':sigma,'util':util,'deflection':defl,
            'RA':float(2*reactions[1]),'RB':float(2*reactions[nd*6+1]),
            'residual':float(np.max(np.abs(reactions[free]))),'records':records,
            'displacements':u.reshape(-1,nd).tolist(),'samples':sample,
            'ok':bool(sigma<=FY/GAMMA and util<=1 and defl<=LIMIT)}

def analytical_beam(result):
    """Independent Macaulay integration, exact distributed and point weights."""
    n=result['n']; _,iner,_=section(n)
    q=2*n*A0*RHO*G
    forces=list(LOADS.items())
    # Additional gravity at stations, calculated from geometry rather than FE f.
    w=np.zeros(7)
    for a,b,nnn,_ in result['extra']:
        mass=np.linalg.norm(np.array(b)-a)*nnn*A0*RHO
        for p in [a,b]: w[np.argmin(abs(XS-p[0]))]-=mass*G/2
    w-=result['connection_mass']*G/7
    forces += list(zip(XS,w))
    rb=(q*L*L/2-sum(p*x for x,p in forces))/L
    ra=q*L-sum(p for _,p in forces)-rb
    def maca(x,power): return ra*x**power+sum(p*np.maximum(x-a,0)**power for a,p in forces)
    C=-(maca(L,3)/6-q*L**4/24)/L
    x=np.linspace(0,L,4501)
    m=maca(x,1)-q*x*x/2
    v=(maca(x,3)/6-q*x**4/24+C*x)/(2*E*iner)
    return {'RA':ra,'RB':rb,'x':x,'M':m,'v':v,'q':q,'weights':w}

def plots(best,all_results):
    fig,ax=plt.subplots(figsize=(9,2.8))
    ax.plot([0,L],[0,0],'k',lw=3)
    for x,p in LOADS.items():
        ax.annotate('',xy=(x,0),xytext=(x,-.8 if p>0 else .8),arrowprops={'arrowstyle':'->','lw':2})
        ax.text(x+30,-.62 if p>0 else .62,f'{abs(p):.0f} Н',va='center')
    for x in [0,L]:
        ax.plot(x,-.07,'^',mfc='white',mec='black',ms=14)
    ax.set(xticks=[0,790,1550,2250],yticks=[],xlabel='x, мм',ylim=(-1,1.05),xlim=(-80,2400))
    ax.text(790,1.0,'D₂ = 1460 мм',ha='center'); ax.text(1550,1.,'D₁ = 700 мм',ha='center')
    fig.tight_layout();fig.savefig(FIG/'loads.png');plt.close(fig)
    fig,axs=plt.subplots(3,1,figsize=(9,5.5))
    for ax,r in zip(axs,best):
        pts=np.array(r['nodes'])
        for a,b,nnn,label in r['edges']:
            ax.plot(pts[[a,b],0],pts[[a,b],1],'k-',lw=1.4+nnn*.35)
        ax.plot(pts[:,0],pts[:,1],'ko',ms=3)
        ax.set(title=f"{r['name']}: m = {r['mass']:.2f} кг; |v|max = {r['deflection']:.2f} мм",ylabel='y, мм',ylim=(-35,max(50,r['h']+35)))
    axs[-1].set_xlabel('x, мм')
    fig.tight_layout();fig.savefig(FIG/'schemes.png');plt.close(fig)
    beam=best[0]; ana=analytical_beam(beam)
    fig,axs=plt.subplots(3,1,figsize=(8.7,8.2),sharex=True)
    x=ana['x']; q=ana['q']
    V=ana['RA']-q*x
    for a,p in list(LOADS.items())+list(zip(XS,ana['weights'])):
        V+=p*(x>=a)
    for ax,y,lab in zip(axs,[V/1000,ana['M']/1e6,ana['v']],['Q, кН','M, кН·м','v, мм']):
        ax.plot(x,y,'k');ax.axhline(0,color='gray',lw=.6);ax.set_ylabel(lab)
    axs[-1].set_xlabel('x, мм')
    fig.tight_layout();fig.savefig(FIG/'beam_diagrams.png');plt.close(fig)
    tr=best[1]; pts=np.array(tr['nodes']);fig,ax=plt.subplots(figsize=(10,3.7))
    maxn=max(abs(z['N']) for z in tr['records'])
    for (a,b,_,_),rr in zip(tr['edges'],tr['records']):
        color='#1c4b77' if rr['N']>=0 else '#a32929'
        ax.plot(pts[[a,b],0],pts[[a,b],1],color=color,lw=1+2*abs(rr['N'])/maxn)
        mid=(pts[a]+pts[b])/2
        ax.text(*mid,f"{rr['id']}",fontsize=8,ha='center',va='bottom',bbox={'fc':'white','ec':'none','pad':.4})
    ax.set(xlabel='x, мм',ylabel='y, мм',title='Номера стержней; синий — растяжение, красный — сжатие')
    ax.set_aspect('equal');fig.tight_layout();fig.savefig(FIG/'truss_forces.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3.8))
    for kind,marker,label in [('beam','o','Балка'),('truss','s','Ферма'),('frame','^','Рама')]:
        rr=[r for r in all_results if r['kind']==kind]
        ax.scatter([r['mass'] for r in rr],[min(r['deflection'],30) for r in rr],marker=marker,label=label,facecolors='none',edgecolors='gray')
        rr=[r for r in rr if r['ok']]
        ax.scatter([r['mass'] for r in rr],[r['deflection'] for r in rr],marker=marker)
    ax.axhline(LIMIT,color='k',ls='--',label='Допуск 7,5 мм')
    ax.set(xlabel='Масса с припуском на соединения, кг',ylabel='Максимальное перемещение, мм',ylim=(0,31))
    ax.legend(ncol=2,fontsize=9);fig.tight_layout();fig.savefig(FIG/'comparison.png');plt.close(fig)

def main():
    rr=[solve('beam',n=n) for n in range(1,6)]
    rr += [solve('truss',h=h,pattern=p) for h in [250,350,450] for p in ['symmetric','alternating']]
    rr += [solve('frame',h=h,n=n) for h in [150,300,450] for n in [1,2,3]]
    best=[min((r for r in rr if r['kind']==k and r['ok']),key=lambda z:(round(z['mass'],6),z['deflection'])) for k in ['beam','truss','frame']]
    checks={}
    b=best[0];an=analytical_beam(b)
    checks['beam_reaction_error_N']=max(abs(b['RA']-an['RA']),abs(b['RB']-an['RB']))
    checks['beam_deflection_error_mm']=abs(b['deflection']-max(abs(an['v'])))
    checks['max_equilibrium_residual_N']=max(r['residual'] for r in rr)
    checks['weight_balance_error_N']=max(abs(r['RA']+r['RB']-900-r['mass']*G) for r in rr)
    checks['refinement']={}
    for r in [best[0],best[2]]:
        fine=solve(r['kind'],r['h'],r['n'],r['pattern'],mesh=4)
        checks['refinement'][r['name']]={'deflection_error_mm':abs(r['deflection']-fine['deflection']),
                                        'stress_error_MPa':abs(r['sigma']-fine['sigma'])}
    # Independent method of joints + unit load method for statically determinate truss.
    tr=best[1];pts=np.array(tr['nodes']);ndof=2*len(pts)
    B=np.zeros((ndof,len(tr['edges'])+3))
    for e,(a,b,_,_) in enumerate(tr['edges']):
        vec=pts[b]-pts[a]; vec/=np.linalg.norm(vec)
        B[2*a:2*a+2,e]=vec;B[2*b:2*b+2,e]=-vec
    B[0,-3]=1;B[1,-2]=1;B[13,-1]=1
    force=np.zeros(ndof)
    # Build loads independently of the FE recovered forces.
    ne=np.array([z['N'] for z in tr['records']]);f=np.zeros(ndof)
    for a,b,nnn,_ in tr['edges']:
        grav=nnn*A0*RHO*G*np.linalg.norm(pts[b]-pts[a])
        f[2*a+1]-=grav/2;f[2*b+1]-=grav/2
    for a,b,nnn,_ in tr['extra']:
        grav=nnn*A0*RHO*G*np.linalg.norm(np.array(b)-a)
        for p in [a,b]:
            idx=np.argmin(np.linalg.norm(pts-np.array(p[:2]),axis=1))
            f[2*idx+1]-=grav/4
    f[1::2]-=tr['connection_mass']*G/(2*len(pts))
    for xx,pp in LOADS.items():
        idx=np.flatnonzero(np.all(pts==[xx,0],axis=1))[0];f[2*idx+1]+=pp/2
    independent=np.linalg.solve(B,-f)
    checks['truss_joint_force_error_N']=float(max(abs(independent[:-3]-ne)))
    unit=np.zeros(ndof);unit[2*4+1]=1
    unit_n=np.linalg.solve(B,-unit)[:-3]
    vunit=sum(ne[i]*unit_n[i]*tr['records'][i]['length']/(E*AR) for i in range(len(ne)))
    checks['truss_virtual_work_error_mm']=abs(vunit-tr['displacements'][4][1])
    checks['stiffness_minus_10_percent']={}
    for r in best:
        red=solve(r['kind'],r['h'],r['n'],r['pattern'],stiffness=.9)
        checks['stiffness_minus_10_percent'][r['name']]={'deflection':red['deflection'],'sigma':red['sigma'],'util':red['util'],'ok':red['ok']}
    assert checks['beam_reaction_error_N']<1e-5
    assert checks['beam_deflection_error_mm']<.001
    assert checks['weight_balance_error_N']<1e-5
    assert checks['truss_virtual_work_error_mm']<1e-8
    assert checks['truss_joint_force_error_N']<1e-6
    assert checks['max_equilibrium_residual_N']<1e-5
    data={'parameters':{'E':E,'rho':RHO,'g':G,'fy':FY,'gamma':GAMMA,'A_nominal':A0,'I_nominal':I0,'A':AR,'I':IR,'W':IR/10,'L':L,'width':WIDTH,'deflection_limit':LIMIT},
          'results':rr,'best':[r['name'] for r in best],'winner':min(best,key=lambda z:z['mass'])['name'],'checks':checks}
    (OUT/'results.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    with (OUT/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        cols=['name','mass','sigma','util','deflection','RA','RB','ok'];w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
        w.writerows({k:r[k] for k in cols} for r in rr)
    plots(best,rr)
    for r in rr: print(f"{r['name']:18} {r['mass']:7.3f} kg  {r['sigma']:9.3f} MPa  {r['util']:6.3f}  {r['deflection']:8.3f} mm  {r['ok']}")
    print('BEST',data['best'],'WINNER',data['winner']);print(json.dumps(checks,indent=2))

if __name__=='__main__': main()
