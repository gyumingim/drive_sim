import numpy as np, sys
for f in ['data/s1_d0.npz','data/s1_d1.npz','data/s1_d2.npz']:
    p=np.load(f); 
    if f.endswith('d0.npz'): print({k:p[k].shape for k in p.files})
    src=p['src']; n=len(src)
    for fam,name in [(2,'obs'),(3,'clo')]:
        m=src==fam; om=p['obj_m'][m]; route=p['route'][m]; wps=p['wps'][m]; ego=p['ego'][m]; cmd=p['cmd'][m]; man=p['man'][m]
        print(f, name, 'n',m.sum(), 'share',round(m.mean(),4),'with obj',round((om.sum(1)>0).mean(),3),'mean nobj',round(om.sum(1).mean(),2),
              'route ids',dict(zip(*np.unique(route,return_counts=True))), 'cmd',dict(zip(*np.unique(cmd,return_counts=True))),'man',int(man.sum()),
              'v<0',int((ego[:,3]<-0.05).sum()), 'wps x<-0.2 any', int((wps[:,:,0]<-0.2).any(1).sum()))
        # lateral label magnitude
        lat=np.abs(wps[:,:,1]).max(1)
        print('   label max|y| >1m:',int((lat>1).sum()),' >2m:',int((lat>2).sum()), ' stationary label (len<0.5):', int((np.linalg.norm(wps[:,-1],axis=1)<0.5).sum()))
        if fam==2:
            # object kinds seen, nearest obj distance in ego frame at samples
            objs=p['objs'][m]; 
            kinds=objs[...,5][om>0]; print('   kinds',dict(zip(*np.unique(kinds,return_counts=True))))
            dx=objs[...,0]-ego[:,None,0]; dy=objs[...,1]-ego[:,None,1]; c=np.cos(ego[:,2])[:,None]; s=np.sin(ego[:,2])[:,None]
            px=c*dx+s*dy; py=-s*dx+c*dy; px[om<0.5]=1e3
            near=(om>0)&(px>0)&(px<30)
            print('   samples with a seen obj 0-30 m ahead:', int(near.any(1).sum()), '; of those on bypass route:', int((near.any(1)&(route==1)).sum()),
                  '; label max|y|>1 among them:', int((near.any(1)&(lat>1)).sum()))
            # first-seen distance per episode
            ep=p['episode'][m]; 
            first=[]
            for e in np.unique(ep)[:300]:
                k=np.where((ep==e)&(om.sum(1)>0))[0]
                if len(k): 
                    j=k[0]; first.append(np.min(np.hypot(dx[j],dy[j])[om[j]>0]))
            print('   first-seen nearest-obj dist: median',np.median(first),'min',np.min(first),'p10',np.percentile(first,10))
