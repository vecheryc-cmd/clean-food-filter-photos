"""Re-make a 400 px clean photo (gray background, drawn shadow, Nov 2026) at 800 px on white from the full-size original:
the old picture is matched to the original, its outline is carried over, the edge is taken from BiRefNet where both agree."""
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFilter
from fixpic import lean, frame
cv2.setNumThreads(1)
sift=cv2.SIFT_create(3000)
def register(C,O):
    """similarity transform original -> clean 400"""
    k1,d1=sift.detectAndCompute(cv2.cvtColor(O,cv2.COLOR_BGR2GRAY),None); k2,d2=sift.detectAndCompute(cv2.cvtColor(C,cv2.COLOR_BGR2GRAY),None)
    if d1 is None or d2 is None: return None
    m=[a for a,b in cv2.BFMatcher().knnMatch(d2,d1,k=2) if a.distance<.75*b.distance]
    if len(m)<8: return None
    A=np.float32([k1[x.trainIdx].pt for x in m]); B=np.float32([k2[x.queryIdx].pt for x in m])
    M,i=cv2.estimateAffinePartial2D(A,B,ransacReprojThreshold=1.2,maxIters=5000)
    if M is None: return None
    s=np.hypot(M[0,0],M[1,0]); r=np.degrees(np.arctan2(M[1,0],M[0,0])); return M,int(i.sum()),len(m),s,r
def shadow_plate(w,h,n=400,bg=None):
    side=n; ox,oy=(n-w)/2,(n-h)/2; k=600/n; S=600
    sh=Image.new('L',(S,S),0); ImageDraw.Draw(sh).ellipse([k*(ox+w*.08),k*(oy+h-h*.03),k*(ox+w*.92),k*(oy+h+h*.05)],fill=255)
    sh=sh.filter(ImageFilter.GaussianBlur(S*.02)).resize((n,n),Image.LANCZOS)
    s=np.asarray(sh,float)/255*.22
    return bg[None,None]*(1-s[...,None])
def alpha400(C,F,valid):
    n=C.shape[0]; bg=np.median(np.concatenate([C[:12,:12].reshape(-1,3),C[:12,-12:].reshape(-1,3)]),0).astype(float)
    # box: pixels clearly off the background, top part is free of shadow
    d=np.abs(C.astype(float)-bg).max(2); m=(d>14)
    best=None
    for w,h in cand_boxes(m,n):
        B=shadow_plate(w,h,n,bg); ys,xs=int((n+h)/2)+3,None
        r=np.abs(C[ys:]-B[ys:]).mean()
        if best is None or r<best[0]: best=(r,w,h,B)
    r,w,h,B=best
    num=((C-B)*(F-B)).sum(2); den=((F-B)**2).sum(2); a=np.clip(num/np.maximum(den,1),0,1); c=np.where(valid,np.minimum(den/ (25**2*3),1),0)+1e-3
    # where the pack is the colour of the plate, borrow from around
    g=lambda x:cv2.GaussianBlur(x,(0,0),2.2); fill=g(a*c)/g(c); a=a*np.minimum(c,1)+fill*(1-np.minimum(c,1))
    hard=(a>.5).astype(np.uint8); N,L,S,_=cv2.connectedComponentsWithStats(hard)
    if N>1:
        big=S[1:,4].max(); keep=np.isin(L,[i for i in range(1,N) if S[i,4]>.02*big]); a=np.where(keep|(cv2.dilate(keep.astype(np.uint8),np.ones((5,5)))>0),a,0); hard=keep.astype(np.uint8)
    inv=1-hard; N,L=cv2.connectedComponents(inv); out=set(np.concatenate([L[0],L[-1],L[:,0],L[:,-1]])); hole=(inv>0)&~np.isin(L,list(out))
    if hole.sum()<.02*hard.sum(): a=np.where(hole,1,a); hard=hard|hole.astype(np.uint8)
    core=cv2.erode(hard,np.ones((7,7)))>0; a=np.where(core,1,a); far=cv2.dilate(hard,np.ones((5,5)))==0; a=np.where(far,0,a)
    return a.astype(np.float32),(w,h,round(float(r),2))
def cand_boxes(m,n):
    big=n/1.18; ys=np.where(m.sum(1)>2)[0]; xs=np.where(m.sum(0)>2)[0]; out=[(big,big)]
    for t in np.arange(40,big+1,4): out+= [(t,big),(big,t)]
    # keep the ones near the measured width / top
    top=ys[0]; w=xs[-1]-xs[0]+1; h=2*(n/2-top)
    return [b for b in out if abs(b[0]-w)<14 and abs(b[1]-h)<14] or [(min(w,big),min(h,big))]

def stage1(a):
    """400 px picture + original -> (original warped onto a 1000 px canvas, old outline there) or a reason"""
    c,cb,obs=a; best=(c,None,'no original')
    for ob in obs:
        r=stage1b(c,cb,ob)
        if r[1] is not None: return r
        best=r
    return fallback(c,cb,best[2])
def fallback(c,cb,why):
    """original not found or not the same picture: work from the 400 px picture, its gray plate and drawn shadow removed"""
    try:
        C=cv2.imdecode(np.frombuffer(cb,np.uint8),1).astype(float); n=C.shape[0]; bg=np.median(np.concatenate([C[:12,:12].reshape(-1,3),C[:12,-12:].reshape(-1,3)]),0); m=np.abs(C-bg).max(2)>14; best=None
        for w,h in cand_boxes(m,n):
            B=shadow_plate(w,h,n,bg); y=int((n+h)/2)+3; r=np.abs(C[y:]-B[y:]).mean()
            if best is None or r<best[0]: best=(r,B)
        a=np.clip((np.abs(C-best[1]).max(2)-7)/12,0,1).astype(np.float32); hard=biggest(cv2.morphologyEx((a>.5).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5)))); a=np.where(cv2.erode(hard.astype(np.uint8),np.ones((5,5)))>0,1,np.where(cv2.dilate(hard.astype(np.uint8),np.ones((3,3)))>0,a,0)).astype(np.float32)
        ys,xs=np.where(hard); x0,x1,y0,y1=xs.min(),xs.max()+1,ys.min(),ys.max()+1; Z=1000; k=Z*.88/max(x1-x0,y1-y0); T=np.array([[k,0,Z/2-k*(x0+x1)/2],[0,k,Z/2-k*(y0+y1)/2]])
        H=cv2.warpAffine(np.clip(C,0,255).astype(np.uint8),T,(Z,Z),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=tuple(float(v) for v in bg)); A=np.clip(cv2.warpAffine(a,T,(Z,Z),flags=cv2.INTER_CUBIC),0,1); A=np.clip((cv2.GaussianBlur(A,(0,0),1.5)-.3)/.5,0,1)
        return c,(H,(A*255).astype(np.uint8)),dict(small=1,why0=why)
    except Exception as e: return c,None,repr(e)[:80]
def stage1b(c,cb,ob):
    try:
        C=cv2.imdecode(np.frombuffer(cb,np.uint8),1); O=cv2.imdecode(np.frombuffer(ob,np.uint8),1); r=register(C,O)
        if r is not None and round(r[4]/90)%4: O=np.ascontiguousarray(np.rot90(O,round(r[4]/90)%4 if False else (-round(r[4]/90))%4)); r=register(C,O)
        if r is None: return c,None,'no match'
        M,inl,nm,s,rot=r
        if inl<25 or inl<.6*nm or abs(rot)>.6: return c,None,f'match {inl}/{nm} rot {rot:.1f}'
        n=C.shape[0]; V=cv2.warpAffine(np.ones(O.shape[:2],np.uint8),M,(n,n))>0
        F=cv2.warpAffine(cv2.GaussianBlur(O,(0,0),.45/s) if s<.8 else O,M,(n,n),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        a0,box=alpha400(C.astype(float),F.astype(float),V); core=a0>.98
        err=np.abs(cv2.GaussianBlur(C.astype(np.float32),(0,0),2)-cv2.GaussianBlur(F.astype(np.float32),(0,0),2))[core].mean() if core.any() else 99
        if err>7.5: return c,None,f'differs {err:.1f}'
        ys,xs=np.where(a0>.4); x0,x1,y0,y1=xs.min(),xs.max()+1,ys.min(),ys.max()+1; Z=1000
        k=Z*.88/max(x1-x0,y1-y0); T=np.array([[k,0,Z/2-k*(x0+x1)/2],[0,k,Z/2-k*(y0+y1)/2],[0,0,1]]); W=(T@np.vstack([M,[0,0,1]]))[:2]; sc=np.hypot(W[0,0],W[1,0])
        H=cv2.warpAffine(cv2.GaussianBlur(O,(0,0),.4/sc) if sc<.7 else O,W,(Z,Z),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        A=np.clip(cv2.warpAffine(a0,T[:2],(Z,Z),flags=cv2.INTER_CUBIC),0,1); A=np.clip((cv2.ximgproc.guidedFilter(H,A,7,60)-.22)/.6,0,1)
        return c,(H,(A*255).astype(np.uint8)),dict(err=round(float(err),1),scale=round(float(sc),2))
    except Exception as e: return c,None,repr(e)[:80]
def biggest(m):
    N,L,S,_=cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if N<2: return m.astype(bool)
    big=S[1:,4].max(); m=np.isin(L,[i for i in range(1,N) if S[i,4]>.03*big]).astype(np.uint8); q,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); return cv2.drawContours(np.zeros_like(m),q,-1,1,-1)>0
def finish(H,A,info,key):
    H=H.astype(np.float32); inn=(A>.985).astype(np.float32); inn=cv2.erode(inn,np.ones((3,3))); den=cv2.GaussianBlur(inn,(0,0),3)+1e-4; Fg=cv2.GaussianBlur(H*inn[...,None],(0,0),3)/den[...,None]
    w=np.where((den>.02),np.clip((1-inn),0,1),0)[...,None]*np.clip((1-A)*2.5,0,1)[...,None]; H=H*(1-w)+Fg*w
    R=np.clip(H*A[...,None]+255*(1-A[...,None]),0,255).astype(np.uint8); R=np.ascontiguousarray(np.rot90(R,info.get('turn',0)//90)); d,li=lean(R); d=round(float(d),1) if abs(d)>=1 else 0; info[key]=d
    return cv2.imencode('.webp',frame(R,0,d),[cv2.IMWRITE_WEBP_QUALITY,90])[1].tobytes()
def stage3(a):
    """new soft edge (BiRefNet) where the two outlines agree on the object, else the old outline and the new one as an
    alternative for the eye check; white, straight, bright, 96%"""
    c,H,A8,P8,info=a
    try:
        A=A8.astype(np.float32)/255; info['edge']='old'; alt=None
        if P8 is not None:
            P=P8.astype(np.float32)/255; m0,m1=biggest(A>.5),biggest(P>.5); iou=(m0&m1).sum()/max((m0|m1).sum(),1); info['iou']=round(float(iou),3); info['more']=round(float((m1&~m0).sum()/max(m0.sum(),1)),3); info['less']=round(float((m0&~m1).sum()/max(m0.sum(),1)),3)
            N=np.where(cv2.dilate(m1.astype(np.uint8),np.ones((7,7)))>0,np.clip((P-.3)/.6,0,1),0); N[cv2.erode(m1.astype(np.uint8),np.ones((9,9)))>0]=1
            if iou>=.95 or (info.get('small') and iou>=.9): near=cv2.dilate(m0.astype(np.uint8),np.ones((31,31)))>0; A=np.where(near,N,0); info['edge']='new'
            elif iou>=.7: alt=finish(H,N,info,'lean_alt')
        return c,finish(H,A,info,'lean'),info,alt
    except Exception as e: return c,None,dict(info,why=repr(e)[:80]),None
