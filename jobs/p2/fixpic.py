"""Small repairs on a finished 800 px photo (white background): turn, straighten, mild light, fill the frame."""
import numpy as np, cv2
def mask(im,t=246):
    m=(im.min(2)<t).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3)))
    N,L,S,_=cv2.connectedComponentsWithStats(m)
    if N<2: return m
    big=S[1:,4].max(); m=np.isin(L,[i for i in range(1,N) if S[i,4]>.004*big]).astype(np.uint8)
    c,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); return cv2.drawContours(np.zeros_like(m),c,-1,1,-1)
def shape_angle(m):
    """lean of the outline: smallest box around it (only for boxy outlines)"""
    c,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not c: return None
    c=max(c,key=cv2.contourArea); (x,y),(w,h),a=cv2.minAreaRect(c)
    if w*h==0: return None
    r=cv2.contourArea(c)/(w*h); a=(a+45)%90-45
    return a,r
def text_angle(im,m,lim=14):
    """lean of the printed lines: the turn at which rows / columns of edges line up best"""
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); g=cv2.resize(g,(400,400),interpolation=cv2.INTER_AREA); k=cv2.erode(cv2.resize(m,(400,400),interpolation=cv2.INTER_NEAREST),np.ones((13,13)))
    e=np.abs(cv2.Sobel(g,cv2.CV_32F,0,1))*k; e=np.minimum(e,np.percentile(e[k>0],98) if k.any() else 1)
    def sc(a):
        M=cv2.getRotationMatrix2D((200,200),a,1); p=cv2.warpAffine(e,M,(400,400)).sum(1); return ((p[1:]-p[:-1])**2).sum()
    A=np.arange(-lim,lim+.1,1.); s=np.array([sc(a) for a in A]); b=A[s.argmax()]; B=np.arange(b-1,b+1.01,.25); t=np.array([sc(a) for a in B]); return float(B[t.argmax()]),float(t.max()/np.median(s))
def lean(im):
    """degrees to turn (cv2 sense, counter-clockwise) so the pack stands straight, or 0 when the two measures disagree"""
    m=mask(im); s=shape_angle(m)
    if s is None: return 0,None
    a,r=s; t,q=text_angle(im,m)
    if r>.8 and abs(a-t)<=2.5 and abs(t)>=1.5 and abs(t)<13.5 and q>1.5: return (a+t)/2,(round(a,1),round(r,2),round(t,1),round(q,1))
    return 0,(round(a,1),round(r,2),round(t,1),round(q,1))
def light(im,m):
    """mild: brightest 1.5% of the pack to about 245, at most 1.35 times; darkest a little down"""
    if m.sum()<500: return im
    v=im.max(2)[m>0]; hi=np.percentile(v,98); k=float(np.clip(243/max(hi,1),1,1.35)); g=1.0
    med=np.median(im.mean(2)[m>0])*k
    if med<95: g=.88
    if k<1.03 and g==1: return im
    x=np.clip(im.astype(np.float32)*k/255,0,1)**g*255; w=cv2.GaussianBlur(m.astype(np.float32),(0,0),1)[...,None]
    return np.clip(im*(1-w)+x*w,0,255).astype(np.uint8)
def light_k(im,m):
    v=im.max(2)[m>0]; return float(np.clip(243/max(np.percentile(v,98),1),1,1.35)) if len(v) else 1.0
def frame(im,turn=0,deg=0,size=800,fill=.96,do_light=True):
    if turn: im=np.ascontiguousarray(np.rot90(im,turn//90))
    m=mask(im)
    if do_light: im=light(im,m)
    out=im.copy(); out[cv2.dilate(m,np.ones((5,5)))==0]=255
    h,w=m.shape; M=np.vstack([cv2.getRotationMatrix2D((w/2,h/2),deg,1),[0,0,1]])
    pts=cv2.findNonZero(m)
    if pts is None: return None
    q=cv2.transform(pts.reshape(-1,1,2).astype(np.float32),M[:2])[:,0]; x0,y0=q.min(0); x1,y1=q.max(0)+1; k=size*fill/max(x1-x0,y1-y0)
    T=np.array([[k,0,size/2-k*(x0+x1)/2],[0,k,size/2-k*(y0+y1)/2],[0,0,1]]); W=(T@M)[:2]
    return cv2.warpAffine(out,W,(size,size),flags=cv2.INTER_CUBIC if k>=1 else cv2.INTER_AREA,borderMode=cv2.BORDER_CONSTANT,borderValue=(255,255,255))
