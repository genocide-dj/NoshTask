"""Phase 5. Each predictor accepts pixels and settings only."""
import cv2 as cv
import numpy as np
from .classical import disk, segment

TRIALS = {
    'T05': ('T02','Watershed','Can distance peaks separate joined regions?'),
    'T08': ('T07','HSV rescue','Use T01 only if the refined ellipse mask is empty.'),
    'T09': ('T01','Local threshold','Can local brightness changes recover dim foreground?'),
    'T10': ('T06','Colour arcs','Search multiple planes for partial elliptical boundaries.'),
    'T11': ('T10','GrabCut','Refine ellipse rims with foreground and background colour models.'),
    'T12': ('T10','Ranked candidates','Prefer smooth interiors and plausible shell geometry.'),
    'T13': ('T12','Hybrid','Refine ranked ellipses and fall back to T08 on a miss.')
}


def watershed(im, mask, cfg):
    """Return disjoint instance labels. Zero denotes background or a boundary."""
    n, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    out = np.zeros(mask.shape,np.int32)
    last = 0
    for i in range(1,n):
        x,y,w,h,area = stats[i]
        if area < cfg['min_area_fraction']*mask.size:
            continue
        sl = np.s_[y:y+h,x:x+w]
        fg = np.pad((labels[sl]==i).astype(np.uint8),2)
        dt = cv.GaussianBlur(cv.distanceTransform(fg,cv.DIST_L2,5),(0,0),3)
        peaks = (dt>=cv.dilate(dt,disk(25))) & (dt>=max(cfg['min_radius'],dt.max()*cfg['peak_fraction']))
        pts = []
        for r,c in sorted(zip(*np.where(peaks)),key=lambda p:-dt[p]):
            if all((r-a)**2+(c-b)**2 >= cfg['gap_px']**2 for a,b in pts):
                pts.append((int(r),int(c)))
        if len(pts)<2:
            last += 1
            out[sl][labels[sl]==i] = last
            continue
        seeds = np.where(fg,0,1).astype(np.int32)
        for j,(r,c) in enumerate(pts,2):
            cv.circle(seeds,(c,r),3,j,-1)
        colour = cv.copyMakeBorder(im[sl],2,2,2,2,cv.BORDER_REPLICATE)
        lab = cv.watershed(colour,seeds)[2:-2,2:-2]
        keep = (lab>=2)&(labels[sl]==i)
        out[sl][keep] = last+lab[keep]-1
        last += len(pts)
    return out


def adaptive(im,c):
    smooth = cv.GaussianBlur(im,(5,5),0)
    grey = cv.cvtColor(smooth,cv.COLOR_BGR2GRAY)
    _,s,v = cv.split(cv.cvtColor(smooth,cv.COLOR_BGR2HSV))
    m = cv.adaptiveThreshold(grey,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                             cv.THRESH_BINARY,c['block'],c['offset'])
    m[(s>c['max_s'])|(v<c['min_v'])]=0
    m = cv.morphologyEx(m,cv.MORPH_CLOSE,disk(15))
    m = cv.morphologyEx(m,cv.MORPH_OPEN,disk(7))
    result=np.zeros_like(m)
    for cnt in cv.findContours(m,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
        if cv.contourArea(cnt)>.003*m.size:
            cv.drawContours(result,[cnt],-1,255,-1)
    return result


def proposals(im,c):
    """Fit ellipses to whole contours and overlapping portions of open arcs."""
    smooth=cv.GaussianBlur(im,(7,7),1.6)
    grey=cv.cvtColor(smooth,cv.COLOR_BGR2GRAY)
    sat=cv.cvtColor(smooth,cv.COLOR_BGR2HSV)[:,:,1]
    planes=[grey,sat,*cv.split(smooth)]
    seen=set()
    h,w=grey.shape
    d=min(h,w)
    for k,plane in enumerate(planes):
        maps=[cv.Canny(plane,c['low_edge'],c['high_edge'])]
        if k<2:
            maps += [cv.threshold(plane,t,255,cv.THRESH_BINARY)[1] for t in range(12,249,c['step'])]
        for m in maps:
            for contour in cv.findContours(m,cv.RETR_LIST,cv.CHAIN_APPROX_NONE)[0]:
                n=len(contour)
                if n<45:
                    continue
                parts=[contour]
                if m is maps[0] and n>=85:
                    for length in (65,130,240):
                        parts.extend(contour[j:j+length] for j in range(0,n-length+1,length//2))
                for arc in parts:
                    (x,y),(a,b),angle=cv.fitEllipse(arc)
                    if not (0<x<w and 0<y<h and d*c['min_axis']<=a<=b<=d*c['max_axis'] and a>=b*c['min_aspect']):
                        continue
                    key=tuple(round(z/4) for z in (x,y,a,b,angle))
                    if key not in seen:
                        seen.add(key)
                        yield (x,y),(a,b),angle


def ranked(im,c,use_quality):
    """Measure colour gradients normal to each ellipse, then suppress duplicates."""
    grey=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    sat=cv.cvtColor(im,cv.COLOR_BGR2HSV)[:,:,1]
    blur=cv.GaussianBlur(im,(5,5),1.1)
    gx=cv.Sobel(blur,cv.CV_32F,1,0)
    gy=cv.Sobel(blur,cv.CV_32F,0,1)
    texture=cv.Canny(cv.GaussianBlur(grey,(3,3),0),35,85)
    h,w=grey.shape
    offsets=np.arange(-c['search_radius'],c['search_radius']+1)[:,None]
    angles=np.arange(c['angles'])*2*np.pi/c['angles']
    u,v=np.cos(angles),np.sin(angles)
    found=[]
    for ellipse in proposals(im,c):
        (x,y),(a,b),angle=ellipse
        sn,cs=np.sin(np.deg2rad(angle)),np.cos(np.deg2rad(angle))
        px=x+(a*u*cs-b*v*sn)/2
        py=y+(a*u*sn+b*v*cs)/2
        nx,ny=u/a*cs-v/b*sn,u/a*sn+v/b*cs
        norm=np.hypot(nx,ny)
        nx,ny=nx/norm,ny/norm
        xx=np.rint(px+offsets*nx).astype(int)
        yy=np.rint(py+offsets*ny).astype(int)
        valid=(xx>=0)&(xx<w)&(yy>=0)&(yy<h)
        xx,yy=xx.clip(0,w-1),yy.clip(0,h-1)
        dx,dy=gx[yy,xx],gy[yy,xx]
        radial=dx*nx[:,None]+dy*ny[:,None]
        tangent=dx*ny[:,None]-dy*nx[:,None]
        evidence=np.maximum(0,abs(radial)-1.5*abs(tangent)).max(axis=2)
        evidence[~valid]=0
        strength=evidence.max(axis=0)
        support=np.mean(strength>c['min_gradient'])
        if support<c['min_support']:
            continue
        # Strong responses close to the curve count more than distant edges.
        tight=np.mean((evidence/(1+.4*abs(offsets))).max(axis=0)>c['min_gradient'])
        score=.45*support+.55*tight
        if use_quality:
            core=np.zeros_like(grey)
            cv.ellipse(core,((x,y),(a*.78,b*.78),angle),255,-1)
            inside=core>0
            colour=float(np.median(sat[inside]))
            busy=float(np.mean(texture[inside]>0))
            brightness=float(np.median(grey[inside]))
            deviation=float(np.std(grey[inside]))
            score += .15*min(a/h/.30,1)-.35*abs(a/b-.77)
            score -= min(.9,busy*6)+max(0,colour-35)*.004+max(0,deviation-22)*.006
            score -= .12*(brightness<80)
        if score>=c['min_score']:
            found.append((float(score),ellipse))
    out=np.zeros_like(grey)
    best=0
    for score,ell in sorted(found,key=lambda p:-p[0]):
        if best and score<max(c['secondary_score'],best*.83):
            break
        mask=np.zeros_like(out)
        cv.ellipse(mask,ell,255,-1)
        if np.count_nonzero(mask&out)>c['max_overlap']*np.count_nonzero(mask):
            continue
        out |= mask
        best=max(score,best)
    return out


def refine(im,mask,c):
    if not mask.any() or mask.all():
        return mask
    k=max(1,int(min(mask.shape)*c['margin']))
    core=cv.erode(mask,disk(2*k+1))
    outer=cv.dilate(mask,disk(2*k+1))
    if not core.any() or outer.all():
        return mask
    seeds=np.full(mask.shape,cv.GC_PR_BGD,np.uint8)
    seeds[mask>0]=cv.GC_PR_FGD
    seeds[outer==0]=cv.GC_BGD
    seeds[core>0]=cv.GC_FGD
    cv.setRNGSeed(c['seed'])
    cv.grabCut(im,seeds,None,np.zeros((1,65)),np.zeros((1,65)),c['iterations'],cv.GC_INIT_WITH_MASK)
    pred=np.isin(seeds,[cv.GC_FGD,cv.GC_PR_FGD])
    area=np.count_nonzero(mask)
    if (pred & (mask>0)).sum()<area*c['min_retained'] or pred.sum()>area*c['max_growth']:
        return mask
    return pred.astype(np.uint8)*255


def predict(image,trial,base,cfg):
    if trial not in TRIALS:
        raise ValueError('Unknown method')
    if trial=='T05':
        ids=watershed(image,segment(image,'T02',base),cfg['watershed'])
        return (ids>0).astype(np.uint8)*255, 'watershed'
    if trial=='T08':
        mask=segment(image,'T07',base)
        if mask.any():
            return mask,'T07'
        return segment(image,'T01',base),'T01'
    if trial=='T09':
        return adaptive(image,cfg['adaptive']),'local'
    h,w=image.shape[:2]
    f=cfg['work_size']/max(h,w)
    small=cv.resize(image,None,fx=f,fy=f,interpolation=cv.INTER_AREA)
    result=ranked(small,cfg['ellipse'],trial in ('T12','T13'))
    if trial=='T13' and not result.any():
        return predict(image,'T08',base,cfg)
    if trial in ('T11','T13'):
        result=refine(small,result,cfg['grabcut'])
    return cv.resize(result,(w,h),interpolation=cv.INTER_NEAREST),trial
