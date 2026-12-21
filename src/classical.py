"""Classical egg masks. No SAM, labels, filenames or image IDs enter prediction."""
import cv2 as cv
import numpy as np

TRIALS = {
    'T00': ('-', 'Otsu', 'Establish a bright foreground baseline.'),
    'T01': ('T00', 'HSV', 'Reject saturated backgrounds with a pale-pixel rule.'),
    'T02': ('T01', 'Morphology', 'Remove specks and close small gaps.'),
    'T03': ('T02', 'Shape filters', 'Reject tiny, irregular or concave regions.'),
    'T04': ('T03', 'CLAHE before HSV', 'Try recovering low contrast shells.'),
    'T06': ('T00', 'Ellipse proposals', 'Test whether shape and rim evidence separate pale objects from clutter.'),
    'T07': ('T06','Refined ellipse','Suppress keyboard and texture errors and support rims of either contrast polarity.')
}


def disk(size):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE,(size,size))


def shapes(mask,cfg):
    output = np.zeros_like(mask)
    for contour in cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
        area = cv.contourArea(contour)
        if area < mask.size*cfg['min_area_fraction']:
            continue
        perimeter = cv.arcLength(contour,True)
        solidity = area/max(cv.contourArea(cv.convexHull(contour)),1)
        roundness = 4*np.pi*area/max(1,perimeter**2)
        if solidity >= cfg['min_solidity'] and roundness >= cfg['min_circularity']:
            cv.drawContours(output,[contour],-1,255,cv.FILLED)
    return output


def ellipses(im,c,refine=False):
    # Multiple thresholds let different eggs have different brightness levels.
    grey = cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    sat = cv.cvtColor(im,cv.COLOR_BGR2HSV)[:,:,1]
    edges = cv.Canny(grey,*c['canny'])
    sources = [cv.morphologyEx(edges,cv.MORPH_CLOSE,disk(5))]
    for level in c['levels']:
        sources.append(cv.threshold(grey,level,255,cv.THRESH_BINARY)[1])
    gx = cv.Sobel(grey,cv.CV_32F,1,0)
    gy = cv.Sobel(grey,cv.CV_32F,0,1)
    h,w = grey.shape
    dim = min(h,w)
    angles = np.arange(96)*2*np.pi/96
    u,v = np.cos(angles),np.sin(angles)
    candidates = []
    for source in sources:
        for contour in cv.findContours(source,cv.RETR_LIST,cv.CHAIN_APPROX_NONE)[0]:
            if len(contour)<20 or cv.contourArea(contour)<.002*grey.size:
                continue
            ellipse = cv.fitEllipse(contour)
            (x,y),(a,b),angle = ellipse
            if not (dim*c['min_axis_fraction'] <= min(a,b) and
                    max(a,b) <= dim*c['max_axis_fraction'] and
                    min(a,b) >= c['min_aspect']*max(a,b)):
                continue
            if not (0<=x<w and 0<=y<h):
                continue
            ratio = cv.contourArea(contour)/(np.pi*a*b/4)
            fit = min(ratio,1/ratio)
            if fit < c['min_fit']:
                continue
            # Sample the rotated ellipse and its outward unit normals.
            cs,sn = np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
            px,py = x+(a*u*cs-b*v*sn)/2, y+(a*u*sn+b*v*cs)/2
            nx,ny = u/a*cs-v/b*sn, u/a*sn+v/b*cs
            norm = np.hypot(nx,ny)
            nx,ny = nx/norm,ny/norm
            offsets = np.arange(-5,6)[:,None]
            ix = np.rint(px+nx*offsets).astype(int)
            iy = np.rint(py+ny*offsets).astype(int)
            inside = (ix>=0)&(ix<w)&(iy>=0)&(iy<h)
            ix,iy = ix.clip(0,w-1),iy.clip(0,h-1)
            dx,dy = gx[iy,ix],gy[iy,ix]
            strength = -(dx*nx+dy*ny)
            if refine:
                strength = abs(strength)
            supported = inside & (strength > c['min_gradient']) & (strength > c.get('minimum_alignment',1.3)*abs(dy*nx-dx*ny))
            support = supported.any(axis=0).mean()
            if support < c['min_support']:
                continue
            # Compare a shrunken interior with the rim. Downweight textured objects.
            core = np.zeros_like(grey)
            cv.ellipse(core,((x,y),(a*.72,b*.72),angle),255,-1)
            s = np.median(sat[core>0])
            if s>c['max_median_saturation']:
                continue
            texture = np.mean(edges[core>0]>0)
            if refine and (texture>c['max_texture'] or np.median(grey[core>0])<c['minimum_value']):
                continue
            score = support+.18*fit-.6*texture-.001*s
            candidates.append((score,ellipse))
    result = np.zeros_like(grey)
    for _,ellipse in sorted(candidates,key=lambda z:z[0],reverse=True):
        mask = np.zeros_like(grey)
        cv.ellipse(mask,ellipse,255,-1)
        overlap = cv.countNonZero(cv.bitwise_and(mask,result))/max(1,cv.countNonZero(mask))
        if overlap <= c['max_overlap']:
            result |= mask
    return result


def segment(image, trial, cfg):
    """Return a same-size uint8 mask with 255 for egg and 0 for background."""
    if trial not in TRIALS:
        raise ValueError('Unknown trial')
    if not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3 or not image.size:
        raise ValueError('Expected a nonempty 8-bit BGR image')
    k = cfg['blur']
    im = cv.GaussianBlur(image,(k,k),0)
    if trial=='T00':
        grey = cv.cvtColor(im,cv.COLOR_BGR2GRAY)
        return cv.threshold(grey,0,255,cv.THRESH_BINARY+cv.THRESH_OTSU)[1]
    if trial=='T07':
        return ellipses(im,cfg['ellipse'] | cfg['refinement'],True)
    if trial=='T06':
        return ellipses(im,cfg['ellipse'])
    if trial=='T04':
        lab = cv.cvtColor(im,cv.COLOR_BGR2LAB)
        n = cfg['tiles']
        lab[:,:,0] = cv.createCLAHE(cfg['clip_limit'],(n,n)).apply(lab[:,:,0])
        im = cv.cvtColor(lab,cv.COLOR_LAB2BGR)
    hsv = cv.cvtColor(im,cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv,(0,0,cfg['v_min']),(179,cfg['s_max'],255))
    if trial=='T01':
        return mask
    mask = cv.morphologyEx(mask,cv.MORPH_OPEN,disk(cfg['open']))
    mask = cv.morphologyEx(mask,cv.MORPH_CLOSE,disk(cfg['close']))
    return mask if trial=='T02' else shapes(mask,cfg)
