"""Known fixed T shape, pose measured from RGB only, no simulator states."""
import cv2
import numpy as np

cv2.setNumThreads(1)
# T centroid is 40.714 units below the centre of the outer horizontal edge.
D = (120*30*15 + 30*90*75)/(120*30 + 30*90)
U = np.exp(2j*np.pi*np.arange(3)/3)

def pose(img):
    # Separate gray T from the green goal and blue pusher, also on AV1 demos.
    mask = cv2.inRange(img, (65, 78, 66), (184, 184, 202))
    m = cv2.moments(mask, binaryImage=True)
    if m['m00'] < 12:
        return np.array([256.,256.,0.,0.],np.float32)
    x,y = m['m10']/m['m00'], m['m01']/m['m00']
    third = complex(m['mu30']-3*m['mu12'],3*m['mu21']-m['mu03'])
    candidates = np.exp(1j*np.angle(third*1j)/3)*U
    # Resolve the 120-degree ambiguity with a rasterized shape fit.
    iy,ix = np.nonzero(mask)
    z = ((ix-x)+1j*(iy-y))*(512/96)
    pts = z[None,:]*candidates.conj()[:,None] + D*1j
    cross = (abs(pts.real)<62)&(pts.imag>-2)&(pts.imag<32)
    stem = (abs(pts.real)<17)&(pts.imag>=32)&(pts.imag<122)
    a = candidates[(cross|stem).sum(1).argmax()]
    return np.array([(x+.5)*512/96, (y+.5)*512/96, a.real, a.imag],np.float32)
