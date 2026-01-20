import numpy as np

class HomographyUtils:
    H_01 = np.array([
        [0.650, 0.015, -120.0],
        [-0.012, 0.685, 250.0],
        [0.000, 0.000, 1.0]
    ])
    H_10 = np.linalg.inv(H_01)

    @staticmethod
    def bottom_center(box):
        return ((box[0]+box[2])/2, box[3])

    @staticmethod
    def project(pt, H):
        p = np.array([pt[0], pt[1], 1.0])
        r = H @ p
        if abs(r[2]) < 1e-6:
            return None
        return (r[0]/r[2], r[1]/r[2])

    @staticmethod
    def spatial_distance(box1, box2, cam1, cam2):
        if cam1 == cam2:
            return None
        bc = HomographyUtils.bottom_center(box1)
        if cam1 == 0 and cam2 == 1:
            proj = HomographyUtils.project(bc, HomographyUtils.H_01)
        elif cam1 == 1 and cam2 == 0:
            proj = HomographyUtils.project(bc, HomographyUtils.H_10)
        else:
            return None
        if proj is None:
            return None
        bc2 = HomographyUtils.bottom_center(box2)
        return np.linalg.norm(np.array(proj) - np.array(bc2))
