"""
fit_video_transform.py
Fits the SUMO-meters -> video-pixels transform from the landmarks in
configs/video_transform.yaml and writes the result back. Once the network
exists, it also saves an overlay image (outputs/transform_check.png).

Usage: python src/calibration/fit_video_transform.py
"""

import os

import cv2
import numpy as np
import sumolib
import yaml

base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CFG = os.path.join(base_dir, 'configs', 'video_transform.yaml')


def main():
    with open(CFG) as f:
        cfg = yaml.safe_load(f)
    lm = np.array(cfg['landmarks'], dtype=float)
    sx, ox = np.polyfit(lm[:, 0], lm[:, 2], 1)
    sy, oy = np.polyfit(lm[:, 1], lm[:, 3], 1)
    proj = np.c_[sx * lm[:, 0] + ox, sy * lm[:, 1] + oy]
    err_px = np.linalg.norm(proj - lm[:, 2:], axis=1)
    print(f"sx={sx:.3f} ox={ox:.3f} sy={sy:.3f} oy={oy:.3f}")
    print(f"landmark error: mean {err_px.mean():.1f} px ({err_px.mean() / abs(sx):.1f} m), max {err_px.max():.1f} px")

    cfg['transform'] = {'sx': round(float(sx), 3), 'ox': round(float(ox), 3),
                        'sy': round(float(sy), 3), 'oy': round(float(oy), 3)}
    text = open(CFG).read()
    head = text[:text.index('transform:')]
    with open(CFG, 'w') as f:
        f.write(head + yaml.safe_dump({'transform': cfg['transform']}, sort_keys=False))

    cap = cv2.VideoCapture(os.path.join(base_dir, cfg['video']['path']))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 300)
    ok, frame = cap.read()
    net_file = os.path.join(base_dir, 'configs', 'intersection.net.xml')
    if ok and os.path.exists(net_file):  # overlay check once the network has been built
        net = sumolib.net.readNet(net_file)
        for e in net.getEdges():
            for lane in e.getLanes():
                s = np.array(lane.getShape())
                pts = np.c_[sx * s[:, 0] + ox, sy * s[:, 1] + oy].astype(np.int32)
                cv2.polylines(frame, [pts], False, (0, 0, 255), 1)
        out = os.path.join(base_dir, 'outputs', 'transform_check.png')
        cv2.imwrite(out, frame)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
