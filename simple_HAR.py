# har_webcam.py
#pip install opencv-python numpy
# A simple Human Action Recognition (HAR) from webcam using motion detection.
import cv2
import numpy as np
import sys
from collections import deque

# ---------------- CONFIG ----------------
CAM_INDEX = int(sys.argv[1]) if len(sys.argv) > 1 else 0
RESIZE_WIDTH = 640      # set None to keep camera native size
BLUR = 7                # blur kernel for noise reduction (odd)
MIN_MOTION_PIX = 500    # below -> considered standing
WINDOW_SEC = 1.0        # window length in seconds for voting
WAVE_UPPER_RATIO = 0.45 # top region ratio for waving detection
WALK_PEAKS_MIN = 1.0    # min peaks/sec to call walking
WALK_PEAKS_MAX = 4.0    # max peaks/sec to call walking
# ----------------------------------------

def safe_read(cap):
    ret, frame = cap.read()
    if not ret or frame is None:
        return False, None
    return True, frame

def compute_motion_mask(prev_gray, gray):
    diff = cv2.absdiff(prev_gray, gray)
    _, th = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
    th = cv2.medianBlur(th, 5)
    return th

def count_motion(mask, region=None):
    if region is not None:
        x1,y1,x2,y2 = region
        sub = mask[y1:y2, x1:x2]
        return int(cv2.countNonZero(sub))
    return int(cv2.countNonZero(mask))

def detect_peaks_1d(arr, thresh):
    peaks = 0
    for i in range(1, len(arr)-1):
        if arr[i] > thresh and arr[i] > arr[i-1] and arr[i] >= arr[i+1]:
            peaks += 1
    return peaks

def classify_window(motion_vals, upper_vals, lower_vals, fps):
    if len(motion_vals) == 0:
        return "unknown"
    mean_motion = np.mean(motion_vals)
    std_motion = np.std(motion_vals)
    mean_upper = np.mean(upper_vals) if len(upper_vals)>0 else 0
    mean_lower = np.mean(lower_vals) if len(lower_vals)>0 else 0

    if mean_motion < MIN_MOTION_PIX:
        return "standing"

    peak_thresh = max(np.percentile(motion_vals, 75), MIN_MOTION_PIX*0.5)
    peaks = detect_peaks_1d(motion_vals, peak_thresh)
    peaks_per_sec = peaks / (len(motion_vals)/fps) if fps>0 else 0.0

    # waving: more activity in upper region + relatively high variance
    if mean_upper > mean_lower * 1.5 and std_motion > (0.2 * mean_motion):
        return "waving"

    # walking: periodic motion (peaks/sec within range) or lower region dominant
    if (peaks_per_sec >= WALK_PEAKS_MIN and peaks_per_sec <= WALK_PEAKS_MAX) or (mean_lower > mean_upper * 1.2):
        return "walking"

    return "unknown"

def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    ok, frame = safe_read(cap)
    if not ok:
        print("Tidak bisa akses webcam. Cek kamera index atau permission.")
        return

    # resize if needed
    h0, w0 = frame.shape[:2]
    if RESIZE_WIDTH is not None and w0 > RESIZE_WIDTH:
        scale = RESIZE_WIDTH / w0
        width = RESIZE_WIDTH
        height = int(h0 * scale)
    else:
        width, height = w0, h0

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    window_size = max(1, int(round(WINDOW_SEC * fps)))
    print(f"Webcam: {width}x{height} @ {fps:.1f} FPS, window_frames={window_size}")

    # prepare first frame and buffers
    frame = cv2.resize(frame, (width, height))
    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    prev_gray = cv2.GaussianBlur(prev_gray, (BLUR, BLUR), 0)

    window_buf = deque(maxlen=window_size)   # store motion totals
    window_upper = deque(maxlen=window_size)
    window_lower = deque(maxlen=window_size)
    frames_buf = deque(maxlen=window_size)

    upper_y = int(height * WAVE_UPPER_RATIO)
    upper_region = (0, 0, width, upper_y)
    lower_region = (0, upper_y, width, height)

    while True:
        ok, frame = safe_read(cap)
        if not ok:
            print("Frame read failed — keluar.")
            break
        frame = cv2.resize(frame, (width, height))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (BLUR, BLUR), 0)

        mask = compute_motion_mask(prev_gray, gray)
        total_motion = count_motion(mask)
        upper_motion = count_motion(mask, upper_region)
        lower_motion = count_motion(mask, lower_region)

        window_buf.append(total_motion)
        window_upper.append(upper_motion)
        window_lower.append(lower_motion)
        frames_buf.append(frame.copy())

        # if window full -> classify and annotate
        if len(window_buf) == window_size:
            pred = classify_window(list(window_buf), list(window_upper), list(window_lower), fps)
            # annotate last frame (realtime)
            disp = frames_buf[-1].copy()
            cv2.putText(disp, f"Action: {pred}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
            cv2.line(disp, (0,upper_y), (width, upper_y), (255,0,0), 1)
            # also show small bar graph of recent motion
            # draw simple sparkline for motion
            mw = 150; mh = 60
            graph = np.zeros((mh, mw, 3), dtype=np.uint8)
            arr = np.array(window_buf, dtype=np.float32)
            if arr.max() > 0:
                scaled = (arr / (arr.max()+1e-6) * (mh-1)).astype(int)
                for i in range(1, len(scaled)):
                    cv2.line(graph, ((i-1)*mw//window_size, mh-1-scaled[i-1]),
                             (i*mw//window_size, mh-1-scaled[i]), (0,255,0), 1)
            # place graph on disp
            gx, gy = width- mw - 10, 10
            disp[gy:gy+mh, gx:gx+mw] = graph

            cv2.imshow("Simple HAR (webcam)", disp)
        else:
            # show live until buffer filled
            tmp = frame.copy()
            cv2.putText(tmp, "Warming up...", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200,200,0), 2)
            cv2.line(tmp, (0,upper_y), (width, upper_y), (255,0,0), 1)
            cv2.imshow("Simple HAR (webcam)", tmp)

        prev_gray = gray

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('p'):
            # pause/resume (press p to pause)
            cv2.waitKey(0)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
