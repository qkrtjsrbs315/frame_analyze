"""
필로우백(pillow pouch) 1fps 분석 + Object Detection + Object Tracking (OpenCV)

파이프라인
  0) 영상 로드: SDR 은 OpenCV, HDR(HLG/PQ, 아이폰 기본 촬영) 은 PyAV 로 읽어
       - 화면 표시용: SDR(BT.709) 로 톤매핑 → 하얗게 날아가지 않게
       - 검출용   : HDR 신호를 그대로 8bit 로 → 흰 벨트 위 흰 파우치의 밝은 영역 계조 보존
  1) 손떨림 보정: 모든 프레임을 기준 프레임에 ORB+RANSAC 호모그래피로 정합 (처리 해상도 720p)
  2) 정합된 프레임들의 픽셀 중앙값으로 '빈 컨베이어' 배경 생성
  3) Detection
       - 기본: ROI 안의 배경 차분 → 이진화 → 모폴로지 → 윤곽선 (ClassicalDetector)
       - 옵션: --weights 로 학습된 YOLO(.pt) 지정 시 YOLO 검출 사용 (YoloDetector)
  4) Tracking: 등속 예측 + 헝가리안 매칭 기반 다중 객체 추적기 (기준 좌표계에서 수행)
  5) 카운팅: 카운팅 라인을 컨베이어 쪽 → 체크웨이어 쪽으로 넘으면 +1
  6) 1fps 분석: 매 1초 샘플 프레임 + 해당 1초 구간 집계 → CSV / 주석 이미지 / 요약 대시보드

ROI(검출 영역) 설정
  영상마다 카메라 구도가 다르므로 ROI 는 '<영상이름>.roi.json' 에 저장됩니다.
  파일이 없으면 OpenCV 설정 창이 자동으로 뜹니다. 다시 지정하려면 --setup-roi.
    좌클릭 = 점 추가, 우클릭/Backspace = 점 취소, Enter = 다음 단계, R = 현재 단계 초기화, Esc = 취소
    단계: 1) conveyor 다각형  2) checkweigher 다각형  3) 카운팅 라인(2점)

사용법 (cmd 에서는 # 뒤 설명은 빼고 입력)
  .venv\\Scripts\\python.exe pillow_tracker.py --video sample2.mp4 --show
  .venv\\Scripts\\python.exe pillow_tracker.py --video sample2.mp4 --show --zoom full
  .venv\\Scripts\\python.exe pillow_tracker.py --video sample2.mp4 --setup-roi
  .venv\\Scripts\\python.exe pillow_tracker.py --video sample.mp4 --weights best.pt

뷰어 키
  SPACE 재생/정지, A/D(←/→) 프레임 이동, 1 = 1fps 모드, S = 요약 대시보드, +/- 속도, H 도움말, Q 종료
  Z = 줌(끔/PiP/전체), [ ] = 줌 배율, E = 대비 강화, M = 검출 마스크 오버레이
"""
import argparse
import csv
import json
import os
from fractions import Fraction

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

# ----------------------------------------------------------------------------------------------
# 파라미터 (720p · 24fps 기준값 — 처리 해상도는 항상 높이 720 이하로 맞추고, 프레임 수 관련 값은 fps 로 보정)
# ----------------------------------------------------------------------------------------------
PROC_HEIGHT = 720
PARAMS = dict(
    DIFF_THRESH=18,        # 배경 차분 '확실한' 임계값 (0~255) — 씨앗
    DIFF_THRESH_LOW=9,     # 씨앗과 연결된 영역은 이 값까지 확장 (hysteresis) — 저대비 파우치 전체 확보
    MIN_AREA=700,          # 최소 검출 면적(px, 720p 기준)
    MAX_AREA=12000,        # 최대 검출 면적(px) — 손/몸 등 큰 덩어리 제외
    TRACK_GATE=130,        # 트랙-검출 매칭 최대 거리(px/프레임 @24fps)
    TRACK_MAX_AGE=6,       # 검출이 끊겨도 트랙을 유지하는 프레임 수 (@24fps)
    BODY_OPEN=0,           # >0 이면 이 크기(px) 원형 커널로 열기 → 이보다 얇은 띠(투명 필름, 끈 등) 제거
    TRACK_MIN_HITS=3,      # 확정 트랙이 되기 위한 최소 검출 횟수
    TRACK_MIN_SEC=0.3,     # 최종 인정 트랙의 최소 지속 시간(초) — 순간적인 잡음 제거
    TRACK_MIN_TRAVEL=60,   # 최종 인정 트랙의 최소 이동 거리(px, 720p) — 움직이지 않는 가장자리/반사 제거
    TRACK_MAX_EDGE_FRAC=0.6,  # 검출 프레임 중 이 비율 이상 화면 경계에 닿은 트랙 제거 — 화면 밖에서 들어온 손/팔 등
    FEATURE_MASK_Y=0.35,   # 화면 높이의 이 비율 아래(설비 영역)에서만 특징점 추출 → 사람 움직임 영향 최소화
    BG_FRAMES=60,          # 배경 중앙값 계산에 쓰는 최대 프레임 수
    STAB_MODEL="homography",  # 손떨림 보정 모델: homography | similarity(회전·이동·배율만, 큰 물체가 화면을 가릴 때 안정적)
    FEATURE_ENHANCE=0,     # 1 = 특징점 추출 전 CLAHE 대비 강화 (나뭇결 등 저대비 배경)
    MIN_TEXTURE=0,         # >0 이면 내부 평균 라플라시안(인쇄·윤곽 무늬)이 이 값보다 작은 덩어리(투명 필름 반사) 제외
    MIN_BRIGHT=0,          # >0 이면 덩어리 밝기(중앙값, 0~255)가 이 값보다 어두우면 제외 (흰 파우치 vs 손·필름)
    MIN_SIZE_FRAC=0.0,     # >0 이면 박스 긴 변 < 파우치 길이×이 값 인 프레임은 '잘린 박스'로 보고 속도 통계에서 제외
    BODY_REFINE=0,         # >0 이면 박스를 '파란 채널이 배경보다 이 값 이상 밝아진' 흰 몸통 영역으로 다듬음 (필름 꼬리 제외)
    GAIN_COMP=0,           # 1 = 프레임별 자동노출(밝기) 변화 보정 후 배경 차분
)

# 색상 (BGR). 데이터 시리즈 1색 + 텍스트/보조선은 무채색
C_SERIES = (224, 125, 37)     # #257de0 (blue)
C_ACCENT = (48, 114, 244)     # #f47230 (orange) – 카운팅 이벤트
C_ROI = (0, 184, 0)
C_TEXT = (25, 25, 25)
C_TEXT2 = (102, 102, 102)
C_GRID = (225, 225, 225)
TRACK_COLORS = [(224, 125, 37), (48, 114, 244), (148, 184, 0), (0, 166, 242), (172, 127, 238), (23, 138, 0)]
JPG = [cv2.IMWRITE_JPEG_QUALITY, 95]


def odd(v):
    v = max(1, int(round(v)))
    return v if v % 2 else v + 1


# ----------------------------------------------------------------------------------------------
# 0) 영상 로드 (HDR 톤매핑 포함)
# ----------------------------------------------------------------------------------------------
_M2020_TO_709 = np.array([[1.6605, -0.5876, -0.0728],
                          [-0.1246, 1.1329, -0.0083],
                          [-0.0182, -0.1006, 1.1187]], np.float32)
_LUMA2020 = np.array([0.2627, 0.6780, 0.0593], np.float32)


def _yuv_planes(f):
    """PyAV yuv420p 프레임 → (Y, U, V) float32, 크로마는 풀해상도로 업샘플."""
    W, H = f.width, f.height
    p = [np.frombuffer(f.planes[i], np.uint8).reshape(-1, f.planes[i].line_size) for i in range(3)]
    Y = p[0][:H, :W].astype(np.float32)
    U = cv2.resize(p[1][:(H + 1) // 2, :(W + 1) // 2].astype(np.float32), (W, H))
    V = cv2.resize(p[2][:(H + 1) // 2, :(W + 1) // 2].astype(np.float32), (W, H))
    return Y, U, V


def _hdr_signal_rgb(f, full_range):
    """BT.2020 YUV → 비선형 R'G'B' (0~1). 이 값이 HLG/PQ '신호' 그대로."""
    Y, U, V = _yuv_planes(f)
    if full_range:
        Y, Cb, Cr = Y / 255.0, (U - 128) / 255.0, (V - 128) / 255.0
    else:
        Y, Cb, Cr = (Y - 16) / 219.0, (U - 128) / 224.0, (V - 128) / 224.0
    return np.stack([Y + 1.4746 * Cr, Y - 0.16455 * Cb - 0.57135 * Cr, Y + 1.8814 * Cb], -1).clip(0, 1)


def _tonemap_to_sdr(rgb, trc, sdr_white_nits=203.0, knee=0.8):
    """HDR 신호 → SDR sRGB (BGR uint8). 1.0 = 1000nit 디스플레이 기준, SDR 흰색 = sdr_white_nits."""
    if trc == 18:  # HLG: 역 OETF → OOTF(γ=1.2, 1000nit)
        a, b, c = 0.17883277, 0.28466892, 0.55991073
        E = np.where(rgb <= 0.5, rgb * rgb / 3.0, (np.exp((rgb - c) / a) + b) / 12.0).astype(np.float32)
        Ys = np.maximum(E @ _LUMA2020, 1e-6)[..., None]
        D = E * np.power(Ys, 0.2)
    else:          # PQ (SMPTE ST 2084): EOTF → nit / 1000
        m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
        p = np.power(rgb, 1 / m2)
        D = (np.power(np.maximum(p - c1, 0) / (c2 - c3 * p), 1 / m1) * 10.0).astype(np.float32)
    D = (D @ _M2020_TO_709.T).clip(0, None) * (1000.0 / sdr_white_nits)
    m = D.max(-1, keepdims=True)  # 색상 유지하며 하이라이트만 부드럽게 압축
    mm = np.where(m > knee, knee + (1 - knee) * (1 - np.exp(-(m - knee) / (1 - knee))), m)
    D = (D * (mm / np.maximum(m, 1e-6))).clip(0, 1)
    s = np.where(D <= 0.0031308, 12.92 * D, 1.055 * np.power(D, 1 / 2.4) - 0.055)
    return (s[..., ::-1] * 255 + 0.5).astype(np.uint8)


def _hlg_compat_sdr(rgb):
    """HLG 하위호환 렌더링: HLG 신호를 SDR 감마(BT.1886 γ2.4) 신호로 해석하고 색역만 BT.2020→BT.709 변환.
    HLG 는 SDR 화면에서 그대로 보여도 자연스럽게 설계된 규격이라 밝은 영역 디테일이 그대로 남음."""
    L = (np.power(rgb, 2.4) @ _M2020_TO_709.T).clip(0, 1)
    return (np.power(L, 1 / 2.4)[..., ::-1] * 255 + 0.5).astype(np.uint8)


def load_video(path, sdr_white_nits=203.0, hdr_mode="auto"):
    """반환: (표시용 프레임들, 검출용 프레임들, fps, 설명 문자열). SDR 이면 두 리스트가 같은 객체.
    hdr_mode: auto(HLG→compat, PQ→tonemap) | compat | tonemap"""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    try:
        import av
        with av.open(path) as c:
            cc = c.streams.video[0].codec_context
            trc, full_range = int(cc.color_trc or 0), int(cc.color_range or 0) == 2
    except Exception:
        av, trc, full_range = None, 0, False

    if av is not None and trc in (16, 18):  # HDR (16 = PQ, 18 = HLG)
        mode = hdr_mode if hdr_mode != "auto" else ("compat" if trc == 18 else "tonemap")
        if trc == 16:
            mode = "tonemap"  # PQ 신호는 그대로 보면 어둡고 평탄 → 항상 톤매핑
        disp, ana = [], []
        with av.open(path) as c:
            st = c.streams.video[0]
            fps = float(st.average_rate or st.guessed_rate or 30)
            for f in c.decode(video=0):
                rgb = _hdr_signal_rgb(f, full_range)
                d = _hlg_compat_sdr(rgb) if mode == "compat" else _tonemap_to_sdr(rgb, trc, sdr_white_nits)
                a = (rgb[..., ::-1] * 255 + 0.5).astype(np.uint8)
                rot = int(getattr(f, "rotation", 0) or 0) % 360
                if rot:
                    k = {90: 1, 180: 2, 270: 3}[rot]
                    d, a = np.ascontiguousarray(np.rot90(d, k)), np.ascontiguousarray(np.rot90(a, k))
                disp.append(d)
                ana.append(a)
        kind = f"HDR {'HLG' if trc == 18 else 'PQ'} -> SDR ({mode})"
        return disp, ana, fps, kind

    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, frames, fps, "SDR"


# ----------------------------------------------------------------------------------------------
# 고화질 영상 저장 (H.264 CRF 18 — 실패 시 OpenCV mp4v)
# ----------------------------------------------------------------------------------------------
class VideoWriterHQ:
    def __init__(self, path, fps, w, h, crf=18):
        self.cv = None
        try:
            import av
            self.c = av.open(path, "w")
            self.s = self.c.add_stream("libx264", rate=Fraction(fps).limit_denominator(1001))
            self.cc = self.s.codec_context
            self.cc.width, self.cc.height, self.cc.pix_fmt = w - w % 2, h - h % 2, "yuv420p"
            self.cc.options = {"crf": str(crf), "preset": "medium"}
            self.s.codec_context.color_primaries = 1   # BT.709 태그
            self.s.codec_context.color_trc = 1
            self.s.codec_context.colorspace = 1
            self.av = av
        except Exception as e:
            print(f"[warn] H.264 writer unavailable ({e}); falling back to mp4v")
            self.cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    def write(self, bgr):
        if self.cv is not None:
            self.cv.write(bgr)
            return
        img = bgr[:self.cc.height, :self.cc.width]
        frame = self.av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="bgr24")
        frame = frame.reformat(format="yuv420p", dst_colorspace="ITU709")
        for p in self.s.encode(frame):
            self.c.mux(p)

    def close(self):
        if self.cv is not None:
            self.cv.release()
            return
        for p in self.s.encode():
            self.c.mux(p)
        self.c.close()


# ----------------------------------------------------------------------------------------------
# ROI 설정 (영상별 JSON) + OpenCV 설정 창
# ----------------------------------------------------------------------------------------------
def default_roi_path(video):
    return os.path.splitext(video)[0] + ".roi.json"


def auto_roi(frame_w, frame_h, ref_frame, path):
    """ROI 파일이 없을 때: 화면 전체를 검출 영역으로, 왼쪽 10% 지점을 출구(카운팅) 선으로 하는 기본 설정 생성.
    파라미터는 테이블 위 파우치(ex1~ex4) 기준. 컨베이어처럼 영역이 정해진 경우는 --setup-roi 로 지정 권장."""
    xe = int(frame_w * 0.1)
    roi = dict(ref_frame=ref_frame, frame_size=[frame_w, frame_h], auto=True,
               rois={"table": [[xe, 0], [frame_w, 0], [frame_w, frame_h], [xe, frame_h]],
                     "exit": [[0, 0], [xe, 0], [xe, frame_h], [0, frame_h]]},
               count_line=[[xe, 0], [xe, frame_h]], count_to="exit",
               params=dict(MIN_AREA=8000, MAX_AREA=80000, TRACK_GATE=300, DIFF_THRESH=25, DIFF_THRESH_LOW=12,
                           BODY_OPEN=41, STAB_MODEL="similarity", FEATURE_MASK_Y=0, FEATURE_ENHANCE=1))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(roi, f, indent=2)
    return roi


def load_roi(path):
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    return r


def setup_roi(frames, init_ref, path, win="ROI setup"):
    """OpenCV 창에서 ROI 를 마우스로 지정해 JSON 저장. 반환: roi dict 또는 None(취소)."""
    n = len(frames)
    h, w = frames[0].shape[:2]
    k = min(1600 / w, 900 / h, 1.0)
    steps = [("conveyor", "polygon"), ("checkweigher", "polygon"), ("count_line", "line")]
    pts = {name: [] for name, _ in steps}
    st = dict(step=0, ref=min(init_ref, n - 1))

    def on_mouse(ev, x, y, flags, _):
        name, kind = steps[st["step"]]
        if ev == cv2.EVENT_LBUTTONDOWN:
            if kind == "line" and len(pts[name]) >= 2:
                pts[name] = []
            pts[name].append((int(x / k), int(y / k)))
        elif ev == cv2.EVENT_RBUTTONDOWN and pts[name]:
            pts[name].pop()

    def on_frame(v):
        st["ref"] = v

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    cv2.createTrackbar("ref frame", win, st["ref"], n - 1, on_frame)
    guide = {
        "conveyor": "1/3  conveyor: click the corners of the white belt surface, ENTER",
        "checkweigher": "2/3  checkweigher: click the corners of the weighing belt, ENTER",
        "count_line": "3/3  count line: click 2 points on the conveyor->checkweigher boundary, ENTER = save",
    }
    result = None
    while True:
        img = cv2.resize(frames[st["ref"]], (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        for name, kind in steps:
            p = (np.array(pts[name]) * k).astype(np.int32)
            col = C_ACCENT if kind == "line" else C_ROI
            if len(p):
                cv2.polylines(img, [p], kind == "polygon" and len(p) > 2, col, 2, cv2.LINE_AA)
                for q in p:
                    cv2.circle(img, tuple(int(v) for v in q), 4, col, -1, cv2.LINE_AA)
                put_label(img, name, p[0] + (0, -6), bg=col)
        name, kind = steps[st["step"]]
        cv2.rectangle(img, (0, 0), (img.shape[1], 60), (40, 40, 40), -1)
        cv2.putText(img, guide[name], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "L-click add   R-click/Backspace undo   R reset step   ESC cancel   "
                    "(slider: pick a frame where the belt is clearly visible)", (10, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.imshow(win, img)
        key = cv2.waitKey(30)
        if key == 27:
            break
        if key in (8, ord("u"), ord("U")) and pts[name]:
            pts[name].pop()
        elif key in (ord("r"), ord("R")):
            pts[name] = []
        elif key in (13, 10, 32):
            need = 2 if kind == "line" else 3
            if len(pts[name]) < need:
                continue
            if st["step"] < len(steps) - 1:
                st["step"] += 1
            else:
                result = dict(ref_frame=st["ref"], frame_size=[w, h],
                              rois={"conveyor": pts["conveyor"], "checkweigher": pts["checkweigher"]},
                              count_line=pts["count_line"][:2])
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(result, f, indent=2)
                print(f"[info] ROI saved -> {path}")
                break
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyWindow(win)
    return result


# ----------------------------------------------------------------------------------------------
# 1) 손떨림 보정
# ----------------------------------------------------------------------------------------------
def estimate_homographies(frames, ref_idx, mask_y, model="homography", max_shift=0.15, enhance=False):
    """각 프레임 → 기준 프레임 호모그래피 (ORB + RANSAC).
    model="similarity" 이면 회전+이동+배율만 추정 (움직이는 물체가 화면을 많이 가릴 때 더 안정적).
    추정 결과가 화면 모서리를 대각선의 max_shift 이상 옮기면(=잘못된 정합) 직전 정상 값을 사용.
    enhance=True 이면 CLAHE + 낮은 FAST 임계값 (나뭇결처럼 대비가 약한 배경에서 특징점 확보)."""
    h, w = frames[0].shape[:2]
    orb = cv2.ORB_create(4000, fastThreshold=5) if enhance else cv2.ORB_create(4000)
    clahe = cv2.createCLAHE(3.0, (8, 8))
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    mask = np.zeros((h, w), np.uint8)
    mask[int(mask_y):, :] = 255
    gray = (lambda f: clahe.apply(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))) if enhance else \
        (lambda f: cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    kr, dr = orb.detectAndCompute(gray(frames[ref_idx]), mask)
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    lim = max_shift * np.hypot(w, h)
    Hs, bad = [], 0
    for f in frames:
        H = None
        k, d = orb.detectAndCompute(gray(f), mask)
        if d is not None and len(k) > 20:
            m = bf.match(d, dr)
            if len(m) > 20:
                src = np.float32([k[x.queryIdx].pt for x in m])
                dst = np.float32([kr[x.trainIdx].pt for x in m])
                if model == "similarity":
                    A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
                    Hc = None if A is None else np.vstack([A, [0, 0, 1]])
                else:
                    Hc, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
                if Hc is not None and inl is not None and int(inl.sum()) >= 15:
                    shift = np.abs(warp_pts(corners, Hc) - corners).max()
                    if np.isfinite(shift) and shift <= lim:
                        H = Hc
        if H is None:
            bad += 1
            H = Hs[-1].copy() if Hs else np.eye(3)
        Hs.append(H)
    if bad:
        print(f"[info] stabilization: {bad}/{len(frames)} frames unreliable -> reused neighbouring transform")
    return Hs


def warp_pts(pts, H):
    pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def median_background(frames, Hs, idx, size, strip=90):
    """정합된 프레임들의 픽셀 중앙값. 메모리 절약을 위해 가로 띠 단위로 계산."""
    w, h = size
    warped = np.stack([cv2.warpPerspective(frames[i], Hs[i], (w, h)) for i in idx])
    bg = np.empty(warped.shape[1:], np.uint8)
    for y in range(0, h, strip):
        bg[y:y + strip] = np.median(warped[:, y:y + strip], axis=0).astype(np.uint8)
    return bg


# ----------------------------------------------------------------------------------------------
# 3) Detector
# ----------------------------------------------------------------------------------------------
class ClassicalDetector:
    """안정화된 프레임 vs 중앙값 배경 차분으로 컨베이어 위 물체를 검출."""

    def __init__(self, background, rois, prm):
        self.k = odd(5)
        self.bg = cv2.GaussianBlur(background, (self.k, self.k), 0)
        self.prm = prm
        h, w = background.shape[:2]
        self.roi_mask = np.zeros((h, w), np.uint8)
        for poly in rois.values():
            cv2.fillPoly(self.roi_mask, [np.int32(poly)], 255)
        self.roi_mask = cv2.erode(self.roi_mask, np.ones((5, 5), np.uint8))
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        self.k_body = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(41), odd(41)))
        self.k_body_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    def __call__(self, stab_frame):
        cur = cv2.GaussianBlur(stab_frame, (self.k, self.k), 0)
        cur0 = cur
        roi = self.roi_mask > 0
        if self.prm.get("GAIN_COMP", 0):  # 자동노출 변화 보정: 채널별 밝기 비율(중앙값)을 배경에 맞춤
            valid = roi & (cur.min(axis=2) > 0)   # 정합 후 빈(검은) 영역 제외
            if valid.sum() > 1000:
                c = cur[valid].astype(np.float32)
                b = self.bg[valid].astype(np.float32)
                g = np.median((b + 1) / (c + 1), axis=0)
                cur = np.clip(cur.astype(np.float32) * g, 0, 255).astype(np.uint8)
        diff = cv2.absdiff(cur, self.bg).max(axis=2)
        hi = ((diff > self.prm["DIFF_THRESH"]) & roi).astype(np.uint8) * 255
        hi = cv2.morphologyEx(hi, cv2.MORPH_OPEN, self.k_open)
        lo = ((diff > self.prm["DIFF_THRESH_LOW"]) & roi).astype(np.uint8) * 255
        lo = cv2.morphologyEx(lo, cv2.MORPH_OPEN, self.k_open)
        lo = cv2.morphologyEx(lo, cv2.MORPH_CLOSE, self.k_close)
        # hysteresis: 씨앗(hi)을 포함하는 lo 연결요소만 남김
        nl, lab = cv2.connectedComponents(lo | hi)
        keep = np.zeros(nl, bool)
        keep[np.unique(lab[hi > 0])] = True
        keep[0] = False
        fg = (keep[lab] * 255).astype(np.uint8)
        if self.prm.get("BODY_OPEN", 0) > 0:  # 얇은 부착물(필름 띠 등) 잘라내고 몸통만 남김
            kb = odd(self.prm["BODY_OPEN"])
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kb, kb)))
        dets = []
        min_tex = self.prm.get("MIN_TEXTURE", 0)
        min_bright = self.prm.get("MIN_BRIGHT", 0)
        body_t = self.prm.get("BODY_REFINE", 0)
        lap = np.abs(cv2.Laplacian(cv2.cvtColor(stab_frame, cv2.COLOR_BGR2GRAY), cv2.CV_32F)) if min_tex > 0 else None
        for c in cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(c)
            if not (self.prm["MIN_AREA"] <= area <= self.prm["MAX_AREA"]):
                continue
            x, y, w, h = cv2.boundingRect(c)
            inside = fg[y:y + h, x:x + w] > 0
            if lap is not None and lap[y:y + h, x:x + w][inside].mean() < min_tex:
                continue  # 인쇄/윤곽 무늬가 거의 없는 덩어리 = 투명 필름 반사 → 제외
            if min_bright > 0 and np.median(stab_frame[y:y + h, x:x + w].max(axis=2)[inside]) < min_bright:
                continue  # 어두운 덩어리 (손·팔, 나무가 비치는 필름) → 흰 파우치가 아님
            score = float(np.clip(diff[y:y + h, x:x + w][fg[y:y + h, x:x + w] > 0].mean() / 60.0, 0, 1))
            if body_t > 0:  # 흰 파우치 몸통만으로 박스 다듬기: 파란 채널이 배경보다 많이 밝아진 픽셀 (나무·필름은 조금만 밝아짐)
                rise = cur0[y:y + h, x:x + w, 0].astype(np.int16) - self.bg[y:y + h, x:x + w, 0].astype(np.int16)
                bm = ((rise > body_t) & inside).astype(np.uint8) * 255
                bm = cv2.morphologyEx(bm, cv2.MORPH_CLOSE, self.k_body_close)   # 인쇄(남색 띠·글자) 구멍 메우기
                bm = cv2.morphologyEx(bm, cv2.MORPH_OPEN, self.k_body)          # 필름 꼬리·반사 줄무늬 제거
                n_, lab_, st_, _ = cv2.connectedComponentsWithStats(bm)
                if n_ > 1:
                    j = 1 + int(np.argmax(st_[1:, cv2.CC_STAT_AREA]))
                    if st_[j, cv2.CC_STAT_AREA] >= self.prm["MIN_AREA"] / 2:
                        bx, by, bw, bh = st_[j, :4]
                        x, y, w, h = x + bx, y + by, bw, bh
            dets.append((x, y, x + w, y + h, score))
        return dets, fg


class YoloDetector:
    """학습된 Ultralytics YOLO 가중치 사용. 원본 프레임에서 검출 후 기준 좌표계로 변환."""

    def __init__(self, weights, conf=0.25):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf = conf

    def __call__(self, frame, H, ps):
        r = self.model.predict(frame, conf=self.conf, verbose=False)[0]
        dets = []
        for (x1, y1, x2, y2), s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            p = warp_pts(np.array([(x1, y1), (x2, y1), (x2, y2), (x1, y2)]) * ps, H)
            dets.append((*p.min(0), *p.max(0), float(s)))
        return dets


# ----------------------------------------------------------------------------------------------
# 4) Tracker (등속 모델 + 헝가리안 매칭)
# ----------------------------------------------------------------------------------------------
class Track:
    def __init__(self, tid, box, frame_idx):
        self.id = tid
        self.box = np.array(box[:4], float)
        self.vel = np.zeros(2)
        self.hits, self.miss = 1, 0
        self.first, self.last = frame_idx, frame_idx
        self.trail = [(frame_idx, *self.center())]   # (frame, cx, cy)
        self.raw = np.array(box[:4], float)          # 마지막으로 검출된 원래 박스 (스무딩 없음, 속도 측정용)

    def center(self):
        return np.array([(self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2])

    def predict(self):
        self.box[[0, 2]] += self.vel[0]
        self.box[[1, 3]] += self.vel[1]

    def update(self, box, frame_idx):
        prev = self.center()
        self.raw = np.array(box[:4], float)
        self.box = 0.3 * self.box + 0.7 * self.raw if self.miss == 0 else self.raw.copy()
        self.vel = 0.5 * self.vel + 0.5 * (self.center() - prev)
        self.hits += 1
        self.miss = 0
        self.last = frame_idx
        self.trail.append((frame_idx, *self.center()))


class CentroidTracker:
    def __init__(self, gate, max_age, min_hits):
        self.gate, self.max_age, self.min_hits = gate, max_age, min_hits
        self.tracks, self.next_id = [], 1
        self.all_tracks = {}

    def step(self, dets, frame_idx):
        for t in self.tracks:
            t.predict()
        if self.tracks and dets:
            tc = np.array([t.center() for t in self.tracks])
            dc = np.array([((d[0] + d[2]) / 2, (d[1] + d[3]) / 2) for d in dets])
            cost = np.linalg.norm(tc[:, None] - dc[None], axis=2)
            rows, cols = linear_sum_assignment(cost)
            matched = [(r, c) for r, c in zip(rows, cols) if cost[r, c] < self.gate]
        else:
            matched = []
        mt = {r for r, _ in matched}
        md = {c for _, c in matched}
        for r, c in matched:
            self.tracks[r].update(dets[c], frame_idx)
        for i, t in enumerate(self.tracks):
            if i not in mt:
                t.miss += 1
        for j, d in enumerate(dets):
            if j not in md:
                self.tracks.append(Track(self.next_id, d, frame_idx))
                self.next_id += 1
        self.tracks = [t for t in self.tracks if t.miss <= self.max_age]
        confirmed = [t for t in self.tracks if t.hits >= self.min_hits]
        for t in confirmed:
            self.all_tracks[t.id] = t
        return confirmed


def relabel(tracks_dict):
    """확정된 트랙만 1,2,3... 순서로 표시 ID 부여 (미확정 후보 때문에 번호가 튀는 것 방지)."""
    return {tid: i + 1 for i, tid in enumerate(sorted(tracks_dict))}


def line_side(p, a, b):
    return np.sign((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))


# ----------------------------------------------------------------------------------------------
# 속도 측정
# ----------------------------------------------------------------------------------------------
class SpeedCalib:
    """기준(처리) 좌표 px → 측정 단위 변환.
    ROI JSON 의 "calibration" 또는 CLI 로 지정 (우선순위: CLI > JSON):
      {"mm_per_px": 0.33}                      : 원본 해상도 1px 의 실제 길이(mm) — 위에서 찍은 영상용
      {"pouch_length_mm": 150}                 : 파우치 실제 길이로 자동 환산 — 위에서 찍은 영상용
      {"pouch_length_mm": 175, "pouch_length_px": 720}
                                               : 파우치 길이를 원본 px 로 직접 잰 값 (자동 추정이 필름·반사로 흔들릴 때)
      {"plane": {"quad": [[x,y]x4], "length_mm": L, "width_mm": W}}
                                               : 벨트 위 사각형 4점(진행방향 p0→p1, 폭 p1→p2)으로 원근 보정
    없으면 원본 해상도 기준 px/s."""

    def __init__(self, roi, rs, mm_per_px=None, pouch_length_mm=None):
        cal = dict(roi.get("calibration", {}))
        if mm_per_px:
            cal = {"mm_per_px": mm_per_px}
        if pouch_length_mm:
            cal = {"pouch_length_mm": pouch_length_mm}
        self.H, self.k, self.pouch_mm, self.len_proc = None, 1.0 / rs, None, None
        self.unit, self.desc = "px/s", "pixels (original resolution, no calibration)"
        if "plane" in cal:
            pl = cal["plane"]
            quad = np.float32([(x * rs, y * rs) for x, y in pl["quad"]])
            L, W = float(pl["length_mm"]), float(pl["width_mm"])
            self.H = cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [L, 0], [L, W], [0, W]]))
            self.unit, self.desc = "mm/s", f"plane homography ({L:g} x {W:g} mm)"
        elif "mm_per_px" in cal:
            self.k = float(cal["mm_per_px"]) / rs
            self.unit, self.desc = "mm/s", f"{cal['mm_per_px']:g} mm/px"
        elif "pouch_length_mm" in cal and "pouch_length_px" in cal:   # 깨끗한 프레임에서 잰 파우치 길이(원본 px)
            mpp = float(cal["pouch_length_mm"]) / float(cal["pouch_length_px"])
            self.k = mpp / rs
            self.len_proc = float(cal["pouch_length_px"]) * rs
            self.unit, self.desc = "mm/s", (f"pouch {cal['pouch_length_mm']:g} mm = {cal['pouch_length_px']:g} px "
                                            f"(measured) -> {mpp:.4f} mm/px")
        elif "pouch_length_mm" in cal:
            self.pouch_mm = float(cal["pouch_length_mm"])
            self.unit = "mm/s"

    def fit_pouch(self, long_sides_px):
        """pouch_length_mm 보정: 덜 번진(느린) 프레임의 박스 긴 변(px)으로 mm/px 산출."""
        if self.pouch_mm is None or not len(long_sides_px):
            return
        px = float(np.median(long_sides_px))
        self.k = self.pouch_mm / px
        self.desc = f"pouch length {self.pouch_mm:g} mm = {px:.0f} proc-px -> {self.k:.3f} mm/proc-px"

    def to_unit(self, pts):
        pts = np.asarray(pts, np.float32).reshape(-1, 2)
        return warp_pts(pts, self.H) if self.H is not None else pts * self.k


def _back_diff(fr, P, n, fps):
    """프레임 fr[k] 의 값과 n 프레임 전 값의 차이 / 경과시간. n 프레임 전이 검출 누락이면
    그보다 이전(최대 2n 전)의 가장 가까운 실측 프레임 사용. 반환: (변화율, 기준 인덱스(-1=없음))"""
    idx = {int(f): k for k, f in enumerate(fr)}
    out = np.full((len(fr),) + P.shape[1:], np.nan)
    src = np.full(len(fr), -1)
    for k, f in enumerate(fr):
        for g in range(int(f) - n, int(f) - 2 * n - 1, -1):
            if g in idx:
                j = idx[g]
                out[k] = (P[k] - P[j]) / ((f - g) / fps)
                src[k] = j
                break
    return out, src


def _fill_nan(x):
    """앞부분 등 계산 불가(nan) 값은 가장 가까운 값으로 채움 (표시용)."""
    x = np.asarray(x, float).copy()
    ok = ~np.isnan(x)
    if ok.any() and not ok.all():
        x[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), x[ok])
    return np.nan_to_num(x)


def measure_speeds(per_frame, tracks, Hd_all, rois, calib, fps, size, n_frames=1, edge_px=3, min_size_frac=0.0):
    """트랙별 프레임 단위 속도. 검출된 원래 박스 중심(스무딩 없음)을 사용.
      sp1/sp2/sp3 : 1·2·3 프레임 간격 속도 (단위/s)
      disp        : 직전 프레임 대비 이동거리 (단위/프레임)
      speed       : 표시·통계용 = n_frames 간격 속도, accel = 그 속도의 n_frames 간격 변화율
      valid       : 두 끝점 박스가 모두 화면 경계에 닿지 않음
                    (min_size_frac>0 이면 박스 긴 변이 파우치 길이의 그 비율 이상 = 잘리지 않은 박스일 것)"""
    w, h = size
    samples = {tid: [] for tid in tracks}
    for i, p in enumerate(per_frame):
        for tid, box, _, miss, raw in p["tracks"]:
            if miss == 0 and tid in samples:
                samples[tid].append((i, raw.copy()))

    def edge_ok(i, b):
        fb = warp_pts([(b[0], b[1]), (b[2], b[3])], Hd_all[i])
        return fb[:, 0].min() > edge_px and fb[:, 0].max() < w - edge_px and \
            fb[:, 1].min() > edge_px and fb[:, 1].max() < h - edge_px

    # pouch_length 보정: 경계에 안 닿은 박스 중 느린(덜 번진) 절반의 긴 변
    if calib.pouch_mm is not None:
        sides, spd = [], []
        for tid, sm in samples.items():
            if len(sm) < 2:
                continue
            fr = np.array([s[0] for s in sm])
            c = np.array([((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for _, b in sm])
            v, _ = _back_diff(fr, c, 1, fps)
            v = _fill_nan(np.hypot(v[:, 0], v[:, 1]))
            for (i, b), vv in zip(sm, v):
                if edge_ok(i, b):
                    sides.append(max(b[2] - b[0], b[3] - b[1]))
                    spd.append(vv)
        if sides:
            order = np.argsort(spd)[:max(1, len(spd) // 2)]
            calib.fit_pouch(np.array(sides)[order])

    res = {}
    for tid, sm in samples.items():
        if len(sm) < 2:
            continue
        fr = np.array([s[0] for s in sm])
        c = np.array([((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for _, b in sm])
        P = calib.to_unit(c)
        eok = np.array([edge_ok(i, b) for i, b in sm])
        if min_size_frac > 0:   # 반사·가림으로 일부만 검출된(잘린) 박스는 중심이 덜 움직이므로 제외
            ls = np.array([max(b[2] - b[0], b[3] - b[1]) for _, b in sm])
            L = calib.len_proc if calib.len_proc else (np.percentile(ls[eok], 75) if eok.any() else 0)
            if L:
                eok &= ls >= min_size_frac * L
        sp, src = {}, {}
        for nn in (1, 2, 3):
            v, sj = _back_diff(fr, P, nn, fps)
            sp[nn], src[nn] = np.hypot(v[:, 0], v[:, 1]), sj
        N = n_frames
        if N not in sp:
            v, sj = _back_diff(fr, P, N, fps)
            sp[N], src[N] = np.hypot(v[:, 0], v[:, 1]), sj
        vp, _ = _back_diff(fr, c, N, fps)                       # 화살표용 (처리 좌표 px/s)
        acc, _ = _back_diff(fr, _fill_nan(sp[N])[:, None], N, fps)
        valid = np.array([eok[k] and src[N][k] >= 0 and eok[src[N][k]] for k in range(len(fr))])
        zone = []
        for cc in c:
            z = "-"
            for name, poly in rois.items():
                if cv2.pointPolygonTest(np.float32(poly), (float(cc[0]), float(cc[1])), False) >= 0:
                    z = name
                    break
            zone.append(z)
        allf = np.arange(fr[0], fr[-1] + 1)
        it = lambda y: np.interp(allf, fr, _fill_nan(y))
        res[tid] = dict(frames=allf, det=np.isin(allf, fr), n=N,
                        speed=it(sp[N]), accel=it(acc[:, 0]),
                        sp1=it(sp[1]), sp2=it(sp[2]), sp3=it(sp[3]), disp=it(sp[1]) / fps,
                        raw_ok={k: np.isin(allf, fr[~np.isnan(sp[k])]) for k in (1, 2, 3)},
                        vpx=it(vp[:, 0]), vpy=it(vp[:, 1]),
                        pos=np.stack([np.interp(allf, fr, P[:, 0]), np.interp(allf, fr, P[:, 1])], 1),
                        valid=np.interp(allf, fr, valid.astype(float)) > 0.5,
                        zone=[zone[int(np.argmin(np.abs(fr - f)))] for f in allf])
    return res


def speed_segments(speeds, disp_id, fps, seg_s):
    """구간 통계: 시간 구간(seg_s 초) + 영역(zone) 구간. 유효(valid)·실측(det) 프레임만 사용."""
    rows = []
    for tid, d in speeds.items():
        m = d["valid"] & d["det"]
        t = d["frames"] / fps
        b0 = np.floor(t[0] / seg_s) * seg_s
        for s in np.arange(b0, t[-1] + 1e-9, seg_s):
            k = m & (t >= s - 1e-9) & (t < s + seg_s - 1e-9)
            if k.any():
                rows.append(dict(track_id=disp_id[tid], type="time", name=f"{s:.2f}-{s + seg_s:.2f}s",
                                 t_start=round(float(t[k][0]), 3), t_end=round(float(t[k][-1]), 3), n=int(k.sum()),
                                 mean=round(float(d["speed"][k].mean()), 1), max=round(float(d["speed"][k].max()), 1),
                                 min=round(float(d["speed"][k].min()), 1),
                                 mean_accel=round(float(d["accel"][k].mean()), 1)))
        zs = d["zone"]
        start = 0
        for i in range(1, len(zs) + 1):
            if i == len(zs) or zs[i] != zs[start]:
                k = np.zeros(len(zs), bool)
                k[start:i] = True
                k &= m
                if k.any():
                    rows.append(dict(track_id=disp_id[tid], type="zone", name=zs[start],
                                     t_start=round(float(t[start]), 3), t_end=round(float(t[i - 1]), 3),
                                     n=int(k.sum()), mean=round(float(d["speed"][k].mean()), 1),
                                     max=round(float(d["speed"][k].max()), 1), min=round(float(d["speed"][k].min()), 1),
                                     mean_accel=round(float(d["accel"][k].mean()), 1)))
                start = i
    return rows


def speed_at(speeds, tid, i):
    """프레임 i 에서 트랙 tid 의 속도 정보 (없으면 None)."""
    d = speeds.get(tid)
    if d is None or not (d["frames"][0] <= i <= d["frames"][-1]):
        return None
    j = i - d["frames"][0]
    return dict(speed=d["speed"][j], accel=d["accel"][j], vpx=d["vpx"][j], vpy=d["vpy"][j],
                valid=bool(d["valid"][j]), zone=d["zone"][j], disp=d["disp"][j], n=d["n"])


# ----------------------------------------------------------------------------------------------
# 그리기 (u = 해상도 배율: 720p 기준 1.0)
# ----------------------------------------------------------------------------------------------
def put_label(img, text, org, fg=(255, 255, 255), bg=(40, 40, 40), scale=0.55, thick=1, u=1.0):
    scale, thick = scale * u, max(1, int(round(thick * u)))
    (tw, th), b = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = int(org[0]), int(org[1])
    pad = int(4 * u)
    cv2.rectangle(img, (x, y - th - 2 * pad + 2), (x + tw + 2 * pad, y + b - 2), bg, -1)
    cv2.putText(img, text, (x + pad, y - pad), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thick, cv2.LINE_AA)


def draw_frame(frame, Hd, rois, count_line, tracks, disp_id, t_sec, count, raw_dets, u, speeds=None, fi=0,
               unit="px/s"):
    """Hd: 기준(처리) 좌표 → 이 프레임의 표시 해상도 좌표. speeds 가 있으면 속도 라벨/화살표 표시."""
    speeds = speeds or {}
    out = frame.copy()
    t1, t2 = max(1, round(u)), max(2, round(2 * u))
    for name, poly in rois.items():
        p = warp_pts(poly, Hd).astype(np.int32)
        cv2.polylines(out, [p], True, C_ROI, t1, cv2.LINE_AA)
        put_label(out, name, p[0] + (0, -2), bg=(0, 120, 0), scale=0.45, u=u)
    line = warp_pts(count_line, Hd).astype(int)
    cv2.line(out, tuple(line[0]), tuple(line[1]), C_ACCENT, t2, cv2.LINE_AA)
    for d in raw_dets:  # 원시 검출(얇은 회색)
        p = warp_pts([(d[0], d[1]), (d[2], d[1]), (d[2], d[3]), (d[0], d[3])], Hd).astype(np.int32)
        cv2.polylines(out, [p], True, (160, 160, 160), t1, cv2.LINE_AA)
    for t in tracks:
        did = disp_id[t.id]
        col = TRACK_COLORS[(did - 1) % len(TRACK_COLORS)]
        b = t.box
        p = warp_pts([(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])], Hd).astype(np.int32)
        cv2.polylines(out, [p], True, col, t1 if t.coasting else t2, cv2.LINE_AA)
        tr = warp_pts(t.trail[-30:], Hd).astype(np.int32)
        cv2.polylines(out, [tr], False, col, t2, cv2.LINE_AA)
        sp = speed_at(speeds, t.id, fi)
        lab = f"pouch #{did}" + (" (pred)" if t.coasting else "")
        if sp is not None:
            lab += f"  {sp['speed']:.0f} {unit}  ({sp['disp']:.1f} {unit.split('/')[0]}/frame)" + \
                ("" if sp["valid"] else " (unreliable)")
            c0 = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
            c1 = c0 + np.array([sp["vpx"], sp["vpy"]]) * 0.1    # 0.1초(30fps 기준 3프레임) 뒤 예상 위치까지 화살표
            q = warp_pts([c0, c1], Hd).astype(int)
            if np.hypot(*(q[1] - q[0])) > 4:
                cv2.arrowedLine(out, tuple(q[0]), tuple(q[1]), (0, 215, 255), t2 + 1, cv2.LINE_AA, tipLength=0.25)
        put_label(out, lab, p.min(0), bg=col, u=u)
    hud_h = 64
    sp_lines = []
    for t in tracks:
        sp = speed_at(speeds, t.id, fi)
        if sp is not None:
            sp_lines.append(f"#{disp_id[t.id]} {sp['speed']:.0f} {unit} [{sp['n']}f]  "
                            f"{sp['disp']:.1f} {unit.split('/')[0]}/frame  [{sp['zone']}]")
    hud_w = 330
    if sp_lines:
        hud_h = 64 + 26 * len(sp_lines)
        hud_w = max(330, 12 + 11 * max(len(x) for x in sp_lines))
    cv2.rectangle(out, (0, 0), (int(hud_w * u), int(hud_h * u)), (255, 255, 255), -1)
    for k, line in enumerate(sp_lines):
        cv2.putText(out, line, (int(10 * u), int((82 + 26 * k) * u)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * u, C_TEXT,
                    max(1, round(u)), cv2.LINE_AA)
    cv2.putText(out, f"t = {t_sec:5.2f} s", (int(10 * u), int(26 * u)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * u,
                C_TEXT, t2, cv2.LINE_AA)
    cv2.putText(out, f"tracks: {len(tracks)}   count: {count}", (int(10 * u), int(54 * u)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65 * u, C_TEXT, t2, cv2.LINE_AA)
    return out


def draw_timeline(width, n_frames, fps, fg_area, spans, count_events, u=1.0, speeds=None, disp_id=None,
                  unit="px/s"):
    """타임라인: (상) 프레임별 ROI 전경 면적, (중) 속도, (하) 트랙 수명 막대. 반환: (이미지, x_of 함수)."""
    S = lambda v: int(round(v * u))
    H1, H2, ml, mr, mt = S(170), S(80), S(70), S(20), S(34)
    H3 = S(150) if speeds else 0
    G3 = S(34) if speeds else 0
    t1 = max(1, round(u))
    img = np.full((mt + H1 + G3 + H3 + S(30) + H2 + S(40), width, 3), 255, np.uint8)
    pw = width - ml - mr
    x_of = lambda f: int(ml + pw * f / max(n_frames - 1, 1))
    txt = lambda s, org, sc, col=C_TEXT: cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, sc * u, col, t1,
                                                     cv2.LINE_AA)
    txt("Foreground area in conveyor ROI per frame (px, 720p scale)", (ml, S(22)), 0.55)
    top, bot = mt, mt + H1
    vmax = int(np.ceil(max(max(fg_area), 1) / 1000.0) * 1000)
    for k in range(5):
        v = vmax * k / 4
        y = int(bot - H1 * v / vmax)
        cv2.line(img, (ml, y), (ml + pw, y), C_GRID, 1)
        txt(f"{int(v)}", (S(6), y + S(4)), 0.4, C_TEXT2)
    y0 = bot + G3 + H3 + S(30)                     # 트랙 수명 패널 시작 (속도 패널이 있으면 그 아래)
    for s in range(int(np.ceil(n_frames / fps)) + 1):
        f = int(round(s * fps))
        if f < n_frames:
            x = x_of(f)
            cv2.line(img, (x, top), (x, y0 + H2), (200, 200, 200), 1)
            txt(f"{s}s", (x - S(8), y0 + H2 + S(18)), 0.45, C_TEXT2)
    bw = max(1, int(pw / n_frames) - 2)
    for f, a in enumerate(fg_area):
        if a > 0:
            x = x_of(f)
            cv2.rectangle(img, (x - bw // 2, int(bot - H1 * a / vmax)), (x + bw // 2, bot), C_SERIES, -1)
    cv2.line(img, (ml, bot), (ml + pw, bot), C_TEXT2, 1)
    if speeds:  # 속도 패널 (단일 축, 트랙별 색, 화면 경계 구간은 회색)
        st_top = bot + G3
        st_bot = st_top + H3
        txt(f"Speed ({unit})  - grey: unreliable (box at frame edge or clipped)", (ml, st_top - S(10)), 0.5)
        allv = np.concatenate([d["speed"][d["valid"]] for d in speeds.values()] or [np.zeros(1)])
        smax = float(allv.max()) if allv.size else 1.0
        step = 10 ** np.floor(np.log10(max(smax, 1e-6)))
        smax = float(np.ceil(smax / step) * step) or 1.0
        for k in range(5):
            v = smax * k / 4
            y = int(st_bot - H3 * v / smax)
            cv2.line(img, (ml, y), (ml + pw, y), C_GRID, 1)
            txt(f"{v:.0f}", (S(6), y + S(4)), 0.4, C_TEXT2)
        for tid, d in speeds.items():
            col = TRACK_COLORS[(disp_id[tid] - 1) % len(TRACK_COLORS)]
            pts = [(x_of(f), int(st_bot - H3 * min(v, smax) / smax)) for f, v in zip(d["frames"], d["speed"])]
            for (pa, pb), ok in zip(zip(pts, pts[1:]), d["valid"][1:] & d["valid"][:-1]):
                cv2.line(img, pa, pb, col if ok else (190, 190, 190), max(2, S(2)), cv2.LINE_AA)
            vv = np.where(d["valid"], d["speed"], -1)
            j = int(np.argmax(vv))
            if vv[j] >= 0:
                cv2.circle(img, pts[j], S(5), col, -1, cv2.LINE_AA)
                put_label(img, f"#{disp_id[tid]} max {vv[j]:.0f} {unit} @ {d['frames'][j] / fps:.2f}s",
                          (pts[j][0] + S(8), max(pts[j][1], st_top + S(16))), bg=col, scale=0.42, u=u)
        cv2.line(img, (ml, st_bot), (ml + pw, st_bot), C_TEXT2, 1)
    txt("Track lifetime", (ml, y0 - S(8)), 0.5)
    rowh = max(S(14), min(S(26), (H2 - S(10)) // max(len(spans), 1)))
    for i, (did, f0, f1) in enumerate(spans):
        y = y0 + S(6) + i * (rowh + S(4))
        col = TRACK_COLORS[(did - 1) % len(TRACK_COLORS)]
        cv2.rectangle(img, (x_of(f0), y), (x_of(f1), y + rowh), col, -1)
        txt(f"#{did}", (S(8), y + rowh - S(4)), 0.45)
        txt(f"{f0 / fps:.2f}-{f1 / fps:.2f}s", (x_of(f1) + S(6), y + rowh - S(4)), 0.42, C_TEXT2)
    for f, did in count_events:
        x = x_of(f)
        cv2.line(img, (x, top), (x, y0 + H2), C_ACCENT, max(2, round(2 * u)))
        put_label(img, f"count +1 (#{did}) @ {f / fps:.2f}s", (x + S(4), top + S(18)), bg=C_ACCENT, scale=0.45,
                  u=u)
    return img, x_of


# ----------------------------------------------------------------------------------------------
# 파우치 확대(줌) 시각화
# ----------------------------------------------------------------------------------------------
def build_zoom_targets(boxes_per_frame, fallback_per_frame, hold=12, smooth=5):
    """프레임별 줌 대상 (cx, cy, bw, bh). 파우치가 있으면 그 박스(여러 개면 합집합),
    없으면 마지막 위치를 hold 프레임 유지, 그 후엔 컨베이어 ROI. 이동평균으로 흔들림 완화."""
    tg, last, age = [], None, 0
    for boxes, fb in zip(boxes_per_frame, fallback_per_frame):
        if boxes:
            b = np.array([bx[1] for bx in boxes])
            last, age = (*b[:, :2].min(0), *b[:, 2:].max(0)), 0
            box = last
        else:
            age += 1
            box = last if (last is not None and age <= hold) else fb
        x1, y1, x2, y2 = box
        tg.append(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    tg = np.array(tg, float)
    if smooth > 1 and len(tg) > smooth:
        pad = np.pad(tg, ((smooth // 2, smooth // 2), (0, 0)), mode="edge")
        k = np.ones(smooth) / smooth
        tg = np.stack([np.convolve(pad[:, c], k, mode="valid") for c in range(4)], 1)
    return tg


_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


def render_zoom(raw, target, out_w, out_h, scale=1.0, tracks=(), fg=None, enhance=False, u=1.0):
    """raw 프레임에서 target 주변을 잘라 out_w x out_h 로 확대. 박스/라벨은 확대 후 그려서 선명하게.
    반환: (확대 이미지, 원본 좌표계의 crop 사각형 (x0, y0, cw, ch))"""
    H, W = raw.shape[:2]
    cx, cy, bw, bh = target
    pad = 2.2 if tracks else 1.1   # 파우치는 주변 맥락 포함, 없을 땐 컨베이어 영역을 꽉 차게
    cw = max(bw * pad, bh * pad * out_w / out_h, 160 * u) / scale
    cw = min(cw, W, H * out_w / out_h)
    ch = cw * out_h / out_w
    x0 = float(np.clip(cx - cw / 2, 0, W - cw))
    y0 = float(np.clip(cy - ch / 2, 0, H - ch))
    k = out_w / cw
    M = np.float32([[k, 0, -x0 * k], [0, k, -y0 * k]])
    interp = cv2.INTER_CUBIC if k >= 1 else cv2.INTER_AREA
    if k < 1:  # 축소는 INTER_AREA 가 warpAffine 에서 지원되지 않으므로 crop 후 resize
        z = cv2.resize(raw[int(y0):int(y0 + ch), int(x0):int(x0 + cw)], (out_w, out_h), interpolation=interp)
    else:
        z = cv2.warpAffine(raw, M, (out_w, out_h), flags=interp)
    if enhance:  # 흰 배경 위 반투명 파우치 대비 강화 (LAB 명도에 CLAHE)
        lab = cv2.cvtColor(z, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = _CLAHE.apply(lab[:, :, 0])
        z = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if fg is not None:  # 검출 마스크(배경 대비 변화 영역) 반투명 오버레이
        m = cv2.warpAffine(fg, M, (out_w, out_h), flags=cv2.INTER_NEAREST) > 0
        tint = z.copy()
        tint[m] = (0, 0, 255)
        z = cv2.addWeighted(tint, 0.35, z, 0.65, 0)
        cnts = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(z, cnts, -1, (0, 0, 255), max(1, round(u)), cv2.LINE_AA)
    lu = max(u * out_w / (1280 * u), 0.8)  # 라벨 크기: 출력 폭 기준
    for did, (bx1, by1, bx2, by2), coasting, *extra in tracks:
        col = TRACK_COLORS[(did - 1) % len(TRACK_COLORS)]
        p1 = (int((bx1 - x0) * k), int((by1 - y0) * k))
        p2 = (int((bx2 - x0) * k), int((by2 - y0) * k))
        cv2.rectangle(z, p1, p2, col, max(1, round(lu)) if coasting else max(2, round(2 * lu)), cv2.LINE_AA)
        put_label(z, f"pouch #{did}" + (" (pred)" if coasting else "") + f"  {bx2 - bx1:.0f}x{by2 - by1:.0f}px" +
                  (f"  {extra[0]}" if extra and extra[0] else ""),
                  (p1[0], max(p1[1], int(24 * lu))), bg=col, u=lu)
    tag = f"ZOOM x{k:.1f}" + ("  +enhance" if enhance else "") + ("  +mask" if fg is not None else "")
    put_label(z, tag, (8, out_h - 8), bg=(40, 40, 40), u=lu)
    if not tracks:
        put_label(z, "no pouch", (8, int(28 * lu)), bg=(102, 102, 102), u=lu)
    return z, (x0, y0, cw, ch)


# ----------------------------------------------------------------------------------------------
# OpenCV 인터랙티브 뷰어
# ----------------------------------------------------------------------------------------------
VIEWER_HELP = [
    "SPACE  play / pause",
    "D / ->  next frame     A / <-  prev frame",
    "1      toggle 1fps mode (sample frames only)",
    "S      toggle summary dashboard",
    "+ / -  playback speed",
    "Z      zoom: off -> PiP -> full",
    "[ / ]  zoom out / in",
    "E      contrast enhance (zoom)",
    "M      detection mask overlay (zoom)",
    "H      toggle this help",
    "Q/ESC  quit",
]
KEY_LEFT, KEY_RIGHT = (2424832, 65361, 81), (2555904, 65363, 83)
ZOOM_MODES = ("off", "pip", "full")


def fit_to_window(canvas, win):
    """창 크기에 맞춰 직접 고품질 리샘플링 (OpenCV 창의 자체 확대/축소는 최근접 보간이라 계단 현상)."""
    try:
        _, _, ww, wh = cv2.getWindowImageRect(win)
    except cv2.error:
        return canvas
    if ww <= 0 or wh <= 0:
        return canvas
    h, w = canvas.shape[:2]
    k = min(ww / w, wh / h)
    if abs(k - 1) < 1e-3:
        return canvas
    nw, nh = max(1, int(w * k)), max(1, int(h * k))
    img = cv2.resize(canvas, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    out = np.zeros((wh, ww, 3), np.uint8)
    y0, x0 = (wh - nh) // 2, (ww - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = img
    return out


def run_viewer(frames, samples, sample_idx, summary, strip, x_of, fps, zoom=None, zoom_mode="pip", u=1.0,
               win="Pillow pouch tracker"):
    """annotated 프레임 + 하단 타임라인(플레이헤드) 뷰어. 트랙바로 프레임 탐색 가능."""
    n = len(frames)
    h, w = frames[0].shape[:2]
    S = lambda v: int(round(v * u))
    state = dict(i=0, play=True, mode="video", speed=1.0, help=True, seek=None,
                 zoom=ZOOM_MODES.index(zoom_mode) if zoom else 0, zscale=1.0, enhance=False, mask=False)
    PIP_W, PIP_H = S(480), S(270)

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    ch = h + strip.shape[0]
    k0 = min(1600 / w, 950 / ch, 1.0)
    cv2.resizeWindow(win, int(w * k0), int(ch * k0))

    def on_track(v):
        state["seek"] = v
    cv2.createTrackbar("frame", win, 0, n - 1, on_track)

    while True:
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if state["seek"] is not None:
            i = state["seek"]
            state["seek"] = None
            state["i"] = i if state["mode"] == "video" else int(np.argmin([abs(s - i) for s in sample_idx]))
        if state["mode"] == "summary":
            canvas = summary.copy()
        else:
            if state["mode"] == "video":
                fi = state["i"]
                img = frames[fi].copy()
            else:
                fi = sample_idx[state["i"]]
                img = samples[state["i"]].copy()
            if zoom and state["zoom"]:
                fg = None
                if state["mask"]:
                    fg = cv2.warpPerspective(zoom["fg"][fi], zoom["Hd"][fi], (w, h), flags=cv2.INTER_NEAREST)
                full = state["zoom"] == 2
                zw, zh = (w, h) if full else (PIP_W, PIP_H)
                zimg, (x0, y0, cw, chh) = render_zoom(zoom["raw"][fi], zoom["targets"][fi], zw, zh,
                                                      state["zscale"], zoom["tracks"][fi], fg, state["enhance"], u)
                yellow = (0, 215, 255)
                if full:  # 전체 화면 확대 + 좌하단 미니맵
                    mini = img.copy()
                    cv2.rectangle(mini, (int(x0), int(y0)), (int(x0 + cw), int(y0 + chh)), yellow, S(4))
                    mw = S(360)
                    mh = int(mw * h / w)
                    mini = cv2.resize(mini, (mw, mh), interpolation=cv2.INTER_AREA)
                    cv2.rectangle(mini, (0, 0), (mw - 1, mh - 1), (255, 255, 255), 2)
                    img = zimg
                    img[h - mh - S(40):h - S(40), S(10):S(10) + mw] = mini
                else:     # PiP: 우상단 확대 창 + 본 화면에 확대 영역 표시
                    cv2.rectangle(img, (int(x0), int(y0)), (int(x0 + cw), int(y0 + chh)), yellow, S(2))
                    px, py = w - PIP_W - S(10), S(50)
                    img[py:py + PIP_H, px:px + PIP_W] = zimg
                    cv2.rectangle(img, (px - 1, py - 1), (px + PIP_W, py + PIP_H), yellow, S(2))
            st = strip.copy()
            for s in sample_idx:  # 1fps 샘플 위치 표시
                cv2.drawMarker(st, (x_of(s), st.shape[0] - S(46)), (102, 102, 102), cv2.MARKER_TRIANGLE_UP,
                               S(10), max(1, S(2)))
            cv2.line(st, (x_of(fi), S(30)), (x_of(fi), st.shape[0] - S(25)), (25, 25, 25), max(2, S(2)))
            canvas = np.vstack([img, st])
            mode = "1fps" if state["mode"] == "1fps" else f"video x{state['speed']:g}"
            status = f"[{mode}] frame {fi}/{n - 1}  t={fi / fps:.2f}s  {'PLAY' if state['play'] else 'PAUSE'}"
            put_label(canvas, status, (w - S(470), S(30)), bg=(40, 40, 40), u=u)
        if state["help"]:
            y0 = S(90)
            cv2.rectangle(canvas, (S(8), y0 - S(22)), (S(430), y0 + S(24) * len(VIEWER_HELP) - S(8)), (40, 40, 40),
                          -1)
            for k, t in enumerate(VIEWER_HELP):
                cv2.putText(canvas, t, (S(16), y0 + S(24) * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * u,
                            (255, 255, 255), max(1, round(u)), cv2.LINE_AA)
        cv2.imshow(win, fit_to_window(canvas, win))

        if state["mode"] == "1fps":
            delay = int(1000 / state["speed"])
        else:
            delay = max(1, int(1000 / (fps * state["speed"])))
        key = cv2.waitKeyEx(delay if state["play"] and state["mode"] != "summary" else 30)
        total = n if state["mode"] == "video" else len(sample_idx)
        if key in (27, ord("q"), ord("Q")):
            break
        elif key == 32:
            state["play"] = not state["play"]
        elif key in (ord("d"), ord("D")) + KEY_RIGHT:
            state["play"] = False
            state["i"] = (state["i"] + 1) % total
        elif key in (ord("a"), ord("A")) + KEY_LEFT:
            state["play"] = False
            state["i"] = (state["i"] - 1) % total
        elif key == ord("1"):
            cur = sample_idx[state["i"]] if state["mode"] == "1fps" else state["i"]   # 현재 프레임 번호
            if state["mode"] == "1fps":
                state["mode"], state["i"] = "video", cur
            else:
                state["mode"], state["i"] = "1fps", int(np.argmin([abs(s - cur) for s in sample_idx]))
        elif key in (ord("s"), ord("S")):
            if state["mode"] == "1fps":
                state["i"] = sample_idx[state["i"]]
            state["mode"] = "video" if state["mode"] == "summary" else "summary"
            state["i"] = min(state["i"], n - 1)
        elif key in (ord("+"), ord("=")):
            state["speed"] = min(state["speed"] * 2, 8)
        elif key in (ord("-"), ord("_")):
            state["speed"] = max(state["speed"] / 2, 0.125)
        elif key in (ord("h"), ord("H")):
            state["help"] = not state["help"]
        elif key in (ord("z"), ord("Z")) and zoom:
            state["zoom"] = (state["zoom"] + 1) % len(ZOOM_MODES)
        elif key == ord("]"):
            state["zscale"] = min(state["zscale"] * 1.25, 4.0)
        elif key == ord("["):
            state["zscale"] = max(state["zscale"] / 1.25, 0.25)
        elif key in (ord("e"), ord("E")):
            state["enhance"] = not state["enhance"]
        elif key in (ord("m"), ord("M")):
            state["mask"] = not state["mask"]
        elif key == -1 and state["play"] and state["mode"] != "summary":
            state["i"] = (state["i"] + 1) % total
        if state["mode"] != "summary":
            cur = state["i"] if state["mode"] == "video" else sample_idx[state["i"]]
            if state["seek"] is None and cv2.getTrackbarPos("frame", win) != cur:  # 사용자가 끈 값은 보존
                cv2.setTrackbarPos("frame", win, cur)
                state["seek"] = None
    cv2.destroyAllWindows()


# ----------------------------------------------------------------------------------------------
# 메인
# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="sample.mp4")
    ap.add_argument("--out", default=None, help="출력 폴더 (기본: output/<영상이름>)")
    ap.add_argument("--roi", default=None, help="ROI JSON 경로 (기본: <영상이름>.roi.json)")
    ap.add_argument("--setup-roi", action="store_true", help="ROI 를 OpenCV 창에서 다시 지정")
    ap.add_argument("--sample-fps", type=float, default=1.0, help="분석 샘플링 주기 (기본 1fps)")
    ap.add_argument("--weights", default=None, help="학습된 YOLO 가중치(.pt). 미지정 시 OpenCV 검출기")
    ap.add_argument("--hdr-mode", choices=("auto", "compat", "tonemap"), default="auto",
                    help="HDR 표시 방식: auto(HLG=compat, PQ=tonemap) / compat(HLG 신호 그대로, 디테일 보존) / tonemap")
    ap.add_argument("--hdr-white", type=float, default=203.0, help="tonemap 모드의 흰색 기준 밝기(nit). 크면 어둡게")
    ap.add_argument("--show", action="store_true", help="처리 후 OpenCV 뷰어 실행")
    ap.add_argument("--speed-seg", type=float, default=0.1, help="속도 시간 구간 길이(초)")
    ap.add_argument("--speed-frames", type=int, default=1,
                    help="표시·통계용 순간 속도 간격(프레임). 1=가장 세밀, 3=더 안정적 (CSV 에는 1/2/3 모두 기록)")
    ap.add_argument("--mm-per-px", type=float, default=None, help="보정: 원본 해상도 1px 당 mm (위에서 찍은 영상)")
    ap.add_argument("--pouch-length-mm", type=float, default=None, help="보정: 파우치 실제 길이(mm)로 자동 환산")
    ap.add_argument("--zoom", choices=ZOOM_MODES, default="pip", help="뷰어 시작 시 줌 모드 (Z 키로 전환)")
    args = ap.parse_args()
    stem = os.path.splitext(os.path.basename(args.video))[0]
    out_dir = args.out or os.path.join("output", stem)
    os.makedirs(os.path.join(out_dir, "frames_1fps"), exist_ok=True)

    # 0) 로드
    frames, ana_full, fps, kind = load_video(args.video, args.hdr_white, args.hdr_mode)
    n = len(frames)
    h, w = frames[0].shape[:2]
    u = h / 720.0                                   # 그리기 배율
    ps = min(1.0, PROC_HEIGHT / h)                  # 처리 배율 (full → proc)
    pw_, ph_ = int(round(w * ps)), int(round(h * ps))
    print(f"[info] {args.video}: {w}x{h}, {fps:.2f} fps, {n} frames, {n / fps:.2f} s, {kind}; "
          f"processing at {pw_}x{ph_}")
    ana = [cv2.resize(f, (pw_, ph_), interpolation=cv2.INTER_AREA) for f in ana_full] if ps < 1 else list(ana_full)
    del ana_full

    # ROI
    roi_path = args.roi or default_roi_path(args.video)
    if args.setup_roi:
        roi = setup_roi(frames, n // 2, roi_path)
        if roi is None:
            print("[error] ROI setup cancelled")
            return
    elif not os.path.exists(roi_path):
        roi = auto_roi(w, h, n - 1, roi_path)
        print(f"[info] {roi_path} not found -> created automatic full-frame ROI "
              f"(edit it or run with --setup-roi to define regions precisely)")
    else:
        roi = load_roi(roi_path)
    rs = ps * (w / roi["frame_size"][0])            # ROI(원본 해상도) → 처리 좌표
    rois = {k: [(x * rs, y * rs) for x, y in v] for k, v in roi["rois"].items()}
    count_line = [(x * rs, y * rs) for x, y in roi["count_line"]]
    ref = min(int(roi["ref_frame"]), n - 1)

    # 파라미터 (fps 보정)
    tf = fps / 24.0
    prm = dict(PARAMS)
    prm.update(roi.get("params", {}))              # 영상별 파라미터 덮어쓰기 (ROI JSON 의 "params")
    if roi.get("params"):
        print(f"[info] param overrides from ROI file: {roi['params']}")
    prm["TRACK_GATE"] = prm["TRACK_GATE"] / tf
    prm["TRACK_MAX_AGE"] = max(2, int(round(prm["TRACK_MAX_AGE"] * tf)))

    # 1) 손떨림 보정 (처리 해상도)
    Hs = estimate_homographies(ana, ref, ph_ * prm["FEATURE_MASK_Y"], prm["STAB_MODEL"],
                               enhance=bool(prm["FEATURE_ENHANCE"]))
    Sd = np.diag([1 / ps, 1 / ps, 1.0])             # proc → full
    Hd_all = [Sd @ np.linalg.inv(H) for H in Hs]     # 기준(proc) 좌표 → 각 프레임 full 좌표
    # 2) 배경
    b0, b1 = roi.get("bg_range", [0, n - 1])        # 배경으로 쓸 프레임 구간 (물체가 없는 구간 지정 가능)
    b0, b1 = max(0, min(int(b0), n - 1)), max(0, min(int(b1), n - 1))
    sel = np.linspace(b0, b1, min(b1 - b0 + 1, prm["BG_FRAMES"])).astype(int)
    background = median_background(ana, Hs, sel, (pw_, ph_))
    cv2.imwrite(os.path.join(out_dir, "background.jpg"), background, JPG)

    # 3) detector / tracker
    classical = ClassicalDetector(background, rois, prm)
    yolo = YoloDetector(args.weights) if args.weights else None
    tracker = CentroidTracker(prm["TRACK_GATE"], prm["TRACK_MAX_AGE"], prm["TRACK_MIN_HITS"])

    # 1차 패스: 검출 + 추적 (전체 프레임 — 컨베이어 속도가 빨라 1fps만으로는 동일 객체 연결 불가)
    per_frame = []
    for i in range(n):
        stab = cv2.warpPerspective(ana[i], Hs[i], (pw_, ph_))
        dets, fg = classical(stab)
        if yolo is not None:
            dets = yolo(frames[i], Hs[i], ps)
        active = tracker.step(dets, i)
        snap = [(t.id, t.box.copy(), [(x, y) for _, x, y in t.trail], t.miss, t.raw.copy()) for t in active]
        per_frame.append(dict(dets=dets, fg_area=int((fg > 0).sum()), tracks=snap, fg=fg))

    # 짧거나 거의 움직이지 않거나, 대부분 화면 경계에 붙어 있는(손·팔 등) 트랙 제거
    min_len = prm["TRACK_MIN_SEC"] * fps
    edge_hits = {}
    for i, p in enumerate(per_frame):
        for tid, _, _, miss, raw in p["tracks"]:
            if miss == 0:
                fb = warp_pts([(raw[0], raw[1]), (raw[2], raw[3])], Hd_all[i])
                touch = fb[:, 0].min() <= 3 or fb[:, 0].max() >= w - 3 or fb[:, 1].min() <= 3 or fb[:, 1].max() >= h - 3
                edge_hits.setdefault(tid, []).append(touch)
    for tid in list(tracker.all_tracks):
        t = tracker.all_tracks[tid]
        tr = np.array([(x, y) for _, x, y in t.trail])
        travel = float(np.linalg.norm(tr.max(0) - tr.min(0)))
        edge_frac = float(np.mean(edge_hits.get(tid, [0])))
        if t.last - t.first + 1 < min_len or travel < prm["TRACK_MIN_TRAVEL"] or \
                edge_frac >= prm["TRACK_MAX_EDGE_FRAC"]:
            if edge_frac >= prm["TRACK_MAX_EDGE_FRAC"]:
                print(f"[info] dropped track (touching frame edge in {edge_frac:.0%} of frames, e.g. hand/arm)")
            del tracker.all_tracks[tid]
    for p in per_frame:
        p["tracks"] = [s for s in p["tracks"] if s[0] in tracker.all_tracks]
    disp_id = relabel(tracker.all_tracks)

    # 카운팅: 카운팅 라인을 checkweigher 쪽으로 넘는 순간
    a_, b_ = count_line
    cw_c = np.mean(rois[roi.get("count_to", "checkweigher")], axis=0)   # 이 영역 쪽으로 넘어가면 카운트
    target = line_side(cw_c, a_, b_)
    count_events = []
    for tid, t in tracker.all_tracks.items():
        for (_, x0, y0), (f1, x1, y1) in zip(t.trail, t.trail[1:]):
            if line_side((x0, y0), a_, b_) != target and line_side((x1, y1), a_, b_) == target:
                count_events.append((f1, disp_id[tid]))
                break
    count_events.sort()

    # 속도 측정
    calib = SpeedCalib(roi, rs, args.mm_per_px, args.pouch_length_mm)
    speeds = measure_speeds(per_frame, tracker.all_tracks, Hd_all, rois, calib, fps, (w, h),
                            max(1, args.speed_frames), min_size_frac=prm["MIN_SIZE_FRAC"])
    unit = calib.unit
    print(f"[info] speed unit: {unit}  ({calib.desc})")
    seg_rows = speed_segments(speeds, disp_id, fps, args.speed_seg)
    with open(os.path.join(out_dir, "speed_segments.csv"), "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["track_id", "type", "segment", "t_start", "t_end", "n_frames", f"mean_{unit}",
                     f"max_{unit}", f"min_{unit}", f"mean_accel_{unit}2"])
        for r in seg_rows:
            wr.writerow([r["track_id"], r["type"], r["name"], r["t_start"], r["t_end"], r["n"], r["mean"], r["max"],
                         r["min"], r["mean_accel"]])
    with open(os.path.join(out_dir, "speed.csv"), "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        pu = unit.split("/")[0]
        wr.writerow(["frame", "time_s", "track_id", f"x_{pu}", f"y_{pu}", f"move_{pu}_per_frame",
                     f"speed_1f_{unit}", f"speed_2f_{unit}", f"speed_3f_{unit}", f"accel_{unit}2", "zone",
                     "valid", "measured"])
        for tid, d in sorted(speeds.items(), key=lambda kv: disp_id[kv[0]]):
            for j, fidx in enumerate(d["frames"]):
                ok = lambda k: d["raw_ok"][k][j]
                wr.writerow([int(fidx), f"{fidx / fps:.3f}", disp_id[tid], f"{d['pos'][j, 0]:.1f}",
                             f"{d['pos'][j, 1]:.1f}", f"{d['disp'][j]:.2f}" if ok(1) else "",
                             *[f"{d[f'sp{k}'][j]:.1f}" if ok(k) else "" for k in (1, 2, 3)],
                             f"{d['accel'][j]:.1f}", d["zone"][j], int(d["valid"][j]), int(d["det"][j])])

    # 2차 패스: 시각화 영상 + 트랙 CSV
    class _T:
        def __init__(self, tid, box, trail, miss, raw=None):
            self.id, self.box, self.trail, self.coasting = tid, box, trail, miss > 0

    vw = VideoWriterHQ(os.path.join(out_dir, "tracked.mp4"), fps, w, h)
    track_rows, annotated = [], []
    for i in range(n):
        count = sum(1 for f, _ in count_events if f <= i)
        # 검출 누락 프레임(coasting)은 그 뒤에 트랙이 다시 검출된 경우에만 예측 박스로 표시
        per_frame[i]["tracks"] = [s for s in per_frame[i]["tracks"]
                                  if s[3] == 0 or i <= tracker.all_tracks[s[0]].last]
        ts = [_T(*s) for s in per_frame[i]["tracks"]]
        Hd = Hd_all[i]
        img = draw_frame(frames[i], Hd, rois, count_line, ts, disp_id, i / fps, count, per_frame[i]["dets"], u,
                         speeds, i, unit)
        annotated.append(img)
        vw.write(img)
        zt = []
        for t in ts:
            b = t.box
            p = warp_pts([(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])], Hd)
            sp = speed_at(speeds, t.id, i)
            zt.append((disp_id[t.id], (*p.min(0), *p.max(0)), t.coasting,
                       f"{sp['speed']:.0f} {unit}" if sp is not None else ""))
            track_rows.append([i, f"{i / fps:.3f}", disp_id[t.id], int(t.coasting),
                               *[f"{v:.1f}" for v in (*p.min(0), *p.max(0))]])
        per_frame[i]["zoom_tracks"] = zt
        roi_pts = warp_pts([pt for poly in rois.values() for pt in poly], Hd)
        per_frame[i]["roi_box"] = (*roi_pts.min(0), *roi_pts.max(0))
    vw.close()

    # 파우치 확대 영상
    targets = build_zoom_targets([p["zoom_tracks"] for p in per_frame], [p["roi_box"] for p in per_frame],
                                 hold=int(round(0.5 * fps)))
    zw = VideoWriterHQ(os.path.join(out_dir, "zoom.mp4"), fps, w, h)
    for i in range(n):
        z, _ = render_zoom(frames[i], targets[i], w, h, 1.0, per_frame[i]["zoom_tracks"], u=u)
        put_label(z, f"t = {i / fps:5.2f} s   frame {i}", (8, int(30 * u)), bg=(40, 40, 40), scale=0.7, thick=2, u=u)
        zw.write(z)
    zw.close()
    with open(os.path.join(out_dir, "tracks.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_s", "track_id", "predicted", "x1", "y1", "x2", "y2"])
        wr.writerows(track_rows)

    # 6) 1fps 분석
    step = fps / args.sample_fps
    n_sec = int(np.ceil(n / step))
    rows, sheet = [], []
    prev_gray = None
    roi_union = classical.roi_mask
    for s in range(n_sec):
        i = int(round(s * step))
        if i >= n:
            break
        j_end = min(int(round((s + 1) * step)), n)
        g = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        sg = cv2.cvtColor(cv2.warpPerspective(ana[i], Hs[i], (pw_, ph_)), cv2.COLOR_BGR2GRAY)
        shift = (warp_pts([(pw_ / 2, ph_ / 2)], Hs[i])[0] - (pw_ / 2, ph_ / 2)) / ps
        motion = float(cv2.absdiff(sg, prev_gray)[roi_union > 0].mean()) if prev_gray is not None else 0.0
        prev_gray = sg
        ids_in_window = sorted({disp_id[tid] for k in range(i, j_end) for tid, *_ in per_frame[k]["tracks"]})
        row = dict(
            second=s, frame=i, time_s=round(i / fps, 3),
            brightness=round(float(g.mean()), 1),
            sharpness_lapvar=round(float(cv2.Laplacian(g, cv2.CV_64F).var()), 1),
            camera_shift_px=round(float(np.hypot(*shift)), 1),
            roi_motion_vs_prev=round(motion, 2),
            detections_at_frame=len(per_frame[i]["tracks"]),
            fg_area_at_frame=per_frame[i]["fg_area"],
            frames_with_pouch_in_window=sum(1 for k in range(i, j_end) if per_frame[k]["tracks"]),
            track_ids_in_window=" ".join(f"#{d}" for d in ids_in_window),
            count_in_window=sum(1 for f, _ in count_events if i <= f < j_end),
            cumulative_count=sum(1 for f, _ in count_events if f < j_end),
        )
        win_sp = [d["speed"][k] for d in speeds.values() for k, f in enumerate(d["frames"])
                  if i <= f < j_end and d["valid"][k] and d["det"][k]]
        now_sp = [sp["speed"] for tid, *_ in per_frame[i]["tracks"]
                  for sp in [speed_at(speeds, tid, i)] if sp is not None]
        row[f"speed_at_frame_{unit}"] = round(float(np.mean(now_sp)), 1) if now_sp else ""
        row[f"mean_speed_in_window_{unit}"] = round(float(np.mean(win_sp)), 1) if win_sp else ""
        row[f"max_speed_in_window_{unit}"] = round(float(np.max(win_sp)), 1) if win_sp else ""
        rows.append(row)
        img = annotated[i].copy()
        info = [f"[1fps sample] sec {s}  (frame {i})",
                f"pouches in this 1s window: {row['track_ids_in_window'] or '-'}",
                f"frames w/ pouch: {row['frames_with_pouch_in_window']}/{j_end - i}   count(win/cum): "
                f"{row['count_in_window']}/{row['cumulative_count']}",
                f"speed in window (mean/max): {row[f'mean_speed_in_window_{unit}'] or '-'} / "
                f"{row[f'max_speed_in_window_{unit}'] or '-'} {unit}",
                f"brightness {row['brightness']}  sharpness {row['sharpness_lapvar']}  "
                f"cam shift {row['camera_shift_px']}px"]
        lh = int(26 * u)
        y = h - int(18 * u) - lh * (len(info) - 1)
        cv2.rectangle(img, (0, y - int(24 * u)), (w, h), (255, 255, 255), -1)
        for k, t in enumerate(info):
            cv2.putText(img, t, (int(10 * u), y + lh * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * u, C_TEXT,
                        max(1, round(u)), cv2.LINE_AA)
        cv2.imwrite(os.path.join(out_dir, "frames_1fps", f"sec_{s:03d}.jpg"), img, JPG)
        sheet.append(img)

    with open(os.path.join(out_dir, "analysis_1fps.csv"), "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    # 요약 대시보드: 1fps 컨택트시트 + 타임라인
    cols, tw = 3, 640
    thumbs = [cv2.resize(im, (tw, int(h * tw / w)), interpolation=cv2.INTER_AREA) for im in sheet]
    while len(thumbs) % cols:
        thumbs.append(np.full_like(thumbs[0], 255))
    grid = np.vstack([np.hstack(thumbs[r * cols:(r + 1) * cols]) for r in range(len(thumbs) // cols)])
    spans = sorted((disp_id[tid], t.first, t.last) for tid, t in tracker.all_tracks.items())
    fg_area = [p["fg_area"] for p in per_frame]
    timeline, _ = draw_timeline(grid.shape[1], n, fps, fg_area, spans, count_events, 1.0, speeds, disp_id, unit)
    title = np.full((50, grid.shape[1], 3), 255, np.uint8)
    cv2.putText(title, f"Pillow pouch analysis  |  {os.path.basename(args.video)}  |  {n / fps:.2f}s @ {fps:.0f}fps"
                f"  |  sampled {args.sample_fps:g} fps  |  tracks: {len(spans)}  |  counted: {len(count_events)}",
                (12, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.75, C_TEXT, 2, cv2.LINE_AA)
    summary = np.vstack([title, grid, timeline])
    cv2.imwrite(os.path.join(out_dir, "summary_1fps.jpg"), summary, JPG)

    print(f"[info] confirmed tracks: {len(spans)}, counted: {len(count_events)}")
    for did, f0, f1 in spans:
        print(f"   pouch #{did}: frames {f0}-{f1} ({f0 / fps:.2f}s - {f1 / fps:.2f}s)")
    pu = unit.split("/")[0]
    for tid, d in sorted(speeds.items(), key=lambda kv: disp_id[kv[0]]):
        print(f"[info] pouch #{disp_id[tid]} frame-by-frame speed ({unit}; '*' = box at frame edge or clipped, unreliable):")
        print(f"   frame   time   move({pu}/f)   1-frame   2-frame   3-frame   zone")
        for j, fidx in enumerate(d["frames"]):
            if not d["det"][j]:
                print(f"   {fidx:5d}  {fidx / fps:5.3f}   (detection missed - interpolated)")
                continue
            c = lambda k, v: f"{v:9.1f}" if d["raw_ok"][k][j] else f"{'-':>9s}"
            print(f"   {fidx:5d}  {fidx / fps:5.3f}   {c(1, d['disp'][j])}  {c(1, d['sp1'][j])} {c(2, d['sp2'][j])} "
                  f"{c(3, d['sp3'][j])}   {d['zone'][j]}{'' if d['valid'][j] else ' *'}")
    print(f"[info] speed segments ({unit}, {max(1, args.speed_frames)}-frame speed):")
    for r in seg_rows:
        print(f"   #{r['track_id']} {r['type']:4s} {r['name']:>14s}  mean {r['mean']:8.1f}  max {r['max']:8.1f}"
              f"  accel {r['mean_accel']:+9.1f}  (n={r['n']})")
    print(f"[info] outputs -> {os.path.abspath(out_dir)}")

    if args.show:
        strip, x_of = draw_timeline(w, n, fps, fg_area, spans, count_events, u, speeds, disp_id, unit)
        sample_idx = [r["frame"] for r in rows]
        zoom = dict(raw=frames, targets=targets, tracks=[p["zoom_tracks"] for p in per_frame],
                    fg=[p["fg"] for p in per_frame], Hd=Hd_all)
        run_viewer(annotated, sheet, sample_idx, summary, strip, x_of, fps, zoom=zoom, zoom_mode=args.zoom, u=u)


if __name__ == "__main__":
    main()
