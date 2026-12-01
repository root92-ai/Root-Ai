import time
import random
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

# ── AI 모델 준비 ──
# 이 파일이 있는 폴더 기준으로 모델을 찾음 → 어느 폴더에서 실행해도 OK
MODEL_PATH = str(Path(__file__).parent / "pose_landmarker_lite.task")

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_poses=1,
)

# ── 게임 설정 ──
WALL_TIME_START = 6.0   # 첫 벽이 다가오는 데 걸리는 시간(초)
WALL_TIME_MIN = 3.0     # 아무리 빨라져도 이 시간보다 짧아지진 않음
SPEED_UP = 0.3          # 통과할 때마다 이만큼 빨라짐
PASS_RATIO = 0.8        # 전체 관절의 80% 이상이 구멍 안에 있어야 통과
HOLE_THICK = 0.07       # 구멍 굵기 (화면 너비 대비 비율, 클수록 쉬움)
RESULT_TIME = 1.5       # 판정 결과를 보여주는 시간(초)
WALL_COLOR = (60, 90, 160)  # 벽 색 (BGR: 갈색 벽돌 느낌)

# 판정에 쓸 관절 번호
BODY_JOINTS = [0, 11, 12, 23, 24, 25, 26]   # 코(머리), 어깨, 엉덩이, 무릎 → 모든 포즈에서 자리가 같음
ARM_JOINTS = [13, 14, 15, 16]               # 팔꿈치, 손목 → 포즈마다 다름. 전부 맞아야 통과!
CHECK_JOINTS = BODY_JOINTS + ARM_JOINTS

# ── 벽 구멍 모양(포즈) 정의 ──
# 좌표는 "거울 모드 화면" 기준 비율 (x: 0=왼쪽 끝, 1=오른쪽 끝 / y: 0=위, 1=아래)
# 이름의 _L, _R 은 "화면에서 왼쪽/오른쪽"이라는 뜻
BASE_BODY = {
    "head": (0.50, 0.20),
    "sh_L": (0.43, 0.35), "sh_R": (0.57, 0.35),
    "hip_L": (0.46, 0.62), "hip_R": (0.54, 0.62),
    "knee_L": (0.46, 0.80), "knee_R": (0.54, 0.80),
}

POSES = {
    "T-POSE": {   # 양팔 옆으로 쭉
        "el_L": (0.30, 0.35), "wr_L": (0.17, 0.35),
        "el_R": (0.70, 0.35), "wr_R": (0.83, 0.35),
    },
    "HANDS UP": {  # 만세
        "el_L": (0.38, 0.22), "wr_L": (0.35, 0.08),
        "el_R": (0.62, 0.22), "wr_R": (0.65, 0.08),
    },
    "ONE ARM UP": {  # 화면 왼쪽 팔만 위로
        "el_L": (0.37, 0.22), "wr_L": (0.34, 0.08),
        "el_R": (0.60, 0.48), "wr_R": (0.61, 0.60),
    },
    "HANDS ON HIPS": {  # 허리에 손
        "el_L": (0.34, 0.48), "wr_L": (0.44, 0.60),
        "el_R": (0.66, 0.48), "wr_R": (0.56, 0.60),
    },
}

# 구멍을 그릴 때 이어줄 뼈대 (점 a ─ 점 b)
BONES = [
    ("sh_L", "sh_R"), ("hip_L", "hip_R"),
    ("sh_L", "hip_L"), ("sh_R", "hip_R"),
    ("sh_L", "el_L"), ("el_L", "wr_L"),
    ("sh_R", "el_R"), ("el_R", "wr_R"),
    ("hip_L", "knee_L"), ("hip_R", "knee_R"),
]

# 팔 부분 뼈대만 (팔 관절 판정용 — 몸통 구멍에 팔을 붙이고 있으면 통과 못 하게)
ARM_BONES = [("sh_L", "el_L"), ("el_L", "wr_L"), ("sh_R", "el_R"), ("el_R", "wr_R")]
ARM_POINTS = ["el_L", "wr_L", "el_R", "wr_R"]


def make_arm_mask(pose_name, w, h):
    """팔 모양 구멍만 그린 마스크 (최종 크기). 팔 관절은 여기 안에 있어야 정답."""
    pose = {**BASE_BODY, **POSES[pose_name]}
    mask = np.zeros((h, w), np.uint8)
    thick = int(HOLE_THICK * w)

    def pt(name):
        x, y = pose[name]
        return (int(x * w), int(y * h))

    for a, b in ARM_BONES:
        cv2.line(mask, pt(a), pt(b), 255, thick)
    for name in ARM_POINTS:
        cv2.circle(mask, pt(name), thick // 2, 255, -1)
    return mask


def make_hole_mask(pose_name, w, h, scale):
    """포즈 모양대로 구멍 마스크를 만든다. 구멍=255, 벽=0.
    scale: 0~1. 작을수록 벽이 멀리 있는 것처럼 작게 그려짐."""
    pose = {**BASE_BODY, **POSES[pose_name]}
    cx, cy = w / 2, h / 2

    def pt(name):
        x, y = pose[name]
        # 화면 가운데를 기준으로 크기 조절 → 벽이 다가오는 효과
        return (int(cx + (x * w - cx) * scale), int(cy + (y * h - cy) * scale))

    mask = np.zeros((h, w), np.uint8)
    thick = max(int(HOLE_THICK * w * scale), 2)

    for a, b in BONES:
        cv2.line(mask, pt(a), pt(b), 255, thick)
    for name in pose:                                   # 관절 부분은 둥글게
        cv2.circle(mask, pt(name), thick // 2, 255, -1)
    cv2.line(mask, pt("head"), pt("sh_L"), 255, thick // 2)   # 목
    cv2.line(mask, pt("head"), pt("sh_R"), 255, thick // 2)
    cv2.circle(mask, pt("head"), int(thick * 0.9), 255, -1)    # 머리
    return mask


def draw_wall(frame, mask, progress):
    """구멍 빼고 나머지를 벽 색으로 덮는다. 가까울수록 진하게."""
    wall = np.full_like(frame, WALL_COLOR)
    alpha = 0.35 + 0.45 * progress          # 0.35 → 0.8
    blended = cv2.addWeighted(frame, 1 - alpha, wall, alpha, 0)
    out = np.where(mask[..., None] == 255, frame, blended)

    # 구멍 테두리 그리기
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 255, 255), 2)
    return out


def check_joints(landmarks, mask, arm_mask, w, h):
    """판정할 관절마다 결과를 돌려준다.
    {관절번호: (x, y, 구멍안에있나)} — 안 보이는 관절은 None (= 실패로 침)
    팔 관절은 전체 구멍이 아니라 '팔 모양 구멍(arm_mask)' 안에 있어야 함"""
    joints = {i: None for i in CHECK_JOINTS}
    if landmarks is None:
        return joints
    for i in CHECK_JOINTS:
        lm = landmarks[i]
        if lm.visibility < 0.5:
            continue
        x, y = int(lm.x * w), int(lm.y * h)
        target = arm_mask if i in ARM_JOINTS else mask
        inside = 0 <= x < w and 0 <= y < h and target[y, x] == 255
        joints[i] = (x, y, inside)
    return joints


def judge(joints):
    """통과 여부와 비율을 계산한다.
    - 안 보이는 관절도 분모에 포함 (화면 밖으로 나가서 쉬워지는 꼼수 방지)
    - 팔 관절 4개는 전부 구멍 안에 있어야 함 (차렷 자세로 통과 방지)"""
    ok = [j is not None and j[2] for j in joints.values()]
    ratio = sum(ok) / len(CHECK_JOINTS)
    arms_ok = all(joints[i] is not None and joints[i][2] for i in ARM_JOINTS)
    return ratio >= PASS_RATIO and arms_ok, ratio, arms_ok


def put_text(img, text, pos, size=1.0, color=(255, 255, 255), thick=2):
    """검은 테두리가 있는 글자 (배경이 밝아도 잘 보이게)"""
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), thick + 3)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, size, color, thick)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("카메라를 열 수 없어요. 시스템 설정 → 개인정보 보호 및 보안 → 카메라 권한을 확인하세요.")
        return

    try:
        with PoseLandmarker.create_from_options(options) as landmarker:
            # ── 게임 상태 (모델 로딩이 끝난 뒤에 시작 → 첫 벽 시간이 안 깎임) ──
            score = 0
            walls = 0
            wall_time = WALL_TIME_START
            pose_name = random.choice(list(POSES))
            start = time.monotonic()
            wall_start = start
            last_ts = -1
            state = "PLAY"   # "PLAY" = 벽이 다가오는 중, "RESULT" = 판정 결과 보여주는 중
            result_text, result_color, result_until = "", (255, 255, 255), 0.0

            while True:
                ok, frame = cap.read()
                if not ok:
                    print("카메라를 읽을 수 없어요")
                    break

                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                now = time.monotonic()

                # AI로 관절 찾기 (타임스탬프는 항상 앞 프레임보다 커야 함)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts = max(int((now - start) * 1000), last_ts + 1)
                last_ts = ts
                result = landmarker.detect_for_video(mp_image, ts)
                landmarks = result.pose_landmarks[0] if result.pose_landmarks else None

                # 벽이 얼마나 다가왔나 (0 = 멀리, 1 = 바로 앞)
                if state == "PLAY":
                    progress = min((now - wall_start) / wall_time, 1.0)
                else:
                    progress = 1.0

                scale = 0.3 + 0.7 * progress
                mask = make_hole_mask(pose_name, w, h, scale)
                full_mask = make_hole_mask(pose_name, w, h, 1.0)   # 판정은 항상 최종 크기로
                arm_mask = make_arm_mask(pose_name, w, h)

                frame = draw_wall(frame, mask, progress)

                # 관절 표시: 구멍 안이면 초록, 밖이면 빨강 → 미리 자세 맞추기용 힌트
                joints = check_joints(landmarks, full_mask, arm_mask, w, h)
                for j in joints.values():
                    if j is not None:
                        x, y, inside = j
                        cv2.circle(frame, (x, y), 9, (0, 255, 0) if inside else (0, 0, 255), -1)

                # ── 판정 ──
                if state == "PLAY" and progress >= 1.0:
                    walls += 1
                    passed, ratio, arms_ok = judge(joints)
                    if passed:
                        score += 1
                        wall_time = max(wall_time - SPEED_UP, WALL_TIME_MIN)
                        result_text, result_color = f"PASS! ({int(ratio * 100)}%)", (0, 255, 0)
                    elif not arms_ok:
                        result_text, result_color = "CRASH! (CHECK ARMS)", (0, 0, 255)
                    else:
                        result_text, result_color = f"CRASH! ({int(ratio * 100)}%)", (0, 0, 255)
                    state = "RESULT"
                    result_until = now + RESULT_TIME

                elif state == "RESULT" and now >= result_until:
                    # 다음 벽 준비 (같은 포즈가 연속으로 안 나오게)
                    pose_name = random.choice([p for p in POSES if p != pose_name])
                    wall_start = now
                    state = "PLAY"

                # ── 화면 글자 ──
                put_text(frame, f"SCORE {score}/{walls}", (20, 40))
                put_text(frame, pose_name, (20, 80), 0.9, (0, 255, 255))
                if state == "PLAY":
                    remain = wall_time * (1 - progress)
                    put_text(frame, f"{remain:.1f}s", (w - 120, 40))
                else:
                    put_text(frame, result_text, (w // 2 - 200, h // 2), 1.4, result_color, 4)

                if landmarks is None:
                    put_text(frame, "NO PERSON", (20, h - 20), 0.8, (0, 0, 255))
                elif any(j is None for j in joints.values()):
                    # 안 보이는 관절이 있으면 실패로 치니까 미리 알려주기
                    put_text(frame, "STEP BACK - SHOW YOUR WHOLE BODY", (20, h - 20), 0.8, (0, 165, 255))

                cv2.imshow("Wall Game - Step 3", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        # 에러가 나거나 Ctrl+C 로 멈춰도 카메라는 꼭 끄기
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
