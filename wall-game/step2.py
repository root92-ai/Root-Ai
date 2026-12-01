import time
from pathlib import Path

import cv2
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
    running_mode=RunningMode.VIDEO,   # 영상처럼 연속으로 처리
    num_poses=1,                      # 한 사람만 찾기
)

# 3단계에서 쓸 주요 관절 번호
KEY_JOINTS = {
    11: "L-shoulder", 12: "R-shoulder",
    13: "L-elbow",    14: "R-elbow",
    15: "L-wrist",    16: "R-wrist",
    23: "L-hip",      24: "R-hip",
    25: "L-knee",     26: "R-knee",
}

cap = cv2.VideoCapture(0)
start = time.monotonic()

try:
    with PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("카메라를 읽을 수 없어요")
                break

            frame = cv2.flip(frame, 1)          # 거울 모드
            h, w = frame.shape[:2]              # 화면 높이, 너비

            # AI에게 화면 넘기기
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.monotonic() - start) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]    # 첫 번째 사람의 관절 33개

                for i, lm in enumerate(landmarks):
                    if lm.visibility < 0.5:             # 잘 안 보이는 관절은 건너뛰기
                        continue
                    x, y = int(lm.x * w), int(lm.y * h) # 0~1 비율 → 화면 픽셀
                    cv2.circle(frame, (x, y), 6, (0, 255, 0), -1)

                    if i in KEY_JOINTS:                 # 주요 관절에는 번호 표시
                        cv2.putText(frame, str(i), (x + 8, y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

                cv2.putText(frame, "POSE FOUND", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "NO PERSON", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            cv2.imshow("Wall Game - Step 2", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
finally:
    # 에러가 나거나 Ctrl+C 로 멈춰도 카메라는 꼭 끄기
    cap.release()
    cv2.destroyAllWindows()
