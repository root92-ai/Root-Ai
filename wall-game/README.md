# 🧱 벽 피하기 게임

웹캠으로 내 자세를 인식해서, 다가오는 벽의 구멍 모양대로 몸을 맞춰 통과하는 게임이에요.

## ▶️ 바로 플레이 (설치 필요 없음)

**https://root92-ai.github.io/Root-Ai/wall-game/web/**

- PC나 폰 브라우저에서 열고 카메라를 허용하면 바로 시작돼요.
- 카메라에서 2~3m 떨어져 무릎까지 보이게 서 주세요. 가로 화면을 추천해요.
- 영상은 브라우저 안에서만 처리되고, 어디에도 전송되지 않아요.

## 🐍 파이썬 버전 (내 컴퓨터에서 실행)

```bash
cd wall-game
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
curl -fLO https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task
python step3.py      # q 키로 종료
```

| 파일 | 내용 |
|---|---|
| `step1.py` | 웹캠 켜기 |
| `step2.py` | MediaPipe로 관절 인식 |
| `step3.py` | 벽 피하기 게임 |
| `web/index.html` | 브라우저용 게임 (GitHub Pages) |
