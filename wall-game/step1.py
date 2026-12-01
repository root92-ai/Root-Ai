import cv2

cap = cv2.VideoCapture(0)       # 0번 카메라(맥북 내장 웹캠) 켜기

try:
    while True:
        ok, frame = cap.read()      # 화면 한 장 읽기
        if not ok:
            print("카메라를 읽을 수 없어요")
            break

        frame = cv2.flip(frame, 1)  # 거울처럼 좌우 반전 (게임할 때 덜 헷갈림)
        cv2.imshow("Wall Game - Step 1", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):   # q 누르면 종료
            break
finally:
    # 에러가 나거나 Ctrl+C 로 멈춰도 카메라는 꼭 끄기
    cap.release()
    cv2.destroyAllWindows()
