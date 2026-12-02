import time

# 1 = 살아 있음, 0 = 죽음  (처음 모양: "글라이더")
board = [[0]*10 for _ in range(10)]
for r, c in [(0,1), (1,2), (2,0), (2,1), (2,2)]:
    board[r][c] = 1

def neighbors(b, r, c):
    count = 0
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if (dr, dc) != (0, 0):
                count += b[(r+dr) % 10][(c+dc) % 10]
    return count

for step in range(20):
    print("\n".join("".join("■" if x else "·" for x in row) for row in board))
    print()
    board = [[1 if (board[r][c] and neighbors(board, r, c) in (2, 3))
              or (not board[r][c] and neighbors(board, r, c) == 3) else 0
              for c in range(10)] for r in range(10)]
    time.sleep(0.3)
