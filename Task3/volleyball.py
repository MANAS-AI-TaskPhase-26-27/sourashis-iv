import cv2 as cv
import numpy as np

vid = cv.VideoCapture('../data/Task3/Volleyball.mp4')
vid.set(cv.CAP_PROP_POS_MSEC, 500)
_, frame = vid.read()
out = cv.VideoWriter('../data/Task3/volleyball-out.mp4',
                     cv.VideoWriter_fourcc(*"mp4v"), vid.get(cv.CAP_PROP_FPS), (frame.shape[1], frame.shape[0]))

frames = []
total = int(vid.get(cv.CAP_PROP_FRAME_COUNT))
for k in np.linspace(0, total-1, 60).astype(int):
    vid.set(cv.CAP_PROP_POS_FRAMES, k)
    can_read, frame = vid.read()
    if can_read:
        frames.append(frame)
median = np.median(frames, axis=0).astype(np.uint8)
bg = median[190:710, 60:1220]

def brazil():
    global yellow
    yellow = cv.inRange(hsv, (12, 90, 90), (35, 255, 255))
    yellow = cv.bitwise_and(yellow, cv.bitwise_and(mask, court))
    yellow = cv.morphologyEx(yellow, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    yellow = cv.dilate(yellow, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2, 17)))

    contours, _ = cv.findContours(yellow, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    count = 0
    for contour in contours:
        if cv.contourArea(contour) > 500:
            x, y, w, h = cv.boundingRect(contour)
            cv.rectangle(roi, (x, y), (x + w, y + h), (0, 255, 0), 2)
            count += 1
    cv.putText(roi, f'Brazil: {count}', (10, 30), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

def argentina():
    below_yellow = cv.dilate(yellow, np.ones((90, 1), np.uint8), anchor=(0, 89))
    blue  = cv.bitwise_and(cv.bitwise_or(
        cv.bitwise_and(cv.inRange(hsv, (98, 40, 40), (130, 255, 215)), cv.bitwise_and(mask, court)),
        cv.bitwise_and(cv.inRange(hsv, (0, 0, 185), (180, 45, 255)), cv.bitwise_and(mask, court))
    ), cv.bitwise_not(below_yellow))
    blue = cv.morphologyEx(blue, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    blue = cv.dilate(blue, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2, 17)))

    contours, _ = cv.findContours(blue, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    count = 0
    for contour in contours:
        if cv.contourArea(contour) > 700:
            x, y, w, h = cv.boundingRect(contour)
            cv.rectangle(roi, (x, y), (x + w, y + h), (0, 255, 0), 2)
            count += 1
    cv.putText(roi, f'Argentina: {count}', (600, 30), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

def ball():
    ball_roi = frame[:710, 60:1220]
    ball_bg = median[:710, 60:1220]
    ball_hsv = cv.cvtColor(ball_roi, cv.COLOR_BGR2HSV)
    orange = cv.inRange(ball_hsv, (8, 95, 130), (25, 255, 255))

    diff = cv.absdiff(cv.GaussianBlur(ball_roi, (5, 5), 0), ball_bg)
    fg = (diff.max(axis=2) > 40).astype(np.uint8) * 255

    players = cv.morphologyEx(fg, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (25, 25)))
    players = cv.dilate(players, cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13)))
    ball = cv.bitwise_and(fg, orange)
    ball = cv.bitwise_and(ball, cv.bitwise_not(players))
    ball = cv.morphologyEx(ball, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # cv.imshow('Ball', ball)

    contours, _ = cv.findContours(ball, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv.contourArea(contour)
        perimeter = cv.arcLength(contour, True)
        if 100 < area < 500 and perimeter > 0:
            roundness = 4 * np.pi * area / perimeter ** 2
            x, y, w, h = cv.boundingRect(contour)
            orange_share = (orange[y:y+h, x:x+w] > 0).mean()
            if roundness > 0.3 and orange_share > 0.2:
                candidates.append((x+w//2, y+h//2, w, h))
    if candidates:
        chosen = max(candidates, key=lambda tup: (tup[2]+tup[3])/2)
        cv.circle(ball_roi, chosen[:2], 12, (0, 0, 255), 2)

COURT_COORDS = np.array([(230, 215), (1030, 215), (1210, 710), (70, 710)]) - [60,190]
vid.set(cv.CAP_PROP_POS_FRAMES, 0)
while True:
    can_read, frame = vid.read()
    if not can_read:
        break

    roi = frame[190:710, 60:1220]
    court = np.zeros((710-190, 1220-60), np.uint8)
    cv.fillPoly(court, [COURT_COORDS], 255)

    diff = cv.absdiff(cv.GaussianBlur(roi, (5, 5), 0), bg)
    mask = (diff.max(axis=2) > 45).astype(np.uint8) * 255

    cv.polylines(roi, [COURT_COORDS], True, (255, 255, 255), 1)
    hsv = cv.cvtColor(roi, cv.COLOR_BGR2HSV)

    brazil()
    argentina()

    ball()

    # cv.imshow('Frame', frame)
    out.write(frame)
    if (round(vid.get(cv.CAP_PROP_POS_FRAMES) / vid.get(cv.CAP_PROP_FRAME_COUNT) * 100, 1) in range(1, 101)):
        print(vid.get(cv.CAP_PROP_POS_FRAMES) / vid.get(cv.CAP_PROP_FRAME_COUNT) * 100)
    # if round(vid.get(cv.CAP_PROP_POS_FRAMES) / vid.get(cv.CAP_PROP_FRAME_COUNT) * 100, 1) == 20:
    #     out.release()
    #     break
    # if cv.waitKey(20) != -1:
    #     break

vid.release()
cv.destroyAllWindows()