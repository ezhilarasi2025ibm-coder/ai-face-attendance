import cv2
import face_recognition
import numpy as np
import os
from datetime import datetime

# Step 1: Load known images and encode them
path = 'ImagesAttendance'  # Folder with student images
images = []
names = []
myList = os.listdir(path)

for img_name in myList:
    curImg = cv2.imread(f'{path}/{img_name}')
    images.append(curImg)
    names.append(os.path.splitext(img_name)[0])  # Get student name

def encode_faces(images):
    encoded_list = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encoded_list.append(encode)
    return encoded_list

encoded_faces = encode_faces(images)
print("Encoding Complete ✅")

# Step 2: Attendance marking function
def mark_attendance(name):
    with open('Attendance.csv', 'r+') as f:
        data = f.readlines()
        name_list = [line.split(',')[0] for line in data]
        if name not in name_list:
            now = datetime.now()
            dt_string = now.strftime('%H:%M:%S')
            f.writelines(f'\n{name},{dt_string}')

# Step 3: Capture from webcam and recognize faces
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    img_small = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    img_small = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)

    faces_cur_frame = face_recognition.face_locations(img_small)
    encodes_cur_frame = face_recognition.face_encodings(img_small, faces_cur_frame)

    for encodeFace, faceLoc in zip(encodes_cur_frame, faces_cur_frame):
        matches = face_recognition.compare_faces(encoded_faces, encodeFace)
        face_dis = face_recognition.face_distance(encoded_faces, encodeFace)
        match_index = np.argmin(face_dis)

        if matches[match_index]:
            name = names[match_index].upper()
            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, name, (x1 + 6, y2 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            mark_attendance(name)

    cv2.imshow('Webcam', img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
