import cv2
import os

# 📁 පින්තූර සේව් කරන්න ෆෝල්ඩර් එකක් හදමු
name = "senal"
path = f"dataset/{name}"
if not os.path.exists(path):
    os.makedirs(path)

cam = cv2.VideoCapture(0)
count = 0

print(f"📷 {name} ගේ පින්තූර ගන්නවා... කැමරාව දෙස බලන්න!")

while count < 100:  # පින්තූර 100ක් ගන්නවා
    ret, frame = cam.read()
    if not ret: break

    # පින්තූරය පෙන්වන්න
    cv2.imshow("Capturing Data", frame)

    # සේව් කරන්න
    file_name = f"{path}/{name}_{count}.jpg"
    cv2.imwrite(file_name, frame)

    count += 1
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cam.release()
cv2.destroyAllWindows()
print(f"✅ පින්තූර {count} ක් සේව් කළා! දැන් අපිට ECHO ට උගන්වන්න පුළුවන්.")