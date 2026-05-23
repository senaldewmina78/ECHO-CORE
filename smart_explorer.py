import requests
import time
import os

# මේකේ තියෙන මාතෘකා තව වැඩි කරපන් (උදා: 100+ මාතෘකා දාපන්)
big_topics = ["Artificial Intelligence", "Cybersecurity", "Computer Science", "Physics", "Chemistry", "Biology",
              "History", "Geography", "Music", "Philosophy", "Space"]

data_file = "training_data.txt"


def get_file_size():
    return f"{os.path.getsize(data_file) / (1024 * 1024):.2f} MB" if os.path.exists(data_file) else "0 MB"


print(f"🚀 දත්ත එකතු කිරීම ඇරඹුනා... දැනට ප්‍රමාණය: {get_file_size()}")

for topic in big_topics:
    try:
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{topic.replace(' ', '_')}"
        response = requests.get(url, timeout=10)

        if response.status_code == 200:
            data = response.json()
            if "extract" in data:
                # දත්ත වල සයිස් එක බලලා එකතු කරනවා
                with open(data_file, "a", encoding="utf-8") as f:
                    f.write(f"\n\n--- IN-DEPTH DISCOVERY: {topic} ---\n{data['extract']}\n")
                print(f"✅ එකතු කළා: {topic} | නව ප්‍රමාණය: {get_file_size()}")

        # සර්වර් එකට කරදරයක් නැති වෙන්න තත්පර 2ක විවේකයක්
        time.sleep(2)
    except Exception as e:
        print(f"⚠️ දෝෂයක්: {topic} - {e}")

print(f"\n✨ වැඩේ ඉවරයි! දැන් ෆයිල් එකේ සම්පූර්ණ ප්‍රමාණය: {get_file_size()}")