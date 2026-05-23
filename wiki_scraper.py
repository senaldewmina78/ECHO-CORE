import os
import wikipediaapi
import requests
import time
from concurrent.futures import ThreadPoolExecutor

wiki = wikipediaapi.Wikipedia(
    user_agent="ECHO_Turbo_Trainer/3.0 (contact: senal@example.com)",
    language="en"
)

data_file = "training_data.txt"
categories = [
    "Category:Computer science", "Category:Software engineering",
    "Category:Programming languages", "Category:Operating systems",
    "Category:Artificial intelligence", "Category:Cybersecurity"
]

print("🚀 ECHO Turbo Wikipedia Scraper ආරම්භ කළා...")

existing_titles = set()
if os.path.exists(data_file):
    with open(data_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("--- Category Discovery:"):
                title = line.replace("--- Category Discovery:", "").replace("---", "").strip()
                existing_titles.add(title.lower())

all_pages = []
for cat_name in categories:
    cat_page = wiki.page(cat_name)
    if cat_page.exists():
        for title, page in list(cat_page.categorymembers.items())[:100]:
            if page.ns == wikipediaapi.Namespace.MAIN and title.lower() not in existing_titles:
                all_pages.append(page)

def download_page(page):
    try:
        text = page.text
        for word in ["See also", "References", "Further reading", "External links"]:
            if word in text: text = text.split(word)[0]
        return f"\n\n--- Category Discovery: {page.title} ---\n{text.strip()}\n"
    except:
        return None

downloaded = 0
with open(data_file, "a", encoding="utf-8") as f:
    with ThreadPoolExecutor(max_workers=5) as executor:
        results = executor.map(download_page, all_pages)
        for res in results:
            if res:
                f.write(res)
                downloaded += 1

print(f"🎉 Wikipedia වැඩේ ඉවරයි! අලුත් පිටු {downloaded}ක් එකතු කළා.")