import re

input_file = "training_data.txt"
output_file = "training_data.txt"

print("🚀 ECHO Ultimate All-in-One Super Cleaner 2.0 පටන් ගත්තා...")

try:
    with open(input_file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    seen_lines = set()
    clean_lines = []

    removed_links_count = 0
    ref_matches_count = 0
    duplicate_count = 0
    blank_removed = 0

    # References සහ රූප ලින්ක්ස් සඳහා Regex patterns
    ref_pattern = re.compile(r"\[\d{1,8}\]")
    # පින්තූර ලින්ක් අඳුරගන්නා Regex එක
    img_link_pattern = re.compile(r'https?://[^\s]+\.(?:jpg|png|webp|gif|jpeg)', re.IGNORECASE)

    for line in lines:
        stripped_line = line.strip()

        # 1. හිස් පේළි අයින් කිරීම
        if not stripped_line:
            blank_removed += 1
            continue

        # 2. රූප ලින්ක්ස්, වෙබ් ලින්ක්ස් සහ රූප සලකුණු (Image tags) අයින් කිරීම
        if (
                "[Image]" in line or
                "![Image]" in line or
                img_link_pattern.search(line) or # අලුතින් එකතු කළ Regex එක
                "http" in line
        ):
            removed_links_count += 1
            continue

        # 3. වගන්ති මැද තියෙන [1] වගේ references සුද්ද කිරීම
        if ref_pattern.search(line):
            ref_matches_count += len(ref_pattern.findall(line))
            line = ref_pattern.sub("", line)
            stripped_line = line.strip()

        # 4. එකම වාක්‍යය නැවත වැදී ඇත්නම් (Duplicate) අයින් කිරීම
        if stripped_line in seen_lines:
            duplicate_count += 1
            continue

        seen_lines.add(stripped_line)
        clean_lines.append(line)

    with open(output_file, "w", encoding="utf-8") as f:
        f.writelines(clean_lines)

    print(f"\n✅ වැඩේ නූලටම ගොඩ සෙනාල්! ෆයිල් එක දැන් පිරිසිදු රත්තරන් වගේ! ✨")
    print(f"🗑️  අනවශ්‍ය රූප/ලින්ක් පේළි {removed_links_count}ක් සම්පූර්ණයෙන්ම මැකුවා.")
    print(f"🔢 වගන්ති මැද තිබ්බ references {ref_matches_count}ක් සුද්ද කළා.")
    print(f"🔄 රිපීට් වුණු වාක්‍ය පේළි {duplicate_count}ක් අයින් කළා.")
    print(f"🪹  හිස් පේළි {blank_removed}ක් ක්ලීන් කළා.")

except FileNotFoundError:
    print("❌ training_data.txt ෆයිල් එක හොයාගන්න බැහැ මචං.")
except Exception as e:
    print(f"❌ අවුලක් වුණා සහෝ: {e}")