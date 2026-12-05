
from PIL import Image, ImageDraw
from pathlib import Path

images = [
    ("QUERY IMAGE", "query_person.jpeg"),
    ("1. Score: 0.327174", "test_gallery/4_cam3_1.jpg"),
    ("2. Score: 0.216220", "test_gallery/25_cam4_1.jpg"),
    ("3. Score: 0.186502", "test_gallery/23_cam1_1.jpg"),
    ("4. Score: 0.145888", "test_gallery/23_cam3_1.jpg"),
    ("5. Score: 0.095996", "test_gallery/2_cam1_1.jpg"),
]

cell_w, cell_h = 500, 560
sheet = Image.new("RGB", (cell_w * 3, cell_h * 2), "white")
draw = ImageDraw.Draw(sheet)

for i, (label, filename) in enumerate(images):
    path = Path(filename)
    img = Image.open(path).convert("RGB")
    original_size = img.size

    img.thumbnail((460, 490), Image.Resampling.LANCZOS)

    x = (i % 3) * cell_w
    y = (i // 3) * cell_h

    sheet.paste(img, (x + (cell_w - img.width) // 2, y + 40))
    draw.text((x + 10, y + 10), label, fill="black")
    draw.text(
        (x + 10, y + 530),
        f"Original size: {original_size[0]} x {original_size[1]}",
        fill="black"
    )

sheet.save("match_comparison.jpg", quality=95)
print("Saved: match_comparison.jpg")
