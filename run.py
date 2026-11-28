from io import BytesIO
from math import ceil, sqrt
from pathlib import Path
import argparse
import zipfile
import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import binary_closing, binary_fill_holes

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ====== ปรับค่าตรงนี้ได้ ======
BORDER_WIDTH = 5              # ความหนาเส้นขอบดำ (พิกเซล)
BORDER_COLOR = (0, 0, 0, 255) # สีดำทึบ
MAX_SIZE = 512                # ด้านยาวสุดของภาพผลลัพธ์ (พิกเซล)
OUTPUT_FORMAT = "WEBP"        # รูปแบบไฟล์ผลลัพธ์
WHITE_THRESHOLD = 248         # เกณฑ์สีขาวพื้นหลัง
# =============================


def remove_cell_background(image: Image.Image) -> Image.Image:
    """Separate one sticker from the opaque or textured background around it."""
    rgba = image.convert("RGBA")
    arr = np.array(rgba)
    alpha = arr[:, :, 3]

    if np.any(alpha < 255):
        result = remove_outer_white_bg(rgba)
        return result if result is not None else rgba

    rgb = arr[:, :, :3].astype(np.int16)
    h, w = rgb.shape[:2]
    sample_width = max(2, min(w, h) // 12)
    corner_samples = np.concatenate(
        (
            rgb[:sample_width, :sample_width].reshape(-1, 3),
            rgb[:sample_width, -sample_width:].reshape(-1, 3),
            rgb[-sample_width:, :sample_width].reshape(-1, 3),
            rgb[-sample_width:, -sample_width:].reshape(-1, 3),
        ),
        axis=0,
    )
    background = np.median(corner_samples, axis=0)
    color_distance = np.linalg.norm(rgb - background, axis=-1)

    # Nearby corners with a different color belong to the sticker/outline.
    foreground = color_distance > 35
    foreground = binary_closing(foreground, iterations=2)
    foreground = binary_fill_holes(foreground)

    if not np.any(foreground):
        return rgba

    ys, xs = np.where(foreground)
    margin = BORDER_WIDTH + 2
    x0 = max(0, int(xs.min()) - margin)
    y0 = max(0, int(ys.min()) - margin)
    x1 = min(w, int(xs.max()) + margin + 1)
    y1 = min(h, int(ys.max()) + margin + 1)

    crop = rgba.crop((x0, y0, x1, y1))
    crop_arr = np.array(crop)
    crop_rgb = crop_arr[:, :, :3].astype(np.int16)
    crop_alpha = np.ones(crop_arr.shape[:2], dtype=np.uint8) * 255
    crop_distance = np.linalg.norm(crop_rgb - background, axis=-1)
    crop_alpha[crop_distance <= 28] = 0
    crop_arr[:, :, 3] = crop_alpha
    return Image.fromarray(crop_arr, mode="RGBA")


def remove_outer_white_bg(image: Image.Image) -> Image.Image | None:
    rgba = image.convert("RGBA")
    arr = np.array(rgba)

    alpha = arr[:, :, 3]
    if np.any(alpha < 255):
        if np.all(alpha == 0):
            return None
        return Image.fromarray(arr, mode="RGBA")

    is_ink = np.min(arr[:, :, :3], axis=2) < WHITE_THRESHOLD
    if not np.any(is_ink):
        return None

    close_radius = 12 if max(arr.shape[:2]) > 600 else 7
    y_grid, x_grid = np.ogrid[-close_radius:close_radius + 1, -close_radius:close_radius + 1]
    structure = x_grid**2 + y_grid**2 <= close_radius**2
    closed_ink = binary_closing(is_ink, structure=structure)
    filled_mask = binary_fill_holes(closed_ink)
    arr[~filled_mask, 3] = 0
    return Image.fromarray(arr, mode="RGBA")


def resize_to_max_size(image: Image.Image, max_size: int | None) -> Image.Image:
    if max_size is None:
        return image
    width, height = image.size
    longest = max(width, height)
    if longest == max_size:
        return image
    scale = max_size / longest
    return image.resize(
        (max(1, round(width * scale)), max(1, round(height * scale))),
        Image.Resampling.LANCZOS,
    )


def crop_to_content(image: Image.Image) -> Image.Image:
    rgba = image.convert("RGBA")
    bbox = rgba.getchannel("A").getbbox()
    return rgba.crop(bbox) if bbox else rgba


def resize_to_square(image: Image.Image) -> Image.Image:
    cropped = crop_to_content(image)
    if cropped.getchannel("A").getbbox() is None:
        return Image.new("RGBA", (MAX_SIZE, MAX_SIZE), (0, 0, 0, 0))

    resized = resize_to_max_size(cropped, MAX_SIZE)
    canvas = Image.new("RGBA", (MAX_SIZE, MAX_SIZE), (0, 0, 0, 0))
    offset = ((MAX_SIZE - resized.width) // 2, (MAX_SIZE - resized.height) // 2)
    canvas.alpha_composite(resized, dest=offset)
    return canvas


def create_contact_sheet(image_paths: list[Path], output_path: Path) -> None:
    if not image_paths:
        return

    columns = ceil(sqrt(len(image_paths)))
    rows = ceil(len(image_paths) / columns)
    cell_width = MAX_SIZE / columns
    cell_height = MAX_SIZE / rows
    padding = min(
        max(2 * max(BORDER_WIDTH, 0), 4),
        max(0, (min(cell_width, cell_height) - 1) / 2),
    )
    content_width = max(1, cell_width - 2 * padding)
    content_height = max(1, cell_height - 2 * padding)
    canvas = Image.new("RGBA", (MAX_SIZE, MAX_SIZE), (0, 0, 0, 0))

    for index, image_path in enumerate(image_paths):
        with Image.open(image_path) as source:
            sticker = crop_to_content(source)
        if sticker.getchannel("A").getbbox() is None:
            continue

        scale = min(content_width / sticker.width, content_height / sticker.height)
        size = (
            max(1, round(sticker.width * scale)),
            max(1, round(sticker.height * scale)),
        )
        sticker = sticker.resize(size, Image.Resampling.LANCZOS)
        column = index % columns
        row = index // columns
        offset = (
            round(column * cell_width + (cell_width - sticker.width) / 2),
            round(row * cell_height + (cell_height - sticker.height) / 2),
        )
        canvas.alpha_composite(sticker, dest=offset)

    canvas.save(output_path, format="WEBP", lossless=True, method=6)


def create_square_webp_zip(image_paths: list[Path], zip_path: Path) -> None:
    if not image_paths:
        return

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for index, image_path in enumerate(image_paths, start=1):
            with Image.open(image_path) as source:
                square = resize_to_square(source)
            buffer = BytesIO()
            square.save(buffer, format="WEBP", lossless=True, method=6)
            archive.writestr(f"{index:02d}_{image_path.stem}.webp", buffer.getvalue())


def fill_inner_transparency(image: Image.Image) -> Image.Image:
    rgba = image.convert("RGBA")
    arr = np.array(rgba)
    opaque = arr[:, :, 3] > 0
    filled = binary_fill_holes(opaque)
    holes = filled & ~opaque
    arr[holes, :3] = (255, 255, 255)
    arr[holes, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def add_black_border(image: Image.Image, border_width: int) -> Image.Image:
    if border_width <= 0:
        return image.convert("RGBA")

    image = image.convert("RGBA")
    pad = border_width + 2
    padded = Image.new("RGBA", (image.width + pad * 2, image.height + pad * 2), (0, 0, 0, 0))
    padded.paste(image, (pad, pad))

    alpha = padded.getchannel("A")
    expanded_alpha = alpha.filter(ImageFilter.MaxFilter(border_width * 2 + 1))

    border_layer = Image.new("RGBA", padded.size, BORDER_COLOR)
    border_layer.putalpha(expanded_alpha)

    result = Image.alpha_composite(border_layer, padded)
    bbox = result.getchannel("A").getbbox()
    return result.crop(bbox) if bbox else result


def process_file(input_path: Path) -> None:
    try:
        with Image.open(input_path) as raw_img:
            image = remove_outer_white_bg(raw_img)
            if image is None:
                print(f"ข้ามไฟล์ว่าง: {input_path.name}")
                return

            image = crop_to_content(image)
        content_size = max(1, MAX_SIZE - 2 * max(BORDER_WIDTH, 0))
        image = resize_to_max_size(image, content_size)
        image = fill_inner_transparency(image)
        result = add_black_border(image, BORDER_WIDTH)

        fmt = OUTPUT_FORMAT.strip().upper()
        if fmt == "WEBP":
            out_path = OUTPUT_DIR / f"{input_path.stem}_border.webp"
            result.save(out_path, format="WEBP", lossless=True, method=6)
        else:
            out_path = OUTPUT_DIR / f"{input_path.stem}_border.png"
            result.save(out_path, format="PNG", optimize=True, compress_level=9)

        sheet_path = OUTPUT_DIR / f"{input_path.stem}_border_512.webp"
        create_contact_sheet([out_path], sheet_path)
        zip_path = OUTPUT_DIR / f"{input_path.stem}_border_512.zip"
        create_square_webp_zip([out_path], zip_path)
        print(
            f"สำเร็จ: {input_path.name} -> {out_path.name}, "
            f"{sheet_path.name}, {zip_path.name}"
        )
    except Exception as e:
        print(f"ผิดพลาด ({input_path.name}): {e}")


def split_stickers(input_path: Path, columns: int, rows: int) -> None:
    try:
        with Image.open(input_path) as raw_img:
            image = raw_img.convert("RGBA")

        width, height = image.size
        cell_width = width / columns
        cell_height = height / rows

        stem_dir = OUTPUT_DIR / f"{input_path.stem}_stickers"
        stem_dir.mkdir(parents=True, exist_ok=True)
        for old_file in stem_dir.iterdir():
            if old_file.is_file() and old_file.suffix.lower() in {".png", ".webp"}:
                old_file.unlink()
        zip_path = OUTPUT_DIR / f"{input_path.stem}_stickers_512.zip"
        if zip_path.exists():
            zip_path.unlink()
        sheet_path = OUTPUT_DIR / f"{input_path.stem}_stickers_512.webp"
        if sheet_path.exists():
            sheet_path.unlink()
        fmt = OUTPUT_FORMAT.strip().upper()

        count = 0
        output_paths = []
        for row in range(rows):
            for column in range(columns):
                x0 = int(round(column * cell_width))
                y0 = int(round(row * cell_height))
                x1 = int(round((column + 1) * cell_width))
                y1 = int(round((row + 1) * cell_height))

                cell = image.crop((x0, y0, x1, y1))
                sticker = remove_cell_background(cell)
                if sticker.getchannel("A").getbbox() is None:
                    continue
                sticker = crop_to_content(sticker)
                content_size = max(1, MAX_SIZE - 2 * max(BORDER_WIDTH, 0))
                sticker = resize_to_max_size(sticker, content_size)
                sticker = fill_inner_transparency(sticker)
                sticker = add_black_border(sticker, BORDER_WIDTH)

                if sticker.getchannel("A").getbbox() is None:
                    continue

                count += 1
                if fmt == "WEBP":
                    out_path = stem_dir / f"{count:02d}.webp"
                    sticker.save(out_path, format="WEBP", lossless=True, method=6)
                else:
                    out_path = stem_dir / f"{count:02d}.png"
                    sticker.save(out_path, format="PNG", optimize=True, compress_level=9)
                output_paths.append(out_path)

        create_contact_sheet(output_paths, sheet_path)
        create_square_webp_zip(output_paths, zip_path)
        print(
            f"แยกสติ๊กเกอร์สำเร็จ: {input_path.name} -> {count} รูปใน "
            f"{stem_dir.name}/, {sheet_path.name} และ {zip_path.name}"
        )
    except Exception as e:
        print(f"ผิดพลาด ({input_path.name}): {e}")


def parse_grid(value: str) -> tuple[int, int]:
    try:
        columns, rows = value.lower().split("x", 1)
        columns_int = int(columns)
        rows_int = int(rows)
        if columns_int < 1 or rows_int < 1:
            raise ValueError
        return columns_int, rows_int
    except (AttributeError, ValueError):
        raise argparse.ArgumentTypeError("รูปแบบตารางต้องเป็นตัวเลขคอลัมน์ x แถว เช่น 4x5")


def main() -> None:
    parser = argparse.ArgumentParser(description="แยกพื้นหลังและสติ๊กเกอร์จากภาพ")
    parser.add_argument(
        "--split",
        action="store_true",
        help="แยกภาพเป็นสติ๊กเกอร์ทีละภาพ",
    )
    parser.add_argument(
        "--grid",
        type=parse_grid,
        default=(4, 4),
        help="จำนวนช่องในภาพ คอลัมน์ x แถว (ค่าเริ่มต้น: 4x4)",
    )
    options = parser.parse_args()

    if not INPUT_DIR.exists():
        INPUT_DIR.mkdir(parents=True, exist_ok=True)
        print("สร้างโฟลเดอร์ input แล้ว ให้นำรูปไปใส่แล้วรันใหม่อีกครั้งครับ")
        return

    exts = {".png", ".webp", ".jpg", ".jpeg"}
    files = sorted([p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts])

    if not files:
        print("ไม่พบไฟล์รูปในโฟลเดอร์ input ครับ")
        return

    for f in files:
        if options.split:
            split_stickers(f, options.grid[0], options.grid[1])
        else:
            process_file(f)


if __name__ == "__main__":
    main()