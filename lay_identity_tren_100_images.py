import os
import pickle
import time

# ============================================================
# CẤU HÌNH
# ============================================================

DATASET_PATH = r"D:\Project I\archive\webface_112x112"

MIN_IMAGES = 100

OUTPUT_FILE = "webface_identities_100plus.pkl"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ============================================================
# SCAN DATASET
# ============================================================

start_time = time.time()

qualified_info = {}

total_identities = 0
total_images = 0

print("Bắt đầu scan dataset...")
print(f"Dataset: {DATASET_PATH}")
print(f"Điều kiện: >= {MIN_IMAGES} ảnh/identity")
print()


with os.scandir(DATASET_PATH) as identities:

    for identity_entry in identities:

        if not identity_entry.is_dir():
            continue

        total_identities += 1

        image_names = []

        with os.scandir(identity_entry.path) as images:

            for image_entry in images:

                if not image_entry.is_file():
                    continue

                ext = os.path.splitext(image_entry.name)[1].lower()

                if ext in IMAGE_EXTENSIONS:
                    image_names.append(image_entry.name)

        num_images = len(image_names)

        total_images += num_images

        # Identity đạt >= 80 ảnh
        if num_images >= MIN_IMAGES:

            qualified_info[identity_entry.name] = image_names

        # Hiển thị tiến độ mỗi 500 identity
        if total_identities % 500 == 0:

            elapsed = time.time() - start_time

            print(
                f"Đã xử lý {total_identities:,} identity | "
                f"{total_images:,} ảnh | "
                f"Đạt điều kiện: {len(qualified_info):,} | "
                f"Thời gian: {elapsed:.1f}s"
            )


# ============================================================
# LƯU FILE
# ============================================================

with open(OUTPUT_FILE, "wb") as f:
    pickle.dump(
        qualified_info,
        f,
        protocol=pickle.HIGHEST_PROTOCOL
    )


# ============================================================
# KẾT QUẢ
# ============================================================

elapsed = time.time() - start_time

total_qualified_images = sum(
    len(images)
    for images in qualified_info.values()
)

print()
print("=" * 65)
print("HOÀN TẤT")
print("=" * 65)

print(f"Tổng số identity              : {total_identities:,}")
print(f"Tổng số ảnh toàn dataset      : {total_images:,}")

print("-" * 65)

print(f"Điều kiện                     : >= {MIN_IMAGES} ảnh/identity")
print(f"Số identity đạt điều kiện    : {len(qualified_info):,}")
print(f"Tổng số ảnh của identity đạt : {total_qualified_images:,}")

print("-" * 65)

print(f"Thời gian chạy                : {elapsed:.2f} giây")
print(f"File output                   : {OUTPUT_FILE}")

print("=" * 65)