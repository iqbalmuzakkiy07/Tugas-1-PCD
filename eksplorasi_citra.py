import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================================
# 1. MEMBACA CITRA (FOTO YANG KAMU UPLOAD)
# ==========================================================

image_path = "image.jpeg"   # Ganti jika nama file berbeda

img = cv2.imread(image_path)

if img is None:
    raise Exception("Gambar tidak ditemukan!")

# Konversi dari BGR ke RGB
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# ==========================================================
# 2. REPRESENTASI MATRIKS DAN VEKTOR
# ==========================================================

print("\n===== REPRESENTASI MATRIKS (5x5 piksel pertama) =====")
print(img_rgb[:5, :5])

flatten_vector = img_rgb.flatten()

print("\n===== REPRESENTASI VEKTOR (20 elemen pertama) =====")
print(flatten_vector[:20])

# ==========================================================
# 3. ANALISIS PARAMETER CITRA
# ==========================================================

height, width, channels = img_rgb.shape
resolution = f"{width} x {height}"
aspect_ratio = width / height

bit_depth_per_channel = img_rgb.dtype.itemsize * 8
total_bit_per_pixel = bit_depth_per_channel * channels

memory_bytes = img_rgb.nbytes
memory_kb = memory_bytes / 1024
memory_mb = memory_kb / 1024

# Simulasi: resolusi 2x dan bit depth setengah
new_width = width * 2
new_height = height * 2
new_bit = total_bit_per_pixel / 2

new_memory_bytes = new_width * new_height * (new_bit / 8)

print("\n===== ANALISIS PARAMETER =====")
print("Resolusi Spasial :", resolution)
print("Jumlah Channel :", channels)
print("Bit depth per channel :", bit_depth_per_channel)
print("Total bit per pixel :", total_bit_per_pixel)
print("Aspect Ratio :", round(aspect_ratio, 3))
print("Ukuran Memori :", round(memory_mb,2), "MB")

print("\nJika resolusi 2x dan bit depth setengah:")
print("Perkiraan memori baru:", round(new_memory_bytes/1024/1024,2), "MB")

# ==========================================================
# 4. MANIPULASI DASAR
# ==========================================================

# Cropping (ambil bagian tengah)
cropped = img_rgb[300:900, 200:800]

# Resizing (diperkecil 50%)
resized = cv2.resize(img_rgb, (width//2, height//2))

# Rotasi 90 derajat
rotated = cv2.rotate(img_rgb, cv2.ROTATE_90_CLOCKWISE)

# Flipping horizontal
flipped = cv2.flip(img_rgb, 1)

# ==========================================================
# 5. VISUALISASI
# ==========================================================

plt.figure(figsize=(12,10))

plt.subplot(2,3,1)
plt.title("Citra Asli")
plt.imshow(img_rgb)
plt.axis("off")

plt.subplot(2,3,2)
plt.title("Cropping")
plt.imshow(cropped)
plt.axis("off")

plt.subplot(2,3,3)
plt.title("Resizing")
plt.imshow(resized)
plt.axis("off")

plt.subplot(2,3,4)
plt.title("Rotasi 90°")
plt.imshow(rotated)
plt.axis("off")

plt.subplot(2,3,5)
plt.title("Flipping")
plt.imshow(flipped)
plt.axis("off")

plt.tight_layout()
plt.show()