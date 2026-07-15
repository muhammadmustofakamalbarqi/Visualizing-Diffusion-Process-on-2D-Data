# Visualizing the Diffusion Process on 2D Data

Lab 4.4 — Modul 4 Pembelajaran Mesin

Implementasi **DDPM (Denoising Diffusion Probabilistic Model)** sederhana pada data toy 2D (*two moons*) untuk memvisualisasikan proses diffusion langkah demi langkah. Ramah CPU — tidak butuh GPU.

## Deskripsi

Notebook ini membangun diffusion model dari nol dengan PyTorch: forward diffusion (menambahkan noise bertahap), training MLP untuk memprediksi noise, lalu reverse diffusion (sampling) untuk menghasilkan data baru dari noise murni.

**Alur (IPO):**
- **Input:** data sintetis two moons (10.000 titik 2D) + jadwal noise (T=1000, beta 1e-4 → 0.02)
- **Proses:** forward diffusion → training MLP prediksi noise (5000 epoch, MSE loss) → reverse diffusion sampling
- **Output:** 2000 sampel hasil generate + visualisasi `diffusion_2d_toy.png` (data asli vs noised vs generated)

## Konfigurasi

| Parameter | Nilai |
|---|---|
| Diffusion steps (T) | 1000 |
| Beta schedule | linear, 1e-4 → 0.02 |
| Model | MLP (hidden 128) + time embedding |
| Epoch | 5000 |
| Batch size | 256 |
| Learning rate | 1e-3 |
| Device | CPU |

## Cara Menjalankan

1. Buka `Lab_4_4.ipynb` di Jupyter/Colab (CPU cukup).
2. Jalankan semua cell — training memakan beberapa menit di CPU.
3. Hasil visualisasi tersimpan sebagai `diffusion_2d_toy.png`.

## Hasil

Sampel hasil reverse diffusion membentuk kembali pola two moons dari noise Gaussian murni, membuktikan model berhasil mempelajari distribusi data.
