"""Klasifikasi kanker payudara dengan K-Nearest Neighbor (tanpa library ML)."""
import csv
import random
from collections import Counter

FILE_DATA = "data_kanker_100.csv"
SEED = 42
RASIO_LATIH = 0.8
K = 3


def baca_data(nama_file):
    with open(nama_file, newline="") as f:
        baris = list(csv.reader(f))[1:]                 # lewati header
    # kolom 0 = nomor data, 1..10 = fitur, 11 = kelas
    return [([float(v) for v in b[1:-1]], b[-1]) for b in baris]


def bagi_data(data):
    """Pembagian stratified: proporsi tiap kelas dipertahankan."""
    acak = random.Random(SEED)
    latih, uji = [], []
    for kelas in sorted({y for _, y in data}):
        grup = [d for d in data if d[1] == kelas]
        acak.shuffle(grup)
        n = int(len(grup) * RASIO_LATIH)
        latih += grup[:n]
        uji += grup[n:]
    return latih, uji


def jarak_manhattan(a, b):
    return sum(abs(p - q) for p, q in zip(a, b))


def prediksi(latih, x, k):
    tetangga = sorted((jarak_manhattan(x, xl), y) for xl, y in latih)[:k]
    return Counter(y for _, y in tetangga).most_common(1)[0][0]


def main():
    data = baca_data(FILE_DATA)
    latih, uji = bagi_data(data)
    print(f"Total data: {len(data)} | latih: {len(latih)} | uji: {len(uji)}\n")

    print(f"K yang digunakan: {K}\n")

    hasil = Counter()
    print("No  Aktual  Prediksi  Ket")
    for i, (x, y) in enumerate(uji, 1):
        p = prediksi(latih, x, K)
        hasil[(y, p)] += 1
        print(f"{i:<3} {y:<7} {p:<9} {'Benar' if p == y else 'Salah'}")

    benar = sum(n for (y, p), n in hasil.items() if y == p)
    print("\nConfusion matrix (aktual -> prediksi):")
    for y in ("Ganas", "Jinak"):
        for p in ("Ganas", "Jinak"):
            print(f"  {y} -> {p}: {hasil[(y, p)]}")
    print(f"\nAkurasi = {benar}/{len(uji)} = {benar / len(uji):.2%}")


if __name__ == "__main__":
    main()
