import math
import numpy as np


def quaternion_to_rotation_matrix(q) -> np.ndarray:
    """PX4 VehicleAttitude (w, x, y, z) kuaterniyonunu FRD->NED donusum matrisine cevirir."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-9:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm

    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


# Alt kamera optik cercevesi (X:sag, Y:asagi, Z:ileri/yere) -> Drone FRD (X:on, Y:sag, Z:asagi)
R_FRD_FROM_CAM = np.array([
    [0.0, -1.0, 0.0],
    [1.0,  0.0, 0.0],
    [0.0,  0.0, 1.0],
], dtype=np.float64)


def egim_hesapla(
    derinlik_m: np.ndarray,
    aday_maske: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    attitude_q,
    ornekleme_adimi: int = 4,
):
    """
    Aday bolgedeki piksellerden 3B nokta bulutu olusturur, PCA ile duzlem uydurur
    ve yercekimi dogrultusuna gore gercek egim acisini (derece) dondurur.
    """
    # Hiz icin pikselleri duzenli aralikla ornekle (ornegin her 4. piksel)
    maske_alt = aday_maske[::ornekleme_adimi, ::ornekleme_adimi]
    derinlik_alt = derinlik_m[::ornekleme_adimi, ::ornekleme_adimi]

    vs, us = np.where(maske_alt & (derinlik_alt > 0.3) & np.isfinite(derinlik_alt))
    if len(us) < 30:
        return None, None  # Duzlem uydurmak icin yetersiz nokta

    # Orijinal piksel koordinatlarina don
    u = us.astype(np.float64) * ornekleme_adimi
    v = vs.astype(np.float64) * ornekleme_adimi
    z = derinlik_alt[vs, us].astype(np.float64)

    # 1. Ters projeksiyon: 2B -> 3B (kamera cercevesi)
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    noktalar = np.stack((x, y, z), axis=1)

    # 2. Duzlem uydurma: Kovaryans matrisinin en kucuk ozvektoru = yuzey normali
    merkez = np.mean(noktalar, axis=0)
    fark = noktalar - merkez
    kovaryans = fark.T @ fark
    _, ozvektorler = np.linalg.eigh(kovaryans)
    normal_cam = ozvektorler[:, 0]  # En kucuk ozdegere ait birim normal

    # Normali kameraya (yukariya, -Z_cam) dogru yonlendir
    if normal_cam[2] > 0:
        normal_cam = -normal_cam

    # 3. Kamera -> FRD -> NED donusumu
    normal_frd = R_FRD_FROM_CAM @ normal_cam
    r_ned_from_frd = quaternion_to_rotation_matrix(attitude_q)
    normal_ned = r_ned_from_frd @ normal_frd

    # 4. Yercekimi (NED Z ekseni) ile aci
    cos_aci = np.clip(abs(normal_ned[2]), 0.0, 1.0)
    egim_derece = math.degrees(math.acos(cos_aci))

    # Duzlem kalinti hatasi (puruzluluk / guvenilirlik gostergesi)
    duzlem_hatasi = float(np.mean(np.abs(fark @ normal_cam)))
    return egim_derece, duzlem_hatasi


def metrik_genislik_hesapla(piksel_alani: int, irtifa_m: float, fx: float, fy: float) -> float:
    """Duz zemin varsayimi altinda aday bolgenin yaklasik metrik capini (metre) hesaplar."""
    if irtifa_m <= 0.2 or piksel_alani <= 0:
        return 0.0
    piksel_basi_alan_m2 = (irtifa_m * irtifa_m) / (fx * fy)
    toplam_alan_m2 = piksel_alani * piksel_basi_alan_m2
    return 2.0 * math.sqrt(toplam_alan_m2 / math.pi)
