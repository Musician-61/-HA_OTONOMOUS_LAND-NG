from abc import ABC, abstractmethod
import cv2
import numpy as np


class TemelAlgilamaModulu(ABC):
    """Arkadasinin PyTorch modeli geldiginde bu siniftan turetilip karar_dugumu'ne takilir."""

    @abstractmethod
    def tahmin_et(self, rgb_img: np.ndarray, **baglam):
        """
        Girdi : rgb_img (H, W, 3) uint8 (BGR)
        Cikti :
            guvenli_maske : (H, W) bool (True = guvenli zemin: cim/asfalt/toprak)
            derinlik_m    : (H, W) float32 veya None
        """
        pass


class MockAlgilamaModulu(TemelAlgilamaModulu):
    """Gercek PyTorch modeli gelene kadar 3 zeminde sistemi test etmek icin gecici modul."""

    def __init__(self, zemin_turu: str = 'asfalt'):
        self.zemin_turu = zemin_turu.lower()

    def tahmin_et(self, rgb_img: np.ndarray, **baglam):
        h, w = rgb_img.shape[:2]
        hsv = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2HSV)

        if self.zemin_turu == 'asfalt':
            # Koyu/orta gri asfalt (parlak kaldirimi ve siyah/gumus araclari dislar)
            guvenli_maske = cv2.inRange(hsv, (0, 0, 18), (179, 32, 135)) > 0
        elif self.zemin_turu == 'toprak':
            # Sicak kahverengi/toprak tonlari
            guvenli_maske = cv2.inRange(hsv, (5, 35, 35), (28, 255, 220)) > 0
        else:
            # Cim (yesil tonlari)
            guvenli_maske = cv2.inRange(hsv, (28, 35, 25), (92, 255, 220)) > 0

        kernel = np.ones((7, 7), np.uint8)
        maske_u8 = cv2.morphologyEx(guvenli_maske.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        maske_u8 = cv2.morphologyEx(maske_u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        guvenli_maske = maske_u8 > 0

        if baglam.get('derinlik_gerekli', False):
            irtifa = max(float(baglam.get('irtifa_m', 9.0)), 1.0)
            derinlik_m = np.full((h, w), irtifa, dtype=np.float32)
        else:
            derinlik_m = None

        return guvenli_maske, derinlik_m


class PyTorchSegmentasyonModulu(TemelAlgilamaModulu):
    """
    ARKADASININ BILGISAYARINDA KULLANILACAK SABLON:
    Egitilen 8M parametreli model hazir oldugunda sadece bu sinif doldurulup
    karar_dugumu.py icinde aktif edilir; tarama ve ucus kodu hic degismez.
    """

    def __init__(self, agirlik_yolu: str, guvenli_sinif_idleri=(1, 2, 3), giris_boyutu=(512, 512)):
        import torch
        self.torch = torch
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.guvenli_sinif_idleri = set(guvenli_sinif_idleri)
        self.giris_boyutu = giris_boyutu
        self.model = None
        raise NotImplementedError("Arkadasinin model sinifini ve agirlik yuklemesini buraya ekle.")

    def tahmin_et(self, rgb_img: np.ndarray, **baglam):
        h, w = rgb_img.shape[:2]
        rgb = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, self.giris_boyutu)
        tensor = self.torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        tensor = tensor.to(self.device)

        with self.torch.no_grad():
            logits = self.model(tensor)
            sinif_haritasi = self.torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

        sinif_orijinal = cv2.resize(
            sinif_haritasi.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
        )
        guvenli_maske = np.isin(sinif_orijinal, list(self.guvenli_sinif_idleri))
        return guvenli_maske, None
