import math
import cv2
import numpy as np

from drone_kontrol.geometri_motoru import quaternion_to_rotation_matrix


class SemantikRiskHaritasi:
    """
    Sifir on bilgili (%100 gri baslayan) Canli 2B Semantik Risk Haritasi.
    - Log-Odds Bayes guncellemesi (gurultuye dayanikli)
    - Risk Inflation (engel sisirme) ve Abort Kara Listesi (Tabu)
    - Pil erisilebilirlik cemberli maliyet fonksiyonu (bilinen guvenli alan secimi)
    - Frontier-Based Exploration (bilinmeyen gri sinirlara spontane kesif)
    """

    def __init__(self, x_min=-38.0, x_max=42.0, y_min=-40.0, y_max=40.0, res=0.40):
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y_min = float(y_min)
        self.y_max = float(y_max)
        self.res = float(res)

        self.rows = int(round((self.x_max - self.x_min) / self.res))
        self.cols = int(round((self.y_max - self.y_min) / self.res))

        # Onceden hesaplanan hucre merkez koordinatlari (NED)
        r_idx = np.arange(self.rows, dtype=np.float32)
        c_idx = np.arange(self.cols, dtype=np.float32)
        self.cell_x = (self.x_max - (r_idx + 0.5) * self.res)[:, None]  # Kuzey = ust satir
        self.cell_y = (self.y_min + (c_idx + 0.5) * self.res)[None, :]  # Dogu  = sag sutun

        self.sifirla()

    def sifirla(self):
        """Haritayi %100 gri (bilinmeyen) haline dondurur."""
        self.log_odds = np.zeros((self.rows, self.cols), dtype=np.float32)
        self.kara_liste = np.zeros((self.rows, self.cols), dtype=bool)
        self.kara_liste_noktalari = []
        self.aktif_frontier_ned = None
        self.son_bilinen_hedef_ned = None
        self.son_frontier_maske = np.zeros((self.rows, self.cols), dtype=bool)

    def _ned_to_rc(self, x_ned: float, y_ned: float):
        r = int((self.x_max - x_ned) / self.res)
        c = int((y_ned - self.y_min) / self.res)
        return r, c

    def _rc_to_ned(self, r: int, c: int):
        x = self.x_max - (r + 0.5) * self.res
        y = self.y_min + (c + 0.5) * self.res
        return float(x), float(y)

    def kara_listeye_ekle(self, x_ned: float, y_ned: float, yaricap_m: float = 2.4):
        """ABORT yiyen veya canli teyitte basarisiz olan noktayi haritada yasaklar."""
        r, c = self._ned_to_rc(x_ned, y_ned)
        if 0 <= r < self.rows and 0 <= c < self.cols:
            r_hucre = max(1, int(round(yaricap_m / self.res)))
            mask_u8 = self.kara_liste.astype(np.uint8)
            cv2.circle(mask_u8, (c, r), r_hucre, 1, -1)
            self.kara_liste = mask_u8 > 0
            self.kara_liste_noktalari.append((float(x_ned), float(y_ned)))
            self.aktif_frontier_ned = None

    def guncelle(
        self,
        guvenli_maske: np.ndarray,
        x_ned: float,
        y_ned: float,
        irtifa_m: float,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        attitude_q,
    ):
        """Alt kameradaki segmentasyon maskesini 3B yonelimle duzeltip 2B haritaya isler."""
        if irtifa_m < 2.2 or fx is None:
            return

        rot = quaternion_to_rotation_matrix(attitude_q)
        # Asiri yatma (>25 deg) sirasinda haritayi bozma
        if rot[2, 2] < 0.90:
            return

        h, w = guvenli_maske.shape
        stride = max(2, min(w, h) // 110)

        us = np.arange(0, w, stride, dtype=np.float32)
        vs = np.arange(0, h, stride, dtype=np.float32)
        uu, vv = np.meshgrid(us, vs)
        sub_mask = guvenli_maske[::stride, ::stride].ravel()

        # Kamera -> FRD isinlari (ust kenar = +X ileri, sag kenar = +Y sag, optik eksen = +Z asagi)
        rx = -(vv.ravel() - cy) / fy
        ry = (uu.ravel() - cx) / fx
        rz = np.ones_like(rx)
        rays_frd = np.vstack((rx, ry, rz))

        # FRD -> NED donusumu (roll/pitch/yaw tam duzeltmeli)
        rays_ned = rot @ rays_frd
        z_comp = rays_ned[2]
        valid = z_comp > 0.40
        if not np.any(valid):
            return

        t = irtifa_m / z_comp[valid]
        gx = x_ned + t * rays_ned[0, valid]
        gy = y_ned + t * rays_ned[1, valid]
        g_safe = sub_mask[valid]

        # Harita sinirlari ve 18m gorus yaricapi icinde kalanlari al
        r_idx = ((self.x_max - gx) / self.res).astype(np.int32)
        c_idx = ((gy - self.y_min) / self.res).astype(np.int32)
        in_bounds = (
            (r_idx >= 0) & (r_idx < self.rows) &
            (c_idx >= 0) & (c_idx < self.cols) &
            ((gx - x_ned) ** 2 + (gy - y_ned) ** 2 <= 18.0 ** 2)
        )
        r_idx = r_idx[in_bounds]
        c_idx = c_idx[in_bounds]
        g_safe = g_safe[in_bounds]

        # Kare basina hucreye tek Bayes guncellemesi (sinir catismasinda engel kazanir)
        safe_hit = np.zeros((self.rows, self.cols), dtype=bool)
        unsafe_hit = np.zeros((self.rows, self.cols), dtype=bool)
        safe_hit[r_idx[g_safe], c_idx[g_safe]] = True
        unsafe_hit[r_idx[~g_safe], c_idx[~g_safe]] = True

        self.log_odds[unsafe_hit] -= 1.05
        self.log_odds[safe_hit & (~unsafe_hit)] += 0.65
        np.clip(self.log_odds, -4.5, 4.5, out=self.log_odds)

    def pil_erisilebilirlik_yaricapi(self, pil_yuzde: float) -> float:
        """Kalan pil yuzdesine gore ulasilabilir guvenli yaricap (m)."""
        return float(np.clip(pil_yuzde * 1.55, 5.0, 28.0))

    def bilinen_guvenli_hedef_bul(
        self,
        x_ned: float,
        y_ned: float,
        pil_yuzde: float,
        min_cap_m: float = 2.2,
    ):
        """
        Hafizada kesinlesmis guvenli alanlar icinden pil erisilebilirlik cemberindeki
        en dusuk maliyetli inis noktasini dondurur.
        """
        # Risk Inflation: engelleri 1 hucre (0.4m) sisir
        engel = (self.log_odds <= -0.5) | self.kara_liste
        engel_sis = cv2.dilate(engel.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

        kesin_guvenli = (self.log_odds >= 1.1) & (~engel_sis)
        if not np.any(kesin_guvenli):
            self.son_bilinen_hedef_ned = None
            return False, None, 0.0

        clear_r_m = cv2.distanceTransform(kesin_guvenli.astype(np.uint8), cv2.DIST_L2, 5) * self.res
        min_r_m = max(0.85, (min_cap_m * 0.5) - 0.15)
        gecerli = clear_r_m >= min_r_m

        if not np.any(gecerli):
            self.son_bilinen_hedef_ned = None
            return False, None, 0.0

        d_drone = np.hypot(self.cell_x - x_ned, self.cell_y - y_ned)
        r_pil = self.pil_erisilebilirlik_yaricapi(pil_yuzde)

        pil_ici = gecerli & (d_drone <= r_pil)
        aday_maske = pil_ici if np.any(pil_ici) else gecerli

        # Pil azaldikca mesafe cezasi artar (enerji koruma)
        pil_baski = max(0.0, (18.0 - pil_yuzde) / 18.0)
        w_mesafe = 0.22 + 0.55 * pil_baski

        skor = np.where(aday_maske, np.minimum(clear_r_m, 2.3) - w_mesafe * d_drone, -9999.0)
        br, bc = np.unravel_index(int(np.argmax(skor)), skor.shape)
        hedef_ned = self._rc_to_ned(int(br), int(bc))
        hedef_cap_m = float(clear_r_m[br, bc] * 2.0 + 0.8)

        self.son_bilinen_hedef_ned = hedef_ned
        return True, hedef_ned, hedef_cap_m

    def frontier_kesif_hedefi_bul(
        self,
        x_ned: float,
        y_ned: float,
        merkez_x: float,
        merkez_y: float,
        pil_yuzde: float,
        max_kesif_yaricapi: float = 22.0,
    ):
        """
        Frontier-Based Exploration: Bilinen ile bilinmeyen gri alanin sinirindaki
        en yuksek bilgi kazancina sahip yakin noktayi secer (baktigi yere geri donmez).
        """
        bilinmeyen = (np.abs(self.log_odds) < 0.25) & (~self.kara_liste)
        bilinen = np.abs(self.log_odds) >= 0.25

        if not np.any(bilinen) or not np.any(bilinmeyen):
            self.son_frontier_maske[:] = False
            self.aktif_frontier_ned = None
            return False, None

        bilinen_genis = cv2.dilate(bilinen.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        frontier = bilinmeyen & bilinen_genis
        self.son_frontier_maske = frontier

        # Bilgi kazanci: 6m x 6m penceredeki bilinmeyen (gri) orani
        info_gain = cv2.boxFilter(bilinmeyen.astype(np.float32), -1, (15, 15))

        # Mevcut frontier hedefine sadik kal (histerezis -> titremeyi onler)
        if self.aktif_frontier_ned is not None:
            fx_n, fy_n = self.aktif_frontier_ned
            fr, fc = self._ned_to_rc(fx_n, fy_n)
            dist_hedef = math.hypot(fx_n - x_ned, fy_n - y_ned)
            dist_merkez = math.hypot(fx_n - merkez_x, fy_n - merkez_y)
            r_pil = self.pil_erisilebilirlik_yaricapi(pil_yuzde)
            if (
                0 <= fr < self.rows and 0 <= fc < self.cols
                and dist_hedef > 2.2
                and dist_hedef <= r_pil
                and dist_merkez <= max_kesif_yaricapi
                and info_gain[fr, fc] >= 0.22
                and not self.kara_liste[fr, fc]
            ):
                return True, self.aktif_frontier_ned

        d_drone = np.hypot(self.cell_x - x_ned, self.cell_y - y_ned)
        d_merkez = np.hypot(self.cell_x - merkez_x, self.cell_y - merkez_y)
        r_pil = self.pil_erisilebilirlik_yaricapi(pil_yuzde)

        # Harita kenarindan 4 hucre iceride, 2.5m'den uzak ve pil menzilinde frontier sec
        kenar_mask = np.zeros((self.rows, self.cols), dtype=bool)
        kenar_mask[4:-4, 4:-4] = True

        aday = (
            frontier
            & kenar_mask
            & (info_gain >= 0.18)
            & (d_drone >= 2.5)
            & (d_drone <= min(r_pil, 18.0))
            & (d_merkez <= max_kesif_yaricapi)
        )

        if not np.any(aday):
            self.aktif_frontier_ned = None
            return False, None

        # Yakinlik + yuksek yeni bilgi kazanci skoru
        skor = np.where(aday, 2.6 * info_gain - 0.16 * d_drone, -9999.0)
        br, bc = np.unravel_index(int(np.argmax(skor)), skor.shape)
        self.aktif_frontier_ned = self._rc_to_ned(int(br), int(bc))
        return True, self.aktif_frontier_ned

    def kesif_orani_hesapla(self, x_ned: float, y_ned: float, yaricap_m: float = 18.0) -> float:
        d = np.hypot(self.cell_x - x_ned, self.cell_y - y_ned)
        bolge = d <= yaricap_m
        if not np.any(bolge):
            return 0.0
        bilinen = np.abs(self.log_odds[bolge]) >= 0.25
        return float(np.mean(bilinen))

    def mini_harita_ciz(
        self,
        x_ned: float,
        y_ned: float,
        attitude_q,
        pil_yuzde: float,
        hedef_ned=None,
        hedef_tipi: str = '',
        panel_boyut: int = 480,
    ) -> np.ndarray:
        """Drone merkezli 52m x 52m canli 2B Semantik Risk Radar Haritasi cizer."""
        # Tum haritayi renklendir (BGR)
        img = np.full((self.rows, self.cols, 3), (52, 52, 56), dtype=np.uint8)  # Gri: Bilinmeyen

        # Engel sisirme katmani (acik bordo)
        engel = self.log_odds <= -0.5
        engel_sis = cv2.dilate(engel.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        img[engel_sis] = (40, 40, 125)

        # Kesin engel (canli kirmizi)
        img[engel] = (45, 45, 215)

        # Guvenli zemin (kesinlestikce parlayan yesil)
        orta_guvenli = (self.log_odds >= 0.35) & (self.log_odds < 1.1) & (~engel_sis)
        kesin_guvenli = (self.log_odds >= 1.1) & (~engel_sis)
        img[orta_guvenli] = (40, 125, 45)
        img[kesin_guvenli] = (50, 200, 60)

        # Abort Kara Listesi (koyu mor-kirmizi)
        img[self.kara_liste] = (95, 20, 130)

        # Aktif Frontier siniri (turkuaz)
        img[self.son_frontier_maske] = (235, 215, 35)

        # Drone merkezli 52m x 52m pencere kirp (130 x 130 hucre)
        dr, dc = self._ned_to_rc(x_ned, y_ned)
        yarim = 65  # 65 * 0.40m = 26m her yone
        pencere = np.full((yarim * 2, yarim * 2, 3), (42, 42, 46), dtype=np.uint8)

        sr0, sr1 = max(0, dr - yarim), min(self.rows, dr + yarim)
        sc0, sc1 = max(0, dc - yarim), min(self.cols, dc + yarim)
        tr0, tc0 = sr0 - (dr - yarim), sc0 - (dc - yarim)
        if sr1 > sr0 and sc1 > sc0:
            pencere[tr0:tr0 + (sr1 - sr0), tc0:tc0 + (sc1 - sc0)] = img[sr0:sr1, sc0:sc1]

        harita = cv2.resize(pencere, (panel_boyut, panel_boyut), interpolation=cv2.INTER_NEAREST)
        px_per_m = panel_boyut / (yarim * 2 * self.res)
        cx_p, cy_p = panel_boyut // 2, panel_boyut // 2

        def ned_to_px(nx, ny):
            px = int(round(cx_p + (ny - y_ned) * px_per_m))
            py = int(round(cy_p - (nx - x_ned) * px_per_m))
            return px, py

        # 5m aralikli hafif radar izgarasi
        for m in range(-25, 26, 5):
            gx = int(round(cx_p + m * px_per_m))
            gy = int(round(cy_p - m * px_per_m))
            cv2.line(harita, (gx, 0), (gx, panel_boyut), (72, 72, 76), 1)
            cv2.line(harita, (0, gy), (panel_boyut, gy), (72, 72, 76), 1)

        # Pil erisilebilirlik cemberi (sari halka)
        r_pil = self.pil_erisilebilirlik_yaricapi(pil_yuzde)
        r_pil_px = int(round(r_pil * px_per_m))
        pil_renk = (0, 215, 255) if pil_yuzde > 10.0 else (0, 80, 255)
        cv2.circle(harita, (cx_p, cy_p), r_pil_px, pil_renk, 2, cv2.LINE_AA)
        cv2.putText(
            harita, f"Pil Menzili: {r_pil:.0f}m",
            (10, panel_boyut - 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, pil_renk, 1, cv2.LINE_AA
        )

        # Kara liste X isaretleri
        for kx, ky in self.kara_liste_noktalari:
            kpx, kpy = ned_to_px(kx, ky)
            if 0 <= kpx < panel_boyut and 0 <= kpy < panel_boyut:
                cv2.drawMarker(harita, (kpx, kpy), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 12, 2)

        # Secilen hedefe giden rota cizgisi
        if hedef_ned is not None:
            hx, hy = hedef_ned
            hpx, hpy = ned_to_px(hx, hy)
            h_renk = (0, 255, 120) if hedef_tipi == 'HAFIZA' else (255, 235, 0)
            cv2.line(harita, (cx_p, cy_p), (hpx, hpy), h_renk, 2, cv2.LINE_AA)
            cv2.circle(harita, (hpx, hpy), 8, h_renk, 2, cv2.LINE_AA)
            cv2.circle(harita, (hpx, hpy), 3, h_renk, -1)
            etiket = 'HAFIZA HEDEFI' if hedef_tipi == 'HAFIZA' else 'FRONTIER KESIF'
            cv2.putText(
                harita, etiket, (min(panel_boyut - 135, max(8, hpx - 50)), max(22, hpy - 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, h_renk, 1, cv2.LINE_AA
            )

        # Drone konumu ve burun yonu (beyaz ok)
        rot = quaternion_to_rotation_matrix(attitude_q)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        ok_x = int(round(cx_p + 16 * math.sin(yaw)))
        ok_y = int(round(cy_p - 16 * math.cos(yaw)))
        cv2.circle(harita, (cx_p, cy_p), 7, (255, 255, 255), -1)
        cv2.arrowedLine(harita, (cx_p, cy_p), (ok_x, ok_y), (255, 220, 40), 2, tipLength=0.45)

        # Kuzey (N) pusula isareti
        cv2.putText(harita, 'N', (panel_boyut - 26, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 235, 235), 2)
        return harita
