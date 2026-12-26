import json
import math
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String
from px4_msgs.msg import VehicleAttitude, VehicleLocalPosition

from drone_kontrol.algilama_modulu import MockAlgilamaModulu
from drone_kontrol.geometri_motoru import (
    egim_hesapla,
    quaternion_to_rotation_matrix,
)
from drone_kontrol.harita_motoru import SemantikRiskHaritasi


class InisKararDugumu(Node):
    def __init__(self):
        super().__init__('inis_karar_dugumu')

        self.declare_parameter('mod', 'segmentasyon')
        self.declare_parameter('zemin_turu', 'asfalt')
        self.declare_parameter('canli_ekran', True)
        self.declare_parameter('egim_esigi_deg', 10.0)
        self.declare_parameter('ayak_izi_m', 2.2)
        self.declare_parameter('min_cap_m', 2.2)
        self.declare_parameter('min_guvenli_oran', 0.88)
        self.declare_parameter('islem_hz', 6.0)
        self.declare_parameter('ema_alpha', 0.25)
        self.declare_parameter('gecis_skor_farki', 0.40)

        self.mod = self.get_parameter('mod').get_parameter_value().string_value
        self.zemin_turu = self.get_parameter('zemin_turu').get_parameter_value().string_value
        self.canli_ekran = self.get_parameter('canli_ekran').get_parameter_value().bool_value
        self.egim_esigi = self.get_parameter('egim_esigi_deg').get_parameter_value().double_value
        self.ayak_izi_m = self.get_parameter('ayak_izi_m').get_parameter_value().double_value
        self.min_cap_m = self.get_parameter('min_cap_m').get_parameter_value().double_value
        self.min_guvenli_oran = self.get_parameter('min_guvenli_oran').get_parameter_value().double_value
        self.ema_alpha = self.get_parameter('ema_alpha').get_parameter_value().double_value
        self.gecis_skor_farki = self.get_parameter('gecis_skor_farki').get_parameter_value().double_value
        self.min_periyot = 1.0 / max(
            self.get_parameter('islem_hz').get_parameter_value().double_value, 0.5
        )

        # Arkadasinin 8M parametreli modeli gelince sadece bu satir PyTorchSegmentasyonModulu olacak
        self.algilama = MockAlgilamaModulu(zemin_turu=self.zemin_turu)
        self.harita = SemantikRiskHaritasi()
        self.bridge = CvBridge()

        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None
        self.attitude_q = [1.0, 0.0, 0.0, 0.0]
        self.x_ned = 0.0
        self.y_ned = 0.0
        self.irtifa_m = 0.0
        self.son_islem_zamani = 0.0

        # Ucus dugumunden gelen durum, pil ve harita sifirlama/kara liste senkronizasyonu
        self.ucus_durumu = 'BEKLEMEDE'
        self.pil_yuzde = 100.0
        self.acil_merkez_ned = (0.0, 0.0)
        self.son_sifirla_id = 0
        self.son_kara_liste_id = 0

        self.takip_uv = None
        self.takip_r_px = 0.0
        self.gecis_sayaci = 0
        self.kararli_kare = 0
        self.grid_sekil = None
        self.uzaklik_px_grid = None

        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.create_subscription(CameraInfo, '/camera/camera_info', self.camera_info_cb, 10)
        self.create_subscription(Image, '/camera/image_raw', self.image_cb, 10)
        self.create_subscription(String, '/ucus_komut', self.ucus_komut_cb, 10)
        self.create_subscription(
            VehicleAttitude, '/fmu/out/vehicle_attitude', self.attitude_cb, px4_qos
        )
        self.create_subscription(
            VehicleLocalPosition, '/fmu/out/vehicle_local_position_v1', self.pos_cb, px4_qos
        )

        self.karar_pub = self.create_publisher(String, '/inis_karari', 10)
        self.get_logger().info(
            f'Karar dugumu hazir (Canli 2B Harita + Frontier + IBVS) | '
            f'Mod: {self.mod.upper()} | Zemin: {self.zemin_turu}'
        )

    def camera_info_cb(self, msg: CameraInfo):
        if self.fx is None:
            self.fx = float(msg.k[0])
            self.cx = float(msg.k[2])
            self.fy = float(msg.k[4])
            self.cy = float(msg.k[5])
            self.get_logger().info(
                f'Kamera kalibrasyonu alindi: fx={self.fx:.2f}, fy={self.fy:.2f}'
            )

    def attitude_cb(self, msg: VehicleAttitude):
        self.attitude_q = msg.q

    def pos_cb(self, msg: VehicleLocalPosition):
        if msg.xy_valid and msg.z_valid:
            self.x_ned = float(msg.x)
            self.y_ned = float(msg.y)
            self.irtifa_m = float(-msg.z)

    def ucus_komut_cb(self, msg: String):
        try:
            veri = json.loads(msg.data)
        except json.JSONDecodeError:
            return

        self.ucus_durumu = str(veri.get('durum', self.ucus_durumu))
        self.pil_yuzde = float(veri.get('pil_yuzde', self.pil_yuzde))
        merkez = veri.get('acil_merkez_ned')
        if merkez and len(merkez) == 2:
            self.acil_merkez_ned = (float(merkez[0]), float(merkez[1]))

        sifirla_id = int(veri.get('harita_sifirla_id', 0))
        if sifirla_id > self.son_sifirla_id:
            self.son_sifirla_id = sifirla_id
            self.harita.sifirla()
            self.takip_uv = None
            self.kararli_kare = 0
            self.get_logger().warn('>>> 2B HARITA SIFIRLANDI (%100 Gri - Sifir On Bilgi Modu)!')

        kara_id = int(veri.get('kara_liste_id', 0))
        if kara_id > self.son_kara_liste_id:
            self.son_kara_liste_id = kara_id
            kl_pt = veri.get('kara_liste_ned')
            if kl_pt and len(kl_pt) == 2:
                self.harita.kara_listeye_ekle(float(kl_pt[0]), float(kl_pt[1]))
                self.get_logger().warn(
                    f'>>> KARA LISTEYE EKLENDI (Tabu): x={kl_pt[0]:.1f}, y={kl_pt[1]:.1f}'
                )

    def _uzaklik_grid_al(self, kh: int, kw: int) -> np.ndarray:
        if self.grid_sekil != (kh, kw):
            yy, xx = np.ogrid[:kh, :kw]
            self.uzaklik_px_grid = (
                np.hypot(xx - (kw / 2.0), yy - (kh / 2.0)).astype(np.float32) * 2.0
            )
            self.grid_sekil = (kh, kw)
        return self.uzaklik_px_grid

    def _en_yakin_yeterli_aday_bul(self, guvenli_maske: np.ndarray, merkez_guvenli: bool):
        h, w = guvenli_maske.shape
        irtifa = max(self.irtifa_m, 1.0)

        if merkez_guvenli:
            merkez_r_px = float((self.ayak_izi_m * 0.5) * self.fx / irtifa)
            self.takip_uv = (w / 2.0, h / 2.0)
            self.takip_r_px = merkez_r_px
            self.gecis_sayaci = 0
            self.kararli_kare = 10
            return True, True, self.ayak_izi_m, self.takip_uv, merkez_r_px, (0.0, 0.0)

        kh, kw = h // 2, w // 2
        kucuk = cv2.resize(
            guvenli_maske.astype(np.uint8), (kw, kh), interpolation=cv2.INTER_NEAREST
        )

        marj_y = max(12, int(kh * 0.08))
        marj_x = max(12, int(kw * 0.08))
        kucuk[:marj_y, :] = 0
        kucuk[-marj_y:, :] = 0
        kucuk[:, :marj_x] = 0
        kucuk[:, -marj_x:] = 0

        dist_px_k = cv2.distanceTransform(kucuk, cv2.DIST_L2, 5)
        dist_m = dist_px_k * (2.0 * irtifa / self.fx)
        uzaklik_m = self._uzaklik_grid_al(kh, kw) * (irtifa / self.fx)

        min_r_m = self.min_cap_m * 0.5
        gecerli = dist_m >= min_r_m

        if not np.any(gecerli) or self.irtifa_m < 2.0:
            self.takip_uv = None
            self.takip_r_px = 0.0
            self.gecis_sayaci = 0
            self.kararli_kare = 0
            return False, False, 0.0, (w / 2.0, h / 2.0), 0.0, (0.0, 0.0)

        skor_map = np.where(gecerli, np.minimum(dist_m, 2.2) - 0.35 * uzaklik_m, -999.0)
        g_v_k, g_u_k = np.unravel_index(int(np.argmax(skor_map)), skor_map.shape)
        g_skor = float(skor_map[g_v_k, g_u_k])
        g_r_px = float(dist_px_k[g_v_k, g_u_k] * 2.0)

        if self.takip_uv is None:
            self.takip_uv = (float(g_u_k * 2), float(g_v_k * 2))
            self.takip_r_px = g_r_px
            self.gecis_sayaci = 0
            self.kararli_kare = 1
        else:
            pu_k = int(np.clip(self.takip_uv[0] / 2.0, 0, kw - 1))
            pv_k = int(np.clip(self.takip_uv[1] / 2.0, 0, kh - 1))
            pencere = max(24, int(kw * 0.12))
            x0, x1 = max(0, pu_k - pencere), min(kw, pu_k + pencere)
            y0, y1 = max(0, pv_k - pencere), min(kh, pv_k + pencere)

            yerel_skor_harita = skor_map[y0:y1, x0:x1]
            lv_rel, lu_rel = np.unravel_index(
                int(np.argmax(yerel_skor_harita)), yerel_skor_harita.shape
            )
            l_v_k, l_u_k = y0 + int(lv_rel), x0 + int(lu_rel)
            l_skor = float(skor_map[l_v_k, l_u_k])
            l_r_px = float(dist_px_k[l_v_k, l_u_k] * 2.0)

            yerel_gecerli = l_skor > -500.0
            cok_daha_iyi = g_skor > (l_skor + self.gecis_skor_farki)

            if yerel_gecerli and not cok_daha_iyi:
                self.gecis_sayaci = 0
                a = self.ema_alpha
                self.takip_uv = (
                    (1.0 - a) * self.takip_uv[0] + a * float(l_u_k * 2),
                    (1.0 - a) * self.takip_uv[1] + a * float(l_v_k * 2),
                )
                self.takip_r_px = (1.0 - a) * self.takip_r_px + a * l_r_px
                self.kararli_kare = min(self.kararli_kare + 1, 50)
            else:
                self.gecis_sayaci += 1
                if (not yerel_gecerli) or (self.gecis_sayaci >= 3):
                    self.takip_uv = (float(g_u_k * 2), float(g_v_k * 2))
                    self.takip_r_px = g_r_px
                    self.gecis_sayaci = 0
                    self.kararli_kare = 1

        aday_u, aday_v = self.takip_uv
        aday_r_px = self.takip_r_px
        aday_cap_m = 2.0 * aday_r_px * irtifa / self.fx

        dx_frd = -(aday_v - self.cy) * irtifa / self.fy
        dy_frd = (aday_u - self.cx) * irtifa / self.fx
        rot = quaternion_to_rotation_matrix(self.attitude_q)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        dx_ned = dx_frd * math.cos(yaw) - dy_frd * math.sin(yaw)
        dy_ned = dx_frd * math.sin(yaw) + dy_frd * math.cos(yaw)

        aday_var = aday_cap_m >= (self.min_cap_m * 0.90)
        aday_kararli = aday_var and (self.kararli_kare >= 3)
        return aday_var, aday_kararli, aday_cap_m, (aday_u, aday_v), aday_r_px, (dx_ned, dy_ned)

    def _cift_panel_ciz(
        self, bgr_img, guvenli_maske, roi_kutu, guvenli, guvenli_oran,
        aday_var, aday_kararli, aday_uv, aday_r_px, aday_cap_m,
        harita_hedef_var, harita_hedef_ned, frontier_var, frontier_ned,
        kesif_orani, sure_ms
    ):
        # 1) SOL PANEL: Alt Kamera + Segmentasyon Maskesi
        h, w = bgr_img.shape[:2]
        sol = bgr_img.copy()
        renk_katmani = np.zeros_like(bgr_img)
        renk_katmani[guvenli_maske] = (0, 200, 0)
        renk_katmani[~guvenli_maske] = (0, 0, 180)
        sol = cv2.addWeighted(sol, 0.72, renk_katmani, 0.28, 0)

        x1, y1, x2, y2 = roi_kutu
        kutu_rengi = (0, 255, 0) if guvenli else (0, 0, 255)
        cv2.rectangle(sol, (x1, y1), (x2, y2), kutu_rengi, 3)
        cv2.drawMarker(
            sol, (w // 2, h // 2), kutu_rengi,
            markerType=cv2.MARKER_CROSS, markerSize=22, thickness=2
        )

        if guvenli:
            cv2.putText(
                sol, f"INIS KILITLI ({self.ayak_izi_m:.1f}m)",
                (x1, max(35, y1 - 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA
            )
        elif aday_var and aday_r_px > 10:
            au, av = int(aday_uv[0]), int(aday_uv[1])
            renk = (255, 255, 0) if aday_kararli else (0, 165, 255)
            etiket = f"IBVS ADAY ({aday_cap_m:.1f}m)" if aday_kararli else "ANALIZ..."
            cv2.circle(sol, (au, av), int(aday_r_px), renk, 2)
            cv2.circle(sol, (au, av), 6, renk, -1)
            cv2.arrowedLine(sol, (w // 2, h // 2), (au, av), renk, 3, tipLength=0.14)
            cv2.putText(
                sol, etiket, (max(10, au - 80), max(35, av - 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, renk, 2, cv2.LINE_AA
            )

        sol_panel = cv2.resize(sol, (680, 510))

        # 2) SAG PANEL: Canli 2B Semantik Risk Haritasi (Fog of War)
        gosterilecek_hedef = None
        hedef_tipi = ''
        if harita_hedef_var and harita_hedef_ned is not None:
            gosterilecek_hedef = harita_hedef_ned
            hedef_tipi = 'HAFIZA'
        elif frontier_var and frontier_ned is not None:
            gosterilecek_hedef = frontier_ned
            hedef_tipi = 'FRONTIER'

        radar = self.harita.mini_harita_ciz(
            self.x_ned, self.y_ned, self.attitude_q, self.pil_yuzde,
            hedef_ned=gosterilecek_hedef, hedef_tipi=hedef_tipi, panel_boyut=450
        )

        sag_panel = np.full((510, 460, 3), (24, 24, 28), dtype=np.uint8)
        cv2.putText(
            sag_panel, f"CANLI 2B HARITA (Kesif: %{kesif_orani*100:.0f})",
            (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 235, 235), 1, cv2.LINE_AA
        )
        sag_panel[30:480, 5:455] = radar
        cv2.putText(
            sag_panel, "Gri:Bilinmeyen | Yesil:Guvenli | Kirmizi:Engel | Mavi:Sinir | [R]:Sifirla",
            (8, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (195, 195, 200), 1, cv2.LINE_AA
        )

        govde = np.hstack((sol_panel, sag_panel))

        # 3) UST HUD BANDI (Durum + Canli Pil Bar + Telemetri)
        toplam_w = govde.shape[1]
        hud = np.full((76, toplam_w, 3), (18, 18, 22), dtype=np.uint8)

        pil_renk = (0, 220, 80) if self.pil_yuzde > 25 else ((0, 190, 255) if self.pil_yuzde > 10 else (0, 50, 255))
        baslik = f"MOD: {self.ucus_durumu}  |  ALT: {'GUVENLI' if guvenli else 'ENGELLI'}"
        cv2.putText(
            hud, baslik, (16, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.76, (0, 255, 120) if guvenli else (0, 215, 255), 2, cv2.LINE_AA
        )
        detay = (
            f"Algilama: {self.mod.upper()} ({self.zemin_turu}) | Ayak Izi: %{guvenli_oran*100:.0f} | "
            f"Irtifa: {self.irtifa_m:.1f}m | Sure: {sure_ms:.1f}ms"
        )
        cv2.putText(
            hud, detay, (16, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.56, (220, 220, 225), 1, cv2.LINE_AA
        )

        # Sag ust pil gostergesi
        bx1, by1, bx2, by2 = toplam_w - 235, 18, toplam_w - 25, 54
        cv2.rectangle(hud, (bx1, by1), (bx2, by2), (180, 180, 185), 2)
        dolu_w = int((bx2 - bx1 - 6) * np.clip(self.pil_yuzde / 100.0, 0.0, 1.0))
        if dolu_w > 0:
            cv2.rectangle(hud, (bx1 + 3, by1 + 3), (bx1 + 3 + dolu_w, by2 - 3), pil_renk, -1)
        cv2.putText(
            hud, f"PIL %{self.pil_yuzde:.1f}", (bx1 + 52, by2 - 11),
            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA
        )

        ekran = np.vstack((hud, govde))
        cv2.imshow('IHA Otonom Acil Inis & Canli 2B Harita', ekran)
        tus = cv2.waitKey(1) & 0xFF
        if tus in (ord('r'), ord('R')):
            self.harita.sifirla()
            self.takip_uv = None
            self.kararli_kare = 0
            self.get_logger().warn('>>> 2B HARITA SIFIRLANDI (OpenCV penceresi [R])!')

    def image_cb(self, msg: Image):
        simdi = time.monotonic()
        if (simdi - self.son_islem_zamani) < self.min_periyot or self.fx is None:
            return
        self.son_islem_zamani = simdi

        t0 = time.perf_counter()
        bgr_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        h, w = bgr_img.shape[:2]

        guvenli_maske, derinlik_m = self.algilama.tahmin_et(
            bgr_img,
            irtifa_m=self.irtifa_m,
            fx=self.fx,
            cx=self.cx,
            x_ned=self.x_ned,
            y_ned=self.y_ned,
            derinlik_gerekli=(self.mod == 'hibrit'),
        )

        # 1) Canli 2B Semantik Haritayi guncelle (0 on bilgi -> kameradan anlik olusur)
        self.harita.guncelle(
            guvenli_maske, self.x_ned, self.y_ned, self.irtifa_m,
            self.fx, self.fy, self.cx, self.cy, self.attitude_q
        )

        # 2) Metrik 2.2m x 2.2m ayak izi kontrolu
        irtifa = max(self.irtifa_m, 1.5)
        rw = int(np.clip((self.ayak_izi_m * self.fx) / irtifa, 72, w * 0.72))
        rh = int(np.clip((self.ayak_izi_m * self.fy) / irtifa, 72, h * 0.72))
        x1, y1 = (w - rw) // 2, (h - rh) // 2
        x2, y2 = x1 + rw, y1 + rh

        merkez_maske = guvenli_maske[y1:y2, x1:x2]
        guvenli_oran = float(np.mean(merkez_maske))

        guvenli = False
        egim_deg = None
        if guvenli_oran < self.min_guvenli_oran:
            sebep = f'ayak_izinde_engel (%{guvenli_oran*100:.0f})'
        elif self.mod == 'segmentasyon':
            guvenli = True
            sebep = f'segmentasyon_uygun (%{guvenli_oran*100:.0f})'
        else:
            tam_merkez = np.zeros_like(guvenli_maske, dtype=bool)
            tam_merkez[y1:y2, x1:x2] = merkez_maske
            egim_deg, _ = egim_hesapla(
                derinlik_m, tam_merkez, self.fx, self.fy, self.cx, self.cy, self.attitude_q
            )
            if egim_deg is None:
                sebep = 'yetersiz_3b_nokta'
            elif egim_deg <= self.egim_esigi:
                guvenli = True
                sebep = f'hibrit_uygun (egim={egim_deg:.1f} deg)'
            else:
                sebep = f'egim_asildi ({egim_deg:.1f} deg)'

        # 3) Anlik kamera IBVS adayi + 2B Harita bilinen hedefi + Frontier spontane kesif hedefi
        aday_var, aday_kararli, aday_cap_m, aday_uv, aday_r_px, aday_ofset_ned = (
            self._en_yakin_yeterli_aday_bul(guvenli_maske, guvenli)
        )
        harita_hedef_var, harita_hedef_ned, harita_hedef_cap = self.harita.bilinen_guvenli_hedef_bul(
            self.x_ned, self.y_ned, self.pil_yuzde, min_cap_m=self.min_cap_m
        )
        mx, my = self.acil_merkez_ned if self.pil_yuzde < 50.0 else (self.x_ned, self.y_ned)
        frontier_var, frontier_ned = self.harita.frontier_kesif_hedefi_bul(
            self.x_ned, self.y_ned, mx, my, self.pil_yuzde
        )
        kesif_orani = self.harita.kesif_orani_hesapla(self.x_ned, self.y_ned)

        islem_suresi_ms = (time.perf_counter() - t0) * 1000.0

        karar_paketi = {
            'mod': self.mod,
            'guvenli': guvenli,
            'guvenli_oran': round(guvenli_oran, 3),
            'aday_var': aday_var,
            'aday_kararli': aday_kararli,
            'aday_cap_m': round(aday_cap_m, 2),
            'aday_ofset_ned': [round(aday_ofset_ned[0], 2), round(aday_ofset_ned[1], 2)],
            'harita_hedef_var': harita_hedef_var,
            'harita_hedef_ned': [round(harita_hedef_ned[0], 2), round(harita_hedef_ned[1], 2)] if harita_hedef_ned else None,
            'harita_hedef_cap_m': round(harita_hedef_cap, 2),
            'frontier_var': frontier_var,
            'frontier_ned': [round(frontier_ned[0], 2), round(frontier_ned[1], 2)] if frontier_ned else None,
            'kesif_orani': round(kesif_orani, 3),
            'egim_deg': round(egim_deg, 2) if egim_deg is not None else None,
            'irtifa_m': round(self.irtifa_m, 2),
            'islem_suresi_ms': round(islem_suresi_ms, 2),
            'sebep': sebep,
        }

        out_msg = String()
        out_msg.data = json.dumps(karar_paketi)
        self.karar_pub.publish(out_msg)

        if self.canli_ekran:
            self._cift_panel_ciz(
                bgr_img, guvenli_maske, (x1, y1, x2, y2),
                guvenli, guvenli_oran, aday_var, aday_kararli,
                aday_uv, aday_r_px, aday_cap_m,
                harita_hedef_var, harita_hedef_ned,
                frontier_var, frontier_ned, kesif_orani, islem_suresi_ms
            )


def main(args=None):
    rclpy.init(args=args)
    dugum = InisKararDugumu()
    try:
        rclpy.spin(dugum)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        dugum.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
