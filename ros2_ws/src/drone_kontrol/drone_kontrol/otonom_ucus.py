import json
import math
import select
import sys
import termios
import time
import tty
from enum import Enum, auto

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from std_msgs.msg import String

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
)


class UcusDurumu(Enum):
    BASLANGIC = auto()
    KALKIS = auto()
    MANUEL_KONTROL = auto()
    ACIL_INIS_YONETIMI = auto()
    KONTROLLU_ALCALMA = auto()
    INIS_IPTAL = auto()
    INIS = auto()
    TAMAMLANDI = auto()


class KapaliDonguUcus(Node):
    def __init__(self):
        super().__init__('kapali_dongu_ucus')

        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.offboard_pub = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', px4_qos
        )
        self.setpoint_pub = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', px4_qos
        )
        self.command_pub = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command_v1', px4_qos
        )
        self.komut_pub = self.create_publisher(String, '/ucus_komut', 10)

        self.create_subscription(
            VehicleLocalPosition, '/fmu/out/vehicle_local_position_v1', self.konum_callback, px4_qos
        )
        self.create_subscription(String, '/inis_karari', self.karar_callback, 10)

        self.durum = UcusDurumu.BASLANGIC
        self.alt_strateji = 'MANUEL'
        self.konum_hazir = False
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0

        self.hedef_x = 0.0
        self.hedef_y = 0.0
        self.hedef_z = -9.0

        # Asmasiz (salinimsiz) referans yorunge durumu
        self.sp_x = 0.0
        self.sp_y = 0.0
        self.sp_z = 0.0
        self.sp_vx = 0.0
        self.sp_vy = 0.0
        self.sp_vz = 0.0

        self.dt = 0.05  # 20 Hz
        self.tarama_irtifasi = 9.0
        self.nav_land_irtifasi = 3.8   # 3.8m'ye kadar guvenli inince NAV_LAND'e gec

        # Dusuk pil koruma limitleri
        self.acil_max_xy_hiz = 1.45
        self.acil_max_xy_ivme = 0.70
        self.acil_alcalma_hizi = 1.10
        self.acil_max_z_ivme = 0.65

        self.pil_yuzde = 100.0
        self.acil_merkez_x = 0.0
        self.acil_merkez_y = 0.0
        self.harita_sifirla_id = 0
        self.kara_liste_id = 0
        self.son_kara_liste_ned = None

        self.spiral_aci = 0.0
        self.spiral_aralik_m = 4.5
        self.max_tarama_yaricapi = 20.0

        self.son_karar = None
        self.son_karar_zamani = 0.0
        self.karar_zaman_asimi = 2.0

        self.kalp_atisi = 0
        self.guvenli_teyit_sayaci = 0
        self.engel_iptal_sayaci = 0
        self.hafiza_varis_sayaci = 0
        self.son_log_zamani = 0.0
        self.son_komut_yayin = 0.0

        self.tty_aktif = sys.stdin.isatty()
        self.eski_term = None
        if self.tty_aktif:
            self.eski_term = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())

        self.timer = self.create_timer(self.dt, self.kontrol_dongusu)
        self._yardim_yazdir()

    def _yardim_yazdir(self):
        print("\n" + "=" * 68)
        print("  IHA DEMO PANELI: CANLI 2B HARITA + FRONTIER + STABIL PIL-KRITIK INIS")
        print("  ----------------------------------------------------------------")
        print("  [W/S/A/D] veya Oklar : Hizli Manuel Hareket")
        print("  [Q / E]              : Yuksel / Alcal (5m - 15m)")
        print("  [R]                  : 2B Haritayi Sifirla (%100 Gri - Sifir On Bilgi)")
        print("  [SPACE / T]          : PIL KRITIK (%18) -> Otonom Acil Inis Baslat")
        print("  [M]                  : Manuel Kontrole Don / Iptal Et")
        print("  [K]                  : Inis Sonrasi Tekrar Kalk (%100 Pil, 9m)")
        print("=" * 68 + "\n")

    def terminali_geri_yukle(self):
        if self.tty_aktif and self.eski_term is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.eski_term)

    def _tus_oku(self):
        if not self.tty_aktif:
            return None
        tus = None
        while select.select([sys.stdin], [], [], 0.0)[0]:
            ch = sys.stdin.read(1)
            if ch == '\x1b':
                if select.select([sys.stdin], [], [], 0.005)[0]:
                    ch2 = sys.stdin.read(1)
                    if ch2 == '[' and select.select([sys.stdin], [], [], 0.005)[0]:
                        ch3 = sys.stdin.read(1)
                        ch = {'A': 'w', 'B': 's', 'C': 'd', 'D': 'a'}.get(ch3, '')
            tus = ch.lower()
        return tus

    def _kinematik_sifirla(self):
        self.sp_x = self.x
        self.sp_y = self.y
        self.sp_z = self.z
        self.sp_vx = 0.0
        self.sp_vy = 0.0
        self.sp_vz = 0.0

    def _komut_yayinla(self, zorla: bool = False):
        simdi = time.monotonic()
        if not zorla and (simdi - self.son_komut_yayin) < 0.2:
            return
        self.son_komut_yayin = simdi
        paket = {
            'durum': self.alt_strateji,
            'pil_yuzde': round(self.pil_yuzde, 1),
            'acil_merkez_ned': [round(self.acil_merkez_x, 2), round(self.acil_merkez_y, 2)],
            'harita_sifirla_id': self.harita_sifirla_id,
            'kara_liste_id': self.kara_liste_id,
            'kara_liste_ned': self.son_kara_liste_ned,
        }
        msg = String()
        msg.data = json.dumps(paket)
        self.komut_pub.publish(msg)

    def _kara_listeye_bildir(self, x_ned: float, y_ned: float):
        self.kara_liste_id += 1
        self.son_kara_liste_ned = [round(float(x_ned), 2), round(float(y_ned), 2)]
        self._komut_yayinla(zorla=True)

    def konum_callback(self, msg: VehicleLocalPosition):
        if msg.xy_valid and msg.z_valid:
            self.x = float(msg.x)
            self.y = float(msg.y)
            self.z = float(msg.z)
            if not self.konum_hazir:
                self.hedef_x = self.x
                self.hedef_y = self.y
                self.hedef_z = -self.tarama_irtifasi
                self._kinematik_sifirla()
                self.konum_hazir = True
                self.get_logger().info(
                    f'Konum kilitlendi (NED): x={self.x:.2f}, y={self.y:.2f} -> Kalkis...'
                )

    def karar_callback(self, msg: String):
        try:
            self.son_karar = json.loads(msg.data)
            self.son_karar_zamani = time.monotonic()
        except json.JSONDecodeError:
            pass

    def karar_taze_mi(self) -> bool:
        return (
            self.son_karar is not None
            and (time.monotonic() - self.son_karar_zamani) <= self.karar_zaman_asimi
        )

    def karar_guvenli_mi(self):
        if not self.karar_taze_mi():
            return False, 'karar_dugumu_verisi_yok'
        return bool(self.son_karar.get('guvenli', False)), self.son_karar.get('sebep', '')

    def _timestamp(self) -> int:
        return int(self.get_clock().now().nanoseconds / 1000)

    def offboard_kalp_atisi_gonder(self):
        msg = OffboardControlMode()
        msg.position = True
        msg.timestamp = self._timestamp()
        self.offboard_pub.publish(msg)

    def dogrudan_konum_gonder(self, x: float, y: float, z: float):
        msg = TrajectorySetpoint()
        msg.position = [float(x), float(y), float(z)]
        msg.yaw = 0.0
        msg.timestamp = self._timestamp()
        self.setpoint_pub.publish(msg)

    def yumusak_hedefe_git(
        self, tx: float, ty: float, tz: float,
        max_xy_hiz: float = None, max_z_hiz: float = None
    ):
        """
        Salinimsiz, fren mesafesi hesapli (critically damped) yorunge ureteci.
        Hatayi gecikmeli drone konumundan degil kendi referans durumundan (sp_x/y/z)
        hesapladigi icin sifir asma (overshoot) ile hedefe oturur.
        """
        if max_xy_hiz is None:
            max_xy_hiz = self.acil_max_xy_hiz
        if max_z_hiz is None:
            max_z_hiz = self.acil_alcalma_hizi

        # 1) Yatay (XY) referans ilerletme
        if max_xy_hiz <= 0.0:
            self.sp_x = float(tx)
            self.sp_y = float(ty)
            self.sp_vx = 0.0
            self.sp_vy = 0.0
        else:
            dx = float(tx) - self.sp_x
            dy = float(ty) - self.sp_y
            d_xy = math.hypot(dx, dy)
            if d_xy < 0.04 and math.hypot(self.sp_vx, self.sp_vy) < 0.10:
                self.sp_x, self.sp_y = float(tx), float(ty)
                self.sp_vx, self.sp_vy = 0.0, 0.0
            else:
                # Fren mesafesi: v = sqrt(2 * a * d) -> hedefe yaklasirken asmadan durur
                v_fren = math.sqrt(2.0 * self.acil_max_xy_ivme * d_xy) * 0.85
                v_des = min(max_xy_hiz, v_fren)
                vx_des = v_des * (dx / max(d_xy, 1e-6))
                vy_des = v_des * (dy / max(d_xy, 1e-6))

                dvx = vx_des - self.sp_vx
                dvy = vy_des - self.sp_vy
                dv_xy = math.hypot(dvx, dvy)
                max_dv = self.acil_max_xy_ivme * self.dt
                if dv_xy > max_dv:
                    self.sp_vx += dvx * (max_dv / dv_xy)
                    self.sp_vy += dvy * (max_dv / dv_xy)
                else:
                    self.sp_vx = vx_des
                    self.sp_vy = vy_des

                self.sp_x += self.sp_vx * self.dt
                self.sp_y += self.sp_vy * self.dt

        # 2) Dikey (Z) referans ilerletme
        dz = float(tz) - self.sp_z
        if abs(dz) < 0.03 and abs(self.sp_vz) < 0.08:
            self.sp_z = float(tz)
            self.sp_vz = 0.0
        else:
            vz_fren = math.sqrt(2.0 * self.acil_max_z_ivme * abs(dz)) * 0.85
            vz_des = math.copysign(min(max_z_hiz, vz_fren), dz)
            dvz = vz_des - self.sp_vz
            max_dvz = self.acil_max_z_ivme * self.dt
            if abs(dvz) > max_dvz:
                self.sp_vz += math.copysign(max_dvz, dvz)
            else:
                self.sp_vz = vz_des
            self.sp_z += self.sp_vz * self.dt

        self.dogrudan_konum_gonder(self.sp_x, self.sp_y, self.sp_z)

    def arac_komutu_gonder(self, command: int, param1: float = 0.0, param2: float = 0.0):
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = float(param1)
        msg.param2 = float(param2)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = self._timestamp()
        self.command_pub.publish(msg)

    def _acil_inisi_baslat(self):
        self._kinematik_sifirla()
        self.pil_yuzde = 18.0
        self.acil_merkez_x = self.x
        self.acil_merkez_y = self.y
        self.spiral_aci = 0.0
        self.guvenli_teyit_sayaci = 0
        self.engel_iptal_sayaci = 0
        self.hafiza_varis_sayaci = 0
        self.durum = UcusDurumu.ACIL_INIS_YONETIMI
        self.alt_strateji = 'ACIL TARAMA'
        self._komut_yayinla(zorla=True)
        self.get_logger().warn(
            '>>> PIL KRITIK (%18)! IBVS / Hafiza / Frontier Acil Inis basliyor...'
        )

    def _pil_tuket(self):
        v_xy = math.hypot(self.sp_vx, self.sp_vy)
        tirmanis_ek = 0.16 if self.sp_vz < -0.2 else 0.0
        tuketim_sn = 0.18 + 0.06 * v_xy + tirmanis_ek
        self.pil_yuzde = max(1.0, self.pil_yuzde - tuketim_sn * self.dt)

    def _manuel_komut_isle(self, tus: str):
        if tus is None:
            return

        if tus == 'r':
            self.harita_sifirla_id += 1
            self.acil_merkez_x = self.x
            self.acil_merkez_y = self.y
            self.hafiza_varis_sayaci = 0
            self._komut_yayinla(zorla=True)
            self.get_logger().warn(
                '>>> [R] 2B HARITA SIFIRLANDI! Sifir on bilgi (%100 gri) modu aktif.'
            )
            return

        if tus == 'm' and self.durum not in (UcusDurumu.BASLANGIC, UcusDurumu.KALKIS, UcusDurumu.TAMAMLANDI):
            self.hedef_x = self.x
            self.hedef_y = self.y
            self.hedef_z = min(-self.tarama_irtifasi, self.z) if abs(self.z) < 4.0 else self.z
            self.pil_yuzde = 100.0
            self.arac_komutu_gonder(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
            self.durum = UcusDurumu.MANUEL_KONTROL
            self.alt_strateji = 'MANUEL'
            self._komut_yayinla(zorla=True)
            self.get_logger().info('>>> HIZLI MANUEL KONTROLE DONULDU')
            return

        if tus == 'k' and self.durum == UcusDurumu.TAMAMLANDI:
            self.hedef_x = self.x
            self.hedef_y = self.y
            self.hedef_z = -self.tarama_irtifasi
            self.pil_yuzde = 100.0
            self.kalp_atisi = 0
            self.durum = UcusDurumu.BASLANGIC
            self.alt_strateji = 'KALKIS'
            self._komut_yayinla(zorla=True)
            self.get_logger().info('>>> TEKRAR KALKIS (%100 Pil, 9m)...')
            return

        if self.durum == UcusDurumu.MANUEL_KONTROL:
            adim = 1.8
            if tus == 'w':
                self.hedef_x = min(self.hedef_x + adim, self.x + 5.0)
            elif tus == 's':
                self.hedef_x = max(self.hedef_x - adim, self.x - 5.0)
            elif tus == 'd':
                self.hedef_y = min(self.hedef_y + adim, self.y + 5.0)
            elif tus == 'a':
                self.hedef_y = max(self.hedef_y - adim, self.y - 5.0)
            elif tus == 'q':
                self.hedef_z = max(self.hedef_z - 1.2, -15.0)
            elif tus == 'e':
                self.hedef_z = min(self.hedef_z + 1.2, -5.0)
            elif tus in (' ', 't'):
                self._acil_inisi_baslat()

    def kontrol_dongusu(self):
        if not self.konum_hazir:
            return

        tus = self._tus_oku()
        self._manuel_komut_isle(tus)
        self._komut_yayinla()

        if self.durum != UcusDurumu.INIS:
            self.offboard_kalp_atisi_gonder()

        if self.durum == UcusDurumu.BASLANGIC:
            self.alt_strateji = 'KALKIS'
            self.dogrudan_konum_gonder(self.hedef_x, self.hedef_y, self.hedef_z)
            self.kalp_atisi += 1
            if self.kalp_atisi == 25:
                self.arac_komutu_gonder(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
                self.arac_komutu_gonder(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
                self.get_logger().info('Offboard + Arm gonderildi -> KALKIS (9m)')
                self.durum = UcusDurumu.KALKIS

        elif self.durum == UcusDurumu.KALKIS:
            self.dogrudan_konum_gonder(self.hedef_x, self.hedef_y, self.hedef_z)
            if abs(self.z - self.hedef_z) < 0.65:
                self.durum = UcusDurumu.MANUEL_KONTROL
                self.alt_strateji = 'MANUEL'
                self.get_logger().info(
                    '9m irtifada -> MANUEL HAZIR! (WASD: Gez | [R]: Harita Sifirla | [SPACE]: Pil Kritik)'
                )

        elif self.durum == UcusDurumu.MANUEL_KONTROL:
            self.alt_strateji = 'MANUEL'
            self.dogrudan_konum_gonder(self.hedef_x, self.hedef_y, self.hedef_z)

        elif self.durum == UcusDurumu.ACIL_INIS_YONETIMI:
            self._pil_tuket()
            guvenli, sebep = self.karar_guvenli_mi()
            z_hedef = -self.tarama_irtifasi

            # 1) Alt bolge guvenli -> hemen yatayda sabitle, 0.7 sn teyitle dik alcalmaya gec
            if guvenli:
                self.alt_strateji = 'TEYIT & SABITLEME'
                if self.guvenli_teyit_sayaci == 0:
                    self.hedef_x = self.x
                    self.hedef_y = self.y
                self.guvenli_teyit_sayaci += 1
                self.hafiza_varis_sayaci = 0
                self.yumusak_hedefe_git(self.hedef_x, self.hedef_y, z_hedef, max_xy_hiz=0.0)
                if self.guvenli_teyit_sayaci >= 14:  # 0.7 sn sabit teyit
                    self.engel_iptal_sayaci = 0
                    self.hedef_x = self.x
                    self.hedef_y = self.y
                    self._kinematik_sifirla()
                    self.get_logger().info(
                        f'GUVENLI ALAN DOGRULANDI ({sebep}, Pil=%{self.pil_yuzde:.1f}) -> DIK ALCALMA!'
                    )
                    self.durum = UcusDurumu.KONTROLLU_ALCALMA
                return

            self.guvenli_teyit_sayaci = 0
            if not self.karar_taze_mi():
                self.yumusak_hedefe_git(self.sp_x, self.sp_y, z_hedef, max_xy_hiz=0.0)
                return

            # 2) Anlik kamerada yakin guvenli bosluk varsa -> IBVS ile asmasiz suzul
            if self.son_karar.get('aday_kararli', False):
                dx, dy = self.son_karar.get('aday_ofset_ned', [0.0, 0.0])
                self.hafiza_varis_sayaci = 0
                self.yumusak_hedefe_git(self.x + float(dx), self.y + float(dy), z_hedef)
                if self.alt_strateji != 'IBVS SUZULME':
                    self.alt_strateji = 'IBVS SUZULME'
                    self.get_logger().info(
                        f'Kamerada aciklik yakalandi (dx={dx:+.1f}m, dy={dy:+.1f}m) -> IBVS suzulme'
                    )
                return

            # 3) 2B Hafiza Haritasinda bilinen guvenli nokta -> PBVS ile don + canli teyit
            if self.son_karar.get('harita_hedef_var', False) and self.son_karar.get('harita_hedef_ned'):
                hx, hy = self.son_karar['harita_hedef_ned']
                dist = math.hypot(float(hx) - self.x, float(hy) - self.y)
                if dist < 0.9:
                    self.hafiza_varis_sayaci += 1
                    if self.hafiza_varis_sayaci >= 30:
                        self.get_logger().warn(
                            f'Hafiza hedefi canli kamerada reddedildi ({sebep}) -> Kara listeye aliniyor!'
                        )
                        self._kara_listeye_bildir(hx, hy)
                        self.hafiza_varis_sayaci = 0
                        return
                else:
                    self.hafiza_varis_sayaci = 0

                self.yumusak_hedefe_git(float(hx), float(hy), z_hedef)
                if self.alt_strateji != 'HAFIZADAN DONUS':
                    self.alt_strateji = 'HAFIZADAN DONUS'
                    self.get_logger().info(
                        f'2B Haritada bilinen guvenli nokta secildi ({dist:.1f}m) -> Donuluyor'
                    )
                return

            # 4) Bilinen yer yok -> FRONTIER (Sinir Tabanli) Spontane Kesif
            self.hafiza_varis_sayaci = 0
            if self.son_karar.get('frontier_var', False) and self.son_karar.get('frontier_ned'):
                fx, fy = self.son_karar['frontier_ned']
                self.yumusak_hedefe_git(float(fx), float(fy), z_hedef)
                simdi = time.monotonic()
                if self.alt_strateji != 'FRONTIER KESIF' or (simdi - self.son_log_zamani) >= 2.5:
                    self.alt_strateji = 'FRONTIER KESIF'
                    self.son_log_zamani = simdi
                    kesif = self.son_karar.get('kesif_orani', 0.0) * 100.0
                    self.get_logger().info(
                        f'FRONTIER KESIF (Kesif=%{kesif:.0f} | Pil=%{self.pil_yuzde:.1f})'
                    )
                return

            # 5) Son care yedek: Yavas Arsimet Spirali
            r = (self.spiral_aralik_m / (2.0 * math.pi)) * self.spiral_aci
            if r > self.max_tarama_yaricapi:
                self.alt_strateji = 'KACINMA (BEKLEME)'
                self.yumusak_hedefe_git(self.x, self.y, z_hedef, max_xy_hiz=0.0)
                return

            ds = self.acil_max_xy_hiz * self.dt
            self.spiral_aci += ds / max(r, 1.5)
            r_yeni = (self.spiral_aralik_m / (2.0 * math.pi)) * self.spiral_aci
            sx = self.acil_merkez_x + r_yeni * math.cos(self.spiral_aci)
            sy = self.acil_merkez_y + r_yeni * math.sin(self.spiral_aci)
            self.yumusak_hedefe_git(sx, sy, z_hedef)
            self.alt_strateji = 'YEDEK SPIRAL'

        elif self.durum == UcusDurumu.KONTROLLU_ALCALMA:
            self._pil_tuket()
            self.alt_strateji = 'KONTROLLU ALCALMA'
            irtifa = -self.z

            guvenli, sebep = self.karar_guvenli_mi()
            if not guvenli:
                self.engel_iptal_sayaci += 1
                if self.engel_iptal_sayaci >= 20:  # 1.0 sn kesintisiz gercek engel
                    self.get_logger().warn(
                        f'ALCALMA SIRASINDA ENGEL (Irtifa={irtifa:.1f}m, {sebep}) -> ABORT & KARA LISTE!'
                    )
                    self._kara_listeye_bildir(self.x, self.y)
                    self._kinematik_sifirla()
                    self.durum = UcusDurumu.INIS_IPTAL
                    return
            else:
                self.engel_iptal_sayaci = 0

            # Yatay (XY) tam sabit kilitli (sifir salinim), sadece dikeyde yumusak alcalma!
            self.yumusak_hedefe_git(
                self.hedef_x, self.hedef_y, -self.nav_land_irtifasi,
                max_xy_hiz=0.0, max_z_hiz=self.acil_alcalma_hizi
            )

            if irtifa <= (self.nav_land_irtifasi + 0.15):
                self.get_logger().info(
                    f'{irtifa:.1f}m alcalma tamamlandi ({sebep}, Kalan Pil=%{self.pil_yuzde:.1f}) -> NAV_LAND!'
                )
                self.arac_komutu_gonder(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                self.durum = UcusDurumu.INIS
                self.alt_strateji = 'INIS (NAV_LAND)'

        elif self.durum == UcusDurumu.INIS_IPTAL:
            self._pil_tuket()
            self.alt_strateji = 'INIS IPTAL (ABORT)'
            self.yumusak_hedefe_git(
                self.hedef_x, self.hedef_y, -self.tarama_irtifasi,
                max_xy_hiz=0.0, max_z_hiz=1.2
            )
            if (-self.z) >= (self.tarama_irtifasi - 0.5):
                self.get_logger().info('Guvenli irtifaya donuldu -> Yeni alan araniyor.')
                self.guvenli_teyit_sayaci = 0
                self._kinematik_sifirla()
                self.durum = UcusDurumu.ACIL_INIS_YONETIMI

        elif self.durum == UcusDurumu.INIS:
            self.alt_strateji = 'INIS (NAV_LAND)'
            if abs(self.z) < 0.35:
                self.get_logger().info(
                    f'>>> GUVENLI INIS TAMAMLANDI (Kalan Pil: %{self.pil_yuzde:.1f})! '
                    f'Tekrar kalkis icin [K] tusuna basin.'
                )
                self.durum = UcusDurumu.TAMAMLANDI
                self.alt_strateji = 'INIS TAMAMLANDI'
                self._komut_yayinla(zorla=True)

        elif self.durum == UcusDurumu.TAMAMLANDI:
            pass


def main(args=None):
    rclpy.init(args=args)
    dugum = KapaliDonguUcus()
    try:
        rclpy.spin(dugum)
    except KeyboardInterrupt:
        pass
    finally:
        dugum.terminali_geri_yukle()
        dugum.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
