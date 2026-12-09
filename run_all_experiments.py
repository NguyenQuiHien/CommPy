import numpy as np
import matplotlib.pyplot as plt
import scipy.special as sp

# Nạp các module từ thư viện CommPy
from commpy.modulation import PSKModem, QAMModem

# ==========================================
# 1. CẤU HÌNH CÁC THAM SỐ MÔ PHỎNG
# ==========================================
N_bits = 100000  # Sử dụng số lượng bit lớn (100,000) để đảm bảo độ chính xác thống kê
snr_db_range = np.arange(-10, 22, 2)  # Dải SNR từ -7.5 dB đến 15 dB, bước nhảy 2 dB

# Khởi tạo các bộ điều chế (Modems)
modems = {
    'BPSK': PSKModem(2),
    'QPSK': PSKModem(4),
    '16-QAM': QAMModem(16)
}

# Khởi tạo từ điển (dictionary) để lưu kết quả BER
ber_awgn = {name: [] for name in modems}
ber_rayleigh = {name: [] for name in modems}

print("Đang chạy mô phỏng, vui lòng đợi (có thể mất vài giây)...")

# ==========================================
# 2. VÒNG LẶP MÔ PHỎNG TÍNH TOÁN
# ==========================================
for mod_name, modem in modems.items():
    print(f"-> Đang tính toán cho {mod_name}...")
    
    for snr_db in snr_db_range:
        # Bước A: Sinh dữ liệu và điều chế
        bits = np.random.randint(0, 2, N_bits)
        symbols = modem.modulate(bits)
        
        # Bước B: Tính toán công suất tín hiệu và nhiễu
        snr_linear = 10 ** (snr_db / 10)
        signal_power = np.mean(np.abs(symbols)**2)
        noise_power = signal_power / snr_linear
        
        # Tạo nhiễu trắng AWGN phức (Gaussian)
        noise = np.sqrt(noise_power / 2) * (np.random.randn(len(symbols)) + 1j * np.random.randn(len(symbols)))
        
        # ----------------------------------------------------
        # MÔI TRƯỜNG 1: KÊNH AWGN (Chỉ có nhiễu trắng)
        # ----------------------------------------------------
        rx_awgn = symbols + noise
        rx_bits_awgn = modem.demodulate(rx_awgn, demod_type='hard')
        
        # Tính tỷ lệ lỗi bit (BER) cho AWGN
        errors_awgn = np.sum(bits != rx_bits_awgn)
        ber_awgn[mod_name].append(errors_awgn / N_bits)
        
        # ----------------------------------------------------
        # MÔI TRƯỜNG 2: KÊNH RAYLEIGH FADING + AWGN
        # ----------------------------------------------------
        # Sinh hệ số kênh Rayleigh h (Phân phối chuẩn phức)
        # Lưu ý: CommPy có SISOFlatChannel, nhưng thao tác sinh h qua Numpy 
        # giúp bạn dễ dàng thực hiện cân bằng kênh (Equalization) ở bộ thu hơn.
        h_rayleigh = np.sqrt(0.5) * (np.random.randn(len(symbols)) + 1j * np.random.randn(len(symbols)))
        
        # Tín hiệu bị suy hao bởi Fading sau đó cộng thêm nhiễu
        rx_rayleigh = (h_rayleigh * symbols) + noise
        
        # Giả định bộ thu biết thông tin kênh truyền lý tưởng (Perfect CSI - Channel State Information)
        # Ta thực hiện bộ cân bằng (Equalizer) bằng cách chia ngược tín hiệu nhận được cho h
        rx_rayleigh_eq = rx_rayleigh / h_rayleigh
        
        # Giải điều chế tín hiệu đã được cân bằng
        rx_bits_rayleigh = modem.demodulate(rx_rayleigh_eq, demod_type='hard')
        
        # Tính tỷ lệ lỗi bit (BER) cho Rayleigh
        errors_rayleigh = np.sum(bits != rx_bits_rayleigh)
        ber_rayleigh[mod_name].append(errors_rayleigh / N_bits)

# ==========================================
# 3. VẼ BIỂU ĐỒ BER VS SNR BẰNG MATPLOTLIB
# ==========================================
plt.figure(figsize=(10, 8))

# ---------------------------------------------------------
# TÍNH TOÁN VÀ VẼ ĐƯỜNG LÝ THUYẾT CHO BPSK (AWGN)
# Chuyển đổi SNR từ dB sang hệ tuyến tính (Linear)
snr_linear_theory = 10**(snr_db_range / 10.0)
# Áp dụng công thức: Pb = 0.5 * erfc(sqrt(SNR))
ber_theoretical_bpsk = 0.5 * sp.erfc(np.sqrt(snr_linear_theory))
# Vẽ đường lý thuyết bằng nét liền đậm màu đen để dễ đối chiếu
plt.semilogy(snr_db_range, ber_theoretical_bpsk, color='black', linestyle='-', linewidth=2, label='BPSK Lý thuyết (AWGN)')
# ---------------------------------------------------------

# Quy định màu sắc và biểu tượng để phân biệt
styles = {
    'BPSK': {'color': 'blue', 'marker': 'o'},
    'QPSK': {'color': 'green', 'marker': 's'},
    '16-QAM': {'color': 'red', 'marker': '^'}
}

for mod_name in modems.keys():
    c = styles[mod_name]['color']
    m = styles[mod_name]['marker']
    
    # Kênh AWGN: Vẽ bằng nét liền (-)
    plt.semilogy(snr_db_range, ber_awgn[mod_name], color=c, marker=m, linestyle='-', label=f'{mod_name} (AWGN)')
    
    # Kênh Rayleigh: Vẽ bằng nét đứt (--)
    plt.semilogy(snr_db_range, ber_rayleigh[mod_name], color=c, marker=m, linestyle='--', label=f'{mod_name} (Rayleigh Fading)')

# Căn chỉnh hiển thị đồ thị
plt.title('Đánh giá hiệu năng BER vs SNR: BPSK, QPSK và 16-QAM', fontsize=14, fontweight='bold')
plt.xlabel('Tỷ số Tín hiệu trên Nhiễu - SNR (dB)', fontsize=12)
plt.ylabel('Tỷ lệ Lỗi Bit - BER', fontsize=12)
plt.grid(True, which="both", ls="-", alpha=0.5)
plt.ylim([1e-5, 1])  # Giới hạn trục Y từ 10^-5 đến 1
plt.xlim([-10, 20])  # Giới hạn trục X từ -7.5 đến 15.5
# Vẽ đường gióng ngang tại mục tiêu BER = 10^-3
plt.axhline(y=1e-3, color='black', linestyle=':', linewidth=1.5, label='Mục tiêu BER = 10^-3')
plt.legend(loc='lower left')
plt.savefig('ber_results.png', dpi=300)

# ==========================================
# 4. IN BẢNG KẾT QUẢ TỰ ĐỘNG THÍCH ỨNG
# ==========================================
# Mức SNR mục tiêu bạn muốn xem trên bảng (có thể tự đổi số này)
target_snr = 10 

# Kiểm tra an toàn: Nếu target_snr không có trong dải bạn đang chạy, 
# tự động lấy giá trị SNR cao nhất (phần tử cuối cùng của mảng)
if target_snr in snr_db_range:
    snr_idx = list(snr_db_range).index(target_snr)
else:
    snr_idx = -1  # -1 trong Python nghĩa là lấy phần tử cuối cùng
    target_snr = snr_db_range[-1]

print(f"\nBẢNG KẾT QUẢ TỶ LỆ LỖI BIT (BER) Ở MỨC SNR = {target_snr} dB")
print("-" * 55)
print(f"{'Điều chế':<10} | {'AWGN':<15} | {'Rayleigh Fading'}")
print("-" * 55)

for mod in modems.keys():
    ber_a = ber_awgn[mod][snr_idx]
    ber_r = ber_rayleigh[mod][snr_idx]
    print(f"{mod:<10} | {ber_a:<15.5f} | {ber_r:.5f}")
print("-" * 55)