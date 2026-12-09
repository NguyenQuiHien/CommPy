import numpy as np
import matplotlib.pyplot as plt
import scipy.special as sp

# Nạp các module từ thư viện CommPy
from commpy.modulation import PSKModem, QAMModem

# ==========================================
# 1. CẤU HÌNH CÁC THAM SỐ MÔ PHỎNG
# ==========================================
N_bits = 100000
ebno_db_range = np.arange(-10, 22, 2) 

modems = {
    'BPSK': PSKModem(2),
    'QPSK': PSKModem(4),
    '16-QAM': QAMModem(16),
    '64-QAM': QAMModem(64)  
}

k_bits = {
    'BPSK': 1, 'QPSK': 2, '16-QAM': 4, '64-QAM': 6   
}

ber_awgn = {name: [] for name in modems}
ber_rayleigh = {name: [] for name in modems}

print("Đang chạy mô phỏng, vui lòng đợi...\n")

# ==========================================
# 2. VÒNG LẶP MÔ PHỎNG TÍNH TOÁN
# ==========================================
for mod_name, modem in modems.items():
    print(f"-> Đang tính toán cho {mod_name}...")
    k = k_bits[mod_name]
    
    for ebno_db in ebno_db_range:
        num_bits = int(np.ceil(N_bits / k) * k)
        bits = np.random.randint(0, 2, num_bits)
        symbols = modem.modulate(bits)
        
        # ----------------------------------------------------
        # NORMALIZATION (CHUẨN HÓA VÀ TÍNH NHIỄU)
        # ----------------------------------------------------
        esno_db = ebno_db + 10 * np.log10(k)
        esno_linear = 10 ** (esno_db / 10)
        
        signal_power = np.mean(np.abs(symbols)**2)
        symbols_norm = symbols / np.sqrt(signal_power)
        
        noise_power = 1.0 / esno_linear
        noise = np.sqrt(noise_power / 2) * (np.random.randn(len(symbols_norm)) + 1j * np.random.randn(len(symbols_norm)))
        
        # ----------------------------------------------------
        # MÔI TRƯỜNG 1: KÊNH AWGN (Dùng để Validate)
        # ----------------------------------------------------
        rx_awgn = symbols_norm + noise
        rx_bits_awgn = modem.demodulate(rx_awgn * np.sqrt(signal_power), demod_type='hard')
        ber_awgn[mod_name].append(np.sum(bits != rx_bits_awgn) / num_bits)
        
        # ----------------------------------------------------
        # MÔI TRƯỜNG 2: KÊNH FLAT RAYLEIGH FADING (Dùng làm Baseline)
        # ----------------------------------------------------
        # 1. Sinh kênh Flat Rayleigh
        h_rayleigh = np.sqrt(0.5) * (np.random.randn(len(symbols_norm)) + 1j * np.random.randn(len(symbols_norm)))
        rx_rayleigh = (h_rayleigh * symbols_norm) + noise
        
        # 2. Perfect CSI & Coherent Detection: 
        # Máy thu biết chính xác h_rayleigh, thực hiện triệt tiêu fading bằng phép chia
        rx_rayleigh_eq = rx_rayleigh / h_rayleigh
        
        rx_bits_rayleigh = modem.demodulate(rx_rayleigh_eq * np.sqrt(signal_power), demod_type='hard')
        ber_rayleigh[mod_name].append(np.sum(bits != rx_bits_rayleigh) / num_bits)
        
    # --- BƯỚC VALIDATE TỰ ĐỘNG CHO BPSK TRÊN KÊNH AWGN ---
    if mod_name == 'BPSK':
        idx_test = list(ebno_db_range).index(4) # Lấy mốc 4dB để test
        ber_sim = ber_awgn['BPSK'][idx_test]
        ber_theo = 0.5 * sp.erfc(np.sqrt(10**(4/10)))
        print(f"   [VALIDATE] Tại Eb/N0 = 4dB | BPSK AWGN Mô phỏng: {ber_sim:.5f} | Lý thuyết: {ber_theo:.5f}")
        if abs(ber_sim - ber_theo) < 1e-3:
            print("   ✅ XÁC NHẬN: Môi trường AWGN hoạt động chuẩn xác, chuẩn hóa đúng.\n")

# ==========================================
# 3. VẼ BIỂU ĐỒ BER VS Eb/N0 BẰNG MATPLOTLIB
# ==========================================
plt.figure(figsize=(10, 8))

ebno_linear_theory = 10**(ebno_db_range / 10.0)
ber_theoretical_bpsk = 0.5 * sp.erfc(np.sqrt(ebno_linear_theory))
plt.semilogy(ebno_db_range, ber_theoretical_bpsk, color='black', linestyle='-', linewidth=4, alpha=0.3, label='BPSK Lý thuyết (Validate)')

styles = {
    'BPSK': {'color': 'blue', 'marker': 'o'},
    'QPSK': {'color': 'green', 'marker': 's'},
    '16-QAM': {'color': 'red', 'marker': '^'},
    '64-QAM': {'color': 'magenta', 'marker': 'v'} 
}

for mod_name in modems.keys():
    c = styles[mod_name]['color']
    m = styles[mod_name]['marker']
    plt.semilogy(ebno_db_range, ber_awgn[mod_name], color=c, marker=m, linestyle='-', label=f'{mod_name} (AWGN - Validate)')
    plt.semilogy(ebno_db_range, ber_rayleigh[mod_name], color=c, marker=m, linestyle='--', label=f'{mod_name} (Rayleigh Baseline)')

plt.title('Đánh giá hiệu năng: BPSK, QPSK, 16-QAM và 64-QAM', fontsize=14, fontweight='bold')
plt.xlabel('Tỷ số Năng lượng Bit trên Nhiễu - Eb/N0 (dB)', fontsize=12)
plt.ylabel('Tỷ lệ Lỗi Bit - BER', fontsize=12)
plt.grid(True, which="both", ls="-", alpha=0.5)
plt.ylim([1e-5, 1]) 
plt.xlim([-10, 20]) 
plt.axhline(y=1e-3, color='black', linestyle=':', linewidth=1.5, label='Mục tiêu BER = 10^-3')
plt.legend(loc='lower left', fontsize=9)
plt.savefig('ber_baseline_results.png', dpi=300)
plt.show()

# ==========================================
# 4. IN BẢNG KẾT QUẢ TỰ ĐỘNG THÍCH ỨNG
# ==========================================
target_ebno = 10 
if target_ebno in ebno_db_range:
    ebno_idx = list(ebno_db_range).index(target_ebno)
else:
    ebno_idx = -1 

print(f"\nBẢNG KẾT QUẢ TỶ LỆ LỖI BIT (BER) Ở MỨC Eb/N0 = {target_ebno} dB")
print("-" * 65)
print(f"{'Điều chế':<10} | {'AWGN (Validate)':<20} | {'Rayleigh Baseline (Perfect CSI)'}")
print("-" * 65)

for mod in modems.keys():
    ber_a = ber_awgn[mod][ebno_idx]
    ber_r = ber_rayleigh[mod][ebno_idx]
    print(f"{mod:<10} | {ber_a:<20.5f} | {ber_r:.5f}")
print("-" * 65)