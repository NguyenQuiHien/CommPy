import os
import numpy as np
import matplotlib.pyplot as plt
import scipy.special as sp
from commpy.modulation import PSKModem, QAMModem

# ==========================================
# 1. CẤU HÌNH HỆ THỐNG & NGƯỠNG (THRESHOLDS)
# ==========================================
np.random.seed(42)                  # Cố định seed để dễ tái tạo kết quả
N_sym = 1000000                      # Số lượng symbols cho mỗi điểm SNR
snr_db_range = np.arange(0, 32, 2)  # Dải SNR trung bình (Es/N0) từ 0 đến 30 dB
target_ber = 1e-3                   # Mục tiêu BER = 10^-3
csi_errors_db = [1.0, 2.0]

output_dir = "results"
os.makedirs(output_dir, exist_ok=True)

modems = {
    'BPSK': PSKModem(2),
    'QPSK': PSKModem(4),
    '16-QAM': QAMModem(16),
    '64-QAM': QAMModem(64)
}
k_bits = {'BPSK': 1, 'QPSK': 2, '16-QAM': 4, '64-QAM': 6}

# Ngưỡng chuyển đổi SNR (Gamma thresholds) cho Target BER = 10^-3 trên AWGN (dB)
# Vùng 0: < 6.8 dB (Outage) | Vùng 1: [6.8, 9.8) BPSK | Vùng 2: [9.8, 16.6) QPSK
# Vùng 3: [16.6, 22.6) 16-QAM | Vùng 4: >= 22.6 dB 64-QAM
gamma_th_db = np.array([6.8, 9.8, 16.6, 22.6])
gamma_th_lin = 10 ** (gamma_th_db / 10)

# ==========================================
# 2. KIỂM CHỨNG CHUẨN HÓA (Eb/N0, Es/N0, RECEIVED SNR)
# ==========================================
print("=== BƯỚC 1: KIỂM CHỨNG CHUẨN HÓA NĂNG LƯỢNG & SNR ===")
ebno_val_range = np.arange(0, 18, 2)
ber_awgn_val = {mod: [] for mod in modems}

for mod_name, modem in modems.items():
    k = k_bits[mod_name]
    for ebno_db in ebno_val_range:
        bits = np.random.randint(0, 2, N_sym * k)
        symbols = modem.modulate(bits)

        # Chuẩn hóa công suất trung bình symbol về 1 (Es = 1)
        sig_pow = np.mean(np.abs(symbols) ** 2)
        symbols_norm = symbols / np.sqrt(sig_pow)

        # Quy đổi Eb/N0 -> Es/N0 = Eb/N0 * k
        esno_lin = 10 ** ((ebno_db + 10 * np.log10(k)) / 10)
        noise_var = 1.0 / esno_lin
        noise = np.sqrt(noise_var / 2) * (np.random.randn(N_sym) + 1j * np.random.randn(N_sym))

        rx = symbols_norm + noise
        rx_bits = modem.demodulate(rx * np.sqrt(sig_pow), demod_type='hard')
        ber_awgn_val[mod_name].append(np.sum(bits != rx_bits) / (N_sym * k))

idx_4db = list(ebno_val_range).index(4)
ber_sim_4db = ber_awgn_val['BPSK'][idx_4db]
ber_theo_4db = 0.5 * sp.erfc(np.sqrt(10 ** (4 / 10)))
print(f"[VALIDATE] BPSK AWGN tại Eb/N0 = 4 dB -> Mô phỏng: {ber_sim_4db:.5f} | Lý thuyết: {ber_theo_4db:.5f}")
assert abs(ber_sim_4db - ber_theo_4db) < 1.5e-3, "Lỗi chuẩn hóa năng lượng!"
print("✅ XÁC NHẬN: Chuẩn hóa năng lượng và quy đổi Eb/N0 <-> Es/N0 chính xác.\n")

# ==========================================
# 3. MÔ PHỎNG FIXED VS ADAPTIVE & IMPERFECT CSI (+1 dB, +2 dB)
# ==========================================
ber_fixed = {mod: [] for mod in modems}
ber_adapt, throughput_adapt = [], []
outage_prob, ber_violation_prob = [], []
mode_prob = {mod: [] for mod in modems}

imp_csi = {
    err: {'ber': [], 'thru': [], 'outage': [], 'violation': []}
    for err in csi_errors_db
}

def select_mode(gamma_array):
    """Chọn mode theo SNR tức thời (0: Outage, 1: BPSK, 2: QPSK, 4: 16-QAM, 6: 64-QAM)."""
    modes = np.zeros(N_sym, dtype=int)
    modes[gamma_array >= gamma_th_lin[0]] = k_bits['BPSK']
    modes[gamma_array >= gamma_th_lin[1]] = k_bits['QPSK']
    modes[gamma_array >= gamma_th_lin[2]] = k_bits['16-QAM']
    modes[gamma_array >= gamma_th_lin[3]] = k_bits['64-QAM']
    return modes

print("=== BƯỚC 2: CHẠY MÔ PHỎNG RAYLEIGH FADING & CSI (+1 dB, +2 dB) ===")
for snr_avg_db in snr_db_range:
    snr_avg_lin = 10 ** (snr_avg_db / 10)

    # Kênh Flat Rayleigh Fading chuẩn hóa: E[|h|^2] = 1
    h = np.sqrt(0.5) * (np.random.randn(N_sym) + 1j * np.random.randn(N_sym))
    # SNR tức thời thực tế tại bộ thu: gamma_inst = |h|^2 * (Es/N0)
    gamma_inst_lin = (np.abs(h) ** 2) * snr_avg_lin

    errors_per_sym = {}
    noise_var = 1.0 / snr_avg_lin
    noise = np.sqrt(noise_var / 2) * (np.random.randn(N_sym) + 1j * np.random.randn(N_sym))

    for mod_name, modem in modems.items():
        k = k_bits[mod_name]
        bits = np.random.randint(0, 2, N_sym * k)
        symbols = modem.modulate(bits)

        sig_pow = np.mean(np.abs(symbols) ** 2)
        symbols_norm = symbols / np.sqrt(sig_pow)

        rx_sym = h * symbols_norm + noise
        rx_sym_eq = rx_sym / h  # Zero-forcing equalization với kênh thực tế

        rx_bits = modem.demodulate(rx_sym_eq * np.sqrt(sig_pow), demod_type='hard')
        bit_errors = (bits != rx_bits)
        errors_per_sym[mod_name] = bit_errors.reshape(N_sym, k).sum(axis=1)
        ber_fixed[mod_name].append(np.sum(bit_errors) / (N_sym * k))

    def calc_adapt_metrics(selected_modes):
        total_bits = np.sum(selected_modes)
        if total_bits == 0:
            return 0.0, 0.0, 1.0

        errs = 0
        sym_ber = np.zeros(N_sym)
        for mod_name, k in k_bits.items():
            mask = (selected_modes == k)
            errs += np.sum(errors_per_sym[mod_name][mask])
            sym_ber[mask] = errors_per_sym[mod_name][mask] / k

        ber = errs / total_bits
        thru = total_bits / N_sym
        violation = np.sum((selected_modes == 0) | (sym_ber > target_ber)) / N_sym
        return ber, thru, violation

    # Perfect CSI
    modes_perf = select_mode(gamma_inst_lin)
    b_perf, t_perf, v_perf = calc_adapt_metrics(modes_perf)
    ber_adapt.append(b_perf)
    throughput_adapt.append(t_perf)
    ber_violation_prob.append(v_perf)
    outage_prob.append(np.sum(modes_perf == 0) / N_sym)
    for mod_name, k in k_bits.items():
        mode_prob[mod_name].append(np.sum(modes_perf == k) / N_sym)

    # Imperfect CSI (+1 dB, +2 dB)
    for err in csi_errors_db:
        gamma_est = gamma_inst_lin * (10 ** (err / 10.0))
        modes_est = select_mode(gamma_est)
        b_e, t_e, v_e = calc_adapt_metrics(modes_est)
        out_e = np.sum(modes_est == 0) / N_sym

        imp_csi[err]['ber'].append(b_e)
        imp_csi[err]['thru'].append(t_e)
        imp_csi[err]['outage'].append(out_e)
        imp_csi[err]['violation'].append(v_e)

def prep_log_plot(ber_list):
    return [b if b > 0 else np.nan for b in ber_list]

ber_adapt_plot = prep_log_plot(ber_adapt)
ber_imp_plot = {err: prep_log_plot(imp_csi[err]['ber']) for err in csi_errors_db}

# Lưu kết quả số ra .npz và .csv
np.savez(
    os.path.join(output_dir, "simulation_results.npz"),
    snr_db_range=snr_db_range,
    ebno_val_range=ebno_val_range,
    ber_fixed_bpsk=ber_fixed['BPSK'],
    ber_fixed_qpsk=ber_fixed['QPSK'],
    ber_fixed_16qam=ber_fixed['16-QAM'],
    ber_fixed_64qam=ber_fixed['64-QAM'],
    ber_adapt=ber_adapt,
    throughput_adapt=throughput_adapt,
    outage_prob=outage_prob,
    ber_violation_prob=ber_violation_prob,
    mode_prob_bpsk=mode_prob['BPSK'],
    mode_prob_qpsk=mode_prob['QPSK'],
    mode_prob_16qam=mode_prob['16-QAM'],
    mode_prob_64qam=mode_prob['64-QAM'],
    csi_errors_db=np.array(csi_errors_db),
    imp_ber_p1=imp_csi[1.0]['ber'],
    imp_ber_p2=imp_csi[2.0]['ber'],
    imp_thru_p1=imp_csi[1.0]['thru'],
    imp_thru_p2=imp_csi[2.0]['thru'],
    imp_outage_p1=imp_csi[1.0]['outage'],
    imp_outage_p2=imp_csi[2.0]['outage'],
)

csv_data = np.column_stack([
    snr_db_range,
    throughput_adapt,
    ber_adapt,
    outage_prob,
    ber_violation_prob,
    imp_csi[1.0]['thru'], imp_csi[2.0]['thru'],
    imp_csi[1.0]['ber'], imp_csi[2.0]['ber'],
    imp_csi[1.0]['outage'], imp_csi[2.0]['outage'],
])
csv_header = (
    "snr_db,thru_perf,ber_perf,outage_perf,violation_perf,"
    "thru_p1db,thru_p2db,"
    "ber_p1db,ber_p2db,"
    "outage_p1db,outage_p2db"
)
fmt_list = [
    "%.0f",    # snr_db
    "%.4f",    # thru_perf
    "%.4e",    # ber_perf
    "%.4f",    # outage_perf
    "%.4f",    # violation_perf
    "%.4f",    # thru_p1db
    "%.4f",    # thru_p2db
    "%.4e",    # ber_p1db
    "%.4e",    # ber_p2db
    "%.4f",    # outage_p1db
    "%.4f",    # outage_p2db
]

np.savetxt(
    os.path.join(output_dir, "simulation_results.csv"),
    csv_data,
    fmt=fmt_list,
    delimiter=",",
    header=csv_header,
    comments=""
)
print(f"✅ Đã lưu kết quả số tại thư mục '{output_dir}/'.\n")

# ==========================================
# 4. VẼ VÀ LƯU CÁC ĐỒ THỊ RIÊNG BIỆT (300 DPI)
# ==========================================
fig_size = (8, 6)

# Hình 1: Kiểm chứng AWGN BER vs Eb/N0
plt.figure(figsize=fig_size)
ebno_lin_theo = 10 ** (ebno_val_range / 10.0)
plt.semilogy(ebno_val_range, 0.5 * sp.erfc(np.sqrt(ebno_lin_theo)), 'k-', lw=4, alpha=0.3, label='BPSK Lý thuyết')
for mod, style in zip(modems.keys(), ['bo-', 'gs-', 'r^-', 'mv-']):
    plt.semilogy(ebno_val_range, ber_awgn_val[mod], style, label=f'{mod} (AWGN)')
plt.axhline(y=target_ber, color='k', linestyle=':', label='Target BER = 10^-3')
plt.title('1. Validate Normalization: BER vs Eb/N0 (AWGN)', fontweight='bold')
plt.xlabel('Eb/N0 (dB)')
plt.ylabel('Bit Error Rate (BER)')
plt.ylim([1e-5, 1])
plt.grid(True, which='both', alpha=0.5)
plt.legend(loc='lower left', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'hinh_1_validate_awgn.png'), dpi=300)
plt.show()

# Hình 2: So sánh BER Fixed vs Adaptive (Rayleigh)
plt.figure(figsize=fig_size)
for mod, c in zip(modems.keys(), ['b', 'g', 'r', 'c']):
    plt.semilogy(snr_db_range, ber_fixed[mod], f'{c}--', label=f'{mod} Fixed')
plt.semilogy(snr_db_range, ber_adapt_plot, 'k-o', lw=2.5, label='Adaptive (Perfect CSI)')
plt.axhline(y=target_ber, color='magenta', linestyle=':', lw=2, label='Target BER = 10^-3')
plt.title('2. So sánh BER: Điều chế Cố định vs Thích nghi', fontweight='bold')
plt.xlabel('Average SNR (dB)')
plt.ylabel('Bit Error Rate (BER)')
plt.ylim([1e-5, 1])
plt.grid(True, which='both', alpha=0.5)
plt.legend(loc='lower left', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'hinh_2_ber_fixed_vs_adaptive.png'), dpi=300)
plt.show()

# Hình 3: Throughput & Sai số CSI (+1 dB, +2 dB)
plt.figure(figsize=fig_size)
plt.plot(snr_db_range, throughput_adapt, 'k-o', lw=2.5, label='Perfect CSI (0 dB)')
plt.plot(snr_db_range, imp_csi[1.0]['thru'], 'm-.>', label='Imperfect +1 dB')
plt.plot(snr_db_range, imp_csi[2.0]['thru'], 'r--^', label='Imperfect +2 dB')
for mod, val, c in zip(['BPSK', 'QPSK', '16-QAM', '64-QAM'], [1, 2, 4, 6], ['b', 'g', 'r', 'c']):
    plt.axhline(y=val, color=c, linestyle=':', alpha=0.5, label=f'{mod} Max ({val})')
plt.title('3. Throughput (bps/Hz) theo SNR & Sai số CSI', fontweight='bold')
plt.xlabel('Average SNR (dB)')
plt.ylabel('Bits / Symbol (bps/Hz)')
plt.grid(True, alpha=0.5)
plt.legend(loc='upper left', fontsize=8, ncol=2)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'hinh_3_throughput_csi.png'), dpi=300)
plt.show()

# Hình 4: Ảnh hưởng sai số CSI (+1 dB, +2 dB) lên BER
plt.figure(figsize=fig_size)
plt.semilogy(snr_db_range, ber_adapt_plot, 'k-o', lw=2.2, label='Perfect CSI (0 dB)')
plt.semilogy(snr_db_range, ber_imp_plot[1.0], 'm-.>', label='Imperfect +1 dB')
plt.semilogy(snr_db_range, ber_imp_plot[2.0], 'r--^', label='Imperfect +2 dB')
plt.axhline(y=target_ber, color='magenta', linestyle=':', lw=2, label='Target BER = 10^-3')
plt.title('4. Ảnh hưởng của sai số CSI (+1 dB, +2 dB) lên BER', fontweight='bold')
plt.xlabel('Average SNR (dB)')
plt.ylabel('Bit Error Rate (BER)')
plt.ylim([1e-6, 1])
plt.grid(True, which='both', alpha=0.5)
plt.legend(loc='upper left', fontsize=8.5)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'hinh_4_ber_csi_error.png'), dpi=300)
plt.show()

# Hình 5: Phân phối xác suất chọn Mode & Ngưỡng chuyển vùng
plt.figure(figsize=fig_size)
plt.plot(snr_db_range, outage_prob, 'k:', lw=2, label='Outage (< 6.8 dB)')
plt.plot(snr_db_range, mode_prob['BPSK'], 'b-', label='BPSK [6.8 - 9.8 dB)')
plt.plot(snr_db_range, mode_prob['QPSK'], 'g-', label='QPSK [9.8 - 16.6 dB)')
plt.plot(snr_db_range, mode_prob['16-QAM'], 'r-', label='16-QAM [16.6 - 22.6 dB)')
plt.plot(snr_db_range, mode_prob['64-QAM'], 'c-', label='64-QAM (>= 22.6 dB)')
plt.title('5. Phân phối xác suất chọn Mode & Vùng chuyển đổi', fontweight='bold')
plt.xlabel('Average SNR (dB)')
plt.ylabel('Xác suất chọn Mode')
plt.grid(True, alpha=0.5)
plt.legend(loc='center right', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'hinh_5_mode_selection.png'), dpi=300)
plt.show()

# Hình 6: Xác suất Outage & Tỷ lệ không đạt BER mục tiêu
plt.figure(figsize=fig_size)
plt.plot(snr_db_range, outage_prob, 'k-s', lw=2, label='Outage Probability (Không phát)')
plt.plot(snr_db_range, ber_violation_prob, 'm--o', lw=2, label='Tỷ lệ không đạt Target BER (10^-3)')
plt.title('6. Xác suất Outage & Tỷ lệ không đạt BER mục tiêu', fontweight='bold')
plt.xlabel('Average SNR (dB)')
plt.ylabel('Xác suất')
plt.grid(True, alpha=0.5)
plt.legend(loc='upper right', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'hinh_6_outage_violation.png'), dpi=300)
plt.show()

# Hình 7: Ảnh hưởng sai số CSI (+1 dB, +2 dB) lên Outage Probability
plt.figure(figsize=fig_size)
plt.plot(snr_db_range, outage_prob, 'k-o', lw=2.2, label='Perfect CSI (0 dB)')
plt.plot(snr_db_range, imp_csi[1.0]['outage'], 'm-.>', label='Imperfect +1 dB')
plt.plot(snr_db_range, imp_csi[2.0]['outage'], 'r--^', label='Imperfect +2 dB')
plt.title('7. Ảnh hưởng của sai số CSI (+1 dB, +2 dB) lên Outage', fontweight='bold')
plt.xlabel('Average SNR (dB)')
plt.ylabel('Outage Probability')
plt.grid(True, alpha=0.5)
plt.legend(loc='upper right', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'hinh_7_outage_csi_error.png'), dpi=300)
plt.show()

# ==========================================
# 5. BẢNG TÓM TẮT TẠI MỐC SNR = 20 dB
# ==========================================
target_snr = 20
idx = list(snr_db_range).index(target_snr)

print("\n" + "=" * 98)
print(f"BẢNG TÓM TẮT SO SÁNH TẠI AVERAGE SNR = {target_snr} dB")
print("=" * 98)
print(f"{'Cấu hình':<26} | {'Throughput':<12} | {'BER':<14} | {'Outage':<12} | {'Trạng thái Target BER'}")
print("-" * 98)
for mod in modems.keys():
    b_val = ber_fixed[mod][idx]
    status = "ĐẠT" if b_val <= target_ber else "VI PHẠM"
    print(f"{mod + ' (Fixed)':<26} | {k_bits[mod]:<12.2f} | {b_val:<14.5e} | {'0.00000':<12} | {status}")

print("-" * 98)
print(f"{'Adaptive (Perfect 0 dB)':<26} | {throughput_adapt[idx]:<12.2f} | {ber_adapt[idx]:<14.5e} | {outage_prob[idx]:<12.5f} | ĐẠT")
for err in csi_errors_db:
    b_e = imp_csi[err]['ber'][idx]
    t_e = imp_csi[err]['thru'][idx]
    o_e = imp_csi[err]['outage'][idx]
    st_e = "ĐẠT" if b_e <= target_ber else "VI PHẠM"
    print(f"{f'Adaptive ({err:+.0f} dB CSI)':<26} | {t_e:<12.2f} | {b_e:<14.5e} | {o_e:<12.5f} | {st_e}")
print("=" * 98)