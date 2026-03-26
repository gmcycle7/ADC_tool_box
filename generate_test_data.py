#!/usr/bin/env python3
"""
測試波形產生器
==============
產生各種 CSV 測試資料，可直接用 Import tab 匯入 toolbox。

用法:
    python generate_test_data.py

產生的檔案會存在 test_data/ 資料夾中。
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from demo.generators import (
    generate_sine_wave,
    generate_adc_output,
    generate_adc_ramp_codes,
    generate_dac_transfer,
    generate_noise_signal,
    generate_clock_signal,
)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_data")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_csv(filename, time, data, header="time,value"):
    """儲存雙欄 CSV (time, value)。"""
    path = os.path.join(OUTPUT_DIR, filename)
    np.savetxt(path, np.column_stack([time, data]),
               delimiter=",", header=header, comments="", fmt="%.10g")
    print(f"  -> {path}  ({len(data)} samples)")


def save_csv_single(filename, data, header="value"):
    """儲存單欄 CSV (value only)。"""
    path = os.path.join(OUTPUT_DIR, filename)
    np.savetxt(path, data, delimiter=",", header=header, comments="", fmt="%.10g")
    print(f"  -> {path}  ({len(data)} samples)")


def save_csv_two_col(filename, col1, col2, header="code,voltage"):
    """儲存雙欄 CSV (code, voltage)。"""
    path = os.path.join(OUTPUT_DIR, filename)
    np.savetxt(path, np.column_stack([col1, col2]),
               delimiter=",", header=header, comments="", fmt="%.10g")
    print(f"  -> {path}  ({len(col1)} rows)")


# ======================================================================
#  1. 乾淨正弦波 (理想 ADC 輸入)
# ======================================================================
print("\n[1] Clean sine wave (fs=1 MHz, fin=10.013 kHz, 8192 pts)")
ds = generate_sine_wave(
    fs=1e6, freq=10013.0, amplitude=0.95,
    num_samples=8192, noise_rms=0.0, nbits=None,
)
save_csv("01_clean_sine.csv", ds.time_axis, ds.data)

# ======================================================================
#  2. 帶雜訊的正弦波
# ======================================================================
print("\n[2] Noisy sine wave (SNR ~ 60 dB)")
ds = generate_sine_wave(
    fs=1e6, freq=10013.0, amplitude=0.9,
    num_samples=8192, noise_rms=0.001,
)
save_csv("02_noisy_sine.csv", ds.time_axis, ds.data)

# ======================================================================
#  3. 帶諧波的正弦波 (模擬失真)
# ======================================================================
print("\n[3] Sine with harmonics (H2=-40dBc, H3=-50dBc, H4=-60dBc)")
ds = generate_sine_wave(
    fs=1e6, freq=10013.0, amplitude=0.9,
    num_samples=8192, noise_rms=0.0005,
    num_harmonics=3, harmonic_levels=[-40, -50, -60],
)
save_csv("03_sine_with_harmonics.csv", ds.time_axis, ds.data)

# ======================================================================
#  4. 12-bit ADC 輸出 (含量化雜訊 + 諧波)
# ======================================================================
print("\n[4] 12-bit ADC output (fs=2 MHz, fin=50.049 kHz)")
ds = generate_adc_output(
    fs=2e6, freq=50049.0, amplitude=0.95,
    num_samples=16384, nbits=12, noise_lsb=0.5,
    num_harmonics=5,
)
save_csv_single("04_adc_12bit_output.csv", ds.data, header="code")

# ======================================================================
#  5. 10-bit ADC 輸出
# ======================================================================
print("\n[5] 10-bit ADC output (fs=500 kHz, fin=7.019 kHz)")
ds = generate_adc_output(
    fs=500e3, freq=7019.0, amplitude=0.9,
    num_samples=8192, nbits=10, noise_lsb=0.3,
    num_harmonics=3,
)
save_csv_single("05_adc_10bit_output.csv", ds.data, header="code")

# ======================================================================
#  6. ADC Ramp codes (供 DNL/INL 靜態分析)
# ======================================================================
print("\n[6] ADC ramp codes for static analysis (12-bit)")
ds = generate_adc_ramp_codes(
    nbits=12, num_samples_per_code=100, noise_lsb=0.3,
)
save_csv_single("06_adc_ramp_12bit.csv", ds.data, header="code")

# ======================================================================
#  7. ADC Ramp codes (有 missing codes)
# ======================================================================
print("\n[7] ADC ramp codes with missing codes (10-bit)")
ds = generate_adc_ramp_codes(
    nbits=10, num_samples_per_code=80,
    missing_codes=[100, 512, 513, 900], noise_lsb=0.2,
)
save_csv_single("07_adc_ramp_10bit_missing.csv", ds.data, header="code")

# ======================================================================
#  8. DAC 轉換資料 (code vs voltage)
# ======================================================================
print("\n[8] DAC transfer curve (10-bit, bow-shaped INL)")
codes, voltages = generate_dac_transfer(
    nbits=10, gain_error=0.005, offset_error=0.003,
    dnl_rms=0.2, inl_shape="bow", full_scale=2.0,
)
save_csv_two_col("08_dac_10bit_transfer.csv", codes, voltages)

# ======================================================================
#  9. DAC 轉換資料 (較差線性度)
# ======================================================================
print("\n[9] DAC transfer curve (8-bit, poor linearity)")
codes, voltages = generate_dac_transfer(
    nbits=8, gain_error=0.02, offset_error=0.01,
    dnl_rms=0.5, inl_shape="bow", full_scale=3.3,
)
save_csv_two_col("09_dac_8bit_poor.csv", codes, voltages)

# ======================================================================
#  10. 雜訊訊號 (white + 1/f)
# ======================================================================
print("\n[10] Noise signal (white + 1/f, corner=1 kHz)")
ds = generate_noise_signal(
    fs=1e6, duration=0.01,
    white_noise_rms=1e-3, flicker_corner=1e3, flicker_amplitude=1e-3,
)
save_csv("10_noise_white_flicker.csv", ds.time_axis, ds.data)

# ======================================================================
#  11. 純白雜訊
# ======================================================================
print("\n[11] Pure white noise (100 uV rms)")
ds = generate_noise_signal(
    fs=1e6, duration=0.005,
    white_noise_rms=100e-6, flicker_corner=0, flicker_amplitude=0,
)
save_csv("11_white_noise.csv", ds.time_axis, ds.data)

# ======================================================================
#  12. Clock 訊號 (含 jitter)
# ======================================================================
print("\n[12] Clock signal 100 MHz with 5 ps rms jitter")
ds = generate_clock_signal(
    fs=10e9, freq=100e6, num_periods=500,
    jitter_rms_ps=5.0, amplitude=1.0,
)
save_csv("12_clock_100mhz_jitter.csv", ds.time_axis, ds.data)

# ======================================================================
#  13. 低頻 clock (方便觀察 jitter)
# ======================================================================
print("\n[13] Clock signal 1 MHz with 100 ps rms jitter")
ds = generate_clock_signal(
    fs=1e9, freq=1e6, num_periods=200,
    jitter_rms_ps=100.0, amplitude=0.8,
)
save_csv("13_clock_1mhz_jitter.csv", ds.time_axis, ds.data)

# ======================================================================
#  14. 多頻正弦波 (two-tone test)
# ======================================================================
print("\n[14] Two-tone signal (f1=10 kHz, f2=11 kHz)")
fs = 1e6
N = 16384
t = np.arange(N) / fs
f1, f2 = 10000.0, 11000.0
signal = 0.45 * np.sin(2 * np.pi * f1 * t) + 0.45 * np.sin(2 * np.pi * f2 * t)
signal += np.random.randn(N) * 0.0005
save_csv("14_two_tone.csv", t, signal)

# ======================================================================
#  15. 階梯波 (DAC 輸出模擬)
# ======================================================================
print("\n[15] Staircase waveform (DAC step output)")
fs = 1e6
steps = 64
samples_per_step = 200
codes_stair = np.repeat(np.arange(steps), samples_per_step)
voltages_stair = codes_stair / (steps - 1) * 2.0 - 1.0  # -1V to +1V
voltages_stair += np.random.randn(len(voltages_stair)) * 0.002  # 加點雜訊
t_stair = np.arange(len(voltages_stair)) / fs
save_csv("15_staircase.csv", t_stair, voltages_stair)


# ======================================================================
print(f"\n{'='*50}")
print(f"完成! 共產生 15 個測試檔案")
print(f"檔案位置: {OUTPUT_DIR}")
print(f"{'='*50}")
print()
print("使用方式:")
print("  1. 啟動 toolbox:  python main.py")
print("  2. 到 Import tab, 點 Browse 選擇 test_data/ 中的 CSV")
print("  3. 設定 sampling rate, bits 等 metadata")
print("  4. 點 Import, 然後到對應的分析 tab")
print()
print("建議搭配:")
print("  01~03  -> FFT / Dynamic tab   (設 fs=1e6)")
print("  04~05  -> FFT / Dynamic tab   (04: fs=2e6, 05: fs=500e3)")
print("  06~07  -> ADC Static tab      (06: 12-bit, 07: 10-bit)")
print("  08~09  -> DAC Analysis tab    (08: 10-bit, 09: 8-bit)")
print("  10~11  -> Noise tab           (設 fs=1e6)")
print("  12~13  -> Jitter tab          (12: fs=10e9, 13: fs=1e9)")
print("  14     -> FFT tab             (設 fs=1e6, 看 IMD)")
print("  15     -> Time Domain tab     (設 fs=1e6)")
