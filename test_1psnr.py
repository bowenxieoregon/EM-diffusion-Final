import numpy as np
import matplotlib.pyplot as plt


x_ours = np.load('psnr_mean_oldgood1.npy')
print(len(x_ours))
print(f"PSNR ours[w/o HQS] is: {x_ours[-1]}")

x_ours2 = np.load('psnr_mean_good1.npy')
print(len(x_ours2))
print(f"PSNR ours[HQS] is: {x_ours2[-1]}")

dps = np.load('psnr_dps.npy')[::-1]
x_dps = [10 * i for i in range(len(dps))]
print(len(dps))
print(f"PSNR qcs sgm base version is: {dps[-1]}")

# Improved Plotting
plt.figure(figsize=(10, 6))

# plt.plot(s_o_slow, label='Ours (Slow)', marker='o', markersize=1, linewidth=1)
# plt.plot(s_o_fast, label='Ours (Fast)', linestyle='--', linewidth=1.5)
# plt.plot(x_qcs, s_base, label='QCS-SGM')
plt.plot(x_ours, label='Ours[w/o HQS]')
plt.plot(x_ours2, label='Ours [HQS]',marker='^', markersize=5, linestyle='-.', linewidth=1)
plt.plot(x_dps,dps, label='DPS', marker='^', markersize=5, linestyle='-.', linewidth=1)

# Adding labels and title
plt.xlabel('Number of Function Evaluations (NFE)', fontsize=12)
plt.ylabel('PSNR[dB]', fontsize=12)
plt.title('PSNR vs. Number of Score Function Evaluations (3 Bits)', fontsize=14)

# Adjusting legend and grid
plt.legend(loc='best', fontsize=10)
plt.grid(True, linestyle='--', alpha=0.5)

# Save and show the plot
plt.tight_layout()
plt.savefig('psnr_comp_3bits.png', dpi=300)
plt.show()