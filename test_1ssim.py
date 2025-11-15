

import numpy as np
import matplotlib.pyplot as plt

# Load data
ssim_dps_ori = np.load('ssim_dps_original_new.npy')
print(f"ssim ours [full steps] is: {ssim_dps_ori[0]}")

ssim_dps_skip = np.load('ssim_dps_skipall_new.npy')
print(f"ssim ours [skpi steps] is: {ssim_dps_skip[0]}")


x_ours = np.load('ssim_mean_hqs0.npy')
print(f"ssim ours[HQS, change noise] is: {x_ours[-1]}")

x_ours2 = np.load('ssim_mean_hqs1.npy')
print(f"ssim ours[HQS, fix noise] is: {x_ours2[-1]}")


# Improved Plotting
plt.figure(figsize=(10, 6))

# plt.plot(s_o_slow, label='Ours (Slow)', marker='o', markersize=1, linewidth=1)
# plt.plot(s_o_fast, label='Ours (Fast)', linestyle='--', linewidth=1.5)
# plt.plot(x_qcs, s_base, label='QCS-SGM')
plt.plot(x_ours, label='HQS + various noise')
plt.plot(x_ours2, label='HQS + fixed noise',marker='^', markersize=5, linestyle='-.', linewidth=1)
plt.plot(ssim_dps_ori[::-1],label='DPS full', marker='^', markersize=5, linestyle='-.', linewidth=1)
plt.plot(ssim_dps_skip[::-1],label='DPS skip', marker='^', markersize=5, linestyle='-.', linewidth=1)

# Adding labels and title
plt.xlabel('Number of Function Evaluations (NFE)', fontsize=12)
plt.ylabel('SSIM', fontsize=12)
plt.title('SSIM vs. Number of Score Function Evaluations (3 Bits)', fontsize=14)

# Adjusting legend and grid
plt.legend(loc='best', fontsize=10)
plt.grid(True, linestyle='--', alpha=0.5)

# Save and show the plot
plt.tight_layout()
plt.savefig('ssim_comp_3bits.png', dpi=300)
plt.show()
