import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import matplotlib.colors as mcolors
from matplotlib.colors import PowerNorm
from numba import njit
import time

def setup_geometry(R_max=0.05, R_tum=0.012, h_water=0.010, h_skin=0.008, h_fat=0.004, 
                   h_muscle=0.02, h_liver=0.09, Nr=500, Nz=2000, debug=False):
    """
    Initializes the Grid with Water, Skin, Fat, Muscle, and Liver layers.
    Returns: R_grid, Z_grid, dr, dz, tissue_map, tumor_mask, z_tum_center, Z_max, dist_sq
    """
    # Calculate total domain height
    Z_max = h_water + h_skin + h_fat + h_muscle + h_liver
    
    # --- Create Grid ---
    dr = R_max / (Nr - 1)
    dz = Z_max / (Nz - 1)
    r_coords = np.linspace(0, R_max, Nr)
    z_coords = np.linspace(0, Z_max, Nz)
    
    R_grid, Z_grid = np.meshgrid(r_coords, z_coords, indexing='ij')
    
    # --- Define Layer Interfaces ---
    z_int_1 = h_water
    z_int_2 = z_int_1 + h_skin
    z_int_3 = z_int_2 + h_fat
    z_int_4 = z_int_3 + h_muscle
    z_int_5 = z_int_4 + h_liver
    
    # --- Create Tissue Map ---
    # 0: Water, 1: Skin, 2: Fat, 3: Muscle, 4: Liver
    tissue_map = np.zeros_like(Z_grid, dtype=int)
    
    tissue_map[Z_grid < z_int_1] = 0                  # Water
    tissue_map[(Z_grid >= z_int_1) & (Z_grid < z_int_2)] = 1  # Skin
    tissue_map[(Z_grid >= z_int_2) & (Z_grid < z_int_3)] = 2  # Fat
    tissue_map[(Z_grid >= z_int_3) & (Z_grid < z_int_4)] = 3  # Muscle
    tissue_map[Z_grid >= z_int_4] = 4  # Liver

    # --- Tumor Geometry ---
    z_tumor_center = z_int_4 + h_liver / 2.0 
    
    dist_sq = R_grid**2 + (Z_grid - z_tumor_center)**2
    tumor_mask = dist_sq <= R_tum**2
    
    # Mark Tumor as ID 5
    tissue_map[tumor_mask] = 5 
    
    if debug:
        plt.figure(figsize=(7, 10))
        # 0:Water(Blue), 1:Skin(Peach), 2:Fat(Yellow), 3:Muscle(Pink), 4:Liver(Red), 5:Tumor(Green)
        colors = ["#4169E1", '#FFDAB9', '#FFFACD', '#E9967A', '#CD5C5C', "#034709"]
        custom_cmap = mcolors.ListedColormap(colors)

        plt.pcolormesh(R_grid, Z_grid, tissue_map, cmap=custom_cmap, shading='nearest', vmin=0, vmax=5)
        plt.contour(R_grid, Z_grid, tumor_mask, levels=[0.5], colors='red', linewidths=2, linestyles='dashed')
        
        # Labels
        z_positions = [h_water/2, h_water+h_skin/2, h_water+h_skin+h_fat/2, 
                       h_water+h_skin+h_fat+h_muscle/2, h_water+h_skin+h_fat+h_muscle+h_liver/2]
        labels = ['Water', 'Skin', 'Fat', 'Muscle', 'Liver']
        
        for z_pos, txt in zip(z_positions, labels):
            plt.text(R_max/2, z_pos, txt, ha='center', va='center', fontsize=12, fontweight='bold', color='black')

        patch_tumor = mpatches.Patch(color=colors[5], label='Tumor')
        tumor_line = Line2D([0], [0], color='red', linewidth=2, linestyle='dashed', label='Boundary')
        plt.legend(handles=[patch_tumor, tumor_line], loc='upper right')

        plt.title(f'Geometry Check\nHeight: {Z_max*1000:.1f} mm')
        plt.axis('equal')
        plt.show()

    return R_grid, Z_grid, dr, dz, tissue_map, tumor_mask, z_tumor_center, Z_max, dist_sq, r_coords, z_coords








def generate_perfusion_map(R_grid, Z_grid, tissue_map, tumor_mask, dist_sq, R_tum, 
                           mode='constant', 
                           w_vals=None, 
                           f_core=0.2, f_rim=0.9, debug=False):
    """
    Generates perfusion field. 
    Handles letter-to-integer conversion if 'w_vals' uses keys like 's','f'.
    """
    # 1. Standardize w_vals to Integer Keys
    defaults = {0: 0.0, 1: 0.001, 2: 0.0005, 3: 0.002, 4: 0.016}
    
    if w_vals is None:
        final_w_vals = defaults
    else:
        mapping = {'w':0, 's':1, 'f':2, 'm':3, 'l':4}
        final_w_vals = {}
        for k, v in w_vals.items():
            if k in mapping:
                final_w_vals[mapping[k]] = v 
            elif isinstance(k, int):
                final_w_vals[k] = v 
        for k, v in defaults.items():
            if k not in final_w_vals:
                final_w_vals[k] = v

    # 2. Create Map
    omega_map = np.zeros_like(tissue_map, dtype=float)
    
    for tid, val in final_w_vals.items():
        omega_map[tissue_map == tid] = val

    # 3. Tumor Logic (ID 5)
    w_liver = final_w_vals.get(4, 0.016)
    
    if mode == 'constant':
        w_tumor = f_rim * w_liver
        omega_map[tissue_map == 5] = w_tumor
        if debug: print(f"[CONSTANT] Tumor Perfusion set to {w_tumor:.4f}")

    elif mode == 'variable':
        w_core = f_core * w_liver
        w_rim  = f_rim  * w_liver
        if debug: print(f"[VARIABLE] Tumor Perfusion: Core={w_core:.4f}, Rim={w_rim:.4f}")

        d2_local = dist_sq[tumor_mask]
        c_val = w_core
        a_val = (w_rim - w_core) / (R_tum**2)
        omega_map[tumor_mask] = a_val * d2_local + c_val

    # 4. Debug Plot (Updated)
    if debug:
        plt.figure(figsize=(7, 9))
        
        # Plot Perfusion
        mesh = plt.pcolormesh(R_grid, Z_grid, omega_map, shading='nearest', cmap='plasma')
        cbar = plt.colorbar(mesh, label='Perfusion Rate [1/s]')
        
        # Overlay Tumor Boundary (Red Dashed)
        plt.contour(R_grid, Z_grid, tumor_mask, levels=[0.5], colors='red', linewidths=2, linestyles='dashed')

        # Detect Interfaces
        center_col_idx = tissue_map.shape[0] // 2
        z_col = Z_grid[center_col_idx, :]
        map_col = tissue_map[center_col_idx, :]
        
        interfaces = []
        for i in range(len(map_col)-1):
            if map_col[i] != map_col[i+1]:
                interfaces.append(z_col[i])
        
        # Draw Divider Lines
        for y in interfaces:
            plt.axhline(y, color='white', linestyle='--', linewidth=1, alpha=0.8)

        # Add Labels
        labels = {0:'Water', 1:'Skin', 2:'Fat', 3:'Muscle', 4:'Liver'}
        r_mid = R_grid[-1, 0] / 2
        
        unique_ids = np.unique(tissue_map)
        for uid in unique_ids:
            if uid == 5: continue 
            mask = (tissue_map == uid)
            if np.any(mask):
                z_center = np.mean(Z_grid[mask])
                name = labels.get(uid, '?')
                plt.text(r_mid, z_center, name, color='white', fontweight='bold', 
                         ha='center', va='center', fontsize=10,
                         bbox=dict(facecolor='black', alpha=0.2, edgecolor='none', pad=1))
        
        # Legend for Tumor
        legend_elements = [Line2D([0], [0], color='red', linestyle='dashed', linewidth=2, label='Tumor Boundary')]
        plt.legend(handles=legend_elements, loc='upper right')

        plt.title('Perfusion Map Generation Check')
        plt.xlabel('Radial Distance r [m]')
        plt.ylabel('Axial Height z [m]')
        plt.axis('equal')
        plt.show()

    return omega_map





def reset_states(Nr, Nz, tissue_map, T_art,T_water=None, t_final=300.0, dt=0.005, 
                 calc_stasis=False, debug=True):
    """
    Initializes simulation time dependent state variables.
    """

    # 1. Time Steps
    steps = int(t_final / dt)
    
    # 2. State Matrices
    T = np.ones((Nr, Nz)) * T_art 
    Omega = np.zeros((Nr, Nz))
    DS = np.zeros((Nr, Nz)) # Vascular Stasis State (0 to 1)

    # 3. Surface Cooling water (if provided)
    if T_water is not None:
        # ID 0 is Water
        water_nodes = (tissue_map == 0)
        T[water_nodes] = T_water

        if debug:
            print(f"Cooling Water Bolus Applied: {T_water - 273.15:.1f}°C")

    # 3. Debug Output
    if debug:
        stasis_status = "ON" if calc_stasis else "OFF"
        print("-" * 30)
        print(f"Model Initialized.")
        print(f"Steps: {steps} | Time: {t_final}s")
        print(f"Vascular Stasis: {stasis_status}")
        print("-" * 30)
        
    return T, Omega, DS, steps






def update_damage(T_field, current_Omega, tissue_map, dt, T_art=310.15):
    """ Calculates dOmega/dt """
    R_gas = 8.314
    # ID-based Properties
    damage_props = {
        1: {'A': 3.1e98,  'dE': 6.28e5},  # Skin
        2: {'A': 7.39e39, 'dE': 2.577e5}, # Fat
        3: {'A': 7.39e39, 'dE': 2.577e5}, # Muscle
        4: {'A': 7.39e39, 'dE': 2.577e5}, # Liver
        5: {'A': 3.25e43, 'dE': 2.814e5}  # Tumor
    }
    dOmega = np.zeros_like(current_Omega)
    T_safe = np.maximum(T_field, T_art)

    for tissue_id, props in damage_props.items():
        mask = (tissue_map == tissue_id)
        if np.any(mask):
            k = props['A'] * np.exp(-props['dE'] / (R_gas * T_safe[mask]))
            dOmega[mask] = k * dt
    return current_Omega + dOmega







def precalculate_physics(R_grid, tissue_map, rho_vals, c_vals, k_vals, rho_b, c_b):
    """
    Generates ALL physics matrices (Thermal + Damage) using Integer ID lookups.
    Returns: rho_c, k, blood_factor, inv_r, A_mat, dE_mat
    """
    # Initialize empty matrices
    rho = np.zeros_like(R_grid)
    c   = np.zeros_like(R_grid)
    k   = np.zeros_like(R_grid)
    
    # Damage matrices
    A_mat = np.zeros_like(R_grid)
    dE_mat = np.zeros_like(R_grid)

    # Damage Properties (ID -> (A, dE))
    # 0:Water (No damage), 1:Skin, 2:Fat, 3:Muscle, 4:Liver, 5:Tumor
    damage_props = {
        0: (0.0, 0.0),
        1: (3.1e98,  6.28e5),  # Skin
        2: (7.39e39, 2.577e5), # Fat
        3: (7.39e39, 2.577e5), # Muscle
        4: (7.39e39, 2.577e5), # Liver
        5: (3.25e43, 2.814e5)  # Tumor
    }

    # List of IDs present in the grid
    present_ids = np.unique(tissue_map)

    for tid in present_ids:
        mask = (tissue_map == tid)
        
        # 1. Thermal Properties
        if tid in rho_vals:
            rho[mask] = rho_vals[tid]
            c[mask]   = c_vals[tid]
            k[mask]   = k_vals[tid]
            
        # 2. Damage Properties
        if tid in damage_props:
            A_val, dE_val = damage_props[tid]
            A_mat[mask] = A_val
            dE_mat[mask] = dE_val

    # Derived Matrices
    rho_c_matrix = rho * c
    blood_factor = rho_b * c_b
    
    # Pre-calculate 1/r
    inv_r = np.zeros_like(R_grid)
    inv_r[1:, :] = 1.0 / R_grid[1:, :]
    
    return rho_c_matrix, k, blood_factor, inv_r, A_mat, dE_mat






def check_stability(k_mat, rho_c_mat, dr, dz, dt, omega_mat=None, rho_b_c_b=None):
    """
    Stability-ish checks for an explicit heat update with:
      - variable-coefficient diffusion (handled conservatively via alpha_max = max(k/(rho c)))
      - optional Pennes perfusion sink term: -omega * (rho_b c_b) * (T - T_art)

    Parameters
    ----------
    k_mat : array
        Thermal conductivity field [W/(m·K)].
    rho_c_mat : array
        Volumetric heat capacity field rho*c [J/(m^3·K)].
    dr, dz : float
        Grid spacings [m].
    dt : float
        Time step [s].
    omega_mat : array or None
        Perfusion field [1/s]. If None, perfusion check is skipped.
    rho_b_c_b : float or None
        Blood volumetric heat capacity rho_b*c_b [J/(m^3·K)].
        Needed if omega_mat is provided.
    """

    # ---- Diffusion limit (conservative) ----
    alpha_mat = k_mat / (rho_c_mat + 1e-12)  # [m^2/s]
    alpha_max = float(np.max(alpha_mat))

    spatial_term = (1.0 / (dr**2)) + (1.0 / (dz**2))
    dt_diff_limit = 0.9 / (2.0 * alpha_max * spatial_term + 1e-30)  # 0.9 safety factor

    # ---- Perfusion sink limit (optional) ----
    dt_perf_limit = np.inf
    lambda_max = 0.0

    if omega_mat is not None:
        if rho_b_c_b is None:
            raise ValueError("rho_b_c_b must be provided when omega_mat is provided (rho_b*c_b).")

        # lambda = omega * (rho_b*c_b) / (rho*c)  [1/s]
        lam = omega_mat * (rho_b_c_b / (rho_c_mat + 1e-12))
        lambda_max = float(np.max(lam))

        # For forward Euler monotone decay, dt*lambda <= 1.
        # We use a safety factor (0.9) similar to diffusion.
        dt_perf_limit = np.inf if lambda_max <= 0 else (0.9 / lambda_max)

    # ---- Combined ----
    dt_limit = min(dt_diff_limit, dt_perf_limit)

    # ---- Print summary ----
    print(f"STABILITY (diff): alpha_max={alpha_max:.2e} m^2/s, dt_max_diff={dt_diff_limit:.5f} s, dt={dt:.5f} s")

    if omega_mat is not None:
        print(f"STABILITY (perf): lambda_max={lambda_max:.2e} 1/s, dt_max_perf={dt_perf_limit:.5f} s")

    print(f"STABILITY (combined): dt_max={dt_limit:.5f} s")

    if dt > dt_limit:
        print("\033[91mWARNING: Potential instability. Reduce dt (or treat perfusion implicitly).\033[0m")
    else:
        print("\033[92mOK\033[0m")











def plot_simulation_results(r_coords, z_coords, T_snapshots, Omega, R_tum, z_tum_center, t_final, 
                            layer_interfaces, omega_map,
                            layer_names=['Water', 'Skin', 'Fat', 'Muscle', 'Liver'],
                            Perf=False):
    """ 
    Visualizes Results.
    - Updated: Draws dashed tissue dividing lines on ALL temperature subplots.
    - Updated: Text labels appear only on the final plot to reduce clutter.
    """
    
    # --- PREPARE DATA ---
    R_plot = np.concatenate((-r_coords[::-1], r_coords))
    Z_plot = z_coords
    R_max_val = r_coords[-1] 
    
    # --- HELPER 1: Draw Lines Only (For all plots) ---
    def add_lines_only(axis):
        for y in layer_interfaces:
            axis.axhline(y, color='white', linestyle=':', linewidth=0.8, alpha=0.6)

    # --- HELPER 2: Draw Text Labels (For the last plot) ---
    def add_labels(axis, txt_col='white'):
        x_pos = 0.0 
        
        # Layer 0: Water
        mid = layer_interfaces[0] / 2
        axis.text(x_pos, mid, layer_names[0], color=txt_col, fontsize=8, fontweight='bold', ha='center', va='center')
        
        # Middle Layers
        for i in range(len(layer_interfaces)-1):
            mid = (layer_interfaces[i] + layer_interfaces[i+1])/2
            axis.text(x_pos, mid, layer_names[i+1], color=txt_col, fontsize=8, fontweight='bold', ha='center', va='center')
            
        # Last Layer
        mid = (layer_interfaces[-1] + z_coords[-1])/2
        axis.text(x_pos, mid, layer_names[-1], color=txt_col, fontsize=8, fontweight='bold', ha='center', va='center')

    # --- HELPER 3: Tumor Boundary ---
    theta = np.linspace(0, 2*np.pi, 100)
    def draw_tum(axis, color='w'):
        axis.plot(R_tum*np.cos(theta), R_tum*np.sin(theta)+z_tum_center, color=color, linestyle='--', linewidth=1.5, label='Tumor Boundary')

    # ==========================================
    # FIGURE 1: TEMPERATURE EVOLUTION (3x3 Grid)
    # ==========================================
    if T_snapshots is not None and len(T_snapshots) >= 9:
        fig1, axes = plt.subplots(3, 3, figsize=(15, 14), constrained_layout=True)
        axes = axes.flatten()
        
        for i, ax in enumerate(axes):
            T_data = T_snapshots[i]
            T_mirror = np.concatenate((T_data[::-1, :], T_data), axis=0) - 273.15
            
            cp = ax.contourf(R_plot, Z_plot, T_mirror.T, 30, cmap='inferno')
            plt.colorbar(cp, ax=ax, label='T [°C]', fraction=0.046, pad=0.04)
            
            # 1. Draw Tumor
            draw_tum(ax, 'red')
            
            # 2. Draw Divider Lines on ALL plots
            add_lines_only(ax) 
            
            # 3. Add Text Labels ONLY on the last plot (index 8)
            # if i == 8: 
            add_labels(ax, 'white') 
            
            current_time = (t_final / 8) * i 
            ax.set_title(f"Time: {current_time:.1f} s")
            ax.set_xlabel('r [m]')
            ax.set_ylabel('z [m]')
            ax.set_aspect('equal', adjustable='box')
            ax.set_xlim(-R_max_val, R_max_val)

        fig1.suptitle(f"Temperature Evolution (0 to {t_final}s)", fontsize=16)
        plt.show()

    # ==========================================
    # FIGURE 2: FINAL DAMAGE (Single Plot)
    # ==========================================
    fig2, ax2 = plt.subplots(figsize=(10, 8), constrained_layout=True)
    
    Omega_plot = np.concatenate((Omega[::-1, :], Omega), axis=0)
    cmap_damage = mcolors.LinearSegmentedColormap.from_list("GreyScale", ["#D3D3D3", "black"])
    
    cp2 = ax2.contourf(R_plot, Z_plot, Omega_plot.T, np.linspace(0, 4.6, 47), cmap=cmap_damage, extend='max')
    cbar = fig2.colorbar(cp2, ax=ax2, label='Arrhenius Damage $\Omega$')
    
    # Necrosis Boundary
    necrosis_col = '#4B0082' 
    cnt = ax2.contour(R_plot, Z_plot, Omega_plot.T, levels=[4.6], colors=necrosis_col, linewidths=3)
    
    draw_tum(ax2, 'red')
    add_lines_only(ax2) # Draw lines
    add_labels(ax2, 'black') # Draw text
    
    # Calc Radius for Text
    z_idx = np.abs(z_coords - z_tum_center).argmin()
    omega_prof = Omega[:, z_idx]
    dead_idx = np.where(omega_prof >= 4.6)[0]
    r_nec = r_coords[dead_idx[-1]] if len(dead_idx)>0 else 0.0
    
    if r_nec > 0:
        stat = "SUCCESS" if r_nec >= R_tum else "INCOMPLETE"
        x_txt = -R_tum * 1.5 
        y_txt = z_tum_center - R_tum * 1.2
        
        ax2.text(x_txt, y_txt, f"R_nec: {r_nec*1000:.1f}mm\n{stat}", 
                 color=necrosis_col, ha='right', va='top', fontweight='bold', 
                 bbox=dict(fc='white', ec=necrosis_col, alpha=0.9))
        
        ax2.plot([-r_nec, r_nec], [z_tum_center, z_tum_center], 'x', color=necrosis_col, ms=10, mew=3)

    line_tum = Line2D([0], [0], color='red', linestyle='--', linewidth=1.5, label='Tumor Boundary')
    line_nec = Line2D([0], [0], color=necrosis_col, linewidth=3, label='Necrosis (99%)')
    ax2.legend(handles=[line_tum, line_nec], loc='upper right')
    
    ax2.set_title("Final Tissue Damage Integral")
    ax2.set_xlabel('r [m]')
    ax2.set_ylabel('z [m]')
    ax2.set_aspect('equal', adjustable='box')
    ax2.set_xlim(-R_max_val, R_max_val)
    plt.show()

    # ==========================================
    # FIGURE 3: FINAL PERFUSION (OPTIONAL)
    # ==========================================
    if Perf:
        fig3, ax3 = plt.subplots(figsize=(10, 8), constrained_layout=True)
        Perf_plot = np.concatenate((omega_map[::-1, :], omega_map), axis=0)
        
        # Boosts the visibility of low values (Muscle) vs Zero (Water)
        cp3 = ax3.pcolormesh(
            R_plot, Z_plot, Perf_plot.T, 
            shading='nearest', 
            cmap='plasma', 
            norm=PowerNorm(gamma=0.5, vmin=0, vmax=np.max(Perf_plot))
        )
        
        # Colorbar with scientific notation for clarity
        cbar = fig3.colorbar(cp3, ax=ax3, format='%.1e')
        cbar.set_label('Perfusion [1/s] (Power Scale $\gamma=0.5$)')
        
        draw_tum(ax3, 'red')
        add_lines_only(ax3)
        add_labels(ax3, 'white')
        
        line_tum_w = Line2D([0], [0], color='red', linestyle='--', linewidth=1.5, label='Tumor Boundary')
        ax3.legend(handles=[line_tum_w], loc='upper right')
        
        ax3.set_title("Perfusion Map")
        ax3.set_xlabel('r [m]')
        ax3.set_ylabel('z [m]')
        ax3.set_aspect('equal', adjustable='box')
        ax3.set_xlim(-R_max_val, R_max_val)
        plt.show()

def plot_time_history(time_data, T_center, T_periph, T_liver_max, t_final, R_tum):
    """
    Plot temperature time histories at key locations.

    Args:
        time_data (np.ndarray): Time stamps [s].
        T_center (np.ndarray): Center temperature history [K].
        T_periph (np.ndarray): Peripheral tumor temperature history [K].
        T_liver_max (np.ndarray): Max liver temperature history [K].
        t_final (float): Final simulation time [s].
        R_tum (float): Tumor radius [m], used only for labeling/annotation.
    """
    fig, ax = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    
    # --- Plot 1: Tumor Temperatures ---
    ax[0].plot(time_data, np.array(T_center) - 273.15, 'r-', linewidth=2, label='Tumor Center (r=0)')
    ax[0].plot(time_data, np.array(T_periph) - 273.15, 'b--', linewidth=2, label=f'Tumor Periphery (r={R_tum*1000:.1f}mm)')
    
    # Add body temp line
    ax[0].axhline(37, color='grey', linestyle=':', label='Body Temp (37°C)')
    
    ax[0].set_title("Tumor Temperature History")
    ax[0].set_xlabel("Time [s]")
    ax[0].set_ylabel("Temperature [°C]")
    ax[0].legend(loc='upper left')
    ax[0].grid(True, alpha=0.3)
    ax[0].set_xlim(0, t_final)

    # --- Plot 2: Maximum Liver Temperature ---
    ax[1].plot(time_data, np.array(T_liver_max) - 273.15, 'g-', linewidth=2, label='Max Liver Temp')
    
    # Safety Threshold (Example: 43C is often a safety limit)
    ax[1].axhline(43, color='orange', linestyle='--', label='Safety Threshold (43°C)')
    ax[1].axhline(37, color='grey', linestyle=':')
    
    ax[1].set_title("Maximum Liver Tissue Temperature")
    ax[1].set_xlabel("Time [s]")
    ax[1].set_ylabel("Temperature [°C]")
    ax[1].legend(loc='upper left')
    ax[1].grid(True, alpha=0.3)
    ax[1].set_xlim(0, t_final)

    plt.suptitle("Thermal Safety & Efficacy Monitoring", fontsize=16)
    plt.show()


@njit(fastmath=True)
def get_m_rel(ds_val):
    """
    Scalar version of m_rel(DS) for use inside Numba loops.
    Piecewise Model 1.
    """
    if ds_val <= 0.0:
        return 1.0
    elif ds_val <= 0.02:
        return 1.0 + 30.0 * ds_val
    elif ds_val <= 0.08:
        return 1.86 - 13.0 * ds_val
    elif ds_val <= 0.97:
        return 0.884 - 0.79 * ds_val
    elif ds_val <= 1.0:
        return 3.87 - 3.87 * ds_val
    else:
        return 0.0 # Complete shutdown

@njit(fastmath=True)
def update_DS_scalar(T_val, current_DS, dt, T_art):
    """
    Scalar Arrhenius update for a single point.
    """
    A_vs  = 1.98e106   # [s^-1]
    E_vs  = 6.67e5     # [J/mol]
    R_gas = 8.314      # [J/mol/K]

    # Clamp T to T_art to prevent math errors
    T_safe = T_val
    if T_safe < T_art: T_safe = T_art
    
    rate = A_vs * np.exp(-E_vs / (R_gas * T_safe))
    return current_DS + rate * dt


# Harmonic Mean
@njit(inline="always")
def harm(a, b):
    s = a + b
    if s <= 0.0:
        return 0.0
    return 2.0 * a * b / s





@njit(fastmath=True, parallel=False)
def solve_heat_numba(T, Omega, DS, k_mat, rho_c, blood_factor, omega_map, 
                     Q_ext, A_mat, dE_mat, T_art, T_water, dr, dz, dt, steps,
                     idx_r_center, idx_z_center, idx_r_periph, liver_mask, water_mask,
                     on_intervals,
                     calc_stasis=True):
    """
    JIT-Compiled Solver with Vascular Stasis (DS).
    """
    Nr, Nz = T.shape
    
    # Constants
    inv_dr2 = 1.0 / (dr * dr)
    inv_dz2 = 1.0 / (dz * dz)
    inv_2dr = 1.0 / (2.0 * dr)
    R_gas = 8.314
    
    T_new = np.copy(T)
    
    # History Setup
    save_interval = 10
    n_save = steps // save_interval
    hist_time = np.zeros(n_save)
    hist_T_center = np.zeros(n_save)
    hist_T_periph = np.zeros(n_save)
    hist_T_liver_max = np.zeros(n_save)
    
    # Snapshots
    snap_indices = np.linspace(0, steps-1, 9).astype(np.int64)
    T_snapshots = np.zeros((9, Nr, Nz))
    snap_count = 0
    
    # Pre-calculate number of intervals to loop over
    num_intervals = on_intervals.shape[0]

    # --- TIME LOOP ---
    for t in range(steps):
        
        heat_on = False
        for k in range(num_intervals):
            start = on_intervals[k, 0]
            end   = on_intervals[k, 1]
            if start <= t < end:
                heat_on = True
                break

        # 1. Interior Points
        for i in range(1, Nr - 1):
            r = i * dr
            inv_r = 1.0 / r
            for j in range(1, Nz - 1):

                # Clamp water cells to bath temperature
                if water_mask[i, j]:
                    T_new[i, j] = T_water
                    continue

                # A. Heat Source
                Q_src = Q_ext[i, j]

                # B. Update Stasis (DS) locally
                m_rel = 1.0
                if calc_stasis:
                    # Update DS based on current Temp
                    DS[i, j] = update_DS_scalar(T[i, j], DS[i, j], dt, T_art)
                    # Calculate multiplier
                    m_rel = get_m_rel(DS[i, j])

                # C. Physics (Diffusion) -- FLUX FORM: div(k grad T)

                    # radii
                    ri  = i * dr
                    rip = (i + 0.5) * dr
                    rim = (i - 0.5) * dr

                    k_c  = k_mat[i, j]
                    k_rp = harm(k_c, k_mat[i+1, j])   # k at (i+1/2, j)
                    k_rm = harm(k_c, k_mat[i-1, j])   # k at (i-1/2, j)
                    k_zp = harm(k_c, k_mat[i, j+1])   # k at (i, j+1/2)
                    k_zm = harm(k_c, k_mat[i, j-1])   # k at (i, j-1/2)

                    # gradients
                    dTdr_p = (T[i+1, j] - T[i, j]) / dr
                    dTdr_m = (T[i, j]   - T[i-1, j]) / dr
                    dTdz_p = (T[i, j+1] - T[i, j]) / dz
                    dTdz_m = (T[i, j]   - T[i, j-1]) / dz

                    # fluxes
                    Fr_p = rip * k_rp * dTdr_p
                    Fr_m = rim * k_rm * dTdr_m
                    div_r = (Fr_p - Fr_m) / (dr * ri)

                    Fz_p = k_zp * dTdz_p
                    Fz_m = k_zm * dTdz_m
                    div_z = (Fz_p - Fz_m) / dz

                    div_k_gradT = div_r + div_z

                
                # D. Source Terms (Apply m_rel to Perfusion)
                # Q_perf = -w * m_rel * c_b * rho_b * (T - T_art)
                Q_perf = -omega_map[i, j] * m_rel * blood_factor * (T[i, j] - T_art)
                
                rhs = div_k_gradT + Q_src + Q_perf
                T_new[i, j] = T[i, j] + dt * (rhs / rho_c[i, j])

        # 2. Boundary Conditions (Symmetry at r=0)
        for j in range(1, Nz - 1):

            if water_mask[0, j]:
                T_new[0, j] = T_water
                continue

            Q_src = Q_ext[0, j] if heat_on else 0.0

            m_rel = 1.0
            if calc_stasis:
                DS[0, j] = update_DS_scalar(T[0, j], DS[0, j], dt, T_art)
                m_rel = get_m_rel(DS[0, j])

            k_c  = k_mat[0, j]
            k_rp = harm(k_c, k_mat[1, j])      # k at r=dr/2
            k_zp = harm(k_c, k_mat[0, j+1])    # k at z+ face
            k_zm = harm(k_c, k_mat[0, j-1])    # k at z- face

            # radial divergence at r=0 (axis limit)
            div_r = 4.0 * k_rp * (T[1, j] - T[0, j]) * inv_dr2

            # axial divergence (flux form)
            dTdz_p = (T[0, j+1] - T[0, j]) / dz
            dTdz_m = (T[0, j]   - T[0, j-1]) / dz
            Fz_p = k_zp * dTdz_p
            Fz_m = k_zm * dTdz_m
            div_z = (Fz_p - Fz_m) / dz

            div_k_gradT = div_r + div_z

            
            Q_perf = -omega_map[0, j] * m_rel * blood_factor * (T[0, j] - T_art)
            
            rhs = div_k_gradT + Q_src + Q_perf
            T_new[0, j] = T[0, j] + dt * (rhs / rho_c[0, j])
        

        # 2b) Dirichlet BCs at Zmax, Rmax and z=0 
        # r = Rmax  (i = Nr-1)
        for j in range(Nz):
            T_new[Nr-1, j] = T_art

        # z = Zmax  (j = Nz-1)
        for i in range(Nr):
            T_new[i, Nz-1] = T_art

        # z=0 (j=0)
        for i in range(Nr):
            T_new[i, 0] = T_water

        T[:] = T_new[:]
        
        # 3. Update Tissue Damage (Omega)
        for i in range(Nr):
            for j in range(Nz):
                if water_mask[i, j]:
                    continue
                if A_mat[i, j] > 0:
                    val_T = max(T[i, j], T_art)
                    k_rate = A_mat[i, j] * np.exp(-dE_mat[i, j] / (R_gas * val_T))
                    Omega[i, j] += k_rate * dt
                    
        # --- PRINT PROGRESS (Every 1000 steps) ---
        if t % 1000 == 0:
            # We must use simple print arguments for Numba
            curr_max = np.max(T) - 273.15
            print("Step:", t, " | Time:", t * dt, "s | Max T:", curr_max)        

        # 4. Save History
        if t % save_interval == 0:
            idx = t // save_interval
            if idx < n_save:
                hist_time[idx] = t * dt
                hist_T_center[idx] = T[idx_r_center, idx_z_center]
                hist_T_periph[idx] = T[idx_r_periph, idx_z_center]
                
                max_liv = T_art
                for i in range(Nr):
                    for j in range(Nz):
                        if liver_mask[i, j] and T[i, j] > max_liv:
                            max_liv = T[i, j]
                hist_T_liver_max[idx] = max_liv

        # 5. Snapshots
        if snap_count < 9:
             if t == snap_indices[snap_count]:
                 T_snapshots[snap_count] = T.copy()
                 snap_count += 1
                 
    if snap_count < 9: T_snapshots[-1] = T.copy()

    # 6. Final Perfusion Adjustment based on DS
    omega_final = np.zeros((Nr, Nz))
    for i in range(Nr):
        for j in range(Nz):
            # Effective Omega = Baseline * Multiplier(DS)
            omega_final[i, j] = omega_map[i, j] * get_m_rel(DS[i, j])


    return T, Omega, DS, omega_final, T_snapshots, hist_time, hist_T_center, hist_T_periph, hist_T_liver_max







# =========================================
# HIFU ENERGY SOURCE APPROX
# =========================================
def build_hifu_gaussian_source(R_grid, Z_grid, tissue_map,
                               z_focus,
                               I0=5e7,         # peak intensity [W/m^2] (tune this)
                               w_r=2e-3,       # radial beam radius [m]
                               w_z=6e-3,       # axial beam length [m]
                               alpha_vals=None,
                               default_alpha=8.0,
                               debug=True):
    """
    Builds a volumetric HIFU heat source:
        q(r,z) = 2 * alpha(r,z) * I(r,z)
    where I is a 2D Gaussian beam around the focus.
    
    Parameters
    ----------
    R_grid, Z_grid : [Nr x Nz] meshes
    tissue_map     : [Nr x Nz], IDs 0..5
    z_focus        : axial position of focus [m] (e.g. z_tum_center)
    I0             : peak intensity at focus [W/m^2]
    w_r, w_z       : radial and axial 1/e^2 beam widths [m]
    alpha_vals     : dict {tissue_id: alpha_in_Np_per_m}
    default_alpha  : fallback alpha if tissue_id not in alpha_vals
    
    Returns
    -------
    Q_ext : [Nr x Nz] volumetric heat source [W/m^3]
    """
    Nr, Nz = tissue_map.shape
    
    # Build acoustic absorption map alpha(r,z) [Np/m]
    alpha_map = np.ones_like(R_grid, dtype=np.float64) * default_alpha
    if alpha_vals is not None:
        for tid, a_val in alpha_vals.items():
            alpha_map[tissue_map == tid] = a_val
    
    # Gaussian intensity field centered at r=0, z=z_focus
    z_rel = Z_grid - z_focus
    r2 = R_grid**2
    z2 = z_rel**2
    
    I_field = I0 * np.exp(-2.0 * (r2 / (w_r**2) + z2 / (w_z**2)))  # [W/m^2]
    
    # Volumetric source: q = 2 * alpha * I
    Q_ext = 2.0 * alpha_map * I_field  # [W/m^3]

    # Plot Volumetric Heat Generation Map
    if debug:
        plt.figure(figsize=(10, 6))
        
        # Create a mirrored view for better visualization (Left-Right symmetry)
        Q_mirror = np.concatenate((Q_ext[::-1, :], Q_ext), axis=0)
        R_mirror = np.concatenate((-R_grid[::-1, :], R_grid), axis=0)
        Z_mirror = np.concatenate((Z_grid[::-1, :], Z_grid), axis=0)
        
        # Plot Heat Source
        mesh = plt.pcolormesh(R_mirror, Z_mirror, Q_mirror, shading='nearest', cmap='inferno')
        cbar = plt.colorbar(mesh, label='Volumetric Heat Generation $Q_{ext}$ [W/m$^3$]')
        
        # Add Focus Marker
        plt.plot([0], [z_focus], 'g+', markersize=15, markeredgewidth=2, label='Focal Point')
        
        # Add Beam Width Indicators (Approximate)
        theta = np.linspace(0, 2*np.pi, 100)
        plt.plot(w_r*np.cos(theta), w_z*np.sin(theta) + z_focus, 'w--', linewidth=1, label='$1/e^2$ Beam Width')

        plt.title(f'HIFU Source Distribution\nPeak I0={I0:.1e} W/m$^2$ | Focus z={z_focus*1000:.1f} mm')
        plt.xlabel('Radial Position [m]')
        plt.ylabel('Axial Depth [m]')
        plt.axis('equal')
        plt.legend(loc='upper right')
        plt.grid(True, alpha=0.3)
        plt.show()
    
    return Q_ext








def build_laser_gnp_source(
    R_grid,
    Z_grid,
    tissue_map,
    dz,
    tumor_mask,
    P_laser=15.0,          # [W]
    w_beam=0.01,           # [m] (1/e^2 radius)
    eta_pt=1.0,            # [-] photothermal efficiency
    mu_a_vals=None,        # dict: tissue_id -> mu_a [1/m]
    mu_s_vals=None,        # dict: tissue_id -> mu_s' [1/m] reduced scattering [1/m]
    default_mu_a=4.0,      # [1/m]
    default_mu_s=60.0,     # [1/m]
    debug=False
):
    """
    Build multi-tissue laser volumetric heat source Q_laser [W/m^3] using:
      - Radial Gaussian beam profile
      - Depth attenuation via diffusion-approx effective attenuation:
            mu_eff = sqrt(3 * mu_a * (mu_a + mu_s'))
      - Volumetric heating:
            Q = eta_pt * mu_a * I(r,z)

    Assumes arrays are shaped (Nr, Nz) and z is axis=1.
    """

    if mu_a_vals is None:
        mu_a_vals = {}
    if mu_s_vals is None:
        mu_s_vals = {}

    # --- Build absorption map mu_a(r,z) [1/m] (same style as your alpha_map) ---
    mu_a_map = np.ones_like(R_grid, dtype=np.float64) * float(default_mu_a)
    for tid, mu_val in mu_a_vals.items():
        mu_a_map[tissue_map == tid] = float(mu_val)

    # --- Build reduced scattering map mu_s'(r,z) [1/m] ---
    mu_s_map = np.ones_like(R_grid, dtype=np.float64) * float(default_mu_s)
    for tid, mu_val in mu_s_vals.items():
        mu_s_map[tissue_map == tid] = float(mu_val)

    # --- Effective attenuation coefficient (diffusion approximation) ---
    mu_eff_map = np.sqrt(3.0 * mu_a_map * (mu_a_map + mu_s_map))  # [1/m]

    # --- Peak intensity [W/m^2] for Gaussian beam with total power P ---
    I0 = 2.0 * P_laser / (np.pi * w_beam**2)

    # --- Radial Gaussian profile ---
    radial_profile = np.exp(-2.0 * (R_grid**2) / (w_beam**2))

    # --- Depth attenuation (Beer–Lambert using mu_eff) ---
    optical_depth = np.cumsum(mu_eff_map * dz, axis=1)
    optical_depth = np.roll(optical_depth, 1, axis=1)
    optical_depth[:, 0] = 0.0
    attenuation = np.exp(-optical_depth)

    # --- Intensity field ---
    I_field = I0 * radial_profile * attenuation  # [W/m^2]

    # --- Volumetric heat source ---
    Q_laser = eta_pt * mu_a_map * I_field        # [W/m^3]

    if debug:
        print(f"[laser] I0={I0:.3e} W/m^2, P_laser={P_laser:.2f} W, w_beam={w_beam*1000:.2f} mm")
        print(f"[laser] mu_a range: {mu_a_map.min():.3e} .. {mu_a_map.max():.3e} 1/m")
        print(f"[laser] mu_s range: {mu_s_map.min():.3e} .. {mu_s_map.max():.3e} 1/m")
        print(f"[laser] mu_eff range: {mu_eff_map.min():.3e} .. {mu_eff_map.max():.3e} 1/m")
        print(f"[laser] Q range: {Q_laser.min():.3e} .. {Q_laser.max():.3e} W/m^3")

        plt.figure(figsize=(6, 4))
        r_mm = R_grid[:, 0] * 1e3
        z_mm = Z_grid[0, :] * 1e3

        im = plt.imshow(
            Q_laser.T,
            origin="lower",
            extent=[r_mm.min(), r_mm.max(), z_mm.min(), z_mm.max()],
            cmap="inferno",
            aspect="equal"
        )
        plt.colorbar(im, label=r"$Q_{\mathrm{laser}}$ [W/m$^3$]")
        plt.xlabel("Radius r [mm]")
        plt.ylabel("Depth z [mm]")
        plt.title("Laser + GNP Volumetric Heat Source")
        plt.tight_layout()
        plt.show()
    return Q_laser







# ==========================================
# PENNES WITH VASCULAR STASIS PERFUSION MODEL AND HIFU (NUMBA VERSION)
# ==========================================
debug = True

# 1. Geometry
R_max, R_tum = 0.05, 0.012
h_water, h_skin, h_fat, h_muscle, h_liver = 0.010, 0.008, 0.004, 0.02, 0.09
Nr, Nz = 200, 200

R_grid, Z_grid, dr, dz, tissue_map, tumor_mask, z_tum_center, Z_max, dist_sq, r_coords, z_coords = setup_geometry(
    R_max, R_tum, h_water, h_skin, h_fat, h_muscle, h_liver, Nr, Nz, debug=debug
)

# 2. Properties
# 0:Water, 1:Skin, 2:Fat, 3:Muscle, 4:Liver, 5:Tumor
rho_vals = {0: 1000, 1: 1100, 2: 916, 3: 1038, 4: 1080, 5: 1045}
c_vals   = {0: 4182, 1: 3600, 2: 2100, 3: 3500, 4: 3455, 5: 3760}
k_vals   = {0: 0.60, 1: 0.30, 2: 0.24, 3: 0.49, 4: 0.50, 5: 0.60}
w_vals   = {0: 0.0,  1: 0.001, 2: 0.0005, 3: 0.002, 4: 0.016}

rho_b, c_b = 1060.0, 3700.0
T_art = 310.15
t_final, dt = 300.0, 0.1

# Water for surface cooling
T_water = 15.0 + 273.15  # 15°C in Kelvin

Q_gen = 1e6


# --- choose heating mode ---
HEATING_MODE = "laser_gnp"



if HEATING_MODE == "vol_uniform":
    Q_default = 1e6  # W/m^3
    print(f"Heating Mode: Uniform Volume Heating ({Q_default:.1e} W/m^3)")
    Q_gen = np.zeros((Nr, Nz))
    Q_gen[tumor_mask] = Q_default

elif HEATING_MODE == "hifu_gaussian":
    # HIFU Gaussian beam centered at tumor
    alpha_vals = {
        0: 0.5,   # water
        1: 8.0,   # skin
        2: 4.0,   # fat
        3: 6.0,   # muscle
        4: 7.0,   # liver
            5: 7.0    # tumor
        }
        
    # HIFU parameters – you will tune these!
    I0 = 3.5e5        # peak intensity [W/m^2]
    w_r = 2e-3      # radial beam width [m]
    w_z = 6e-3      # axial beam length [m]
    z_focus = z_tum_center  # focus in tumor center
    
    print(f"Heating Mode: HIFU Gaussian Source Centerd at Tumor Center | I0={I0:.1e} W/m^2, w_r={w_r*1000:.1f}mm, w_z={w_z*1000:.1f}mm")

    Q_gen = build_hifu_gaussian_source(
        R_grid, Z_grid, tissue_map,
        z_focus=z_focus,
        I0=I0,
        w_r=w_r,
        w_z=w_z,
        alpha_vals=alpha_vals,
        default_alpha=5.0,
        debug=debug
    )

elif HEATING_MODE == "laser_gnp":
    # --- Laser + GNP heating (multi-tissue optical properties) ---

    # Laser parameters (tune)
    P_laser = 25.0     # [W]
    w_beam  = 0.01     # [m]
    eta_pt  = 1.0      # [-]

    # Tissue IDs: 0 Water, 1 Skin, 2 Fat, 3 Muscle, 4 Liver, 5 Tumor
    # Absorption mu_a [1/m]
    mu_a_vals = {
        0: 0.01,  # water
        1: 2.0,   # skin
        2: 1.0,   # fat
        3: 3.0,   # muscle
        4: 4.0,   # liver
        5: 35.0    # tumor 
    }

    # Reduced scattering mu_s' [1/m]
    mu_s_vals = {
        0: 0.1,    # water
        1: 80.0,   # skin
        2: 50.0,   # fat
        3: 70.0,   # muscle
        4: 60.0,   # liver
        5: 60.0    # tumor
    }

    default_mu_a = 4.0   # [1/m] fallback
    default_mu_s = 60.0  # [1/m] fallback


    print(
        "Heating Mode: LASER + GNP (multi-tissue) | "
        f"P={P_laser:.1f} W, w_beam={w_beam*1000:.1f} mm, "
    )

    # Build spatial volumetric heat source [W/m^3]
    Q_gen = build_laser_gnp_source(
        R_grid=R_grid,
        Z_grid=Z_grid,
        tissue_map=tissue_map,
        dz=dz,
        tumor_mask=tumor_mask,
        P_laser=P_laser,
        w_beam=w_beam,
        eta_pt=eta_pt,
        mu_a_vals=mu_a_vals,
        mu_s_vals=mu_s_vals,
        default_mu_a=default_mu_a,
        default_mu_s=default_mu_s,
        debug=debug
    )

        

# On Intervals for heating source
# e.g just on for 30s

on_intervals = np.array([
    [0, int(300.0 / dt)]
], dtype=np.int64)

# 3. Maps & Physics
omega_map = generate_perfusion_map(
    R_grid, Z_grid, tissue_map, tumor_mask, dist_sq, R_tum, 
    mode='variable', w_vals=w_vals, f_core=0.2, f_rim=0.9, debug=debug
)

rho_c, k_mat, blood_factor, inv_r, A_mat, dE_mat = precalculate_physics(
    R_grid, tissue_map, rho_vals, c_vals, k_vals, rho_b, c_b
)

rho_b_c_b = rho_b * c_b
check_stability(k_mat, rho_c, dr, dz, dt, omega_mat=omega_map, rho_b_c_b=rho_b_c_b)


# --- Vascular Stasis Toggle ---
USE_STASIS = True

# 4. Reset States
T, Omega, DS, steps = reset_states(
    Nr, Nz, tissue_map, T_art, T_water=T_water, t_final=t_final, dt=dt,
    calc_stasis=USE_STASIS,
    debug=True
)


# 5. Setup Indices for History
idx_z_center = np.abs(z_coords - z_tum_center).argmin()
idx_r_center = 0
idx_r_periph = np.abs(r_coords - R_tum).argmin()
liver_mask_bool = (tissue_map == 4)
water_mask_bool = (tissue_map == 0)

print(f"Running Numba Simulation ({steps} steps)...")
start_time = time.time()

# --- CALL NUMBA SOLVER ---
T, Omega, DS, omega_final, T_snapshots, h_time, h_T_c, h_T_p, h_T_liv = solve_heat_numba(
    T, Omega, DS, k_mat, rho_c, blood_factor, omega_map, 
    Q_gen, A_mat, dE_mat, T_art, T_water, dr, dz, dt, steps,
    idx_r_center, idx_z_center, idx_r_periph, liver_mask_bool, water_mask_bool,
    on_intervals,
    calc_stasis=True
)

end_time = time.time()
print(f"Simulation Complete. Time: {end_time - start_time:.2f} seconds")

# 6. Visualize Results
interfaces = [h_water, h_water+h_skin, h_water+h_skin+h_fat, h_water+h_skin+h_fat+h_muscle]

# Plot 1: Spatial Maps
plot_simulation_results(
    r_coords, z_coords, T_snapshots, Omega, R_tum, z_tum_center, t_final,
    layer_interfaces=interfaces,
    omega_map=omega_final,
    Perf=True
)

# Plot 2: Time History
plot_time_history(h_time, h_T_c, h_T_p, h_T_liv, t_final, R_tum)