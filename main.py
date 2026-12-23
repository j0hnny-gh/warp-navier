import warp as wp
import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image
from matplotlib.colors import Normalize

wp.config.kernel_cache_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), ".warp_cache")
wp.config.launch_array_access_mode = wp.config.LaunchArrayAccessMode.CHECKED

# Grid resolution
N_GRID = 512

# Box size
LEN = 2 * np.pi

# Delta t for timestepping (by how much time does a simulation advance per iteration)
DT = 0.0005

# Reynolds number (global simulation parameter)
RE = 1000.0

# Derived grid constants (captured by Warp kernels)
H = LEN / N_GRID  # grid size

# Precompute 1/(kx^2 + ky^2) in NumPy for the spectral Poisson solver
k = np.fft.fftfreq(N_GRID, d=1.0 / N_GRID)
kx, ky = np.meshgrid(k, k)
k2 = kx**2 + ky**2
inv_k_sq_np = np.zeros_like(k2)
nonzero = k2 != 0
inv_k_sq_np[nonzero] = 1.0 / k2[nonzero]
inv_k_sq_np = inv_k_sq_np.astype(np.float32)
inv_k_sq = wp.array(inv_k_sq_np, dtype=float)

def init(omega_init_np):
    omega_0 = wp.array(omega_init_np, dtype=float)
    omega_1 = wp.zeros_like(omega_0)
    omega_hat = np.fft.fft2(omega_init_np)
    psi_init_np = np.fft.ifft2(omega_hat * inv_k_sq_np).real.astype(np.float32)
    psi = wp.array(psi_init_np, dtype=float)
    
    for name, arr in [("omega_0", omega_0), ("omega_1", omega_1), ("psi", psi)]:
        assert arr is not None, f"{name} is still None - fill in the allocation"
        assert isinstance(arr, wp.array), f"{name} should be a wp.array, got {type(arr)}"
        assert arr.shape == (N_GRID, N_GRID), f"{name}.shape = {arr.shape}, expected ({N_GRID}, {N_GRID})"
        assert arr.dtype == wp.float32, f"{name}.dtype = {arr.dtype}, expected float"

    print("All arrays allocated correctly")
    return omega_0, omega_1, psi

@wp.func
def cyclic_index(idx: int, n: int) -> int:
    """Map any index to [0, n-1] for periodic boundary conditions."""
    ret_idx = idx % n
    if ret_idx < 0:
        ret_idx += n
    return ret_idx

@wp.kernel
def diffusion_kernel(
    omega: wp.array2d[float],
    laplacian: wp.array2d[float],
):
    i, j = wp.tid() # type: ignore
    i_r = cyclic_index(i + 1, N_GRID)
    i_l = cyclic_index(i - 1, N_GRID)
    j_u = cyclic_index(j + 1, N_GRID)
    j_d = cyclic_index(j - 1, N_GRID)
    
    # Apply the 5-point stencil for the Laplacian operator
    laplacian[i, j] = (omega[i_r, j] + omega[i_l, j] + omega[i, j_u] + omega[i, j_d] - 4.0 * omega[i, j]) / (H * H)

@wp.kernel
def advection_kernel(
    omega: wp.array2d[float],
    psi: wp.array2d[float],
    advection_out: wp.array2d[float],
):
    i, j = wp.tid() # type: ignore
    i_l = cyclic_index(i - 1, N_GRID)
    i_r = cyclic_index(i + 1, N_GRID)
    j_d = cyclic_index(j - 1, N_GRID)
    j_u = cyclic_index(j + 1, N_GRID)

    # left neighbor: [i_left, j], right neighbor: [i_right, j], top neighbor: [i, j_top], bottom neighbor: [i, j_down]
    advection_out[i, j] = (
        (omega[i_r, j] - omega[i_l, j]) / (2.0 * H) * (psi[i, j_u] - psi[i, j_d]) / (2.0 * H)
        - (omega[i, j_u] - omega[i, j_d]) / (2.0 * H) * (psi[i_r, j] - psi[i_l, j]) / (2.0 * H)
    )

@wp.kernel
def viscous_advection_kernel(
    omega_0: wp.array2d[float],
    psi: wp.array2d[float],
    omega_1: wp.array2d[float],
):
    i, j = wp.tid() # type: ignore
    i_left = cyclic_index(i - 1, N_GRID)
    i_right = cyclic_index(i + 1, N_GRID)
    j_top = cyclic_index(j + 1, N_GRID)
    j_down = cyclic_index(j - 1, N_GRID)

    # Diffusion
    diff = (omega_0[i_left, j] + omega_0[i_right, j] +
            omega_0[i, j_top] + omega_0[i, j_down] -
            4.0 * omega_0[i, j]) / (H * H)

    # Advection
    adv = (
        (omega_0[i_right, j] - omega_0[i_left, j]) / (2.0 * H) * (psi[i, j_top] - psi[i, j_down]) / (2.0 * H)
        - (omega_0[i, j_top] - omega_0[i, j_down]) / (2.0 * H) * (psi[i_right, j] - psi[i_left, j]) / (2.0 * H)
    )

    # Forward Euler: omega^(n+1) = omega^n + dt * R(omega^n)
    omega_1[i, j] = omega_0[i, j] + DT * (diff / RE - adv)

@wp.kernel
def copy_float_to_complex(
    omega: wp.array2d[float], omega_complex: wp.array2d[wp.vec2f]
):
    i, j = wp.tid() # type: ignore
    omega_complex[i, j] = wp.vec2f(omega[i, j], 0.0)

@wp.kernel
def transpose(x: wp.array2d[wp.vec2f], y: wp.array2d[wp.vec2f]):
    i, j = wp.tid() # type: ignore
    y[i, j] = x[j, i]

@wp.kernel(module="dft_kernels")
def fft_tiled(x: wp.array2d[wp.vec2f], y: wp.array2d[wp.vec2f]):
    i = wp.tid()
    a = wp.tile_load(x, shape=(1, N_GRID), offset=(i, 0)) # load one row of ``x`` per block
    wp.tile_fft(a) # FFT in-place
    wp.tile_store(y, a, offset=(i, 0)) # store result in one row of ``y``


@wp.kernel(module="dft_kernels")
def ifft_tiled(x: wp.array2d[wp.vec2f], y: wp.array2d[wp.vec2f]):
    i = wp.tid()
    a = wp.tile_load(x, shape=(1, N_GRID), offset=(i, 0))
    wp.tile_ifft(a)
    wp.tile_store(y, a, offset=(i, 0))

@wp.kernel
def extract_real_and_scale(
    scale: float,
    complex_array: wp.array2d[wp.vec2f],
    real_array: wp.array2d[float],
):
    i, j = wp.tid() # type: ignore
    real_array[i, j] = complex_array[i, j].x / scale

@wp.kernel
def multiply_k2_inverse(
    inv_k_sq: wp.array2d[float],
    omega_hat: wp.array2d[wp.vec2f],
    psi_hat: wp.array2d[wp.vec2f],
):
    i, j = wp.tid() # type: ignore
    psi_hat[i, j] = omega_hat[i, j] * inv_k_sq[i, j]

def advance_vorticity_by_dt(omega_0, omega_1, psi):
    # Allocate temporary buffers for FFT operations (outside advance_vorticity_by_dt())
    omega_complex = wp.zeros((N_GRID, N_GRID), dtype=wp.vec2f)
    fft_temp_1 = wp.zeros((N_GRID, N_GRID), dtype=wp.vec2f)
    fft_temp_2 = wp.zeros((N_GRID, N_GRID), dtype=wp.vec2f)
    fft_temp_3 = wp.zeros((N_GRID, N_GRID), dtype=wp.vec2f)


    # === Building Block 1: Solve equation 1 to update vorticity ===
    # Compute finite difference approximations of Eq. 1, advance omega by one timestep
    wp.launch(
        viscous_advection_kernel,
        dim=(N_GRID, N_GRID),
        inputs=[omega_0, psi, omega_1],
    )
    wp.copy(omega_0, omega_1)
    
    # === Building Block 2: Solve equation 2 using FFT ===
    # 2-D FFT to obtain vorticity in Fourier space
    wp.launch(
        copy_float_to_complex,
        dim=(N_GRID, N_GRID),
        inputs=[omega_1, omega_complex],
    )
    wp.launch_tiled(
        fft_tiled,
        dim=[N_GRID, 1],
        inputs=[omega_complex, fft_temp_1],
        block_dim=N_GRID // 2,
    )
    wp.launch(
        transpose, dim=[N_GRID, N_GRID], inputs=[fft_temp_1, fft_temp_2],
    )
    wp.launch_tiled(
        fft_tiled,
        dim=[N_GRID, 1],
        inputs=[fft_temp_2, fft_temp_3],
        block_dim=N_GRID // 2,
    )

    # Solve the Poisson equation in Fourier space
    wp.launch(
        multiply_k2_inverse,
        dim=(N_GRID, N_GRID),
        inputs=[inv_k_sq, fft_temp_3, fft_temp_1],
    )

    # 2-D inverse FFT to obtain stream function in physical space
    wp.launch_tiled(
        ifft_tiled,
        dim=[N_GRID, 1],
        inputs=[fft_temp_1, fft_temp_2],
        block_dim=N_GRID // 2,
    )
    wp.launch(
        transpose, dim=[N_GRID, N_GRID], inputs=[fft_temp_2, fft_temp_3]
    )
    wp.launch_tiled(
        ifft_tiled,
        dim=[N_GRID, 1],
        inputs=[fft_temp_3, fft_temp_1],
        block_dim=N_GRID // 2,
    )
    # Extract real part and scale by 1/N^2
    wp.launch(
        extract_real_and_scale,
        dim=(N_GRID, N_GRID),
        inputs=[float(N_GRID * N_GRID), fft_temp_1, psi],
    )


def initialize_decaying_turbulence(n_grid: int, seed: int = 42) -> np.ndarray:
    import math

    # Energy spectrum parameters (San & Staples 2012)
    k_p = 12.0  # Peak wavenumber
    s = 3  # Shape parameter

    # Compute wavenumber magnitudes
    k = np.fft.fftfreq(n_grid, d=1.0 / n_grid)
    kx, ky = np.meshgrid(k, k)
    k_mag = np.sqrt(kx**2 + ky**2)

    # Compute energy spectrum E(k) following San & Staples 2012
    s_float = float(s)
    a_s = (2.0 * s_float + 1.0) ** (s_float + 1.0) / (2.0**s_float * math.factorial(s))

    # Avoid division by zero at k=0
    with np.errstate(divide="ignore", invalid="ignore"):
        k_ratio = k_mag / k_p
        energy_k = (
            (a_s / (2.0 * k_p))
            * k_ratio ** (2.0 * s_float + 1.0)
            * np.exp(-(s_float + 0.5) * k_ratio**2)
        )
        energy_k = np.nan_to_num(energy_k, nan=0.0, posinf=0.0, neginf=0.0)

    # Compute amplitude from energy spectrum
    with np.errstate(divide="ignore", invalid="ignore"):
        amplitude = np.sqrt(k_mag / np.pi * energy_k)
        amplitude = np.nan_to_num(amplitude, nan=0.0, posinf=0.0, neginf=0.0)

    # Generate random phases with symmetry constraints for real-valued physical field
    rng = np.random.default_rng(seed)
    n_half = n_grid // 2 + 1
    zeta = 2.0 * np.pi * rng.random((n_half, n_half))
    eta = 2.0 * np.pi * rng.random((n_half, n_half))

    # Build full phase array with proper symmetry
    phase = np.zeros((n_grid, n_grid), dtype=np.float64)
    for i in range(n_grid):
        for j in range(n_grid):
            i_idx = i if i < n_half else n_grid - i
            j_idx = j if j < n_half else n_grid - j

            # Clamp indices to valid range
            i_idx = min(i_idx, n_half - 1)
            j_idx = min(j_idx, n_half - 1)

            if i < n_half and j < n_half:
                phase[i, j] = zeta[i_idx, j_idx] + eta[i_idx, j_idx]
            elif i >= n_half and j < n_half:
                phase[i, j] = -zeta[i_idx, j_idx] + eta[i_idx, j_idx]
            elif i >= n_half and j >= n_half:
                phase[i, j] = -zeta[i_idx, j_idx] - eta[i_idx, j_idx]
            else:
                phase[i, j] = zeta[i_idx, j_idx] - eta[i_idx, j_idx]

    # Construct omega_hat in Fourier space
    omega_hat = amplitude * (np.cos(phase) + 1j * np.sin(phase))

    # Transform to physical space (scale by N² since numpy's ifft2 normalizes by 1/N²)
    omega = (n_grid * n_grid * np.fft.ifft2(omega_hat)).real.astype(np.float32)

    return omega


def main():
    if wp.get_cuda_device_count() > 0:
        print("GPU detected successfully")
        print("Current Device: ", wp.get_device())
        print("Kernel cache directory: ", wp.config.kernel_cache_dir)
    else:
        raise RuntimeError("No CUDA-capable GPU detected. This notebook assumes at least one NVIDIA GPU.")

    omega_init_np = initialize_decaying_turbulence(n_grid=N_GRID, seed=42)
    omega_0, omega_1, psi = init(omega_init_np)

    NUM_FRAMES = 50
    STEPS_PER_FRAME = 20
    GIF_SIZE = 256

    # Colormap setup
    cmap = plt.cm.twilight
    norm = Normalize(vmin=-15, vmax=15)

    frames_baseline = []
    print(f"Running {NUM_FRAMES} frames ({STEPS_PER_FRAME} steps between consecutive frames)...")

    for frame in range(NUM_FRAMES):
        for _ in range(STEPS_PER_FRAME):
            advance_vorticity_by_dt(omega_0, omega_1, psi)

        # Capture frame (resize immediately to keep memory bounded)
        vorticity = omega_1.numpy().T  # Transpose for correct orientation
        colored = cmap(norm(vorticity))
        rgb = (colored[:, :, :3] * 255).astype(np.uint8)
        pil_frame = Image.fromarray(rgb).resize((GIF_SIZE, GIF_SIZE), Image.LANCZOS)
        frames_baseline.append(pil_frame)
        # pil_frame.save(f"./images/turbulence_{N_GRID}x{N_GRID}_Re{int(RE)}_{frame}.png")

        if (frame + 1) % 5 == 0:
            print(f"  Frame {frame + 1}/{NUM_FRAMES}")

    total_steps = NUM_FRAMES * STEPS_PER_FRAME

    os.makedirs("./images/", exist_ok=True)
    output_file_baseline = f"./images/turbulence_{N_GRID}x{N_GRID}_Re{int(RE)}.gif"
    frames_baseline[0].save(
        output_file_baseline,
        save_all=True,
        append_images=frames_baseline[1:],
        duration=50,
        loop=0,
    )
    
    print(f"Saved: {output_file_baseline}")

if __name__ == "__main__":
    main()
