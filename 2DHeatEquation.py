import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # cần cho plot3d
import math
import matplotlib.cm as cm

# Aluminum
# name = "Aluminium"
# conductivity = 204.3  # thermal conductivity (J/m.C.sec)
# specific_heat = 910  # specific heat (J/kg.C)
# density = 2700.0  # density (kg/m^3)

# Copper
# name = "Copper"
# conductivity = 401  # thermal conductivity (W/m.K)
# specific_heat = 390  # specific heat (J/kg.K)
# density = 8940  # density (kg/m^3)

# Silver
name = "Silver"  # Material name
conductivity = 629  # thermal conductivity (W/m.K)
specific_heat = 233  # specific heat (J/kg.K)
density = 10490  # density (kg/m^3)

# Custom material
# name = 'Custom Material'
# conductivity = ...
# specific_heat = ...
# density = ...

Lx = 1.0  # plate width (m)
Ly = 1.0  # plate length (m)
Nx = 40  # nodes in x direction
Ny = 40  # nodes in y direction

T_initial = 200.0  # Initial temperature in all nodes (the whole plate)
T_east = 0.0  # temperature on the upper side (at y=0 "Dirichlet Condition")
T_west = 0.0  # temperature on the lower side (at y=Ly "Dirichlet Condition")
T_north = 0.0  # temperature on the left side (at x=0 "Dirichlet Condition")
T_south = 200.0  # temperature on the right side (at x=Lx "Dirichlet Condition")

t_end = 100.0  # final time for visual simulation (sec)
dt = 0.6  # time step (sec)

tolerance = 0.5  # tolerance for numerical simulation (0.5 deg Celsius)
tolerance_ss = 0.001  # tolerance for steady state section (0.001 deg Celsius)

k = 0  # iteration counter
err_SS_max = [1]  # initial error
err_SS_min = [1]

dx = Lx / Nx  # delta x
dy = Ly / Ny  # delta y
n_time = round(t_end / dt)  # number of iterations for time

alpha = conductivity / (specific_heat * density)  # alpha (1/sec)

T_max = max([T_east, T_west, T_north, T_south, T_initial])  # max T for plotting
T_min = min([T_east, T_west, T_north, T_south, T_initial])  # min T for plotting

print("Which method do you want to use?")
print("1: Euler")
print("2: 2nd order Runge-Kutte")
choice = input("Enter 1 or 2: ")
if choice == "2":
    Solution_type = "2nd order Runge-Kutte"
else:
    Solution_type = "Euler"

# Stability condition check
stability_limit = 1 / (2 * alpha * ((1 / dx**2) + (1 / dy**2)))
if dt > stability_limit:
    print(
        f"Error, the stability condition is not met. Please choose dt smaller than {stability_limit}"
    )
    exit()

print("Your computer is now solving the problem, Please wait.....")

max_iterations = 75000
T = np.zeros((Nx + 2, Ny + 2, max_iterations))

T[:, 0, :] = T_south  # south boundary (y=0)
T[:, Ny + 1, :] = T_north  # north boundary (y=Ly)
T[:, Ny + 2 - 1, :] = T_north  # redundant for plotting, same as above
T[Nx + 1, :, :] = T_east  # east boundary (x=Lx)
T[Nx + 2 - 1, :, :] = T_east  # redundant for plotting, same as above
T[0, :, :] = T_west  # west boundary (x=0)
T[:, :, 0] = T_initial  # initial temperature at t=0

# ------- Initial Conditions for steady state section -------
Tss = np.zeros((Nx + 2, Ny + 2))
Tss2 = np.zeros((Nx + 2, Ny + 2))

Tss[:, 0] = T_south
Tss2[:, 0] = T_south

Tss[:, Ny + 1] = T_north
Tss2[:, Ny + 1] = T_north

Tss[:, Ny + 2 - 1] = T_north  # redundant
Tss2[:, Ny + 2 - 1] = T_north  # redundant

Tss[Nx + 1, :] = T_east
Tss2[Nx + 1, :] = T_east

Tss[Nx + 2 - 1, :] = T_east  # redundant
Tss2[Nx + 2 - 1, :] = T_east  # redundant

Tss[0, :] = T_west
Tss2[0, :] = T_west

# ---------  Steady-State section -----

while err_SS_max[k] >= tolerance_ss or err_SS_min[k] >= tolerance_ss:
    for i in range(1, Nx + 1):
        for j in range(1, Ny + 1):
            Tss2[i, j] = 0.25 * (
                Tss[i + 1, j] + Tss[i, j + 1] + Tss[i - 1, j] + Tss[i, j - 1]
            )

    k += 1
    err_SS_max.append(abs(np.max(Tss2 - Tss)))
    err_SS_min.append(abs(np.min(Tss2 - Tss)))
    Tss = Tss2.copy()

# -----  Finite difference section -----

k = 0

if Solution_type == "2nd order Runge-Kutte":
    err_R_k_max = [100]
    err_R_k_min = [100]

    while err_R_k_max[k] >= tolerance or err_R_k_min[k] >= tolerance:
        for i in range(1, Nx + 1):
            for j in range(1, Ny + 1):
                k1 = alpha * (
                    (T[i - 1, j, k] - 2 * T[i, j, k] + T[i + 1, j, k]) / dx**2
                    + (T[i, j - 1, k] - 2 * T[i, j, k] + T[i, j + 1, k]) / dy**2
                )
                Tk = T[:, :, k] + k1 * dt
                k2 = alpha * (
                    (Tk[i - 1, j] - 2 * Tk[i, j] + Tk[i + 1, j]) / dx**2
                    + (Tk[i, j - 1] - 2 * Tk[i, j] + Tk[i, j + 1]) / dy**2
                )
                T[i, j, k + 1] = T[i, j, k] + (dt / 2) * (k1 + k2)

        k += 1
        err_R_k_max.append(abs(np.max(T[:, :, k] - Tss)))
        err_R_k_min.append(abs(np.min(T[:, :, k] - Tss)))

        # Convergence test
        if k > 0:
            if (
                round(err_R_k_max[k], 5) == round(err_R_k_max[k - 1], 5)
            ) and err_R_k_max[k] != 0:
                print(
                    "The solution is not converging, Please choose a larger tolerance"
                )
                exit()
            if (
                round(err_R_k_min[k], 5) == round(err_R_k_min[k - 1], 5)
            ) and err_R_k_min[k] != 0:
                print(
                    "The solution is not converging, Please choose a larger tolerance"
                )
                exit()

elif Solution_type == "Euler":
    err_E_max = [100]
    err_E_min = [100]

    while err_E_max[k] >= tolerance or err_E_min[k] >= tolerance:
        for i in range(1, Nx + 1):
            for j in range(1, Ny + 1):
                T[i, j, k + 1] = T[i, j, k] + dt * alpha * (
                    (T[i - 1, j, k] - 2 * T[i, j, k] + T[i + 1, j, k]) / dx**2
                    + (T[i, j - 1, k] - 2 * T[i, j, k] + T[i, j + 1, k]) / dy**2
                )

        k += 1
        err_E_max.append(abs(np.max(T[:, :, k] - Tss)))
        err_E_min.append(abs(np.min(T[:, :, k] - Tss)))

        # Convergence test
        if k > 0:
            if (round(err_E_max[k], 5) == round(err_E_max[k - 1], 5)) and err_E_max[
                k
            ] != 0:
                print(
                    "The solution is not converging, Please choose a larger tolerance"
                )
                exit()
            if (round(err_E_min[k], 5) == round(err_E_min[k - 1], 5)) and err_E_min[
                k
            ] != 0:
                print(
                    "The solution is not converging, Please choose a larger tolerance"
                )
                exit()

else:
    print(
        "Error, Please re-run the code and choose Euler or 2nd order Runge-Kutte to continue the solution"
    )
    exit()

# Delete unused zero layers
T = T[:, :, : k + 1]

SStime = k * dt

# ----------------------------
# Printed results section
# ----------------------------

print(
    f"This is the solution of the heat equation through out a plate of dimensions {Lx} X {Ly} of material {name}"
)
print('The solution is based on "Dirichlet Boundary Conditions" with initial values')
print(
    f"T(x,0,t)={T_south} , T(x,{Ly},t)={T_north} , T(0,y,t)={T_west} , T({Lx},y,t)={T_east} , T(x,y,0)={T_initial}"
)
print(
    f"The plate takes {round(SStime)} seconds to reach steady-state temperature with tolerance {tolerance:.2f}"
)
print(
    f"Now, Simulation is running with final time {t_end:.2f} seconds and step {dt:.2f} second"
)

x = np.linspace(0, Lx, Nx + 2)
y = np.linspace(0, Ly, Ny + 2)
X, Y = np.meshgrid(x, y, indexing="ij")

fig = plt.figure(figsize=(12, 10))
fig.suptitle(f"2D Heat Equation Simulation for {name} ", fontsize=16, fontweight="bold")
plt.subplots_adjust(hspace=0.5)


ax3 = fig.add_subplot(2, 2, 3, projection="3d")
ax3.set_title(f"Temperature at steady state time : {round(SStime)} seconds")
surf = ax3.plot_surface(X, Y, Tss, cmap=cm.viridis)
ax3.scatter(Lx / 4, Ly / 4, T_max, color="r", marker="o")
ax3.scatter(Lx / 2, Ly / 2, T_max, color="g", marker="o")
ax3.scatter(3 * Lx / 4, 3 * Ly / 4, T_max, color="b", marker="o")
ax3.scatter(Lx / 4, Ly / 4, T_min, color="r", marker="o")
ax3.scatter(Lx / 2, Ly / 2, T_min, color="g", marker="o")
ax3.scatter(3 * Lx / 4, 3 * Ly / 4, T_min, color="b", marker="o")
ax3.set_xlim([0, Lx + (Lx / (Nx + 1))])
ax3.set_ylim([0, Ly + (Ly / (Ny + 1))])
ax3.set_zlim([T_min, T_max])
ax3.set_xlabel("Width")
ax3.set_ylabel("Length")
ax3.set_zlabel("Temperature")
ax3.view_init(elev=-90, azim=90)
surf3 = ax3.plot_surface(X, Y, T[:, :, 0], cmap=cm.viridis, vmin=T_min, vmax=T_max)
cbar3 = fig.colorbar(surf3, ax=ax3, shrink=0.5, pad=0.1)
ax3.zaxis.set_ticks([])
ax3.set_zticklabels([])
ax3.set_zlabel("")
ax3.grid(False)

ax4 = fig.add_subplot(2, 2, 4)
ax4.set_title(f"Temperature at steady state time : {round(SStime)} seconds")
k = SStime / dt
points = [
    (int(np.floor(Nx / 4)), int(np.floor(Ny / 4)), "r", "Red Point"),
    (int(np.floor(Nx / 2)), int(np.floor(Ny / 2)), "g", "Green Point"),
    (int(np.floor(3 * Nx / 4)), int(np.floor(3 * Ny / 4)), "b", "Blue Point"),
]
for idx_x, idx_y, color, label in points:
    temp_val = Tss[idx_x, idx_y]
    ax4.scatter(k, temp_val, color=color, marker="o", label=label)
    ax4.text(k, temp_val, f"T = {temp_val:.2f}", horizontalalignment="left")
ax4.set_xlabel("Time Iterations")
ax4.set_ylabel("Temperature")
ax4.set_ylim([T_min, T_max])
ax4.legend(loc="lower right")
ax4.autoscale(enable=True, axis="x", tight=True)

ax1 = fig.add_subplot(2, 2, 1, projection="3d")
# Create an initial surface for color bar
surf1 = ax1.plot_surface(X, Y, T[:, :, 0], cmap=cm.viridis, vmin=T_min, vmax=T_max)
cbar1 = fig.colorbar(surf1, ax=ax1, shrink=0.5, pad=0.1)
ax1.set_xlabel("Width")
ax1.set_ylabel("Length")
ax1.set_zlabel("Temperature")
ax1.set_xlim([0, Lx + (Lx / (Nx + 1))])
ax1.set_ylim([0, Ly + (Ly / (Ny + 1))])
ax1.set_zlim([T_min, T_max])
ax1.view_init(elev=-90, azim=90)
ax1.zaxis.set_ticks([])  # ẩn ticks
ax1.set_zticklabels([])  # ẩn tick labels
ax1.set_zlabel("")  # ẩn tên trục
ax1.grid(False)  # tắt lưới nếu cần

ax2 = fig.add_subplot(2, 2, 2)
ax2.set_xlabel("Time Iterations")
ax2.set_ylabel("Temperature")
# ax2.set_ylim([T_min, T_max])
ax2.legend(["Red Point", "Green Point", "Blue Point"], loc="upper right")

plt.ion()

temp_red = []
temp_green = []
temp_blue = []
time_points = []

for j in range(n_time):
    ax1.clear()
    ax2.clear()

    ax1.set_title(f"Temperature at time : {round(j * dt)} seconds")
    ax1.plot_surface(X, Y, T[:, :, j], cmap=cm.viridis)
    ax1.scatter(Lx / 4, Ly / 4, T_max, color="r", marker="o")
    ax1.scatter(Lx / 2, Ly / 2, T_max, color="g", marker="o")
    ax1.scatter(3 * Lx / 4, 3 * Ly / 4, T_max, color="b", marker="o")
    ax1.scatter(Lx / 4, Ly / 4, T_min, color="r", marker="o")
    ax1.scatter(Lx / 2, Ly / 2, T_min, color="g", marker="o")
    ax1.scatter(3 * Lx / 4, 3 * Ly / 4, T_min, color="b", marker="o")
    ax1.set_xlim([0, Lx + (Lx / (Nx + 1))])
    ax1.set_ylim([0, Ly + (Ly / (Ny + 1))])
    ax1.set_zlim([T_min, T_max])
    ax1.set_xlabel("Width")
    ax1.set_ylabel("Length")
    ax1.set_zlabel("Temperature")
    ax1.view_init(elev=-90, azim=90)
    ax1.zaxis.set_ticks([])
    ax1.set_zticklabels([])
    ax1.set_zlabel("")
    ax1.grid(False)

    ax2.set_title(f"Temperature at time : {round((j + 1) * dt)} seconds")

    idx_r = (int(np.floor((Nx + 2) / 4)), int(np.floor((Ny + 2) / 4)))
    idx_g = (int(np.ceil((Nx + 2) / 2)), int(np.ceil((Ny + 2) / 2)))
    idx_b = (int(np.ceil(3 * (Nx + 2) / 4)), int(np.ceil(3 * (Ny + 2) / 4)))

    temp_red.append(T[idx_r[0], idx_r[1], j])
    temp_green.append(T[idx_g[0], idx_g[1], j])
    temp_blue.append(T[idx_b[0], idx_b[1], j])
    ax2.plot(range(len(temp_red)), temp_red, "r-", label="Red Point")
    ax2.plot(range(len(temp_green)), temp_green, "g-", label="Green Point")
    ax2.plot(range(len(temp_blue)), temp_blue, "b-", label="Blue Point")
    ax2.set_xlabel("Time Iterations")
    ax2.set_ylabel("Temperature")
    # ax2.set_ylim([T_min, T_max])
    ax2.legend(loc="upper left")
    ax2.autoscale(enable=True, axis="y", tight=True)
    ax2.autoscale(enable=True, axis="x", tight=True)
    fig.canvas.draw_idle()
    fig.canvas.flush_events()
    plt.pause(0.1)

plt.ioff()
plt.show()
