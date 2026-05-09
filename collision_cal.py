import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# Parameters
# =========================================================

r = 67.5  # wheel radius [mm]
L = 315.0  # wheelbase [mm]
motor_h = 100.0  # motor height from ground [mm]
motor_oh = 70.0  # motor overhang from front edge of crawler [mm]

h = r + 8.0  # suspension pivot height from wheelbase center [mm]

# mower motor relative position from suspension pivot
motor_rel = np.array([L / 2 + r + motor_oh, motor_h - h])  # [mm]

xmin = -500
xmax = 700

# =========================================================
# Wheel-center path
# y = max(r, x + sqrt(2)*r)
# =========================================================

x_path = np.linspace(xmin, xmax, 5000)

y_flat = np.full_like(x_path, r)
y_slope = x_path + np.sqrt(2) * r

y_path = np.maximum(y_flat, y_slope)

path = np.column_stack([x_path, y_path])

# =========================================================
# Find rear wheel center
# =========================================================


def find_rear_point(path, front_index, L):

    Pf = path[front_index]

    previous_path = path[: front_index + 1]

    d = np.linalg.norm(previous_path - Pf, axis=1)

    f = d - L

    candidates = np.where(f[:-1] * f[1:] <= 0)[0]

    if len(candidates) == 0:
        return None

    i = candidates[-1]

    p1 = previous_path[i]
    p2 = previous_path[i + 1]

    f1 = f[i]
    f2 = f[i + 1]

    if abs(f2 - f1) < 1e-12:
        return p1

    t = -f1 / (f2 - f1)

    Pr = p1 + t * (p2 - p1)

    return Pr


# =========================================================
# Main calculation
# =========================================================

front_points = []
rear_points = []
center_points = []
suspension_points = []
theta_list = []

for i in range(len(path)):
    Pf = path[i]

    Pr = find_rear_point(path, i, L)

    if Pr is None:
        continue

    # crawler pitch angle
    theta = np.arctan2(Pf[1] - Pr[1], Pf[0] - Pr[0])

    # wheelbase center
    Pc = (Pf + Pr) / 2.0

    # rotation matrix
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])

    # suspension pivot
    p_rel = np.array([0.0, h])

    Ps = Pc + R @ p_rel

    front_points.append(Pf)
    rear_points.append(Pr)
    center_points.append(Pc)
    suspension_points.append(Ps)
    theta_list.append(theta)

# convert to numpy arrays
front_points = np.array(front_points)
rear_points = np.array(rear_points)
center_points = np.array(center_points)
suspension_points = np.array(suspension_points)
theta_list = np.array(theta_list)

# =========================================================
# Motor trajectories for representative suspension angles
# =========================================================

motor_trajectories = {}

for phi_deg in [-7.5, 0.0, 7.5]:
    motor_points = []

    phi = np.deg2rad(phi_deg)

    for Ps, theta in zip(suspension_points, theta_list):
        R_sus = np.array(
            [
                [np.cos(theta + phi), -np.sin(theta + phi)],
                [np.sin(theta + phi), np.cos(theta + phi)],
            ]
        )

        Pm = Ps + R_sus @ motor_rel

        motor_points.append(Pm)

    motor_trajectories[phi_deg] = np.array(motor_points)

# =========================================================
# Ground
# =========================================================

xg1 = np.linspace(xmin, 0, 300)
yg1 = np.zeros_like(xg1)

xg2 = np.linspace(0, xmax, 300)
yg2 = xg2

# =========================================================
# Plot
# =========================================================

plt.figure(figsize=(12, 6))

# ground
plt.plot(xg1, yg1, "k", linewidth=2, label="ground y=0")
plt.plot(xg2, yg2, "k", linewidth=2, label="ground y=x")

# wheel-center path
plt.plot(x_path, y_path, "--", linewidth=2, label="wheel-center path")

# wheel centers
plt.plot(front_points[:, 0], front_points[:, 1], label="front wheel center")

plt.plot(rear_points[:, 0], rear_points[:, 1], label="rear wheel center")

# wheelbase center
plt.plot(
    center_points[:, 0], center_points[:, 1], linewidth=2, label="wheelbase center"
)

# suspension pivot
plt.plot(
    suspension_points[:, 0],
    suspension_points[:, 1],
    linewidth=2,
    label="suspension pivot",
)

# motor trajectories
for phi_deg, motor_points in motor_trajectories.items():
    plt.plot(
        motor_points[:, 0],
        motor_points[:, 1],
        linewidth=2,
        label=f"motor trajectory phi={phi_deg} deg",
    )

plt.axis("equal")

plt.grid(True)

plt.xlabel("x [mm]")
plt.ylabel("y [mm]")

plt.legend()

plt.show()
