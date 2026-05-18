import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.linalg import inv

# System parameters
L = 1.0  # Length [m]
EI = 10.0  # Flexural rigidity [Nm²]
rhoA = 0.5  # Mass per unit length [kg/m]
Ih = 0.1  # Hub inertia [kg·m²]
mp = 0.2  # Tip mass [kg]

# Mode shape constants (first mode approximation)
def phi(x):
    """Mode shape function"""
    return 1 - np.cos(np.pi * x / (2 * L))

def phi_xx(x):
    """Second derivative of mode shape"""
    return (np.pi/(2*L))**2 * np.cos(np.pi * x / (2 * L))

# Numerical integration for parameters
x = np.linspace(0, L, 100)
dx = x[1] - x[0]

# Calculate integrals
J = Ih + rhoA * np.sum(x**2) * dx + mp * L**2
Mc_coupling = rhoA * np.sum(x * phi(x)) * dx + mp * L * phi(L)
mt = rhoA * np.sum(phi(x)**2) * dx + mp * phi(L)**2
k = EI * np.sum(phi_xx(x)**2) * dx

# Natural frequency
omega_n = np.sqrt(k / mt)
print(f"Natural Frequency: {omega_n:.2f} rad/s")

# Mass matrix and stiffness matrix
M = np.array([[J, Mc_coupling], [Mc_coupling, mt]])
K = np.array([[0, 0], [0, k]])

# Inverse of mass matrix
M_inv = inv(M)

# State-space matrices
A_cont = np.zeros((4, 4))
A_cont[0, 2] = 1  # theta dot
A_cont[1, 3] = 1  # q dot

# Second row from dynamics
A_cont[2:4, 0:2] = -M_inv @ K
B_cont = np.zeros((4, 1))
B_cont[2:4, 0] = M_inv[:, 0]

# Simulation parameters
dt = 0.01
t_final = 10.0
t = np.arange(0, t_final, dt)

# Input torque (step input)
tau = 1.0 * np.ones_like(t)  # 1 Nm step input

# Initial conditions [theta, q, theta_dot, q_dot]
x0 = np.array([0, 0, 0, 0])

# Simulation function
def dynamics(t, x, tau_func, t_array):
    """System dynamics"""
    # Find current input torque
    tau_current = np.interp(t, t_array, tau_func)
    
    # State derivatives
    dxdt = np.zeros(4)
    dxdt[0] = x[2]  # theta dot
    dxdt[1] = x[3]  # q dot
    
    # Accelerations
    q_ddot = M_inv @ (np.array([tau_current, 0]) - K @ x[0:2])
    dxdt[2] = q_ddot[0]  # theta double dot
    dxdt[3] = q_ddot[1]  # q double dot
    
    return dxdt

# Solve ODE
sol = solve_ivp(dynamics, [0, t_final], x0, t_eval=t, args=(tau, t))

# Extract results
theta = sol.y[0, :]
q = sol.y[1, :]
theta_dot = sol.y[2, :]
q_dot = sol.y[3, :]

# Calculate tip position
tip_pos = theta * L + phi(L) * q

# Plot results
fig, axes = plt.subplots(3, 2, figsize=(12, 10))

# Time series plots
axes[0, 0].plot(t, theta)
axes[0, 0].set_xlabel('Time [s]')
axes[0, 0].set_ylabel('Hub Angle [rad]')
axes[0, 0].grid(True)
axes[0, 0].set_title('Rigid Body Motion')

axes[0, 1].plot(t, q)
axes[0, 1].set_xlabel('Time [s]')
axes[0, 1].set_ylabel('Modal Coordinate [m]')
axes[0, 1].grid(True)
axes[0, 1].set_title('Vibration Amplitude')

axes[1, 0].plot(t, theta_dot)
axes[1, 0].set_xlabel('Time [s]')
axes[1, 0].set_ylabel('Angular Velocity [rad/s]')
axes[1, 0].grid(True)
axes[1, 0].set_title('Hub Velocity')

axes[1, 1].plot(t, q_dot)
axes[1, 1].set_xlabel('Time [s]')
axes[1, 1].set_ylabel('Modal Velocity [m/s]')
axes[1, 1].grid(True)
axes[1, 1].set_title('Vibration Velocity')

axes[2, 0].plot(t, tip_pos)
axes[2, 0].set_xlabel('Time [s]')
axes[2, 0].set_ylabel('Tip Position [m]')
axes[2, 0].grid(True)
axes[2, 0].set_title('Tip Displacement')

# Phase plane
axes[2, 1].plot(q, q_dot)
axes[2, 1].set_xlabel('Modal Coordinate [m]')
axes[2, 1].set_ylabel('Modal Velocity [m/s]')
axes[2, 1].grid(True)
axes[2, 1].set_title('Vibration Phase Plane')

plt.tight_layout()
plt.show()

# Energy analysis
KE_rigid = 0.5 * J * theta_dot**2
KE_flex = 0.5 * mt * q_dot**2 + Mc_coupling * theta_dot * q_dot
PE = 0.5 * k * q**2
total_energy = KE_rigid + KE_flex + PE

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(t, KE_rigid, label='Rigid Kinetic Energy')
ax.plot(t, KE_flex, label='Flexible Kinetic Energy')
ax.plot(t, PE, label='Potential Energy')
ax.plot(t, total_energy, label='Total Energy', linewidth=2)
ax.set_xlabel('Time [s]')
ax.set_ylabel('Energy [J]')
ax.set_title('Energy Distribution')
ax.legend()
ax.grid(True)
plt.show()

# Animation function (simplified)
def animate_flexible_link(t, theta, q, L, skip=10):
    """Create animation frames"""
    from matplotlib.animation import FuncAnimation
    from IPython.display import HTML
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect('equal')
    ax.grid(True)
    ax.set_title('Flexible Link Manipulator')
    
    line, = ax.plot([], [], 'b-', linewidth=2)
    hub, = ax.plot([], [], 'ro', markersize=10)
    tip, = ax.plot([], [], 'g*', markersize=10)
    
    def update(frame):
        i = frame * skip
        # Calculate deformed shape
        x_link = np.linspace(0, L, 20)
        x_def = x_link * np.cos(theta[i]) - q[i] * phi(x_link) * np.sin(theta[i])
        y_def = x_link * np.sin(theta[i]) + q[i] * phi(x_link) * np.cos(theta[i])
        
        line.set_data(x_def, y_def)
        hub.set_data([0], [0])
        tip.set_data([x_def[-1]], [y_def[-1]])
        return line, hub, tip
    
    anim = FuncAnimation(fig, update, frames=len(t)//skip, 
                         interval=50, blit=True)
    plt.close()
    return anim
