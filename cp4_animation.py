"""
author: Alex Martinez
author: Chris Kowalski
purpose: Challenge 4 - Inverted Pendulum implementation and animation using matplotlib
"""
import matplotlib.animation as animation
import matplotlib.pyplot as plt
from matplotlib import patches
import numpy as np
import math
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_are

CART_WIDTH = 0.4
CART_HEIGHT = 0.2
WHEEL_RADIUS = 0.04
PEND_LENGTH = 0.4
PEND_BOB_RADIUS = 0.05
CART_MASS = 1.0
PEND_MASS = 0.5
COEF_FRICTION = 0.01
M = 1 # mass in kg
m = 0.5 # mass in kg
L = 0.4 # length to pendulum center of mass in meters
g = 9.81 # gravity
b = 0.01 # cart friction in Ns/m

def cart_pendulum(t, y, controller=None):
    """
    Computes the derivatives of the state variables for the inverted pendulum on a cart system.
    """
    x, x_dot, theta, theta_dot = y
    F = 0.0 if controller is None else controller(t, y)

    sint = np.sin(theta)
    cost = np.cos(theta)

    # Compute the second derivatives using the equations of motion
    numerator = F - b * x_dot + m * L * (theta_dot**2) * sint - m * g * sint * cost
    denom = M + m * (sint**2)

    x_double_dot = numerator / denom
    theta_double_dot = (g* sint - x_double_dot * cost) / L

    return [x_dot, x_double_dot, theta_dot, theta_double_dot]

def question_1_b():
    """
    Produce the two graphs needed for the second deliverable for question 1. 
    """
    y0 = [0, 0, math.radians(5), 0]
    span = (0, 5)
    eval = np.linspace(span[0], span[1], 500)
    # Calculate the solution using solve_ivp with the cart_pendulum function
    solved = solve_ivp(cart_pendulum, span, y0, t_eval=eval, method='RK45')

    # Plotting the results
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax1.plot(solved.t, solved.y[0], label='Cart Position x (m)')
    ax1.set_ylabel('Position (m)'); ax1.legend(); ax1.grid(True)
    ax2.plot(solved.t, solved.y[2], color='orange', label='Pendulum Angle θ (rad)')
    ax2.set_ylabel('Angle (rad)'); ax2.set_xlabel('Time (s)'); ax2.legend(); ax2.grid(True)
    plt.tight_layout()
    plt.show()

def lin_state_space():
    """
    Returns the linearized state-space representation of the inverted pendulum on a cart system.
    The state-space representation is given by the matrices A and B, where:
    dx/dt = A*x + B*u
    """
    A = np.array([[0, 1, 0, 0],
                  [0, -b/M, -m*g/M, 0],
                  [0, 0, 0, 1],
                  [0, b/(M*L), (M+m)*g/(M*L), 0]])
    B = np.array([[0], [1/M], [0], [-1/ (M*L)]])
    return A, B

def lqr_design(Q=None, R=None):
    """
    Designs an LQR controller for the inverted pendulum on a cart system.
    If Q and R are not provided, default values are used.
    """
    A, B = lin_state_space()
    if Q is None:
        Q = np.diag([1.0, 1.0, 100.0, 10.0])
    if R is None:
        R = np.array([[0.1]])
    # Do calculations to find the optimal gain matrix K using the continuous-time algebraic Riccati equation
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P
    return K

def lqr_controller(t, y):
    """
    Further defines the first LQR controller for the inverted pendulum on a cart system.
    """
    k = lqr_design()
    return -(k @ np.asarray(y)).item()

def question_2(intial_angle):
    """
    Implements the LQR controller for the inverted pendulum on a cart system and simulates its behavior.
    Plots the cart position and pendulum angle over time.
    """
    # Set initial conditions for the simulation
    y0 = [0, 0, math.radians(intial_angle), 0]
    teval = np.linspace(0, 5.0, 500)
    # Solve the system using solve_ivp with the cart_pendulum function and the LQR controller
    sols = solve_ivp(cart_pendulum, (0, 5.0), y0, t_eval=teval, method='RK45', args=(lqr_controller,))

    # Plotting the results
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax1.plot(sols.t, sols.y[0], label='Cart Position x (m)')
    ax1.set_ylabel('Position (m)'); ax1.legend(); ax1.grid(True)
    ax2.plot(sols.t, sols.y[2], color='orange', label='Pendulum Angle θ (rad)')
    ax2.set_ylabel('Angle (rad)'); ax2.set_xlabel('Time (s)'); ax2.legend(); ax2.grid(True)
    plt.tight_layout()
    plt.show()

    cart_anim(sols.y[2], sols.y[0])

def lqr_step_controller(t, y):
    """
    From u = -Kx, to y = Cx +Du for step controller,
    new u = -Kx+K_r r
    Find K_r from K_r = -1/(C(A-BK)^-1 B)
    and apply to solv_ivp with step input r = 1.0
    and C = [1, 0, 0, 0] to track cart position
    """
    k = lqr_design()
    r = 1.0  # Step input
    A, B = lin_state_space()
    C = np.array([[1, 0, 0, 0]])
    K_r = -1 / (C @ np.linalg.inv(A - B @ k) @ B)
    return -(k @ np.asarray(y)).item() + (K_r * r).item()

def question_3(initial_angle):
    """
    Implements the LQR controller with a step input for the inverted pendulum on a cart system and simulates its behavior.
    Plots the cart position and pendulum angle over time within the simulation. 
    """
    y0 = [0, 0, math.radians(initial_angle), 0]
    span = (0, 5)
    eval = np.linspace(span[0], span[1], 500)
    solved = solve_ivp(cart_pendulum, span, y0, t_eval=eval, method='RK45', args=(lqr_step_controller,))
    cart_anim(solved.y[2],solved.y[0])

class Cart:
    """
    Represents a cart in the inverted pendulum system. 
    The cart has a specified width, height, and wheel radius. 
    It can be added to a matplotlib axis and its position can be updated.
    """
    def __init__(self, x, width=CART_WIDTH, height=CART_HEIGHT, wheel_radius=WHEEL_RADIUS):
        self.x = x
        self.width = width
        self.height = height
        self.wheel_radius = wheel_radius
        self.wheel_offsets = (-width * 0.3, width * 0.3)

        self.body = patches.FancyBboxPatch(
            (x - width / 2, wheel_radius),
            width,
            height,
            boxstyle="round, pad=0.0, rounding_size=0.05",
            facecolor="steelblue",
            edgecolor="darkblue",
            linewidth=2,
        )
        self.wheels = [
            patches.Circle(
                (x + offset, wheel_radius),
                radius=wheel_radius,
                facecolor="black",
                edgecolor="black",
            )
            for offset in self.wheel_offsets
        ]

    def add_to_axes(self, axis):
        """
        Adds the cart and its wheels to the specified matplotlib axis.
        """
        for wheel in self.wheels:
            axis.add_patch(wheel)
        axis.add_patch(self.body)

    def set_x(self, x):
        """
        Updates the x position of the cart and its wheels.
        """
        self.x = x
        self.body.set_x(x - self.width / 2)
        for wheel, offset in zip(self.wheels, self.wheel_offsets):
            wheel.center = (x + offset, self.wheel_radius)

class Pendulum:
    """
    Represents a pendulum in the inverted pendulum system.
    The pendulum has a specified length and bob radius.
    It can be added to a matplotlib axis and its pose can be updated.
    """
    def __init__(self, pivot_x, pivot_y, theta, length=PEND_LENGTH, bob_radius=PEND_BOB_RADIUS):
        self.length = length
        self.bob_radius = bob_radius
        self.center = (pivot_x,pivot_y)

        self.bob_x, self.bob_y = pendulum_pos(pivot_x, theta, length, pivot_y)

        self.joint = patches.Wedge(
            center=self.center,
            r=0.05,
            theta1=0,
            theta2=180,
            facecolor="dimgray",
            edgecolor="black",
            linewidth=1,
        )
        self.rod = patches.FancyArrowPatch(
            (pivot_x, pivot_y),
            (self.bob_x, self.bob_y),
            arrowstyle="-",
            color="dimgray",
            linewidth=4,
            zorder=3,
        )
        self.bob = patches.Circle(
            (self.bob_x, self.bob_y),
            radius=bob_radius,
            facecolor="gold",
            edgecolor="darkgoldenrod",
            linewidth=2,
            zorder=4,
        )

    def add_to_axes(self, axis):
        """
        Adds the pendulum and its components to the specified matplotlib axis.
        """
        axis.add_patch(self.rod)
        axis.add_patch(self.joint)
        axis.add_patch(self.bob)

    def set_pose(self, pivot_x, pivot_y, theta):
        """
        Updates the pose of the pendulum.
        """
        bob_x, bob_y = pendulum_pos(
            pivot_x, theta, self.length, pivot_y
        )
        self.joint.set_center((pivot_x, pivot_y))
        self.rod.set_positions((pivot_x, pivot_y), (bob_x, bob_y))
        self.bob.center = (bob_x, bob_y)
        return self.rod, self.joint, self.bob

def pendulum_pos(cart_x, theta, length, rev_jnt_y):
    """
    Calculates the position of the pendulum bob based on the cart's x position, the pendulum's angle, and its length.
    """
    pend_x = cart_x + length * np.sin(theta)
    pend_y = rev_jnt_y + length * np.cos(theta)

    return pend_x, pend_y

def update_frame(frame, angles, cart_pos, ax1, time, pend, cart, rev_jnt_y, theta_line, cart_line, ground_line, time_label):
    """
    Updates the frame for the animation of the inverted pendulum on a cart system.
    This function is called by the animation.FuncAnimation to update the positions of the cart and pend
    """
    theta = angles[frame]
    cart_x = cart_pos[frame]
    cart.set_x(cart_x)
    pend_artists = pend.set_pose(cart_x, rev_jnt_y, theta)
    
    
    #Updating to focus on moving cart.
    view_width = 2.0  # Width of the view window
    ax1.set_xlim(cart_x - view_width/2, cart_x + view_width/2)
    ax1.set_ylim(-0.2, 1.0)    

    ground_line.set_data(
    [cart_x - view_width / 2, cart_x + view_width / 2],
    [0, 0],
)
    cart_line.set_data(time[:frame + 1], cart_pos[:frame + 1])
    theta_line.set_data(time[:frame + 1], np.rad2deg(angles[:frame + 1]))
    return (*pend_artists, cart.body, *cart.wheels, theta_line, cart_line, ground_line, time_label)

def cart_anim(angles, cart_pos):
    """
    Main animation function for the inverted pendulum on a cart system. 
    It sets up the figure, axes, and animation parameters, and then creates the animation using FuncAnimation.
    """
    #Arbitrary initial conditions for cart
    theta = np.deg2rad(angles[0])
    cart = Cart(x=0)
    # #Revolute joint location (more of a hinge, but whatever),
    # #as well as pendulum end position
    rev_jnt_x = cart.x
    rev_jnt_y = cart.height + cart.wheel_radius
    pend = Pendulum(rev_jnt_x,rev_jnt_y,theta)

    #Arbitrary initial conditions for x, theta plot
    time = np.linspace(0, 5, 500)
    cart_x_step = cart_pos[0]
    cart_x_values = np.full_like(time, cart_x_step) # Replace with cart state history
    theta_values = np.full_like(time, theta)

    #Begin plot
    fig, (ax1, ax2) = plt.subplots(2,1)
    cart.add_to_axes(ax1)
    pend.add_to_axes(ax1)
 
    ax1.plot([-1.5,1.5],[0,0], color='black')
    fig.suptitle('PID Inverted Pendulum')
    ax2_right = ax2.twinx()

    ax2.plot(time, cart_x_values, color="tab:blue", label="Cart x")
    ax2.set_ylabel("Cart position x (m)", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")

    ax2_right.plot(time, np.rad2deg(theta_values),
                color="tab:red", label="Pendulum theta")
    ax2_right.set_ylabel("Theta (deg)", color="tab:red")
    ax2_right.tick_params(axis="y", labelcolor="tab:red")

    lims_ax_theta = [min(np.rad2deg(angles))-5,max(np.rad2deg(angles))+5]
    lims_cart_x = [min(cart_pos)-abs(min(cart_pos)/10),max(cart_pos)+max(cart_pos)/10]
    ax2.set_ylim(lims_cart_x[0], lims_cart_x[1])
    ax2_right.set_ylim(lims_ax_theta[0], lims_ax_theta[1])
    ax2.set_xlabel("Time (s)")
    ax2.grid(True)

    cart_line, = ax2.plot([], [], color="tab:blue", label="Cart x")
    theta_line, = ax2_right.plot([], [], color="tab:red", label="Pendulum theta")
    time_label = ax2.text(0.02, 0.9, "", transform=ax2.transAxes)

    ground_line, = ax1.plot(
        [],
        [],
        color="black",
        )

    ax1.set_aspect("equal")
    step = 3
    dt = time[1] - time[0]
    ani = animation.FuncAnimation(
        fig,
        update_frame,
        frames=range(0, len(angles), step),
        fargs=(angles, cart_pos, ax1, time, pend, cart, rev_jnt_y,
            theta_line, cart_line, ground_line, time_label),
        interval=3000 * dt * step,
        blit=False
        )
    plt.show()

def question_1():
    """
    Simulates the inverted pendulum on a cart system without any control input and animates its behavior.
    The initial angle of the pendulum is set to 5 degrees.
    """
    y0 = [0, 0, math.radians(5), 0]
    span = (0, 5)
    eval = np.linspace(span[0], span[1], 500)
    solved = solve_ivp(cart_pendulum, span, y0, t_eval=eval, method='RK45')
    cart_anim(solved.y[2],solved.y[0])

def main():
    question_1()
    # question_2(5)
    # question_3(5)

if __name__ == '__main__':
    main()
