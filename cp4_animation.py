import matplotlib.animation as animation
import matplotlib.pyplot as plt
from matplotlib import patches
import matplotlib.colors
import numpy as np
import math
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_are

'''
Use built-in matplotlib animation tool.
'''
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
    x, x_dot, theta, theta_dot = y
    F = 0.0 if controller is None else controller(t, y)

    sint = np.sin(theta)
    cost = np.cos(theta)

    numerator = F - b * x_dot + m * L * (theta_dot**2) * sint - m * g * sint * cost
    denom = M + m * (sint**2)

    x_double_dot = numerator / denom
    theta_double_dot = (g* sint - x_double_dot * cost) / L

    return [x_dot, x_double_dot, theta_dot, theta_double_dot]

def question_1_b():
    y0 = [0, 0, math.radians(5), 0]
    span = (0, 5)
    eval = np.linspace(span[0], span[1], 500)
    solved = solve_ivp(cart_pendulum, span, y0, t_eval=eval, method='RK45')

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax1.plot(solved.t, solved.y[0], label='Cart Position x (m)')
    ax1.set_ylabel('Position (m)'); ax1.legend(); ax1.grid(True)
    ax2.plot(solved.t, solved.y[2], color='orange', label='Pendulum Angle θ (rad)')
    ax2.set_ylabel('Angle (rad)'); ax2.set_xlabel('Time (s)'); ax2.legend(); ax2.grid(True)
    plt.tight_layout()
    plt.show()

def lin_state_space():
    A = np.array([[0, 1, 0, 0],
                  [0, -b/M, -m*g/M, 0],
                  [0, 0, 0, 1],
                  [0, b/(M*L), (M+m)*g/(M*L), 0]])
    B = np.array([[0], [1/M], [0], [-1/ (M*L)]])
    return A, B

def lqr_design(Q=None, R=None):
    A, B = lin_state_space()
    if Q is None:
        Q = np.diag([1.0, 1.0, 100.0, 10.0])
    if R is None:
        R = np.array([[0.1]])
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P
    return K

def lqr_controller(t, y):
    k = lqr_design()
    return -(k @ np.asarray(y)).item()

def question_2(intial_angle):
    y0 = [0, 0, math.radians(intial_angle), 0]
    teval = np.linspace(0, 5.0, 500)
    sols = solve_ivp(cart_pendulum, (0, 5.0), y0, t_eval=teval, method='RK45', args=(lqr_controller,))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax1.plot(sols.t, sols.y[0], label='Cart Position x (m)')
    ax1.set_ylabel('Position (m)'); ax1.legend(); ax1.grid(True)
    ax2.plot(sols.t, sols.y[2], color='orange', label='Pendulum Angle θ (rad)')
    ax2.set_ylabel('Angle (rad)'); ax2.set_xlabel('Time (s)'); ax2.legend(); ax2.grid(True)
    plt.tight_layout()
    plt.show()

    # s = sols[0]
    cart_anim(sols.y[2], sols.y[0])

def lqr_step_controller(t, y):
    #From u = -Kx, to y = Cx +Du for step controller,
    #new u = -Kx+K_r r
    #Find K_r from K_r = -1/(C(A-BK)^-1 B)
    #and apply to solv_ivp with step input r = 1.0
    #and C = [1, 0, 0, 0] to track cart position
    k = lqr_design()
    r = 1.0  # Step input
    A, B = lin_state_space()
    C = np.array([[1, 0, 0, 0]])
    K_r = -1 / (C @ np.linalg.inv(A - B @ k) @ B)
    return -(k @ np.asarray(y)).item() + (K_r * r).item()

def question_3(initial_angle):
    y0 = [0, 0, math.radians(initial_angle), 0]
    span = (0, 5)
    eval = np.linspace(span[0], span[1], 500)
    solved = solve_ivp(cart_pendulum, span, y0, t_eval=eval, method='RK45', args=(lqr_step_controller,))
    cart_anim(solved.y[2],solved.y[0])

class Cart:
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
        for wheel in self.wheels:
            axis.add_patch(wheel)
        axis.add_patch(self.body)

    def set_x(self, x):
        self.x = x
        self.body.set_x(x - self.width / 2)
        for wheel, offset in zip(self.wheels, self.wheel_offsets):
            wheel.center = (x + offset, self.wheel_radius)

class Pendulum:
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
        axis.add_patch(self.rod)
        axis.add_patch(self.joint)
        axis.add_patch(self.bob)

    def set_pose(self, pivot_x, pivot_y, theta):
        bob_x, bob_y = pendulum_pos(
            pivot_x, theta, self.length, pivot_y
        )
        self.joint.set_center((pivot_x, pivot_y))
        self.rod.set_positions((pivot_x, pivot_y), (bob_x, bob_y))
        self.bob.center = (bob_x, bob_y)
        return self.rod, self.joint, self.bob

#Pendulum position
def pendulum_pos(cart_x, theta, length, rev_jnt_y):
    pend_x = cart_x + length * np.sin(theta)
    pend_y = rev_jnt_y + length * np.cos(theta)

    return pend_x, pend_y

def update_frame(frame, angles, cart_pos, ax1, time, pend, cart, rev_jnt_y,
                 theta_line, cart_line, ground_line, time_label):

    theta = angles[frame]
    cart_x = cart_pos[frame]
    cart.set_x(cart_x)
    pend_artists = pend.set_pose(cart_x, rev_jnt_y, theta)
    
    '''
    Updating to focus on moving cart.
    '''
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

    

    #Animation designs (Moved to classes)
    
    #Add wheels? for rolling friction?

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


def main():

    y0 = [0, 0, math.radians(5), 0]
    span = (0, 5)
    eval = np.linspace(span[0], span[1], 500)
    solved = solve_ivp(cart_pendulum, span, y0, t_eval=eval, method='RK45')

    '''
    Replace test case with data.
    '''
    #Test case for changing theta
    forward_pend = np.linspace(-30, 30, 150, endpoint=False)
    backward_pend = np.linspace(30, -30, 150)
    forward_cart = np.linspace(-0.0, 0.5, 150, endpoint=False)
    backward_cart = np.linspace(0.5, -0.5, 150)
    theta_test_set = np.deg2rad(np.concatenate((forward_pend, backward_pend)))
    cart_test_set = np.concatenate((forward_cart, backward_cart))


    cart_anim(solved.y[2],solved.y[0])

if __name__ == '__main__':
    question_2(5)
    question_3(5)



'''Code Graveyard'''
   
    # #Added wheels
    # wheel_radius = 0.04
    # wheel_y = wheel_radius
    # wheel_offset = cart_width * 0.3

    # #Revolute joint location (more of a hinge, but whatever),
    # #as well as pendulum end position
    # rev_jnt_x = cart_x
    # rev_jnt_y = cart_height + wheel_radius
    # pend_x, pend_y = pendulum_pos(cart_x, theta, pend_len, rev_jnt_y)

    # for wheel_x in (cart_x - wheel_offset, cart_x + wheel_offset):
    #     ax1.add_patch(
    #         patches.Circle(
    #             (wheel_x, wheel_y),
    #             radius=wheel_radius,
    #             facecolor="black",
    #             edgecolor="black",
    #             zorder=3,
    #         )
    #     )
    # round_rect = patches.FancyBboxPatch(
    #         (cart_x - cart_width/2, wheel_radius),
    #         cart_width,
    #         cart_height,
    #         boxstyle='round, pad=0.0, rounding_size=0.05',
    #         facecolor = 'steelblue',
    #         edgecolor = 'darkblue',
    #         linewidth = 2)
    # joint_shape = patches.Wedge(
    #         center=(rev_jnt_x, rev_jnt_y),
    #         r = 0.05,
    #         theta1 = 0,
    #         theta2 = 180,
    #         facecolor="dimgray",
    #         edgecolor="black",
    #         linewidth=1
    #         )
    # rod = patches.FancyArrowPatch(
    #         (rev_jnt_x, rev_jnt_y),
    #         (pend_x, pend_y),
    #         arrowstyle="-",
    #         color="dimgray",
    #         linewidth=4,
    #         zorder=3,
    #         )

    # pend = patches.Circle(
    #         (pend_x, pend_y),
    #         radius=0.05,
    #         facecolor="gold",
    #         edgecolor="darkgoldenrod",
    #         linewidth=2,
    #         zorder=4,
    #         )

    # ax1.add_patch(rod)
    # ax1.add_patch(joint_shape)
    # ax1.add_patch(pend)
    # ax1.add_patch(round_rect)

    # ax1.set_xlim(lims_cart_x[0], lims_cart_x[1])
    # ax1.set_ylim(-0.2, 1.0)
    # ax1.plot([-1.5,1.5],[0,0], color='black')
