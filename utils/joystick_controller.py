import pygame
import sys
import math

from dataclasses import dataclass, field
from typing import List

class PS5KeyMap:
    # Button indices (may vary by platform)
    CROSS = 0       # X
    CIRCLE = 1      # O
    TRIANGLE = 2
    SQUARE = 3
    L1 = 4
    R1 = 5
    L2 = 6
    R2 = 7
    SHARE = 8
    OPTIONS = 9
    PS = 10
    L3 = 11
    R3 = 12

    # D-pad keys (mapped from hats, not buttons)
    UP = 13
    DOWN = 14
    LEFT = 15
    RIGHT = 16

    TOTAL_BUTTONS = 17


@dataclass
class PS5ControllerState:
    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    buttons: List[int] = field(default_factory=lambda: [0] * PS5KeyMap.TOTAL_BUTTONS)

class PS5JoystickController:
    def __init__(self):
        pygame.init()
        pygame.joystick.init()

        if pygame.joystick.get_count() == 0:
            raise RuntimeError("No joystick detected.")

        self.joystick = pygame.joystick.Joystick(0)
        self.joystick.init()

        self.state = PS5ControllerState()
        self.button_tracker = ButtonTracker(PS5KeyMap.TOTAL_BUTTONS)

    def read_state(self):
        pygame.event.pump()

        # Axes
        #   X-axis: Left  (-1.0) ← → (+1.0) Right
        #   Y-axis: Up    (+1.0) ↑ ↓ (-1.0) Down (inverted here to match common convention)
        self.state.lx = self.joystick.get_axis(0)
        self.state.ly = -self.joystick.get_axis(1)
        self.state.rx = self.joystick.get_axis(3)
        self.state.ry = -self.joystick.get_axis(4)

        # Buttons
        for i in range(self.joystick.get_numbuttons()):
            self.state.buttons[i] = self.joystick.get_button(i)

        # D-pad (hat) buttons
        hat_x, hat_y = self.joystick.get_hat(0)
        self.state.buttons[PS5KeyMap.UP] = int(hat_y == 1)
        self.state.buttons[PS5KeyMap.DOWN] = int(hat_y == -1)
        self.state.buttons[PS5KeyMap.LEFT] = int(hat_x == -1)
        self.state.buttons[PS5KeyMap.RIGHT] = int(hat_x == 1)

        self.button_tracker.update(self.state.buttons)

    def print_state(self):
        s = self.state
        print(f"LX: {s.lx:.2f}, LY: {s.ly:.2f}, RX: {s.rx:.2f}, RY: {s.ry:.2f}")
        print("Buttons:", s.buttons)


class ButtonTracker:
    def __init__(self, num_buttons):
        self.prev = [0] * num_buttons
        self.curr = [0] * num_buttons

    def update(self, new_states):
        self.prev = self.curr.copy()
        self.curr = new_states.copy()

    def is_rising_edge(self, button_id):
        return self.curr[button_id] and not self.prev[button_id]

    def is_falling_edge(self, button_id):
        return not self.curr[button_id] and self.prev[button_id]

    def is_pressed(self, button_id):
        return self.curr[button_id]


class PS5VelocityController(PS5JoystickController):
    def __init__(self, linear_scale=1.0, angular_scale=1.0):
        super().__init__()
        self.linear_scale = linear_scale
        self.angular_scale = angular_scale

    def get_command(self):
        self.read_state()
        return (
            self.linear_scale * self.state.ly,
            -self.linear_scale * self.state.lx,
            -self.angular_scale * self.state.rx,
        )

def main():
    # === Inner Class: Robot ===
    class Robot:
        def __init__(self, x=0.0, y=0.0, theta=0.0):
            self.x = x
            self.y = y
            self.theta = theta

        def update(self, lin_vel_x, lin_vel_y, ang_vel_z, dt=0.05):
            self.theta += ang_vel_z * dt
            dx = lin_vel_x * math.cos(self.theta) - lin_vel_y * math.sin(self.theta)
            dy = lin_vel_x * math.sin(self.theta) + lin_vel_y * math.cos(self.theta)
            self.x += dx
            self.y += dy

    # === Inner Class: Visualizer ===
    class Visualizer:
        def __init__(self, width=600, height=600):
            self.WIDTH = width
            self.HEIGHT = height
            self.BODY_COLOR = (0, 255, 0)
            self.HEADING_COLOR = (255, 0, 0)
            self.BODY_RADIUS = 15
            self.HEADING_LENGTH = 30
            self.BG_COLOR = (30, 30, 30)

            pygame.init()
            self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
            pygame.display.set_caption("Joystick Velocity Visualization")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.Font(None, 36)

        def draw(self, robot: Robot, lin_vel, ang_vel):
            self.screen.fill(self.BG_COLOR)

            x, y, theta = robot.x, robot.y, robot.theta
            hx = x + self.HEADING_LENGTH * math.cos(theta)
            hy = y + self.HEADING_LENGTH * math.sin(theta)

            def world_to_screen(wx, wy):
                sx = int(self.WIDTH / 2 - wy)
                sy = int(self.HEIGHT / 2 - wx)
                return max(self.BODY_RADIUS, min(self.WIDTH - self.BODY_RADIUS, sx)), \
                       max(self.BODY_RADIUS, min(self.HEIGHT - self.BODY_RADIUS, sy))

            body_pos = world_to_screen(x, y)
            heading_end = world_to_screen(hx, hy)

            pygame.draw.circle(self.screen, self.BODY_COLOR, body_pos, self.BODY_RADIUS)
            pygame.draw.line(self.screen, self.HEADING_COLOR, body_pos, heading_end, 3)

            lin_vel_text = self.font.render(f"Linear: ({lin_vel[0]:.2f}, {lin_vel[1]:.2f})", True, (255, 255, 255))
            ang_vel_text = self.font.render(f"Angular: {ang_vel:.2f}", True, (255, 255, 255))
            self.screen.blit(lin_vel_text, (10, 10))
            self.screen.blit(ang_vel_text, (10, 50))

            pygame.display.flip()
            self.clock.tick(20)

    # === Instantiate controller, robot, visualizer ===
    controller = PS5VelocityController(linear_scale=1.0, angular_scale=1.0)
    robot = Robot()
    visualizer = Visualizer()

    # === Main loop ===
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        lin_x, lin_y, ang_z = controller.get_command()
        robot.update(lin_x, lin_y, ang_z)
        visualizer.draw(robot, (lin_x, lin_y), ang_z)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
