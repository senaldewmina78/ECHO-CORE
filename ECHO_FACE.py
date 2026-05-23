import pygame
import random
import time

# --- ⚙️ SETTINGS ---
WIDTH, HEIGHT = 500, 400
BLACK = (0, 0, 0)
CYAN = (0, 255, 255)


def run_echo_face():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("ECHO CORE - VISUAL INTERFACE")

    clock = pygame.time.Clock()
    eye_height = 80
    blinking = False

    running = True
    while running:
        screen.fill(BLACK)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # --- ඇසිපිය ගැසීමේ ලොජික් එක ---
        if not blinking and random.random() < 0.01:
            blinking = True

        if blinking:
            eye_height -= 15
            if eye_height <= 5:
                blinking = False
        else:
            if eye_height < 80:
                eye_height += 15

        # --- ඇස් දෙක ඇඳීම ---
        # වම් ඇස
        pygame.draw.rect(screen, CYAN, (120, 150, 80, eye_height), border_radius=15)
        # දකුණු ඇස
        pygame.draw.rect(screen, CYAN, (300, 150, 80, eye_height), border_radius=15)

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    run_echo_face()