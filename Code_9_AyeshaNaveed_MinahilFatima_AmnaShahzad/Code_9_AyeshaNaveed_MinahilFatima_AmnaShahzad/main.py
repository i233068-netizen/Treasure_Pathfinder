import pygame
import sys
from queue import PriorityQueue
import itertools
import time

# CONFIG
TILE_SIZE = 30
ROWS, COLS = 14, 18

# Colors
BG = (245, 240, 255)
GRID = (220, 210, 240)
WALL = (90, 60, 120)
START = (80, 200, 120)
END = (240, 80, 80)
PLAYER = (30, 30, 30)

PATH = (70, 130, 255)
AI_PATH = (10, 15, 10)
VISITED = (180, 180, 220)

TREASURE = (255, 215, 0)
TRAP = (160, 82, 45)

TEXT = (40, 40, 40)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

NORM_COST = 1
TRAP_PEN = 10

SCREEN_W = COLS * TILE_SIZE       # 540
SCREEN_H = ROWS * TILE_SIZE + 120  # 540
import random
# ─── MAZE ────────────────────────────────────────────────────────────────────
class Maze:
    def random_empty_cell(self, exclude=set()):
        while True:
            r = random.randint(1, ROWS - 2)
            c = random.randint(1, COLS - 2)
            if self.grid[r][c] == 0 and (r, c) not in exclude:
                return (r, c)
            
    def __init__(self):
        self.grid = [
            [2]*18,
            [2,1,1,1,1,1,1,1,0,0,0,0,0,0,1,1,1,2],
            [2,1,0,0,0,1,0,0,0,1,1,1,1,0,0,0,0,2],
            [2,0,0,1,0,0,0,1,0,1,1,1,1,1,1,0,1,2],
            [2,0,1,1,0,1,0,1,0,0,0,0,0,0,1,0,1,2],
            [2,0,1,1,0,1,0,0,0,1,1,1,1,0,0,0,1,2],
            [2,0,1,1,0,1,0,1,0,0,0,0,1,0,1,0,1,2],
            [2,0,0,1,0,1,1,1,0,1,0,1,1,0,1,0,1,2],
            [2,1,0,1,0,0,0,0,0,1,0,0,0,0,1,0,1,2],
            [2,1,0,1,0,1,0,1,1,1,1,1,0,1,1,0,1,2],
            [2,1,0,0,1,0,0,0,0,0,0,0,0,0,0,0,1,2],
            [2,1,1,0,0,0,1,1,1,1,1,1,1,1,1,1,1,2],
            [2,1,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,2],
            [2]*18
        ]
        self.start = self.random_empty_cell()
        self.goal  = self.random_empty_cell({self.start})

        self.treasures = [
            self.random_empty_cell({self.start, self.goal})
            for _ in range(4)
        ]

        self.traps = [
            self.random_empty_cell({self.start, self.goal, *self.treasures})
            for _ in range(4)
        ]

    def neighbors(self, pos):
        r, c = pos
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < ROWS and 0 <= nc < COLS:
                if self.grid[nr][nc] == 0:
                    yield (nr, nc)

# ─── AI ──────────────────────────────────────────────────────────────────────
class AI:
    def __init__(self, maze):
        self.maze    = maze
        self.counter = itertools.count()

    def manhattan(self, a, b):
        return abs(a[0]-b[0]) + abs(a[1]-b[1])

    def mst(self, nodes):
        if len(nodes) <= 1:
            return 0
        nodes   = list(nodes)
        visited = {nodes[0]}
        total   = 0
        while len(visited) < len(nodes):
            edges = [(self.manhattan(a, b), b) for a in visited for b in nodes if b not in visited]
            cost, nxt = min(edges, key=lambda x: x[0])
            total += cost
            visited.add(nxt)
        return total

    def heuristic(self, pos, remain):
        if not remain:
            return self.manhattan(pos, self.maze.goal)
        remain    = list(remain)
        nearest   = min(self.manhattan(pos, t) for t in remain)
        mst_cost  = self.mst(remain)
        exit_dist = min(self.manhattan(t, self.maze.goal) for t in remain)
        return nearest + mst_cost + exit_dist

    def neighbors(self, pos):
        r, c = pos
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < ROWS and 0 <= nc < COLS:
                if self.maze.grid[nr][nc] == 0:
                    yield (nr, nc)

    def treasure_path(self, start):
        remain = frozenset(self.maze.treasures)
        pq     = PriorityQueue()
        pq.put((0, next(self.counter), 0, start, remain))
        g_cost = {}
        parent = {}

        while not pq.empty():
            f, _, g, curr, remain = pq.get()
            state = (curr, remain)
            if state in g_cost and g_cost[state] <= g:
                continue
            g_cost[state] = g

            if curr == self.maze.goal and len(remain) == 0:
                return self.reconstruct(parent, state)

            for n in self.neighbors(curr):
                new_remain = set(remain)
                step_cost = 1

                if n in self.maze.traps:
                    step_cost += TRAP_PEN

                if n in new_remain: 
                    new_remain.remove(n)
                g_new     = g + step_cost
                h         = self.heuristic(n, new_remain)
                f_new     = g_new + h
                new_state = (n, frozenset(new_remain))
                if new_state not in g_cost or g_new < g_cost.get(new_state, float('inf')):
                    parent[new_state] = state
                    pq.put((f_new, next(self.counter), g_new, n, frozenset(new_remain)))
        return []

    def reconstruct(self, parent, goal_state):
        path  = []
        state = goal_state
        while state in parent:
            path.append(state[0])
            state = parent[state]
        path.append(state[0])
        return list(reversed(path))

# ─── UI HELPERS ──────────────────────────────────────────────────────────────
def draw_text_centered(surface, text, font, color, cx, cy):
    surf = font.render(text, True, color)
    surface.blit(surf, (cx - surf.get_width()//2, cy - surf.get_height()//2))

def draw_rounded_rect(surface, color, rect, radius=12, alpha=None):
    """Draw a filled rounded rectangle (with optional per-surface alpha)."""
    if alpha is not None:
        tmp = pygame.Surface((rect[2], rect[3]), pygame.SRCALPHA)
        pygame.draw.rect(tmp, (*color, alpha), (0, 0, rect[2], rect[3]), border_radius=radius)
        surface.blit(tmp, (rect[0], rect[1]))
    else:
        pygame.draw.rect(surface, color, rect, border_radius=radius)

# ─── LOGIN SCREEN ────────────────────────────────────────────────────────────
class LoginScreen:
    """
    Replicates the 'Treasure Pathfinder – A* Search Adventure' login UI
    shown in the reference screenshot.
    """
    PANEL_W, PANEL_H = 360, 200

    def __init__(self, screen, bg, title_font, subtitle_font, body_font):
        self.screen       = screen
        self.bg           = bg
        self.title_font   = title_font
        self.subtitle_font= subtitle_font
        self.body_font    = body_font

        self.username     = ""
        self.active       = True       # text field always focused

        w, h = screen.get_size()
        px   = (w - self.PANEL_W) // 2
        py   = h // 2 - 40

        # Input box
        self.input_rect = pygame.Rect(px + 20, py + 60, self.PANEL_W - 40, 44)
        # Login button
        self.btn_rect   = pygame.Rect(px + 20, py + 118, self.PANEL_W - 40, 44)

    # ── draw ──────────────────────────────────────────────────────────────
    def draw(self):
        w, h = self.screen.get_size()
        # Background image
        if self.bg:
            self.screen.blit(pygame.transform.scale(self.bg, (w, h)), (0, 0))
        else:
            self.screen.fill((30, 10, 60))

        # Dark semi-transparent overlay to make text readable
        overlay = pygame.Surface((w, h), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 80))
        self.screen.blit(overlay, (0, 0))

        # Title  — golden yellow like the screenshot
        title_surf = self.title_font.render("TREASURE PATHFINDER", True, (255, 215, 0))
        self.screen.blit(title_surf,
                         (w//2 - title_surf.get_width()//2, h//2 - 200))

        # Sub-title
        sub_surf = self.subtitle_font.render("A* Search Adventure", True, (200, 180, 255))
        self.screen.blit(sub_surf,
                         (w//2 - sub_surf.get_width()//2, h//2 - 148))

        # Input box  — purple-tinted like the screenshot
        box_color  = (140, 100, 200)
        border_col = (200, 160, 255)
        pygame.draw.rect(self.screen, box_color, self.input_rect, border_radius=10)
        pygame.draw.rect(self.screen, border_col, self.input_rect, 2, border_radius=10)

        if self.username:
            txt = self.body_font.render(self.username, True, WHITE)
        else:
            txt = self.body_font.render("username here...", True, (200, 180, 230))
        self.screen.blit(txt, (self.input_rect.x + 12,
                               self.input_rect.centery - txt.get_height()//2))

        # Login button
        btn_c = (140, 100, 210)
        pygame.draw.rect(self.screen, btn_c, self.btn_rect, border_radius=10)
        draw_text_centered(self.screen, "Login", self.body_font, WHITE,
                           self.btn_rect.centerx, self.btn_rect.centery)

        pygame.display.flip()

    # ── events ────────────────────────────────────────────────────────────
    def handle(self, event):
        """Return the username string if login is confirmed, else None."""
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_RETURN:
                name = self.username.strip() or "Adventurer"
                return name
            elif event.key == pygame.K_BACKSPACE:
                self.username = self.username[:-1]
            else:
                if len(self.username) < 20:
                    self.username += event.unicode
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if self.btn_rect.collidepoint(event.pos):
                name = self.username.strip() or "Adventurer"
                return name
        return None

# ─── MENU SCREEN ─────────────────────────────────────────────────────────────
class MenuScreen:
    """
    Welcome / How-it-Works screen with a 'Start Game' button.
    Matches the dark semi-transparent card aesthetic in the second screenshot.
    """
    def __init__(self, screen, bg, username, title_font, subtitle_font, body_font, small_font):
        self.screen        = screen
        self.bg            = bg
        self.username      = username
        self.title_font    = title_font
        self.subtitle_font = subtitle_font
        self.body_font     = body_font
        self.small_font    = small_font

        w, h = screen.get_size()
        card_w, card_h = 480, 320
        cx = (w - card_w) // 2
        cy = (h - card_h) // 2 - 10
        self.card_rect = pygame.Rect(cx, cy, card_w, card_h)

        btn_w, btn_h = 220, 50
        # Button sits 18px BELOW the card, horizontally centred
        self.btn_rect = pygame.Rect(cx + (card_w - btn_w)//2,
                                    cy + card_h + 18, btn_w, btn_h)

    # ── draw ──────────────────────────────────────────────────────────────
    def draw(self):
        w, h = self.screen.get_size()
        if self.bg:
            self.screen.blit(pygame.transform.scale(self.bg, (w, h)), (0, 0))
        else:
            self.screen.fill((20, 5, 50))

        # dim overlay
        overlay = pygame.Surface((w, h), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 110))
        self.screen.blit(overlay, (0, 0))

        # Welcome heading  — golden, top of screen
        welcome = self.title_font.render(f"Welcome, {self.username}!", True, (255, 215, 0))
        self.screen.blit(welcome, (w//2 - welcome.get_width()//2, 40))

        # Dark card
        draw_rounded_rect(self.screen, (20, 10, 40), self.card_rect, radius=16, alpha=200)

        # Section heading inside card
        heading = self.subtitle_font.render("HOW IT WORKS — A* SEARCH", True, (255, 215, 0))
        self.screen.blit(heading, (self.card_rect.x + 24, self.card_rect.y + 18))

        # Separator line
        pygame.draw.line(self.screen, (255, 215, 0),
                         (self.card_rect.x + 24, self.card_rect.y + 52),
                         (self.card_rect.right - 24, self.card_rect.y + 52), 1)

        # Description paragraphs
        lines = [
            "Move with Arrow Keys.  The AI highlights the",
            "optimal path from YOUR position each step.",
            "",
            "Optimal = max treasures · min traps · shortest path",
            "Heuristic: nearest treasure + MST + exit distance",
            "",
            "  🟡  Collect gold treasures hidden in the maze.",
            "  🟫  Avoid brown traps — each costs +10 moves.",
            "  🟢  Reach the green EXIT after grabbing all loot!",
            "",
            "Your score is compared with the AI optimal cost.",
            "Try to match or beat it for a perfect rating!",
        ]

        y_off = self.card_rect.y + 68
        for line in lines:
            surf = self.small_font.render(line, True, (220, 215, 240))
            self.screen.blit(surf, (self.card_rect.x + 24, y_off))
            y_off += 20

        # Start Game button
        mouse = pygame.mouse.get_pos()
        btn_hover = self.btn_rect.collidepoint(mouse)
        btn_color = (180, 130, 255) if btn_hover else (130, 80, 210)
        draw_rounded_rect(self.screen, btn_color, self.btn_rect, radius=12)
        pygame.draw.rect(self.screen, (220, 180, 255), self.btn_rect, 2, border_radius=12)
        draw_text_centered(self.screen, " Start Game", self.body_font, WHITE,
                           self.btn_rect.centerx, self.btn_rect.centery)

        pygame.display.flip()

    # ── events ────────────────────────────────────────────────────────────
    def handle(self, event):
        """Return True if the player clicked Start Game."""
        if event.type == pygame.MOUSEBUTTONDOWN:
            if self.btn_rect.collidepoint(event.pos):
                return True
        if event.type == pygame.KEYDOWN and event.key == pygame.K_RETURN:
            return True
        return False
def play_music(file, volume=0.5, loop=True):
        pygame.mixer.music.stop()
        pygame.mixer.music.load(file)
        pygame.mixer.music.set_volume(volume)
        pygame.mixer.music.play(-1 if loop else 0)
# ─── GAME ────────────────────────────────────────────────────────────────────
class Game:
    def __init__(self, username):
        self.username = username
        self.maze     = Maze()
        self.ai       = AI(self.maze)
        self.coin_sound = pygame.mixer.Sound("treasure.mp3")
        self.trap_sound = pygame.mixer.Sound("trap.mp3")
        self.player           = self.maze.start
        self.path_taken       = [self.player]
        self.original_treasures = list(self.maze.treasures)
        self.full_ai_path     = self.ai.treasure_path(self.maze.start)
        self.ai_path          = self.ai.treasure_path(self.player)
        self.cost             = 0
        self.traps_hit        = 0
        self.done             = False
        self.show_result      = False
        self.end_music_played = False
        self.animation_step   = 0
        self.move_sound = pygame.mixer.Sound("move.mp3")
        self.move_sound.set_volume(0.4)   # optional (avoid being too loud)
        self.start_time = pygame.time.get_ticks()
        self.elapsed_time = 0
    def format_time(self):
        mins = self.elapsed_time // 60
        secs = self.elapsed_time % 60
        return f"{mins:02d}:{secs:02d}"
    # ── movement ──────────────────────────────────────────────────────────
    def move(self, dx, dy):
        if self.done:
            return
        r, c    = self.player
        nr, nc  = r+dx, c+dy
        if (nr, nc) in self.maze.neighbors(self.player):
            self.player = (nr, nc)
            self.move_sound.play()
            self.path_taken.append(self.player)
            self.cost += 1
            if self.player in self.maze.traps:
                self.cost += TRAP_PEN
                self.traps_hit += 1
                self.trap_sound.play()

            if self.player in self.maze.treasures:
                self.maze.treasures.remove(self.player)
                self.coin_sound.play()

            if self.player == self.maze.goal:
                if len(self.maze.treasures) == 0:
                    if not self.end_music_played:
                        pygame.mixer.music.fadeout(2000)
                        play_music("end2.mp3", loop=False)  # play once
                        self.end_music_played = True

                    self.done        = True
                    self.show_result = True
            self.animation_step = 0
            self.ai_path = self.ai.treasure_path(self.player)

    # ── drawing ───────────────────────────────────────────────────────────
    def draw_grid(self, screen):
        for r in range(ROWS):
            for c in range(COLS):
                rect  = pygame.Rect(c*TILE_SIZE, r*TILE_SIZE, TILE_SIZE, TILE_SIZE)
                color = BG
                if self.maze.grid[r][c] == 1: color = WALL
                if (r, c) == self.maze.start:  color = START
                if (r, c) == self.maze.goal:   color = END
                pygame.draw.rect(screen, color, rect)
                pygame.draw.rect(screen, GRID,  rect, 1)

    def draw(self, screen, text_font, title_font):
        screen.fill(BG)
        if not self.show_result:
            self.elapsed_time = (pygame.time.get_ticks() - self.start_time) // 1000
        if not self.show_result:
            self.draw_grid(screen)
            for t in self.maze.treasures:
                pygame.draw.circle(screen, TREASURE, (t[1]*30+15, t[0]*30+15), 6)
            for t in self.maze.traps:
                pygame.draw.rect(screen, TRAP, (t[1]*30+8, t[0]*30+8, 14, 14))
            for p in self.path_taken:
                pygame.draw.rect(screen, PATH, (p[1]*30+6, p[0]*30+6, 18, 18))
            for p in self.ai_path:
                pygame.draw.rect(screen, AI_PATH, (p[1]*30+12, p[0]*30+12, 6, 6))
            pygame.draw.circle(screen, PLAYER, (self.player[1]*30+15, self.player[0]*30+15), 6)

            # HUD strip
            hud_y = ROWS * TILE_SIZE + 4

            # TIMER (bottom-left, red)
            timer_surf = text_font.render(
                f"Time: {self.format_time()}",
                True,
                (220, 50, 50)
            )
            screen.blit(timer_surf, (10, hud_y))

            # Other HUD info (shifted right so it doesn't overlap)
            labels = [
                f"Player: {self.username}",
                f"Cost: {self.cost}",
                f"Traps: {self.traps_hit}",
                f"Treasures left: {len(self.maze.treasures)}",
            ]

            for i, lbl in enumerate(labels):
                surf = text_font.render(lbl, True, TEXT)
                screen.blit(surf, (170 + i * 140, hud_y))
        else:
            self._draw_result(screen, text_font, title_font)

    def _draw_result(self, screen, text_font, title_font):
        screen.fill(BG)
        title = title_font.render("RESULTS", True, TEXT)
        screen.blit(title, (SCREEN_W//2 - title.get_width()//2, 50))
        optimal_cost = 0
        for i in range(1, len(self.full_ai_path)):
            optimal_cost += 1
            if self.full_ai_path[i] in self.maze.traps:
                optimal_cost += TRAP_PEN        

        efficiency = int((optimal_cost / self.cost) * 100) if self.cost > 0 else 0
        if efficiency == 100:
            comment = "Perfect Optimal Path!"
        elif efficiency > 80:
            comment = "Good, but slightly inefficient."
        else:
            comment = "Needs improvement. Avoid traps!"

        texts = [
            f"Your Cost: {self.cost}",
            f"Optimal Cost: {optimal_cost}",
            f"Efficiency: {efficiency}%",
            f"Traps Hit: {self.traps_hit}",
            comment,
        ]
        for i, t in enumerate(texts):
            surf = text_font.render(t, True, TEXT)
            screen.blit(surf, (SCREEN_W//2 - surf.get_width()//2, 150 + i*40))

# ─── MAIN ────────────────────────────────────────────────────────────────────
def main():
    pygame.init()
    pygame.mixer.init()
    
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption("Treasure Pathfinder")
    clock  = pygame.time.Clock()

    # Fonts
    try:
        title_font    = pygame.font.Font("PirataOne-Regular.ttf", 40)
        subtitle_font = pygame.font.Font("PirataOne-Regular.ttf", 22)
    except FileNotFoundError:
        title_font    = pygame.font.SysFont("serif", 40, bold=True)
        subtitle_font = pygame.font.SysFont("serif", 22, bold=True)

    body_font  = pygame.font.SysFont(None, 26)
    small_font = pygame.font.SysFont(None, 22)

    # Background image (optional)
    try:
        bg = pygame.image.load("background.png").convert()
    except (pygame.error, FileNotFoundError):
        bg = None

    # ── SCREEN 1 : LOGIN ──────────────────────────────────────────────────
    play_music("login2.mp3")
    login = LoginScreen(screen, bg, title_font, subtitle_font, body_font)
    username = None
    while username is None:
        clock.tick(30)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            result = login.handle(event)
            if result is not None:
                username = result
        login.draw()

    # ── SCREEN 2 : MENU ───────────────────────────────────────────────────
    play_music("menu.mp3")
    menu = MenuScreen(screen, bg, username,
                      title_font, subtitle_font, body_font, small_font)
    start = False
    while not start:
        clock.tick(30)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if menu.handle(event):
                start = True
        menu.draw()

    # ── SCREEN 3 : GAME ───────────────────────────────────────────────────
    play_music("game2.mp3")
    game = Game(username)
    while True:
        clock.tick(20)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_UP:    game.move(-1,  0)
                if event.key == pygame.K_DOWN:  game.move( 1,  0)
                if event.key == pygame.K_LEFT:  game.move( 0, -1)
                if event.key == pygame.K_RIGHT: game.move( 0,  1)
        game.draw(screen, body_font, title_font)
        pygame.display.flip()
if __name__ == "__main__":
    main()