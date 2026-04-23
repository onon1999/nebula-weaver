import cv2, math, os, time, urllib.request, random
import numpy as np, mediapipe as mp, pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# -------------------------------
#  DOWNLOAD HAND LANDMARK MODEL
# -------------------------------
model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    print("Downloading model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        model_path)

CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
               (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),
               (15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]

# -------------------------------
#  COSMIC PARTICLE (NEBULA DUST)
# -------------------------------
class NebulaParticle:
    def __init__(self, x, y, z):
        self.pos = np.array([x, y, z], dtype=float)
        self.vel = np.random.randn(3) * 0.5
        self.life = 1.0
        self.decay = random.uniform(0.003, 0.012)
        self.size = random.uniform(2, 6)
        # Color based on position – rainbow nebula
        self.hue = (math.atan2(y, x) + math.pi) / (2*math.pi)
        self.sat = 0.8
        self.val = 0.9 + random.uniform(0, 0.3)
    def update(self):
        self.pos += self.vel
        self.life -= self.decay
        return self.life > 0
    def get_color(self):
        # Convert HSV to RGB
        h = self.hue + self.pos[2] * 0.01   # FIXED: use [2] instead of .z
        s = self.sat * self.life
        v = self.val * self.life
        r = abs(math.sin(h * 2*math.pi)) * v
        g = abs(math.sin((h + 1/3) * 2*math.pi)) * v
        b = abs(math.sin((h + 2/3) * 2*math.pi)) * v
        return (r, g, b, self.life * 0.7)
    def draw(self):
        glPointSize(self.size * self.life)
        glColor4f(*self.get_color())
        glBegin(GL_POINTS)
        glVertex3f(*self.pos)
        glEnd()

# -------------------------------
#  GRAVITY WELL (PINCH EFFECT)
# -------------------------------
class GravityWell:
    def __init__(self, x, y, z, strength=2.5):
        self.pos = np.array([x, y, z], dtype=float)
        self.strength = strength
        self.life = 1.0
        self.radius = 80
    def update(self):
        self.life -= 0.02
        return self.life > 0
    def draw(self):
        glDisable(GL_LIGHTING)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        glLineWidth(3)
        glColor4f(1.0, 0.5, 0.2, self.life * 0.8)
        glBegin(GL_LINE_LOOP)
        for i in range(40):
            ang = i * math.pi*2 / 40
            r = self.radius * (1 - self.life*0.5)
            x = self.pos[0] + r * math.cos(ang)
            y = self.pos[1] + r * math.sin(ang) * 0.7
            glVertex3f(x, y, self.pos[2])
        glEnd()
        glEnable(GL_LIGHTING)

# -------------------------------
#  BACKGROUND STARS (TWINKLING)
# -------------------------------
class Star:
    def __init__(self):
        self.x = random.uniform(-1000, 1000)
        self.y = random.uniform(-800, 800)
        self.z = random.uniform(-500, -100)
        self.bright = random.uniform(0.3, 1.0)
        self.twinkle = random.uniform(0.5, 2.0)
    def draw(self, t):
        b = self.bright * (0.6 + 0.4*math.sin(t * self.twinkle))
        glColor3f(b, b*0.8, b)
        glPointSize(1.5)
        glBegin(GL_POINTS)
        glVertex3f(self.x, self.y, self.z)
        glEnd()

# -------------------------------
#  HELPER: HAND DETECTION & GESTURES
# -------------------------------
def detect_gesture(lm, w, h):
    # Returns: 'open', 'pinch', 'neutral'
    wrist = lm[0]
    index_tip = lm[8]
    thumb_tip = lm[4]
    dist = math.hypot((index_tip.x - thumb_tip.x)*w, (index_tip.y - thumb_tip.y)*h)
    if dist < 25:
        return 'pinch'
    # Check if hand is open (all fingers extended)
    tips = [8,12,16,20]
    extended = 0
    for tip in tips:
        if lm[tip].y < lm[tip-2].y - 0.03:
            extended += 1
    if extended >= 3:
        return 'open'
    return 'neutral'

def draw_skeleton(frame, lm, w, h, color=(0,255,0)):
    pts = [(int(l.x*w), int(l.y*h)) for l in lm]
    for a,b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2)
    for p in pts:
        cv2.circle(frame, p, 5, (255,50,50), -1)

# -------------------------------
#  RENDER BACKGROUND WITH WEBCAM
# -------------------------------
def upload_bg(frame, tex):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    flip = cv2.flip(rgb, 0)
    h,w = flip.shape[:2]
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, flip.tobytes())

def draw_bg():
    glDisable(GL_LIGHTING)
    glDisable(GL_DEPTH_TEST)
    glEnable(GL_TEXTURE_2D)
    glColor3f(1,1,1)
    glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity(); glOrtho(0,1,0,1,-1,1)
    glMatrixMode(GL_MODELVIEW); glPushMatrix(); glLoadIdentity()
    glBegin(GL_QUADS)
    glTexCoord2f(0,0); glVertex2f(0,0)
    glTexCoord2f(1,0); glVertex2f(1,0)
    glTexCoord2f(1,1); glVertex2f(1,1)
    glTexCoord2f(0,1); glVertex2f(0,1)
    glEnd()
    glPopMatrix(); glMatrixMode(GL_PROJECTION); glPopMatrix()
    glDisable(GL_TEXTURE_2D)
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)

# -------------------------------
#  MAIN PROGRAM: NEBULA WEAVER
# -------------------------------
def main():
    cap = cv2.VideoCapture(0)
    _, tmp = cap.read()
    H, W = tmp.shape[:2]
    pygame.init()
    pygame.display.set_mode((W, H), DOUBLEBUF | OPENGL)
    pygame.display.set_caption("🌌 NEBULA WEAVER - Hand-Painted Cosmos | Pinch=Gravity | Clap=Supernova")
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glClearColor(0,0,0,1)
    # Lighting for subtle depth
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glLightfv(GL_LIGHT0, GL_POSITION, [0,0,1,0])
    glLightfv(GL_LIGHT0, GL_DIFFUSE, [0.5,0.5,0.8,1])
    glLightfv(GL_LIGHT0, GL_AMBIENT, [0.2,0.2,0.3,1])
    # Background texture
    bg_tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, bg_tex)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    
    # Stars
    stars = [Star() for _ in range(300)]
    
    # State
    particles = []
    gravity_wells = []
    last_clap_dist = None
    clap_cooldown = 0
    time_val = 0.0
    clock = pygame.time.Clock()
    
    opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        num_hands=2,
        running_mode=mp_vision.RunningMode.VIDEO
    )
    
    with mp_vision.HandLandmarker.create_from_options(opts) as lmk:
        running = True
        while running:
            dt = clock.tick(60) / 1000.0
            time_val += dt
            for event in pygame.event.get():
                if event.type == QUIT or (event.type == KEYDOWN and event.key == K_q):
                    running = False
            
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            
            # Hand detection
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = lmk.detect_for_video(mp_img, int(time.time()*1000))
            
            hands = []
            if result.hand_landmarks:
                for lm in result.hand_landmarks:
                    gesture = detect_gesture(lm, w, h)
                    cx = int(lm[9].x * w)
                    cy = int(lm[9].y * h)
                    hands.append({
                        'lm': lm,
                        'center': (cx, cy),
                        'gesture': gesture,
                        'wrist': (lm[0].x*w, lm[0].y*h)
                    })
                    draw_skeleton(frame, lm, w, h, (0,200,100))
                    # Show gesture text
                    cv2.putText(frame, gesture.upper(), (cx-30, cy-40), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
            
            # --- PARTICLE EMISSION (open palm) ---
            for hand in hands:
                if hand['gesture'] == 'open':
                    cx, cy = hand['center']
                    # Emit a burst of nebula particles
                    for _ in range(3):
                        x = cx + random.uniform(-40, 40)
                        y = cy + random.uniform(-40, 40)
                        z = random.uniform(-50, 50)
                        particles.append(NebulaParticle(x, y, z))
            
            # --- GRAVITY WELL (pinch) ---
            for hand in hands:
                if hand['gesture'] == 'pinch':
                    cx, cy = hand['center']
                    gravity_wells.append(GravityWell(cx, cy, 0))
            
            # --- CLAP SUPERNOVA (both hands come together quickly) ---
            if len(hands) == 2 and clap_cooldown <= 0:
                dist = math.hypot(hands[0]['center'][0] - hands[1]['center'][0],
                                  hands[0]['center'][1] - hands[1]['center'][1])
                if last_clap_dist is not None and last_clap_dist - dist > 50:
                    # Supernova: clear all particles and create explosion
                    particles.clear()
                    gravity_wells.clear()
                    for _ in range(300):
                        x = random.uniform(0, w)
                        y = random.uniform(0, h)
                        z = random.uniform(-100, 100)
                        p = NebulaParticle(x, y, z)
                        p.vel = np.random.randn(3) * 8
                        p.life = 1.0
                        p.decay = 0.02
                        particles.append(p)
                    clap_cooldown = 1.0
                last_clap_dist = dist
            else:
                last_clap_dist = None
                if clap_cooldown > 0:
                    clap_cooldown -= dt
            
            # --- UPDATE PARTICLES (apply gravity from wells) ---
            for well in gravity_wells:
                for p in particles:
                    dir_vec = well.pos - p.pos
                    dist = np.linalg.norm(dir_vec)
                    if dist < well.radius and dist > 5:
                        force = dir_vec / dist * well.strength * well.life
                        p.vel += force * 0.1
            # Update all particles
            particles = [p for p in particles if p.update()]
            # Limit particle count
            if len(particles) > 2000:
                particles = particles[-2000:]
            # Update gravity wells
            gravity_wells = [w for w in gravity_wells if w.update()]
            
            # --- HUD (draw text on frame) ---
            cv2.putText(frame, "OPEN PALM = PAINT NEBULA", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,200,100), 2)
            cv2.putText(frame, "PINCH = GRAVITY WELL", (10, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,200,100), 2)
            cv2.putText(frame, "CLAP = SUPERNOVA (reset)", (10, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,200,100), 2)
            cv2.putText(frame, f"PARTICLES: {len(particles)}", (10, h-20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
            
            # --- RENDERING (OpenGL) ---
            # Upload the final frame (with text) as background texture
            upload_bg(frame, bg_tex)
            
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            draw_bg()   # draws the textured quad (webcam + HUD)
            
            # Setup 3D view (perspective)
            glMatrixMode(GL_PROJECTION)
            glLoadIdentity()
            gluPerspective(45, w/h, 1, 2000)
            glMatrixMode(GL_MODELVIEW)
            glLoadIdentity()
            gluLookAt(w/2, h/2, 600, w/2, h/2, 0, 0, 1, 0)
            
            # Draw stars
            glDisable(GL_LIGHTING)
            glPointSize(1.5)
            for star in stars:
                star.draw(time_val)
            
            # Draw particles (Nebula) with additive blending
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE)
            for p in particles:
                p.draw()
            # Draw gravity wells
            for well in gravity_wells:
                well.draw()
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glEnable(GL_LIGHTING)
            
            pygame.display.flip()
    
    cap.release()
    pygame.quit()

if __name__ == "__main__":
    main()