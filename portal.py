import cv2, math, os, time, urllib.request, random, sys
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

# Constants
CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
               (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),
               (15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]
IDLE, ACTIVE, EXPLODING = 0, 1, 2

# -------------------------------
#  ADVANCED PARTICLE SYSTEMS
# -------------------------------
class Particle:
    def __init__(self, cx, cy, sz, ptype='fire'):
        self.ptype = ptype
        if ptype == 'fire':
            a = random.uniform(0, 2*math.pi)
            r = random.uniform(sz*.15, sz*1.1)
            self.x = cx + r*math.cos(a); self.y = cy + r*math.sin(a)
            self.z = random.uniform(-sz, sz)
            sp = sz*.055
            self.vx = random.uniform(-sp, sp)
            self.vy = -random.uniform(sp*.4, sp*2.8)
            self.vz = random.uniform(-sp*.2, sp*.2)
            self.life = random.uniform(.35, 1.); self.ml = self.life
            self.ps = random.uniform(3., max(4., sz*.13))
        elif ptype == 'spark':
            self.x = cx + random.uniform(-sz*1.2, sz*1.2)
            self.y = cy + random.uniform(-sz*1.2, sz*1.2)
            self.z = random.uniform(-sz, sz)
            self.vx = random.uniform(-8, 8)
            self.vy = random.uniform(-12, 5)
            self.vz = random.uniform(-5, 5)
            self.life = 1.0
            self.ml = 1.0
            self.ps = random.uniform(2, 6)
        elif ptype == 'smoke':
            self.x = cx + random.uniform(-sz, sz)
            self.y = cy + random.uniform(-sz, sz)
            self.z = random.uniform(-sz*0.5, sz*0.5)
            self.vx = random.uniform(-1, 1)
            self.vy = random.uniform(-2, -0.5)
            self.vz = random.uniform(-0.5, 0.5)
            self.life = random.uniform(0.8, 1.5)
            self.ml = self.life
            self.ps = random.uniform(5, 12)
        elif ptype == 'trail':
            self.x = cx; self.y = cy; self.z = 0
            self.vx = 0; self.vy = 0; self.vz = 0
            self.life = 0.4
            self.ml = 0.4
            self.ps = random.uniform(2, 5)
    def update(self):
        if self.ptype == 'fire':
            self.x+=self.vx; self.y+=self.vy; self.z+=self.vz
            self.vy+=.28; self.vx*=.98; self.life-=.022
            return self.life > 0
        elif self.ptype == 'spark':
            self.x+=self.vx; self.y+=self.vy; self.z+=self.vz
            self.vy+=0.5; self.vx*=0.98; self.life-=0.03
            return self.life > 0
        elif self.ptype == 'smoke':
            self.x+=self.vx; self.y+=self.vy; self.z+=self.vz
            self.life-=0.015
            self.ps += 0.1
            return self.life > 0
        else:  # trail
            self.life-=0.025
            return self.life > 0
    @property
    def col(self):
        t = self.life/self.ml
        if self.ptype == 'fire':
            if t>.65: return (1., 1., min(1.,(t-.65)/.35)*.7, t*.9)
            elif t>.35: return (1., (t-.35)/.3*.7+.05, 0., t*.9)
            else: return (t/.35*.75, 0., 0., t*.8)
        elif self.ptype == 'spark':
            return (1., 0.7+0.3*t, 0.1, t)
        elif self.ptype == 'smoke':
            return (0.2, 0.15, 0.1, t*0.5)
        else:
            return (1., 0.8, 0.2, t)

# Explosion Shard (same)
class Shard:
    def __init__(self, verts, cx, cy):
        self.v = list(verts)
        mc = [sum(v[i] for v in self.v)/3 for i in range(3)]
        dx,dy,dz = mc[0]-cx, mc[1]-cy, mc[2]
        n = max(.001, math.sqrt(dx*dx+dy*dy+dz*dz))
        sp = random.uniform(8, 24)
        self.vel = np.array([dx/n*sp+random.uniform(-5,5),
                             dy/n*sp+random.uniform(-5,5),
                             dz/n*sp*.4+random.uniform(-3,3)], dtype=float)
        ax = np.array([random.uniform(-1,1),random.uniform(-1,1),random.uniform(-1,1)])
        ln = np.linalg.norm(ax)
        self.ax = ax/ln if ln>0 else np.array([0.,1.,0.])
        self.rs = random.uniform(4,15); self.ang = 0.; self.pos = np.zeros(3)
        self.alpha = 1.; self.alive = True
        self.c = random.choice([(1.,.3,.0),(1.,.6,.0),(.9,.15,.0),(1.,.8,.1),(1.,.45,.0)])
    def update(self):
        self.vel[1]+=1.5; self.vel*=.97; self.pos+=self.vel
        self.ang+=self.rs; self.alpha-=.013
        if self.alpha<=0: self.alive=False
    def draw(self):
        glPushMatrix()
        glTranslatef(*self.pos.tolist()); glRotatef(self.ang,*self.ax.tolist())
        glColor4f(*self.c, self.alpha)
        glBegin(GL_TRIANGLES)
        for v in self.v: glVertex3f(*v)
        glEnd()
        glColor4f(1.,.85,.2,self.alpha*.85)
        glBegin(GL_LINE_LOOP)
        for v in self.v: glVertex3f(*v)
        glEnd()
        glPopMatrix()

def make_shards(cx, cy, sz, rx, ry):
    raw = [
        [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1)],
        [(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)],
        [(-1,-1,-1),(-1,-1,1),(-1,1,1),(-1,1,-1)],
        [(1,-1,-1),(1,-1,1),(1,1,1),(1,1,-1)],
        [(-1,-1,-1),(1,-1,-1),(1,-1,1),(-1,-1,1)],
        [(-1,1,-1),(1,1,-1),(1,1,1),(-1,1,1)],
    ]
    def rpt(v):
        x,y,z = v[0]*sz, v[1]*sz, v[2]*sz
        rxr,ryr = math.radians(rx), math.radians(ry)
        x2=x*math.cos(ryr)+z*math.sin(ryr); z2=-x*math.sin(ryr)+z*math.cos(ryr)
        y3=y*math.cos(rxr)-z2*math.sin(rxr); z3=y*math.sin(rxr)+z2*math.cos(rxr)
        return (cx+x2, cy+y3, z3)
    out=[]
    for face in raw:
        pts=[rpt(v) for v in face]
        fc=tuple(sum(pts[i][j] for i in range(4))/4 for j in range(3))
        for i in range(4):
            tri=[pts[i],pts[(i+1)%4],fc]
            mc2=tuple(sum(tri[k][j] for k in range(3))/3 for j in range(3))
            for k in range(3):
                out.append(Shard([tri[k],tri[(k+1)%3],mc2], cx, cy))
    return out

# -------------------------------
#  VISUAL EFFECTS: PORTAL, CUBE, SHOCKWAVE
# -------------------------------
def draw_portal(cx, cy, t):
    glPushMatrix()
    glTranslatef(cx, cy, 0)
    glDisable(GL_LIGHTING)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    # Outer ring
    ring_radius = 120
    glPointSize(4)
    glBegin(GL_POINTS)
    for i in range(200):
        ang = t*2.5 + i * 0.1
        r = ring_radius + 10*math.sin(ang*5)
        x = r * math.cos(ang)
        y = r * 0.8 * math.sin(ang)
        col = (0.8+0.2*math.sin(ang), 0.3+0.4*math.sin(ang*2), 0.2+0.3*math.cos(ang*3))
        glColor3f(*col)
        glVertex3f(x, y, -20)
    glEnd()
    # Glowing arcs
    glLineWidth(3)
    for layer in range(3):
        rad = 80 + layer*25
        alpha = 0.3 - layer*0.08
        glColor4f(1.0, 0.5, 0.1, alpha)
        glBegin(GL_LINE_LOOP)
        for i in range(60):
            ang = i * math.pi*2/60 + t*1.2
            x = rad * math.cos(ang)
            y = rad * 0.7 * math.sin(ang)
            glVertex3f(x, y, -10 - layer*5)
        glEnd()
    # Inner swirl
    glColor4f(0.9, 0.4, 0.0, 0.5)
    glBegin(GL_TRIANGLE_FAN)
    glVertex3f(0, 0, -5)
    for i in range(40):
        ang = i * math.pi*2/40 + t*3
        r = 50 + 15*math.sin(ang*4)
        x = r * math.cos(ang)
        y = r * 0.7 * math.sin(ang)
        glVertex3f(x, y, -5)
    glEnd()
    glEnable(GL_LIGHTING)
    glPopMatrix()

def draw_fire_cube(cx, cy, sz, rx, ry, t):
    if sz < 2: return
    LIGHT = np.array([0.577,-0.577,0.577])
    flicker = 0.8 + 0.2*math.sin(t*13.7)
    pts = [(-sz,-sz,-sz),(sz,-sz,-sz),(sz,sz,-sz),(-sz,sz,-sz),
           (-sz,-sz, sz),(sz,-sz, sz),(sz,sz, sz),(-sz,sz, sz)]
    faces  = [(0,1,2,3),(4,5,6,7),(0,4,7,3),(1,5,6,2),(3,7,6,2),(0,4,5,1)]
    norms  = [(0,0,-1),(0,0,1),(-1,0,0),(1,0,0),(0,1,0),(0,-1,0)]
    edges  = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]

    glPushMatrix()
    glTranslatef(cx,cy,0); glRotatef(rx,1,0,0); glRotatef(ry,0,1,0)
    glDisable(GL_LIGHTING)
    glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA); glEnable(GL_DEPTH_TEST)

    # Faces
    glBegin(GL_QUADS)
    for fi,(face,n) in enumerate(zip(faces,norms)):
        diff = max(0.35, np.dot(np.array(n,dtype=float), LIGHT))
        ph = fi*1.05 + t*7.3
        r = min(1., (0.80+0.12*math.sin(ph)) * diff * flicker)
        g = min(1., (0.22+0.07*math.sin(ph+1)) * diff * flicker)
        glColor4f(r, g, 0., 0.88)
        for vi in face: glVertex3f(*pts[vi])
    glEnd()
    # Edges
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)
    glColor4f(1., 0.85, 0.15, 0.95*flicker)
    glLineWidth(2.5)
    glBegin(GL_LINES)
    for a,b in edges: glVertex3f(*pts[a]); glVertex3f(*pts[b])
    glEnd(); glLineWidth(1.)
    # Outer glow
    for li in range(4):
        inf = 1. + (li+1)*.14
        al  = (0.11 - li*.022) * flicker
        glColor4f(1., 0.3, 0., al)
        glBegin(GL_QUADS)
        for face in faces:
            for vi in face:
                v=pts[vi]; glVertex3f(v[0]*inf, v[1]*inf, v[2]*inf)
        glEnd()
    # Inner flash
    glColor4f(1., 0.9, 0.5, 0.18*flicker)
    glBegin(GL_QUADS)
    inf2 = 0.55
    for face in faces:
        for vi in face:
            v=pts[vi]; glVertex3f(v[0]*inf2, v[1]*inf2, v[2]*inf2)
    glEnd()
    glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA)
    glPopMatrix(); glEnable(GL_LIGHTING)

def draw_shockwave(cx, cy, t, active):
    if not active: return
    radius = t * 80
    alpha = max(0, 1 - t/0.8)
    if alpha<=0: return
    glDisable(GL_LIGHTING)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)
    glLineWidth(3)
    glColor4f(1.0, 0.5, 0.0, alpha*0.8)
    glBegin(GL_LINE_LOOP)
    for i in range(36):
        ang = i * math.pi*2/36
        x = cx + radius * math.cos(ang)
        y = cy + radius * math.sin(ang)
        glVertex3f(x, y, 0)
    glEnd()
    glColor4f(1.0, 0.8, 0.2, alpha*0.6)
    glBegin(GL_LINE_LOOP)
    for i in range(36):
        ang = i * math.pi*2/36
        x = cx + radius*0.7 * math.cos(ang)
        y = cy + radius*0.7 * math.sin(ang)
        glVertex3f(x, y, 0)
    glEnd()
    glEnable(GL_LIGHTING)

# -------------------------------
#  BACKGROUND & RENDERING HELPERS
# -------------------------------
def draw_starfield(t):
    glDisable(GL_LIGHTING)
    glDisable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)
    glPointSize(1.5)
    glBegin(GL_POINTS)
    for i in range(400):
        # pseudo-random stars
        ang = i * 137.5
        r = 800 + 50*math.sin(t*0.2 + i)
        x = math.cos(ang) * r
        y = math.sin(ang) * r * 0.6
        bright = 0.5 + 0.5*math.sin(t*0.5 + i)
        glColor3f(bright, bright*0.8, bright)
        glVertex3f(x, y, -500)
    glEnd()
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)

def upload_bg(frame, tex):
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB); flip=cv2.flip(rgb,0)
    h2,w2=flip.shape[:2]; glBindTexture(GL_TEXTURE_2D,tex)
    glTexImage2D(GL_TEXTURE_2D,0,GL_RGB,w2,h2,0,GL_RGB,GL_UNSIGNED_BYTE,flip.tobytes())

def draw_bg():
    glDisable(GL_LIGHTING); glDisable(GL_DEPTH_TEST)
    glEnable(GL_TEXTURE_2D); glColor3f(1,1,1)
    glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity(); glOrtho(0,1,0,1,-1,1)
    glMatrixMode(GL_MODELVIEW); glPushMatrix(); glLoadIdentity()
    glBegin(GL_QUADS)
    glTexCoord2f(0,0); glVertex2f(0,0); glTexCoord2f(1,0); glVertex2f(1,0)
    glTexCoord2f(1,1); glVertex2f(1,1); glTexCoord2f(0,1); glVertex2f(0,1)
    glEnd()
    glPopMatrix(); glMatrixMode(GL_PROJECTION); glPopMatrix(); glMatrixMode(GL_MODELVIEW)
    glDisable(GL_TEXTURE_2D); glEnable(GL_DEPTH_TEST); glEnable(GL_LIGHTING)

def draw_particles_gl(parts):
    if not parts: return
    glDisable(GL_LIGHTING); glDisable(GL_DEPTH_TEST)
    glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA,GL_ONE)
    glBegin(GL_QUADS)
    for p in parts:
        c=p.col; s=p.ps*(p.life/p.ml)
        glColor4f(*c)
        glVertex3f(p.x-s,p.y-s,p.z); glVertex3f(p.x+s,p.y-s,p.z)
        glVertex3f(p.x+s,p.y+s,p.z); glVertex3f(p.x-s,p.y+s,p.z)
    glEnd()
    glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA); glEnable(GL_DEPTH_TEST); glEnable(GL_LIGHTING)

def draw_shards_gl(shards):
    if not shards: return
    glDisable(GL_LIGHTING); glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA)
    for s in shards: s.draw()
    glEnable(GL_LIGHTING)

def draw_flash(alpha, w, h):
    if alpha<=0: return
    glDisable(GL_LIGHTING); glDisable(GL_DEPTH_TEST); glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA)
    glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity(); glOrtho(0,w,h,0,-1,1)
    glMatrixMode(GL_MODELVIEW); glPushMatrix(); glLoadIdentity()
    glColor4f(1.,.5,.1,min(1.,alpha))
    glBegin(GL_QUADS); glVertex2f(0,0); glVertex2f(w,0); glVertex2f(w,h); glVertex2f(0,h); glEnd()
    glPopMatrix(); glMatrixMode(GL_PROJECTION); glPopMatrix(); glMatrixMode(GL_MODELVIEW)
    glEnable(GL_DEPTH_TEST); glEnable(GL_LIGHTING)

def draw_lightning_cv(frame, p1, p2):
    x1,y1=p1; x2,y2=p2; dx,dy=x2-x1,y2-y1
    L=max(1,math.hypot(dx,dy)); px,py=-dy/L,dx/L; prev=p1
    for i in range(1,14):
        t2=i/13; mx=int(x1+dx*t2); my=int(y1+dy*t2)
        off=int(random.randint(-22,22)*math.sin(t2*math.pi))
        nxt=(int(mx+px*off),int(my+py*off))
        cv2.line(frame,prev,nxt,(160,210,255),2); cv2.line(frame,prev,nxt,(255,255,255),1); prev=nxt
    cv2.line(frame,prev,p2,(160,210,255),2)

def draw_skeleton(frame, lm, w, h):
    pts=[(int(l.x*w),int(l.y*h)) for l in lm]
    for a,b in CONNECTIONS: cv2.line(frame,pts[a],pts[b],(0,220,0),2)
    for p in pts: cv2.circle(frame,p,6,(20,20,220),-1); cv2.circle(frame,p,6,(255,255,255),1)

# -------------------------------
#  GESTURE RECOGNITION
# -------------------------------
def detect_gesture(lm, w, h):
    # Returns: 'peace', 'fist', 'thumbs_up', 'point', or None
    tips = [4,8,12,16,20]  # thumb, index, middle, ring, pinky
    # Get y-coordinates of fingertips relative to palm (wrist 0)
    wrist_y = lm[0].y
    tip_ys = [lm[t].y for t in tips]
    # Check thumb orientation (x relative to palm)
    thumb_x = lm[4].x
    palm_x = lm[0].x
    # Peace: index and middle up, others down
    if tip_ys[1] < wrist_y - 0.05 and tip_ys[2] < wrist_y - 0.05 and tip_ys[3] > wrist_y - 0.02 and tip_ys[4] > wrist_y - 0.02:
        return 'peace'
    # Fist: all tips below wrist
    if all(ty > wrist_y - 0.03 for ty in tip_ys[1:]):
        return 'fist'
    # Thumbs up: thumb tip x far from palm x (left or right) and others down
    if abs(thumb_x - palm_x) > 0.07 and all(ty > wrist_y - 0.03 for ty in tip_ys[1:]):
        return 'thumbs_up'
    # Pointing: index up, others down
    if tip_ys[1] < wrist_y - 0.05 and tip_ys[2] > wrist_y - 0.02 and tip_ys[3] > wrist_y - 0.02 and tip_ys[4] > wrist_y - 0.02:
        return 'point'
    return None

# -------------------------------
#  MAIN LOOP WITH GOD MODE FEATURES
# -------------------------------
cap=cv2.VideoCapture(0); _,tmp=cap.read(); H,W=tmp.shape[:2]
pygame.init()
pygame.display.set_mode((W,H),DOUBLEBUF|OPENGL)
pygame.display.set_caption("🔥 GOD MODE FIRE CUBE | TikTok Viral 🔥")
glEnable(GL_DEPTH_TEST); glEnable(GL_LIGHTING); glShadeModel(GL_SMOOTH); glEnable(GL_NORMALIZE)
glEnable(GL_LIGHT0)
glLightfv(GL_LIGHT0,GL_POSITION,[1.5,-2.5,4.,0]); glLightfv(GL_LIGHT0,GL_AMBIENT,[.18,.18,.18,1])
glLightfv(GL_LIGHT0,GL_DIFFUSE,[1.,1.,.95,1]); glLightfv(GL_LIGHT0,GL_SPECULAR,[1.,1.,1.,1])
glEnable(GL_LIGHT1)
glLightfv(GL_LIGHT1,GL_POSITION,[-2.,1.,2.,0]); glLightfv(GL_LIGHT1,GL_DIFFUSE,[.08,.15,.55,1])
bg_tex=glGenTextures(1); glBindTexture(GL_TEXTURE_2D,bg_tex)
glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR)
glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR)

state=IDLE; cube_cx=W//2; cube_cy=H//2
cube_sz=0.; cube_sz_target=80.
cube_rx=20.; cube_ry=30.
particles=[]; shards=[]; hand_trails = []
hand_prev={}; hand_old={}
flash_alpha=0.; t=0.; spawn_t=0.
SPAWN_DUR=0.45; explode_lock=0
clock=pygame.time.Clock()
prev_hand_distance = None
clap_cooldown = 0
grab_active = False
grab_hand_id = None
grab_offset_x = 0
grab_offset_y = 0
shockwave_timer = 0  # seconds
screen_shake = 0
shake_offset = (0,0)

opts=mp_vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=model_path),
    num_hands=2, running_mode=mp_vision.RunningMode.VIDEO)

with mp_vision.HandLandmarker.create_from_options(opts) as lmk:
    running=True
    while running:
        dt = clock.tick(60) / 1000.0  # delta time in seconds
        for e in pygame.event.get():
            if e.type==QUIT: running=False
            if e.type==KEYDOWN and e.key==K_q: running=False

        ret,frame=cap.read()
        if not ret: break
        frame=cv2.flip(frame,1); h2,w2=frame.shape[:2]

        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        mp_img=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
        result=lmk.detect_for_video(mp_img,int(time.time()*1000))

        t += dt

        hands_data = []
        if result.hand_landmarks:
            for lm in result.hand_landmarks:
                draw_skeleton(frame,lm,w2,h2)
                cx=int(lm[9].x*w2); cy=int(lm[9].y*h2)
                R=math.hypot((lm[12].x-lm[0].x)*w2,(lm[12].y-lm[0].y)*h2)*0.82
                thumb = lm[4]; index = lm[8]
                pinch_dist = math.hypot((thumb.x-index.x)*w2, (thumb.y-index.y)*h2)
                gesture = detect_gesture(lm, w2, h2)
                hands_data.append({'lm': lm, 'center': (cx,cy), 'radius': R, 'pinch': pinch_dist, 'gesture': gesture})
                # Add trailing particles for fast moving hands
                if state == ACTIVE and not grab_active:
                    hand_trails.append(Particle(cx, cy, 20, 'trail'))
        hand_trails = [p for p in hand_trails if p.update()]
        hand_trails = hand_trails[-200:]

        # Velocities for rotation
        hand_vels=[]
        for i, hand in enumerate(hands_data):
            hx, hy = hand['center']
            vel = math.hypot(hx - hand_old.get(i, (hx,hy))[0], hy - hand_old.get(i, (hx,hy))[1])
            hand_vels.append(vel)
        hand_old = dict(hand_prev)
        for i, hand in enumerate(hands_data): hand_prev[i] = hand['center']
        if not hands_data: hand_prev.clear(); hand_old.clear()

        # Screen shake decay
        if screen_shake > 0:
            screen_shake -= dt*8
            if screen_shake < 0: screen_shake = 0
            shake_offset = (random.randint(-int(screen_shake*5), int(screen_shake*5)),
                            random.randint(-int(screen_shake*5), int(screen_shake*5)))
        else:
            shake_offset = (0,0)

        # Shockwave update
        if shockwave_timer > 0:
            shockwave_timer += dt
            if shockwave_timer > 0.8: shockwave_timer = 0

        # State machine
        if state == IDLE:
            if len(hands_data) == 2:
                (x1,y1), (x2,y2) = hands_data[0]['center'], hands_data[1]['center']
                r1, r2 = hands_data[0]['radius'], hands_data[1]['radius']
                draw_lightning_cv(frame, (x1,y1), (x2,y2))
                if math.hypot(x2-x1, y2-y1) < (r1+r2)*.75:
                    cube_cx = (x1+x2)//2
                    cube_cy = (y1+y2)//2 - int((r1+r2)*.4)
                    cube_sz_target = max(55., (r1+r2)*.52)
                    cube_sz = 0.
                    cube_rx = 20.; cube_ry = 30.
                    particles.clear(); shards.clear()
                    spawn_t = t
                    explode_lock = 55
                    state = ACTIVE
                    flash_alpha = .45
                    prev_hand_distance = None
                    clap_cooldown = 0
                    grab_active = False

        elif state == ACTIVE:
            explode_lock = max(0, explode_lock-1)
            if clap_cooldown > 0: clap_cooldown -= dt*30

            grow = min(1., (t-spawn_t)/SPAWN_DUR)
            cube_sz = cube_sz_target * grow

            # Grab & Move
            if not grab_active:
                for i, hand in enumerate(hands_data):
                    if hand['pinch'] < 25 and math.hypot(hand['center'][0]-cube_cx, hand['center'][1]-cube_cy) < cube_sz*1.5:
                        grab_active = True
                        grab_hand_id = i
                        grab_offset_x = cube_cx - hand['center'][0]
                        grab_offset_y = cube_cy - hand['center'][1]
                        break
            else:
                if grab_hand_id < len(hands_data):
                    hx, hy = hands_data[grab_hand_id]['center']
                    cube_cx = int(hx + grab_offset_x)
                    cube_cy = int(hy + grab_offset_y)
                else:
                    grab_active = False

            # Scale via pinch (if grabbing, use that hand's pinch; else first hand)
            if hands_data:
                hand_idx = grab_hand_id if grab_active and grab_hand_id<len(hands_data) else 0
                pinch = hands_data[hand_idx]['pinch']
                new_target = np.clip(pinch * 1.8, 40, 180)
                cube_sz_target = cube_sz_target * 0.95 + new_target * 0.05

            # Gesture superpowers
            for hand in hands_data:
                gesture = hand['gesture']
                if gesture == 'peace' and clap_cooldown <= 0:
                    # Peace sign: spawn fire rain
                    for _ in range(30):
                        px = cube_cx + random.randint(-int(cube_sz), int(cube_sz))
                        py = cube_cy - 50
                        particles.append(Particle(px, py, cube_sz*0.8, 'spark'))
                    clap_cooldown = 0.5
                elif gesture == 'fist' and clap_cooldown <= 0:
                    # Fist: shrink cube rapidly
                    cube_sz_target = max(40, cube_sz_target - 20)
                    clap_cooldown = 0.3
                elif gesture == 'thumbs_up' and clap_cooldown <= 0:
                    # Thumbs up: expand cube and add smoke
                    cube_sz_target = min(180, cube_sz_target + 25)
                    for _ in range(15):
                        particles.append(Particle(cube_cx, cube_cy, cube_sz, 'smoke'))
                    clap_cooldown = 0.4

            # Regular fire particles
            if cube_sz > 10:
                for _ in range(6):
                    particles.append(Particle(cube_cx, cube_cy, cube_sz, 'fire'))
            particles = particles[-500:]
            particles = [p for p in particles if p.update()]

            # Rotation (if not grabbing)
            if not grab_active:
                for i, hand in enumerate(hands_data):
                    if i in hand_old:
                        hx, hy = hand['center']
                        dx = hx - hand_old[i][0]
                        dy = hy - hand_old[i][1]
                        cube_ry += dx * 0.45
                        cube_rx += dy * 0.45
                    break

            # Clap explosion
            if len(hands_data) == 2 and clap_cooldown <= 0 and explode_lock == 0:
                (x1,y1), (x2,y2) = hands_data[0]['center'], hands_data[1]['center']
                current_dist = math.hypot(x2-x1, y2-y1)
                if prev_hand_distance is not None:
                    delta = prev_hand_distance - current_dist
                    if delta > 45 and current_dist < cube_sz * 2.2:
                        near1 = math.hypot(x1-cube_cx, y1-cube_cy) < cube_sz * 2.0
                        near2 = math.hypot(x2-cube_cx, y2-cube_cy) < cube_sz * 2.0
                        if near1 and near2:
                            shards = make_shards(cube_cx, cube_cy, cube_sz, cube_rx, cube_ry)
                            for _ in range(250):
                                particles.append(Particle(cube_cx, cube_cy, cube_sz*1.8, 'spark'))
                            flash_alpha = 1.2
                            state = EXPLODING
                            clap_cooldown = 0.8
                            grab_active = False
                            screen_shake = 0.6
                            shockwave_timer = 0.01
                prev_hand_distance = current_dist
            else:
                prev_hand_distance = None

        elif state == EXPLODING:
            for _ in range(8):
                particles.append(Particle(cube_cx, cube_cy, cube_sz*0.8, 'spark'))
            particles = particles[-600:]
            particles = [p for p in particles if p.update()]
            for s in shards: s.update()
            shards = [s for s in shards if s.alive]
            if not shards and not particles:
                state = IDLE

        flash_alpha = max(0., flash_alpha - 0.035)

        # HUD
        msgs = {IDLE: "✨ BRING HANDS TOGETHER TO SUMMON ✨",
                ACTIVE: "🤏 PINCH=GRAB/MOVE  ✌️ PEACE=FIRE RAIN  ✊ FIST=SHRINK  👍 THUMBS UP=GROW  👏 CLAP=EXPLODE",
                EXPLODING: "💥 MEGA EXPLOSION 💥"}
        cv2.putText(frame, msgs[state], (10, h2-18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,200,50), 2)
        if state == ACTIVE:
            cv2.putText(frame, f"SIZE: {int(cube_sz_target)}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
            if grab_active:
                cv2.putText(frame, "⚡ GRABBING ⚡", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        # OpenGL rendering with shake offset
        glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT)
        upload_bg(frame, bg_tex); draw_bg()
        glMatrixMode(GL_PROJECTION); glLoadIdentity(); glOrtho(0+shake_offset[0], w2+shake_offset[0], h2+shake_offset[1], 0+shake_offset[1], -2000, 2000)
        glMatrixMode(GL_MODELVIEW); glLoadIdentity()

        # Starfield background (behind webcam, adds depth)
        draw_starfield(t)

        if state == IDLE:
            for hand in hands_data:
                cx, cy = hand['center']
                if hand['radius'] > 28:
                    draw_portal(cx, cy, t)

        if state == ACTIVE:
            draw_fire_cube(cube_cx, cube_cy, cube_sz, cube_rx, cube_ry, t)
            draw_particles_gl(particles)
            draw_particles_gl(hand_trails)  # hand trails
            # Glow ring
            glDisable(GL_LIGHTING); glEnable(GL_BLEND)
            glLineWidth(2)
            glColor4f(1,0.4,0,0.3)
            glBegin(GL_LINE_LOOP)
            for i in range(36):
                ang = i*math.pi*2/36
                x = cube_cx + cube_sz*1.3*math.cos(ang)
                y = cube_cy + cube_sz*0.9*math.sin(ang)
                glVertex3f(x, y, 0)
            glEnd()
            glEnable(GL_LIGHTING)

        elif state == EXPLODING:
            draw_particles_gl(particles)
            draw_shards_gl(shards)
            draw_shockwave(cube_cx, cube_cy, shockwave_timer, shockwave_timer>0)

        draw_flash(flash_alpha, w2, h2)
        pygame.display.flip()

cap.release(); pygame.quit()