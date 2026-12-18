// --- Shared Physics Constants (matches train.py) ---
const WIDTH = 960;
const HEIGHT = 600;
const WALL_PAD = 18;
const WALL_BUFFER = 62;
const SENSE_RANGE = 450;
const TURN_RATE = 0.085;

const FISH_MIN_SPEED = 1.6;
const FISH_MAX_SPEED = 3.4;
const DOLPHIN_MIN_SPEED = 1.7;
const DOLPHIN_MAX_SPEED = 3.65;
const EAT_RADIUS = 18;

const SCHOOL_SIZE = 26;
const DOLPHIN_ROUND_SECONDS = 45;
const FOOD_COUNT = 8;
const FOOD_PICKUP_RADIUS = 18;

// --- Canvas Setup (Retina / HiDPI crisp) ---
const canvas = document.getElementById("tank");
const ctx = canvas.getContext("2d");
const dpr = window.devicePixelRatio || 1;
canvas.width = WIDTH * dpr;
canvas.height = HEIGHT * dpr;
canvas.style.width = `${WIDTH}px`;
canvas.style.height = `${HEIGHT}px`;
ctx.scale(dpr, dpr);

// --- Optional Custom Sprites (assets/dolphin.png & assets/fish.png) ---
function loadOptionalSprite(src) {
  const img = new Image();
  const entry = { img, loaded: false };
  img.onload = () => {
    entry.loaded = img.naturalWidth > 0;
  };
  img.onerror = () => {
    entry.loaded = false;
  };
  img.src = src;
  return entry;
}

const sprites = {
  dolphin: loadOptionalSprite("assets/dolphin.png"),
  fish: loadOptionalSprite("assets/fish.png"),
};

// --- Keyboard Input (WASD + Arrow Keys) ---
const keys = new Set();
const BLOCKED_KEYS = new Set([
  "ArrowUp",
  "ArrowDown",
  "ArrowLeft",
  "ArrowRight",
  "Space",
  " ",
]);

window.addEventListener("keydown", (e) => {
  if (BLOCKED_KEYS.has(e.key)) e.preventDefault();
  keys.add(e.key.toLowerCase());
  if (e.key === "Escape" && (state.mode === "dolphin" || state.mode === "fish")) {
    showMenu();
  }
});

window.addEventListener("keyup", (e) => {
  keys.delete(e.key.toLowerCase());
});

function getPlayerControls() {
  const left = keys.has("a") || keys.has("arrowleft");
  const right = keys.has("d") || keys.has("arrowright");
  const up = keys.has("w") || keys.has("arrowup");
  const down = keys.has("s") || keys.has("arrowdown");

  const turn = (right ? 1 : 0) - (left ? 1 : 0);
  let thrust = 0.68;
  if (up && !down) thrust = 1.0;
  else if (down && !up) thrust = 0.1;

  return { turn, thrust };
}

// --- Math & Neural Network Engine (mirrors train.py) ---
function wrapAngle(a) {
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function sigmoid(z) {
  const c = clamp(z, -20, 20);
  return 1 / (1 + Math.exp(-c));
}

class NeuralBrain {
  constructor(data) {
    this.w1 = data.w1;
    this.b1 = data.b1;
    this.w2 = data.w2;
    this.b2 = data.b2;
  }

  forward(inputs) {
    const hiddenSize = this.b1.length;
    const a1 = new Array(hiddenSize);

    for (let i = 0; i < hiddenSize; i++) {
      let sum = this.b1[i];
      const row = this.w1[i];
      for (let j = 0; j < inputs.length; j++) {
        sum += row[j] * inputs[j];
      }
      a1[i] = Math.tanh(sum);
    }

    const out = [0, 0];
    for (let o = 0; o < 2; o++) {
      let sum = this.b2[o];
      const row = this.w2[o];
      for (let i = 0; i < hiddenSize; i++) {
        sum += row[i] * a1[i];
      }
      out[o] = sum;
    }

    return {
      turn: Math.tanh(out[0]),
      thrust: sigmoid(out[1]),
    };
  }
}

function makeRandomBrainData() {
  const randMat = (r, c) =>
    Array.from({ length: r }, () =>
      Array.from({ length: c }, () => (Math.random() * 2 - 1) * 0.5)
    );
  return {
    w1: randMat(14, 7),
    b1: Array(14).fill(0),
    w2: randMat(2, 14),
    b2: [0, 0],
  };
}

let fishBrain = new NeuralBrain(makeRandomBrainData());
let dolphinBrain = new NeuralBrain(makeRandomBrainData());

async function loadWeights() {
  const statusEl = document.getElementById("brainStatus");
  try {
    const res = await fetch("./weights.json", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const arch = data.meta?.architecture;
    if (!arch || arch[0] !== 7) {
      throw new Error("Outdated weights.json — re-run python3 train.py");
    }
    fishBrain = new NeuralBrain(data.fish);
    dolphinBrain = new NeuralBrain(data.dolphin);
    const gens = data.meta?.generations ?? "?";
    statusEl.textContent = `Evolved brains loaded (${gens} co-evolution generations)`;
    statusEl.classList.remove("warn");
  } catch (err) {
    statusEl.textContent = err.message || "weights.json not loaded — run train.py";
    statusEl.classList.add("warn");
  }
}

// --- Smooth Curve Helper ---
function drawSmoothClosedCurve(points) {
  const n = points.length;
  const last = points[n - 1];
  const first = points[0];
  ctx.beginPath();
  ctx.moveTo((last.x + first.x) / 2, (last.y + first.y) / 2);
  for (let i = 0; i < n; i++) {
    const curr = points[i];
    const next = points[(i + 1) % n];
    ctx.quadraticCurveTo(
      curr.x,
      curr.y,
      (curr.x + next.x) / 2,
      (curr.y + next.y) / 2
    );
  }
  ctx.closePath();
}

// --- Procedural Spine Creature ---
class SpineCreature {
  constructor(x, y, angle, radii, segLen, maxBend, waveAmp, waveFreq, minSpeed, maxSpeed) {
    this.radii = radii;
    this.segLen = segLen;
    this.maxBend = maxBend;
    this.waveAmp = waveAmp;
    this.waveFreq = waveFreq;
    this.minSpeed = minSpeed;
    this.maxSpeed = maxSpeed;

    this.angle = angle;
    this.speed = (minSpeed + maxSpeed) * 0.6;
    this.swimPhase = Math.random() * Math.PI * 2;
    this.alive = true;

    this.joints = [];
    this.angles = [];
    for (let i = 0; i < radii.length; i++) {
      this.joints.push({
        x: x - Math.cos(angle) * segLen * i,
        y: y - Math.sin(angle) * segLen * i,
      });
      this.angles.push(angle);
    }
  }

  get x() {
    return this.joints[0].x;
  }
  get y() {
    return this.joints[0].y;
  }

  sense(tx, ty) {
    const dx = tx - this.x;
    const dy = ty - this.y;
    const dist = Math.hypot(dx, dy);
    const rel = wrapAngle(Math.atan2(dy, dx) - this.angle);
    const prox = 1 - Math.min(dist, SENSE_RANGE) / SENSE_RANGE;
    return [
      Math.sin(rel),
      Math.cos(rel),
      prox,
      (2 * this.x) / WIDTH - 1,
      (2 * this.y) / HEIGHT - 1,
      Math.cos(this.angle),
      Math.sin(this.angle),
    ];
  }

  applyAction(turn, thrust) {
    this.angle = wrapAngle(this.angle + clamp(turn, -1, 1) * TURN_RATE);
    const targetSpeed = this.minSpeed + clamp(thrust, 0, 1) * (this.maxSpeed - this.minSpeed);
    this.speed += (targetSpeed - this.speed) * 0.35;

    const nx = this.joints[0].x + Math.cos(this.angle) * this.speed;
    const ny = this.joints[0].y + Math.sin(this.angle) * this.speed;

    // Smooth boundary curve & wall-gliding (matches train.py — zero instant flips)
    const span = WALL_BUFFER - WALL_PAD;
    let pushX = 0;
    let pushY = 0;

    if (nx < WALL_BUFFER) {
      const t = clamp((WALL_BUFFER - nx) / span, 0, 1);
      pushX += t * t * 0.95;
    } else if (nx > WIDTH - WALL_BUFFER) {
      const t = clamp((nx - (WIDTH - WALL_BUFFER)) / span, 0, 1);
      pushX -= t * t * 0.95;
    }

    if (ny < WALL_BUFFER) {
      const t = clamp((WALL_BUFFER - ny) / span, 0, 1);
      pushY += t * t * 0.95;
    } else if (ny > HEIGHT - WALL_BUFFER) {
      const t = clamp((ny - (HEIGHT - WALL_BUFFER)) / span, 0, 1);
      pushY -= t * t * 0.95;
    }

    if (pushX !== 0 || pushY !== 0) {
      let vx = Math.cos(this.angle);
      let vy = Math.sin(this.angle);

      // Bank smoothly toward tank center if approaching a wall head-on
      if (pushX !== 0 && vx * pushX < 0 && Math.abs(vy) < 0.35) {
        vy += (ny < HEIGHT * 0.5 ? 0.45 : -0.45) * Math.min(1, Math.abs(pushX));
      }
      if (pushY !== 0 && vy * pushY < 0 && Math.abs(vx) < 0.35) {
        vx += (nx < WIDTH * 0.5 ? 0.45 : -0.45) * Math.min(1, Math.abs(pushY));
      }

      const desired = Math.atan2(vy + pushY, vx + pushX);
      const diff = wrapAngle(desired - this.angle);
      this.angle = wrapAngle(this.angle + clamp(diff, -0.16, 0.16));
    }

    this.joints[0].x = clamp(nx, WALL_PAD, WIDTH - WALL_PAD);
    this.joints[0].y = clamp(ny, WALL_PAD, HEIGHT - WALL_PAD);
    this.angles[0] = this.angle;

    // Distance + bend-constrained spine chain
    for (let i = 1; i < this.joints.length; i++) {
      const prev = this.joints[i - 1];
      const curr = this.joints[i];
      const targetAng = Math.atan2(prev.y - curr.y, prev.x - curr.x);
      const diff = wrapAngle(targetAng - this.angles[i - 1]);
      const clamped = wrapAngle(
        this.angles[i - 1] + clamp(diff, -this.maxBend, this.maxBend)
      );
      this.angles[i] = clamped;
      curr.x = prev.x - Math.cos(clamped) * this.segLen;
      curr.y = prev.y - Math.sin(clamped) * this.segLen;
    }

    this.swimPhase += this.speed * this.waveFreq;
  }

  getAnimatedJoints() {
    const n = this.joints.length;
    return this.joints.map((p, i) => {
      const t = i / (n - 1);
      const perp = this.angles[i] + Math.PI / 2;
      const sway = Math.sin(this.swimPhase - i * 0.65) * (t * t) * this.waveAmp;
      return {
        x: p.x + Math.cos(perp) * sway,
        y: p.y + Math.sin(perp) * sway,
        angle: this.angles[i],
      };
    });
  }
}

// --- Dolphin (Dolfih) ---
class Dolphin extends SpineCreature {
  constructor(x, y, isPlayer = false) {
    const radii = [2.4, 4.2, 10.0, 13.5, 13.0, 10.8, 8.0, 5.5, 3.6, 2.3];
    super(
      x,
      y,
      Math.random() * Math.PI * 2,
      radii,
      8.0,
      0.32,
      8.2,
      0.068,
      DOLPHIN_MIN_SPEED,
      DOLPHIN_MAX_SPEED
    );
    this.isPlayer = isPlayer;
  }

  update(school) {
    if (this.isPlayer) {
      const { turn, thrust } = getPlayerControls();
      this.applyAction(turn, thrust);
      return;
    }

    let nearest = null;
    let minDist = Infinity;
    for (const f of school) {
      if (!f.alive) continue;
      const d = Math.hypot(f.x - this.x, f.y - this.y);
      if (d < minDist) {
        minDist = d;
        nearest = f;
      }
    }

    if (nearest) {
      const { turn, thrust } = dolphinBrain.forward(this.sense(nearest.x, nearest.y));
      this.applyAction(turn, thrust);
    } else {
      this.applyAction(0, 0.5);
    }
  }

  draw() {
    if (sprites.dolphin.loaded) {
      ctx.save();
      ctx.translate(this.x, this.y);
      ctx.rotate(this.angle);
      ctx.drawImage(sprites.dolphin.img, -46, -24, 92, 48);
      ctx.restore();
      return;
    }

    const pts = this.getAnimatedJoints();
    const n = pts.length;

    const pec = pts[3];
    const finSpread = 0.08 * Math.sin(this.swimPhase);
    for (const side of [-1, 1]) {
      ctx.save();
      ctx.translate(pec.x, pec.y);
      ctx.rotate(pec.angle + side * (1.95 + finSpread));
      ctx.fillStyle = "#487696";
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.quadraticCurveTo(14, side * -5, 26, side * -1);
      ctx.quadraticCurveTo(14, side * 7, 0, side * 6);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    const tail = pts[n - 1];
    ctx.save();
    ctx.translate(tail.x, tail.y);
    ctx.rotate(tail.angle);
    ctx.fillStyle = "#44708f";
    ctx.beginPath();
    ctx.moveTo(2, 0);
    ctx.quadraticCurveTo(-8, -14, -17, -21);
    ctx.quadraticCurveTo(-11, -6, -9, 0);
    ctx.quadraticCurveTo(-11, 6, -17, 21);
    ctx.quadraticCurveTo(-8, 14, 2, 0);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    const leftPts = [];
    const rightPts = [];
    for (let i = 0; i < n; i++) {
      const a = pts[i].angle;
      const r = this.radii[i];
      leftPts.push({
        x: pts[i].x + Math.cos(a + Math.PI / 2) * r,
        y: pts[i].y + Math.sin(a + Math.PI / 2) * r,
      });
      rightPts.push({
        x: pts[i].x + Math.cos(a - Math.PI / 2) * r,
        y: pts[i].y + Math.sin(a - Math.PI / 2) * r,
      });
    }
    const snout = {
      x: pts[0].x + Math.cos(pts[0].angle) * 6,
      y: pts[0].y + Math.sin(pts[0].angle) * 6,
    };

    const grad = ctx.createLinearGradient(pts[0].x, pts[0].y, tail.x, tail.y);
    grad.addColorStop(0, "#85b8d9");
    grad.addColorStop(0.45, "#5e90b3");
    grad.addColorStop(1, "#3d6987");

    drawSmoothClosedCurve([snout, ...leftPts, ...rightPts.reverse()]);
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(pts[1].x, pts[1].y);
    for (let i = 2; i < n - 2; i++) ctx.lineTo(pts[i].x, pts[i].y);
    ctx.strokeStyle = "rgba(215, 243, 255, 0.3)";
    ctx.lineWidth = 4;
    ctx.lineCap = "round";
    ctx.stroke();

    const bend = wrapAngle(pts[4].angle - pts[3].angle);
    const d4 = pts[4];
    const d5 = pts[5];
    const perp = d4.angle + Math.PI / 2;
    const shift = clamp(bend * 18, -7, 7);

    ctx.fillStyle = "#365c78";
    ctx.beginPath();
    ctx.moveTo(d4.x + Math.cos(d4.angle) * 6, d4.y + Math.sin(d4.angle) * 6);
    ctx.quadraticCurveTo(
      d4.x + Math.cos(perp) * shift,
      d4.y + Math.sin(perp) * shift,
      d5.x - Math.cos(d5.angle) * 10 + Math.cos(perp) * shift * 1.4,
      d5.y - Math.sin(d5.angle) * 10 + Math.sin(perp) * shift * 1.4
    );
    ctx.lineTo(d5.x - Math.cos(d5.angle) * 2, d5.y - Math.sin(d5.angle) * 2);
    ctx.closePath();
    ctx.fill();

    const head = pts[2];
    for (const side of [-1, 1]) {
      const ex = head.x + Math.cos(head.angle + side * 1.15) * 7.2;
      const ey = head.y + Math.sin(head.angle + side * 1.15) * 7.2;
      ctx.fillStyle = "#081524";
      ctx.beginPath();
      ctx.arc(ex, ey, 1.8, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

// --- Fish (Fih) with Natural Boids Schooling ---
const FISH_PALETTES = [
  { body: "#4ce0ff", fin: "rgba(130, 240, 255, 0.6)" },
  { body: "#ff924c", fin: "rgba(255, 190, 120, 0.65)" },
  { body: "#6ef3b3", fin: "rgba(155, 255, 210, 0.6)" },
  { body: "#74b9ff", fin: "rgba(165, 215, 255, 0.6)" },
];
const PLAYER_FISH_PALETTE = {
  body: "#ffe066",
  fin: "rgba(255, 245, 175, 0.85)",
};

class Fish extends SpineCreature {
  constructor(x, y, isPlayer = false) {
    const radii = [2.2, 5.2, 5.4, 3.8, 2.0, 0.9];
    // Slight per-fish speed variance (±4%) prevents identical clone stacking
    const speedJitter = isPlayer ? 1.0 : 0.96 + Math.random() * 0.08;
    super(
      x,
      y,
      Math.random() * Math.PI * 2,
      radii,
      4.4,
      0.45,
      4.6,
      0.13,
      FISH_MIN_SPEED * speedJitter,
      FISH_MAX_SPEED * speedJitter
    );
    this.isPlayer = isPlayer;
    this.palette = isPlayer
      ? PLAYER_FISH_PALETTE
      : FISH_PALETTES[Math.floor(Math.random() * FISH_PALETTES.length)];
  }

  computeSchooling(school, dolphin) {
    const SEP_RADIUS = 32;
    const ALIGN_RADIUS = 78;
    const COH_RADIUS = 95;

    let sepX = 0;
    let sepY = 0;
    let alignX = 0;
    let alignY = 0;
    let alignCount = 0;
    let cohX = 0;
    let cohY = 0;
    let cohCount = 0;

    for (const other of school) {
      if (other === this || !other.alive) continue;
      const dx = this.x - other.x;
      const dy = this.y - other.y;
      const d = Math.hypot(dx, dy);

      if (d < 0.001) {
        sepX += (Math.random() - 0.5) * 2;
        sepY += (Math.random() - 0.5) * 2;
        continue;
      }

      if (d < SEP_RADIUS) {
        const push = (SEP_RADIUS - d) / SEP_RADIUS;
        sepX += (dx / d) * push;
        sepY += (dy / d) * push;
      }
      if (d < ALIGN_RADIUS) {
        alignX += Math.cos(other.angle);
        alignY += Math.sin(other.angle);
        alignCount++;
      }
      if (d < COH_RADIUS) {
        cohX += other.x;
        cohY += other.y;
        cohCount++;
      }
    }

    // Threat factor: 0 when safe -> 1 when dolphin closes in (fountain split)
    const predDist = Math.hypot(dolphin.x - this.x, dolphin.y - this.y);
    const panic = clamp(1 - (predDist - 85) / 145, 0, 1);

    // Keep separation strong even in panic so fish split cleanly instead of clumping
    let vecX = sepX * 2.1;
    let vecY = sepY * 2.1;

    const calm = 1 - panic * 0.75;
    if (alignCount > 0) {
      vecX += (alignX / alignCount) * 0.85 * calm;
      vecY += (alignY / alignCount) * 0.85 * calm;
    }
    if (cohCount > 0) {
      const toCx = cohX / cohCount - this.x;
      const toCy = cohY / cohCount - this.y;
      const cDist = Math.hypot(toCx, toCy);
      if (cDist > SEP_RADIUS) {
        vecX += (toCx / cDist) * 0.45 * calm;
        vecY += (toCy / cDist) * 0.45 * calm;
      }
    }

    const mag = Math.hypot(vecX, vecY);
    if (mag < 0.01) return { turn: 0, weight: 0 };

    const desiredAngle = Math.atan2(vecY, vecX);
    const turn = clamp(wrapAngle(desiredAngle - this.angle) / 1.1, -1, 1);
    const weight = clamp(mag * 0.32, 0, 0.55 - panic * 0.2);
    return { turn, weight };
  }

  update(dolphin, school) {
    if (!this.alive) return;
    if (this.isPlayer) {
      const { turn, thrust } = getPlayerControls();
      this.applyAction(turn, thrust);
      return;
    }

    const nn = fishBrain.forward(this.sense(dolphin.x, dolphin.y));
    const boid = this.computeSchooling(school, dolphin);
    const blendedTurn = nn.turn * (1 - boid.weight) + boid.turn * boid.weight;
    this.applyAction(blendedTurn, nn.thrust);
  }

  draw(time) {
    if (!this.alive) return;

    if (this.isPlayer) {
      const pulse = 15 + Math.sin(time * 6) * 2.5;
      ctx.save();
      ctx.strokeStyle = "rgba(255, 232, 115, 0.72)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(this.joints[1].x, this.joints[1].y, pulse, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    if (sprites.fish.loaded) {
      ctx.save();
      ctx.translate(this.x, this.y);
      ctx.rotate(this.angle);
      ctx.drawImage(sprites.fish.img, -16, -10, 32, 20);
      ctx.restore();
      return;
    }

    const pts = this.getAnimatedJoints();
    const n = pts.length;

    const tail = pts[n - 1];
    ctx.save();
    ctx.translate(tail.x, tail.y);
    ctx.rotate(tail.angle);
    ctx.fillStyle = this.palette.fin;
    ctx.beginPath();
    ctx.moveTo(1, 0);
    ctx.lineTo(-10, -7);
    ctx.lineTo(-6, 0);
    ctx.lineTo(-10, 7);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    const mid = pts[1];
    for (const side of [-1, 1]) {
      ctx.save();
      ctx.translate(mid.x, mid.y);
      ctx.rotate(mid.angle + side * 2.0);
      ctx.fillStyle = this.palette.fin;
      ctx.beginPath();
      ctx.ellipse(4, 0, 5, 2, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    const leftPts = [];
    const rightPts = [];
    for (let i = 0; i < n; i++) {
      const a = pts[i].angle;
      const r = this.radii[i];
      leftPts.push({
        x: pts[i].x + Math.cos(a + Math.PI / 2) * r,
        y: pts[i].y + Math.sin(a + Math.PI / 2) * r,
      });
      rightPts.push({
        x: pts[i].x + Math.cos(a - Math.PI / 2) * r,
        y: pts[i].y + Math.sin(a - Math.PI / 2) * r,
      });
    }
    const nose = {
      x: pts[0].x + Math.cos(pts[0].angle) * 3,
      y: pts[0].y + Math.sin(pts[0].angle) * 3,
    };

    drawSmoothClosedCurve([nose, ...leftPts, ...rightPts.reverse()]);
    ctx.fillStyle = this.palette.body;
    ctx.fill();
  }
}

// --- Collectible Food Pellets (Play as Fih Mode Only) ---
function createFoodPellet(avoidX = -999, avoidY = -999) {
  let x = 100;
  let y = 100;
  for (let tries = 0; tries < 25; tries++) {
    x = 75 + Math.random() * (WIDTH - 150);
    y = 75 + Math.random() * (HEIGHT - 165);
    if (Math.hypot(x - avoidX, y - avoidY) > 130) break;
  }
  return {
    x,
    y,
    phase: Math.random() * Math.PI * 2,
    r: 4.5 + Math.random() * 1.5,
  };
}

function drawFoodPellets(pellets, time) {
  for (const f of pellets) {
    const bobY = f.y + Math.sin(time * 2.8 + f.phase) * 3.5;
    const pulse = 1 + Math.sin(time * 4.5 + f.phase) * 0.18;

    const glow = ctx.createRadialGradient(f.x, bobY, 1, f.x, bobY, f.r * 3.1 * pulse);
    glow.addColorStop(0, "rgba(255, 232, 120, 0.85)");
    glow.addColorStop(0.5, "rgba(255, 195, 75, 0.3)");
    glow.addColorStop(1, "rgba(255, 195, 75, 0)");
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(f.x, bobY, f.r * 3.1 * pulse, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#fff1a8";
    ctx.beginPath();
    ctx.arc(f.x, bobY, f.r * 0.85, 0, Math.PI * 2);
    ctx.fill();
  }
}

// --- Ocean Scenery & Particles ---
const kelp = Array.from({ length: 28 }, (_, i) => ({
  x: (i + 0.5) * (WIDTH / 28) + (Math.random() - 0.5) * 18,
  height: 55 + Math.random() * 80,
  phase: Math.random() * Math.PI * 2,
  width: 4.5 + Math.random() * 4.5,
  hue: 142 + Math.random() * 26,
}));

const bubbles = Array.from({ length: 34 }, () => ({
  x: Math.random() * WIDTH,
  y: Math.random() * HEIGHT,
  r: 1.5 + Math.random() * 3.2,
  speed: 0.35 + Math.random() * 0.75,
  wobble: Math.random() * Math.PI * 2,
}));

const splashes = [];
const floatingTexts = [];

function spawnSplash(x, y, color = "#a8ecff") {
  for (let i = 0; i < 10; i++) {
    const a = Math.random() * Math.PI * 2;
    const spd = 1 + Math.random() * 2.8;
    splashes.push({
      x,
      y,
      vx: Math.cos(a) * spd,
      vy: Math.sin(a) * spd,
      life: 1,
      r: 2 + Math.random() * 3,
      color,
    });
  }
}

function spawnFloatText(x, y, text, color = "#ffe066") {
  floatingTexts.push({ x, y, text, color, life: 1 });
}

function drawOcean(time) {
  const grad = ctx.createLinearGradient(0, 0, 0, HEIGHT);
  grad.addColorStop(0, "#127eb3");
  grad.addColorStop(0.5, "#0b4b7d");
  grad.addColorStop(1, "#062544");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, WIDTH, HEIGHT);

  for (let i = 0; i < 5; i++) {
    const x = 110 + i * 195 + Math.sin(time * 0.4 + i) * 30;
    const ray = ctx.createLinearGradient(x, 0, x + 90, HEIGHT * 0.78);
    ray.addColorStop(0, "rgba(175, 240, 255, 0.11)");
    ray.addColorStop(1, "rgba(175, 240, 255, 0)");
    ctx.fillStyle = ray;
    ctx.beginPath();
    ctx.moveTo(x - 30, 0);
    ctx.lineTo(x + 50, 0);
    ctx.lineTo(x + 155, HEIGHT * 0.8);
    ctx.lineTo(x + 20, HEIGHT * 0.8);
    ctx.closePath();
    ctx.fill();
  }

  ctx.strokeStyle = "rgba(200, 244, 255, 0.3)";
  ctx.lineWidth = 1;
  for (const b of bubbles) {
    b.y -= b.speed;
    if (b.y < -10) {
      b.y = HEIGHT + 10;
      b.x = Math.random() * WIDTH;
    }
    const bx = b.x + Math.sin(time * 1.4 + b.wobble) * 4;
    ctx.beginPath();
    ctx.arc(bx, b.y, b.r, 0, Math.PI * 2);
    ctx.stroke();
  }

  ctx.fillStyle = "rgba(4, 26, 48, 0.6)";
  ctx.beginPath();
  ctx.moveTo(0, HEIGHT);
  for (let x = 0; x <= WIDTH; x += 60) {
    ctx.lineTo(x, HEIGHT - 16 - Math.sin(x * 0.012) * 8);
  }
  ctx.lineTo(WIDTH, HEIGHT);
  ctx.closePath();
  ctx.fill();

  for (const k of kelp) {
    const sway = Math.sin(time * 1.6 + k.phase) * 18;
    ctx.strokeStyle = `hsla(${k.hue}, 58%, 38%, 0.78)`;
    ctx.lineWidth = k.width;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(k.x, HEIGHT + 6);
    ctx.quadraticCurveTo(
      k.x + sway * 0.5,
      HEIGHT - k.height * 0.5,
      k.x + sway,
      HEIGHT - k.height
    );
    ctx.stroke();
  }
}

function updateAndDrawEffects() {
  for (let i = splashes.length - 1; i >= 0; i--) {
    const p = splashes[i];
    p.x += p.vx;
    p.y += p.vy;
    p.vx *= 0.94;
    p.vy *= 0.94;
    p.life -= 0.035;
    if (p.life <= 0) {
      splashes.splice(i, 1);
      continue;
    }
    ctx.globalAlpha = p.life;
    ctx.fillStyle = p.color;
    ctx.beginPath();
    ctx.arc(p.x, p.y, p.r * p.life, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.font = "700 14px -apple-system, BlinkMacSystemFont, sans-serif";
  ctx.textAlign = "center";
  for (let i = floatingTexts.length - 1; i >= 0; i--) {
    const ft = floatingTexts[i];
    ft.y -= 0.9;
    ft.life -= 0.025;
    if (ft.life <= 0) {
      floatingTexts.splice(i, 1);
      continue;
    }
    ctx.globalAlpha = ft.life;
    ctx.fillStyle = ft.color;
    ctx.fillText(ft.text, ft.x, ft.y);
  }
  ctx.globalAlpha = 1;
}

// --- Game State & Mode Management ---
const state = {
  mode: "menu", // "menu" | "dolphin" | "fish" | "end" | "quit"
  lastPlayMode: "dolphin",
  dolphin: null,
  school: [],
  playerFish: null,
  foodPellets: [],
  foodCollected: 0,
  eaten: 0,
  elapsed: 0,
};

const hudEl = document.getElementById("hud");
const hudModeEl = document.getElementById("hudMode");
const hudPrimaryEl = document.getElementById("hudPrimary");
const hudSecondaryEl = document.getElementById("hudSecondary");
const hudTertiaryEl = document.getElementById("hudTertiary");
const menuOverlay = document.getElementById("menuOverlay");
const endOverlay = document.getElementById("endOverlay");
const quitOverlay = document.getElementById("quitOverlay");

function spawnWorld(mode) {
  const dx = WIDTH * 0.25;
  const dy = HEIGHT * 0.5;
  state.dolphin = new Dolphin(dx, dy, mode === "dolphin");
  state.school = [];
  state.playerFish = null;
  state.foodPellets = [];
  state.foodCollected = 0;
  state.eaten = 0;
  state.elapsed = 0;
  splashes.length = 0;
  floatingTexts.length = 0;

  for (let i = 0; i < SCHOOL_SIZE; i++) {
    let x, y;
    for (let tries = 0; tries < 25; tries++) {
      x = 70 + Math.random() * (WIDTH - 140);
      y = 70 + Math.random() * (HEIGHT - 140);
      if (Math.hypot(x - dx, y - dy) > 200) break;
    }
    const isPlayer = mode === "fish" && i === 0;
    const fish = new Fish(x, y, isPlayer);
    if (isPlayer) state.playerFish = fish;
    state.school.push(fish);
  }

  // Spawn collectible food ONLY in Play as Fih mode
  if (mode === "fish") {
    for (let i = 0; i < FOOD_COUNT; i++) {
      state.foodPellets.push(createFoodPellet(state.playerFish.x, state.playerFish.y));
    }
  }
}

function startMode(mode) {
  state.mode = mode;
  state.lastPlayMode = mode;
  spawnWorld(mode);
  menuOverlay.classList.add("hidden");
  endOverlay.classList.add("hidden");
  quitOverlay.classList.add("hidden");
  hudEl.classList.add("visible");
  hudModeEl.textContent = mode === "dolphin" ? "Playing as Dolfih" : "Playing as Fih";

  if (mode === "fish") {
    hudPrimaryEl.classList.add("food");
    hudTertiaryEl.classList.remove("hidden");
  } else {
    hudPrimaryEl.classList.remove("food");
    hudTertiaryEl.classList.add("hidden");
  }
}

function showMenu() {
  state.mode = "menu";
  spawnWorld("menu");
  hudEl.classList.remove("visible");
  endOverlay.classList.add("hidden");
  quitOverlay.classList.add("hidden");
  menuOverlay.classList.remove("hidden");
}

function endRound(title, statText, detailText) {
  state.mode = "end";
  hudEl.classList.remove("visible");
  document.getElementById("endTitle").textContent = title;
  document.getElementById("endStat").textContent = statText;
  document.getElementById("endDetail").textContent = detailText;
  endOverlay.classList.remove("hidden");
}

// Button hooks
document.getElementById("btnPlayDolphin").addEventListener("click", () => startMode("dolphin"));
document.getElementById("btnPlayFish").addEventListener("click", () => startMode("fish"));
document.getElementById("btnPlayAgain").addEventListener("click", () => startMode(state.lastPlayMode));
document.getElementById("btnBackMenu").addEventListener("click", showMenu);
document.getElementById("btnHudMenu").addEventListener("click", showMenu);
document.getElementById("btnReopen").addEventListener("click", showMenu);
document.getElementById("btnQuit").addEventListener("click", () => {
  state.mode = "quit";
  menuOverlay.classList.add("hidden");
  quitOverlay.classList.remove("hidden");
  window.close();
});

// --- Main Loop ---
let lastTime = performance.now();
spawnWorld("menu");
loadWeights();

function tick(now) {
  const dt = Math.min((now - lastTime) / 1000, 0.05);
  lastTime = now;
  const timeSec = now * 0.001;

  drawOcean(timeSec);

  if (state.mode !== "quit") {
    state.dolphin.update(state.school);
    for (const f of state.school) {
      f.update(state.dolphin, state.school);
    }

    // Check dolphin catches
    for (const f of state.school) {
      if (!f.alive) continue;
      if (Math.hypot(f.x - state.dolphin.x, f.y - state.dolphin.y) < EAT_RADIUS) {
        f.alive = false;
        state.eaten += 1;
        spawnSplash(f.x, f.y, f.palette.body);

        if (state.mode === "menu") {
          setTimeout(() => {
            if (state.mode === "menu") {
              const rx = 70 + Math.random() * (WIDTH - 140);
              const ry = 70 + Math.random() * (HEIGHT - 140);
              const idx = state.school.indexOf(f);
              if (idx !== -1) state.school[idx] = new Fish(rx, ry, false);
            }
          }, 900);
        }
      }
    }

    // Check food collection (Play as Fih mode only)
    if (state.mode === "fish" && state.playerFish && state.playerFish.alive) {
      for (let i = 0; i < state.foodPellets.length; i++) {
        const pellet = state.foodPellets[i];
        if (Math.hypot(pellet.x - state.playerFish.x, pellet.y - state.playerFish.y) < FOOD_PICKUP_RADIUS) {
          state.foodCollected += 1;
          spawnSplash(pellet.x, pellet.y, "#ffe066");
          spawnFloatText(pellet.x, pellet.y - 8, "+1", "#ffe066");
          state.foodPellets[i] = createFoodPellet(state.playerFish.x, state.playerFish.y);
        }
      }
    }

    // Active game mode rules & HUD
    if (state.mode === "dolphin") {
      state.elapsed += dt;
      const remaining = Math.max(0, DOLPHIN_ROUND_SECONDS - state.elapsed);
      const aliveCount = state.school.filter((f) => f.alive).length;

      hudPrimaryEl.innerHTML = `Eaten: <strong>${state.eaten}/${SCHOOL_SIZE}</strong>`;
      hudSecondaryEl.innerHTML = `Time Left: <strong>${remaining.toFixed(1)}s</strong>`;

      if (aliveCount === 0) {
        endRound(
          "Apex Hunter!",
          `${state.elapsed.toFixed(1)}s`,
          `You caught all ${SCHOOL_SIZE} evolved AI fih with ${remaining.toFixed(1)}s to spare.`
        );
      } else if (remaining <= 0) {
        endRound(
          "Time's Up",
          `${state.eaten} / ${SCHOOL_SIZE}`,
          `You caught ${state.eaten} evolved AI fih before the timer ran out.`
        );
      }
    } else if (state.mode === "fish") {
      state.elapsed += dt;
      const aliveCount = state.school.filter((f) => f.alive).length;

      hudPrimaryEl.innerHTML = `Food: <strong>${state.foodCollected}</strong>`;
      hudSecondaryEl.innerHTML = `Survived: <strong>${state.elapsed.toFixed(1)}s</strong>`;
      hudTertiaryEl.innerHTML = `School: <strong>${aliveCount}/${SCHOOL_SIZE}</strong>`;

      if (!state.playerFish.alive) {
        endRound(
          "Chomped!",
          `${state.foodCollected} Food`,
          `You survived ${state.elapsed.toFixed(1)}s while dodging the evolved AI dolfih.`
        );
      }
    }

    // Draw food (only present in fish mode), entities, and particle effects
    if (state.mode === "fish") {
      drawFoodPellets(state.foodPellets, timeSec);
    }
    for (const f of state.school) f.draw(timeSec);
    state.dolphin.draw();
    updateAndDrawEffects();
  }

  requestAnimationFrame(tick);
}

requestAnimationFrame(tick);