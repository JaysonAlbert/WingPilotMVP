const canvas = document.querySelector("#game");
const ctx = canvas.getContext("2d");
const video = document.querySelector("#webcam");
const overlay = document.querySelector("#overlay");
const overlayCtx = overlay.getContext("2d");

const startBtn = document.querySelector("#startBtn");
const calibrateBtn = document.querySelector("#calibrateBtn");
const pauseBtn = document.querySelector("#pauseBtn");
const poseStatus = document.querySelector("#poseStatus");
const bankMeter = document.querySelector("#bankMeter");
const liftMeter = document.querySelector("#liftMeter");

const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task";
const MEDIAPIPE_VERSION = "0.10.35";
const MEDIAPIPE_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}`;

const landmarkIndex = {
  leftShoulder: 11,
  rightShoulder: 12,
  leftElbow: 13,
  rightElbow: 14,
  leftWrist: 15,
  rightWrist: 16,
};

let poseLandmarker;
let FilesetResolver;
let PoseLandmarker;
let stream;
let running = false;
let paused = false;
let lastVideoTime = -1;
let lastFrameTime = performance.now();
let latestPose = null;
let bank = 0;
let lift = 0;
let bankZero = 0;
let liftZero = 0;

const plane = {
  x: 0.5,
  y: 0.64,
  vx: 0,
  vy: 0,
  roll: 0,
  speed: 0.26,
  distance: 0,
};

const clouds = Array.from({ length: 18 }, (_, i) => ({
  x: Math.random(),
  y: Math.random() * 1.25 - 0.2,
  r: Math.random() * 34 + 28,
  layer: Math.random() * 0.45 + 0.55,
  seed: i * 137,
}));

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function resizeCanvas() {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

async function createPoseLandmarker() {
  poseStatus.textContent = "加载中";
  if (!FilesetResolver || !PoseLandmarker) {
    const mediapipe = await import(`${MEDIAPIPE_BASE}/vision_bundle.mjs`);
    FilesetResolver = mediapipe.FilesetResolver;
    PoseLandmarker = mediapipe.PoseLandmarker;
  }

  const vision = await FilesetResolver.forVisionTasks(
    `${MEDIAPIPE_BASE}/wasm`,
  );

  poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: MODEL_URL,
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numPoses: 1,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
}

async function startCamera() {
  startBtn.disabled = true;
  startBtn.textContent = "启动中";

  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("当前浏览器不支持摄像头 API");
  }

  if (!poseLandmarker) {
    await createPoseLandmarker();
  }

  stream = await navigator.mediaDevices.getUserMedia({
    video: {
      width: { ideal: 640 },
      height: { ideal: 480 },
      facingMode: "user",
    },
    audio: false,
  });

  video.srcObject = stream;
  await video.play();

  running = true;
  paused = false;
  poseStatus.textContent = "寻找姿态";
  startBtn.textContent = "已启动";
  calibrateBtn.disabled = false;
  pauseBtn.disabled = false;
  pauseBtn.textContent = "暂停";
}

function usable(point) {
  return point && (point.visibility ?? 1) > 0.52;
}

function updatePoseControls(landmarks) {
  const ls = landmarks[landmarkIndex.leftShoulder];
  const rs = landmarks[landmarkIndex.rightShoulder];
  const le = landmarks[landmarkIndex.leftElbow];
  const re = landmarks[landmarkIndex.rightElbow];
  const lw = landmarks[landmarkIndex.leftWrist];
  const rw = landmarks[landmarkIndex.rightWrist];

  if (![ls, rs, le, re, lw, rw].every(usable)) {
    poseStatus.textContent = "姿态不完整";
    return;
  }

  const shoulderSpan = Math.max(0.12, Math.abs(rs.x - ls.x));
  const leftArm = (ls.y - lw.y) / shoulderSpan;
  const rightArm = (rs.y - rw.y) / shoulderSpan;
  const rawBank = clamp((leftArm - rightArm - bankZero) * 1.05, -1, 1);
  const rawLift = clamp(((leftArm + rightArm) / 2 - liftZero) * 0.95, -1, 1);

  bank = lerp(bank, rawBank, 0.22);
  lift = lerp(lift, rawLift, 0.2);

  bankMeter.value = bank;
  liftMeter.value = lift;
  poseStatus.textContent = "飞行中";
  latestPose = landmarks;
}

function calibrate() {
  if (!latestPose) return;

  const ls = latestPose[landmarkIndex.leftShoulder];
  const rs = latestPose[landmarkIndex.rightShoulder];
  const lw = latestPose[landmarkIndex.leftWrist];
  const rw = latestPose[landmarkIndex.rightWrist];
  const shoulderSpan = Math.max(0.12, Math.abs(rs.x - ls.x));
  const leftArm = (ls.y - lw.y) / shoulderSpan;
  const rightArm = (rs.y - rw.y) / shoulderSpan;

  bankZero = leftArm - rightArm;
  liftZero = (leftArm + rightArm) / 2;
  poseStatus.textContent = "已校准";
}

function drawOverlay() {
  overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
  if (!latestPose) return;

  const points = latestPose.map((p) => ({
    x: overlay.width - p.x * overlay.width,
    y: p.y * overlay.height,
    visible: usable(p),
  }));

  overlayCtx.lineWidth = 4;
  overlayCtx.lineCap = "round";
  overlayCtx.strokeStyle = "rgba(82, 199, 232, 0.92)";
  overlayCtx.fillStyle = "rgba(126, 224, 141, 0.95)";

  const bones = [
    ["leftShoulder", "leftElbow"],
    ["leftElbow", "leftWrist"],
    ["rightShoulder", "rightElbow"],
    ["rightElbow", "rightWrist"],
    ["leftShoulder", "rightShoulder"],
  ];

  for (const [a, b] of bones) {
    const pa = points[landmarkIndex[a]];
    const pb = points[landmarkIndex[b]];
    if (!pa.visible || !pb.visible) continue;
    overlayCtx.beginPath();
    overlayCtx.moveTo(pa.x, pa.y);
    overlayCtx.lineTo(pb.x, pb.y);
    overlayCtx.stroke();
  }

  for (const key of Object.values(landmarkIndex)) {
    const p = points[key];
    if (!p.visible) continue;
    overlayCtx.beginPath();
    overlayCtx.arc(p.x, p.y, 5, 0, Math.PI * 2);
    overlayCtx.fill();
  }
}

function updateGame(dt) {
  const keyboardBank = (keys.ArrowLeft ? -1 : 0) + (keys.ArrowRight ? 1 : 0);
  const keyboardLift = (keys.ArrowUp ? 1 : 0) + (keys.ArrowDown ? -1 : 0);
  const controlBank = keyboardBank || bank;
  const controlLift = keyboardLift || lift;

  plane.vx = lerp(plane.vx, controlBank * 0.24, 0.07);
  plane.vy = lerp(plane.vy, -controlLift * 0.18, 0.08);
  plane.x = clamp(plane.x + plane.vx * dt, 0.08, 0.92);
  plane.y = clamp(plane.y + plane.vy * dt, 0.22, 0.76);
  plane.roll = lerp(plane.roll, controlBank * 0.46, 0.1);
  plane.distance += plane.speed * dt * 100;

  for (const cloud of clouds) {
    cloud.y += dt * plane.speed * cloud.layer;
    if (cloud.y > 1.18) {
      cloud.x = Math.random();
      cloud.y = -0.18 - Math.random() * 0.28;
      cloud.r = Math.random() * 34 + 28;
      cloud.layer = Math.random() * 0.45 + 0.55;
    }
  }
}

function drawCloud(x, y, r) {
  ctx.fillStyle = "rgba(255, 255, 255, 0.82)";
  ctx.beginPath();
  ctx.arc(x - r * 0.52, y + r * 0.1, r * 0.44, 0, Math.PI * 2);
  ctx.arc(x - r * 0.12, y - r * 0.14, r * 0.58, 0, Math.PI * 2);
  ctx.arc(x + r * 0.42, y + r * 0.04, r * 0.48, 0, Math.PI * 2);
  ctx.rect(x - r * 0.75, y + r * 0.05, r * 1.5, r * 0.48);
  ctx.fill();
}

function drawPlane(x, y, size, roll) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(roll - Math.PI / 2);

  ctx.fillStyle = "#f5f8ff";
  ctx.strokeStyle = "rgba(8, 13, 22, 0.45)";
  ctx.lineWidth = 2;

  ctx.beginPath();
  ctx.moveTo(size * 1.12, 0);
  ctx.lineTo(-size * 0.82, -size * 0.26);
  ctx.lineTo(-size * 0.6, 0);
  ctx.lineTo(-size * 0.82, size * 0.26);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#52c7e8";
  ctx.beginPath();
  ctx.moveTo(size * 0.08, 0);
  ctx.lineTo(-size * 0.42, -size * 0.95);
  ctx.lineTo(-size * 0.18, 0);
  ctx.lineTo(-size * 0.42, size * 0.95);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#f5bd45";
  ctx.beginPath();
  ctx.arc(size * 0.5, 0, size * 0.12, 0, Math.PI * 2);
  ctx.fill();

  ctx.restore();
}

function drawGame() {
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;

  const sky = ctx.createLinearGradient(0, 0, 0, h);
  sky.addColorStop(0, "#18456f");
  sky.addColorStop(0.58, "#65b9dc");
  sky.addColorStop(1, "#88c3a3");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, h);

  const runwayOffset = (plane.distance * 0.9) % 90;
  ctx.strokeStyle = "rgba(255, 255, 255, 0.18)";
  ctx.lineWidth = 1;
  for (let i = -1; i < 10; i += 1) {
    const y = i * 90 + runwayOffset;
    const spread = (y / h) * w * 0.46;
    ctx.beginPath();
    ctx.moveTo(w * 0.5 - spread, y);
    ctx.lineTo(w * 0.5 + spread, y);
    ctx.stroke();
  }

  ctx.strokeStyle = "rgba(25, 75, 62, 0.42)";
  ctx.lineWidth = 2;
  for (const x of [0.18, 0.32, 0.68, 0.82]) {
    ctx.beginPath();
    ctx.moveTo(w * 0.5, 0);
    ctx.lineTo(w * x, h);
    ctx.stroke();
  }

  for (const cloud of clouds) {
    drawCloud(cloud.x * w, cloud.y * h, cloud.r);
  }

  const px = plane.x * w;
  const py = plane.y * h;
  drawPlane(px, py, Math.min(w, h) * 0.082, plane.roll);

  ctx.fillStyle = "rgba(5, 8, 14, 0.42)";
  ctx.font = "700 15px Inter, system-ui, sans-serif";
  ctx.fillText(`${Math.floor(plane.distance)} m`, w - 92, 34);
}

function predictPose() {
  if (!running || paused || !poseLandmarker || video.readyState < 2) return;

  if (video.currentTime !== lastVideoTime) {
    const result = poseLandmarker.detectForVideo(video, performance.now());
    lastVideoTime = video.currentTime;

    if (result.landmarks?.[0]) {
      updatePoseControls(result.landmarks[0]);
    } else {
      poseStatus.textContent = "寻找姿态";
      latestPose = null;
    }
  }
}

function tick(now) {
  const dt = Math.min(0.04, (now - lastFrameTime) / 1000);
  lastFrameTime = now;

  predictPose();
  if (!paused) updateGame(dt);
  drawGame();
  drawOverlay();

  requestAnimationFrame(tick);
}

const keys = {};
window.addEventListener("keydown", (event) => {
  keys[event.key] = true;
});
window.addEventListener("keyup", (event) => {
  keys[event.key] = false;
});

startBtn.addEventListener("click", () => {
  startCamera().catch((error) => {
    console.error(error);
    if (error.name === "NotAllowedError") {
      poseStatus.textContent = "摄像头权限被拒绝";
      startBtn.textContent = "重试授权";
    } else if (error.name === "NotFoundError") {
      poseStatus.textContent = "未找到摄像头";
      startBtn.textContent = "重试";
    } else if (error.name === "NotReadableError") {
      poseStatus.textContent = "摄像头被占用";
      startBtn.textContent = "重试";
    } else {
      poseStatus.textContent = "摄像头失败";
      startBtn.textContent = "重试";
    }
    startBtn.disabled = false;
  });
});

calibrateBtn.addEventListener("click", calibrate);
pauseBtn.addEventListener("click", () => {
  paused = !paused;
  pauseBtn.textContent = paused ? "继续" : "暂停";
  poseStatus.textContent = paused ? "暂停" : "飞行中";
});

window.addEventListener("resize", resizeCanvas);
resizeCanvas();
requestAnimationFrame(tick);
