/*
  Face check on the phone, using face-api (runs inside the browser, no internet needed after first load).
  - load():           loads the 3 face models (about 7 MB, saved by the browser after first time)
  - startCamera(v):   opens the front camera in <video> v
  - liveness(v, cb):  asks the person to turn the head to one side and back (a printed photo cannot do this)
  - capture(v):       reads the face and returns { descriptor: [128 numbers], photo: "data:image/jpeg;base64,..." }
*/
(function () {
  "use strict";
  const MODEL_URL = (window.SFSS_BASE || "./") + "vendor/face-api/model";
  let loaded = null;
  let stream = null;

  function load() {
    if (loaded) return loaded;
    loaded = (async () => {
      if (!window.faceapi) throw new Error("Face program did not load. Refresh the page.");
      try {
        await faceapi.tf.setBackend("webgl");
      } catch (e) { /* fall back below */ }
      await faceapi.tf.ready();
      if (!faceapi.tf.getBackend()) {
        await faceapi.tf.setBackend("cpu");
        await faceapi.tf.ready();
      }
      await Promise.all([
        faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL),
        faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL),
        faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URL),
      ]);
    })();
    loaded.catch(() => { loaded = null; });
    return loaded;
  }

  async function startCamera(video) {
    stopCamera();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Camera is not available. Open this page in Chrome, using the https:// link.");
    }
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      });
    } catch (e) {
      if (e && (e.name === "NotAllowedError" || e.name === "SecurityError")) {
        throw new Error(/SFSSAttendanceApp|SFSSDuty/.test(navigator.userAgent)
          ? "Camera permission is off. Open phone Settings > Apps > SFSS Duty > Permissions > Camera > Allow."
          : "Camera permission is blocked. Tap the lock icon near the address bar > Permissions > Camera > Allow. Then refresh.");
      }
      throw new Error("Could not open the camera. Close other camera apps and try again.");
    }
    video.srcObject = stream;
    video.setAttribute("playsinline", "");
    video.muted = true;
    await video.play().catch(() => {});
    await new Promise((resolve) => {
      if (video.readyState >= 2 && video.videoWidth) return resolve();
      video.onloadeddata = () => resolve();
      setTimeout(resolve, 3000);
    });
  }

  function stopCamera() {
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
  }

  const fastOpts = () => new faceapi.TinyFaceDetectorOptions({ inputSize: 224, scoreThreshold: 0.45 });
  const goodOpts = () => new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.5 });

  /* nose position between the two jaw edges: about 0.5 when looking straight */
  function turnRatio(landmarks) {
    const p = landmarks.positions;
    const left = p[0].x, right = p[16].x, nose = p[30].x;
    const w = right - left;
    if (Math.abs(w) < 1) return 0.5;
    return (nose - left) / w;
  }

  function faceCheck(det, video) {
    const box = det.detection.box;
    const vw = video.videoWidth || 640, vh = video.videoHeight || 480;
    const cx = (box.x + box.width / 2) / vw, cy = (box.y + box.height / 2) / vh;
    if (box.width / vw < 0.22) return "Come closer to the camera";
    if (cx < 0.22 || cx > 0.78 || cy < 0.18 || cy > 0.82) return "Keep your face in the middle";
    return "";
  }

  async function detectAll(video, opts) {
    return faceapi.detectAllFaces(video, opts).withFaceLandmarks();
  }

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  /*
    onStatus(text, good) is called with instructions for the person.
    Resolves when the head was turned to one side and brought back to the middle.
  */
  async function liveness(video, onStatus, opts) {
    opts = opts || {};
    const timeoutMs = opts.timeoutMs || 45000;
    const t0 = Date.now();
    let stage = 0;           // 0 = find face, 1 = wait for turn, 2 = wait for straight
    let straightFrames = 0;
    let baseline = 0.5;
    let goodStart = 0;
    while (Date.now() - t0 < timeoutMs) {
      if (opts.cancelled && opts.cancelled()) throw new Error("cancelled");
      const dets = await detectAll(video, fastOpts());
      if (dets.length === 0) {
        onStatus(stage === 1 ? "Turn your head slowly to one side" : "Show your face to the camera", false);
        await sleep(120);
        continue;
      }
      if (dets.length > 1) {
        onStatus("Only one person should be in the camera", false);
        stage = 0; goodStart = 0;
        await sleep(200);
        continue;
      }
      const det = dets[0];
      const r = turnRatio(det.landmarks);
      if (stage === 0) {
        const problem = faceCheck(det, video);
        if (problem) { onStatus(problem, false); goodStart = 0; await sleep(120); continue; }
        if (Math.abs(r - 0.5) > 0.12) { onStatus("Look straight at the camera", false); goodStart = 0; await sleep(120); continue; }
        if (!goodStart) goodStart = Date.now();
        onStatus("Hold still…", true);
        if (Date.now() - goodStart > 600) { baseline = r; stage = 1; }
      } else if (stage === 1) {
        onStatus("Now turn your head slowly to one side", true);
        if (Math.abs(r - baseline) > 0.16) { stage = 2; straightFrames = 0; }
      } else {
        onStatus("Good. Now look straight again", true);
        if (Math.abs(r - baseline) < 0.06 && !faceCheck(det, video)) {
          straightFrames += 1;
          if (straightFrames >= 2) return true;
        } else {
          straightFrames = 0;
        }
      }
      await sleep(80);
    }
    throw new Error("Time over. Please try again in good light.");
  }

  function framePhoto(video, box) {
    const vw = video.videoWidth, vh = video.videoHeight;
    let side = Math.max(box.width, box.height) * 1.7;
    let sx = box.x + box.width / 2 - side / 2;
    let sy = box.y + box.height / 2 - side * 0.55;
    sx = Math.max(0, Math.min(sx, vw - Math.min(side, vw)));
    sy = Math.max(0, Math.min(sy, vh - Math.min(side, vh)));
    const sw = Math.min(side, vw), sh = Math.min(side * 1.25, vh - sy);
    const outW = 240, outH = Math.round(240 * sh / sw);
    const c = document.createElement("canvas");
    c.width = outW; c.height = outH;
    c.getContext("2d").drawImage(video, sx, sy, sw, sh, 0, 0, outW, outH);
    let q = 0.72, url = c.toDataURL("image/jpeg", q);
    while (url.length > 120000 && q > 0.35) { q -= 0.12; url = c.toDataURL("image/jpeg", q); }
    return url;
  }

  /* Read the face now. Tries a few frames and keeps the clearest one. */
  async function capture(video) {
    let best = null;
    for (let i = 0; i < 4; i++) {
      const dets = await faceapi.detectAllFaces(video, goodOpts()).withFaceLandmarks().withFaceDescriptors();
      if (dets.length > 1) throw new Error("Only one person should be in the camera.");
      if (dets.length === 1 && Math.abs(turnRatio(dets[0].landmarks) - 0.5) < 0.12) {
        if (!best || dets[0].detection.score > best.detection.score) {
          best = dets[0];
          best.photo = framePhoto(video, dets[0].detection.box);
        }
        if (best.detection.score > 0.8) break;
      }
      await sleep(120);
    }
    if (!best) throw new Error("Face not clear. Look straight at the camera in good light.");
    return { descriptor: Array.from(best.descriptor).map((x) => Math.round(x * 1e6) / 1e6), photo: best.photo,
             score: best.detection.score };
  }

  window.FaceKit = { load, startCamera, stopCamera, liveness, capture, turnRatio };
})();
