const CLASS_LABELS = [
    { en: "T-shirt/top", uk: "Футболка / топ" },
    { en: "Trouser", uk: "Штани" },
    { en: "Pullover", uk: "Светр" },
    { en: "Dress", uk: "Сукня" },
    { en: "Coat", uk: "Пальто" },
    { en: "Sandal", uk: "Сандалі" },
    { en: "Shirt", uk: "Сорочка" },
    { en: "Sneaker", uk: "Кросівки" },
    { en: "Bag", uk: "Сумка" },
    { en: "Ankle boot", uk: "Черевики" },
  ];
  
  const MODEL_URL = "./model/model.json";
  
  const statusBadge = document.getElementById("statusBadge");
  const fileInput = document.getElementById("fileInput");
  const previewImg = document.getElementById("previewImg");
  const drawCanvas = document.getElementById("drawCanvas");
  const drawCtx = drawCanvas.getContext("2d");
  const clearCanvasBtn = document.getElementById("clearCanvasBtn");
  const predictCanvasBtn = document.getElementById("predictCanvasBtn");
  const modelInputCanvas = document.getElementById("modelInputCanvas");
  const modelInputCtx = modelInputCanvas.getContext("2d");
  const invertToggle = document.getElementById("invertToggle");
  const topLabelEl = document.querySelector(".top-result__label");
  const topConfEl = document.querySelector(".top-result__confidence");
  const predictionsList = document.getElementById("predictionsList");
  
  const tabs = document.querySelectorAll(".tab");
  const uploadPanel = document.getElementById("uploadPanel");
  const drawPanel = document.getElementById("drawPanel");
  
  let model = null;
  let modelKind = null;
  let activeMode = "upload";
  let isDrawing = false;
  let lastSource = null;
  
  function setStatus(text, kind) {
    statusBadge.textContent = text;
    statusBadge.className = `status status--${kind}`;
  }
  
  function initProbList() {
    predictionsList.innerHTML = CLASS_LABELS.map(
      (cls, idx) => `
        <li class="prob-item" data-idx="${idx}">
          <div class="prob-item__meta">
            <span>${cls.uk} <small style="color:#94a3b8">(${cls.en})</small></span>
            <span class="prob-val">0.0%</span>
          </div>
          <div class="prob-item__bar-bg">
            <div class="prob-item__bar"></div>
          </div>
        </li>
      `
    ).join("");
  }
  
  function renderProbabilities(probs) {
    const indexed = probs.map((p, i) => ({ idx: i, prob: p }));
    indexed.sort((a, b) => b.prob - a.prob);
  
    const best = indexed[0];
    const bestCls = CLASS_LABELS[best.idx];
    topLabelEl.textContent = `${bestCls.uk} (${bestCls.en})`;
    topConfEl.textContent = `${(best.prob * 100).toFixed(1)}%`;
  
    probs.forEach((p, idx) => {
      const li = predictionsList.querySelector(`[data-idx="${idx}"]`);
      if (!li) return;
      const pct = (p * 100).toFixed(1);
      li.querySelector(".prob-val").textContent = `${pct}%`;
      li.querySelector(".prob-item__bar").style.width = `${Math.min(100, p * 100)}%`;
    });
  }
  
  function clearDrawCanvas() {
    drawCtx.fillStyle = "#000000";
    drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
    predictCanvasBtn.disabled = true;
  }
  
  function getCanvasPoint(e) {
    const rect = drawCanvas.getBoundingClientRect();
    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    const clientY = e.touches ? e.touches[0].clientY : e.clientY;
    return {
      x: ((clientX - rect.left) / rect.width) * drawCanvas.width,
      y: ((clientY - rect.top) / rect.height) * drawCanvas.height,
    };
  }
  
  function setupDrawing() {
    clearDrawCanvas();
    drawCtx.strokeStyle = "#ffffff";
    drawCtx.lineWidth = 18;
    drawCtx.lineCap = "round";
    drawCtx.lineJoin = "round";
  
    const start = (e) => {
      e.preventDefault();
      isDrawing = true;
      const pt = getCanvasPoint(e);
      drawCtx.beginPath();
      drawCtx.moveTo(pt.x, pt.y);
      predictCanvasBtn.disabled = false;
    };
  
    const move = (e) => {
      if (!isDrawing) return;
      e.preventDefault();
      const pt = getCanvasPoint(e);
      drawCtx.lineTo(pt.x, pt.y);
      drawCtx.stroke();
    };
  
    const stop = () => {
      if (!isDrawing) return;
      isDrawing = false;
      drawCtx.closePath();
      lastSource = drawCanvas;
      runPrediction(drawCanvas);
    };
  
    drawCanvas.addEventListener("mousedown", start);
    drawCanvas.addEventListener("mousemove", move);
    window.addEventListener("mouseup", stop);
  
    drawCanvas.addEventListener("touchstart", start, { passive: false });
    drawCanvas.addEventListener("touchmove", move, { passive: false });
    window.addEventListener("touchend", stop);
  
    clearCanvasBtn.addEventListener("click", () => {
      clearDrawCanvas();
      modelInputCtx.clearRect(0, 0, 28, 28);
      topLabelEl.textContent = "Очікування даних…";
      topConfEl.textContent = "—";
      initProbList();
    });
  
    predictCanvasBtn.addEventListener("click", () => {
      lastSource = drawCanvas;
      runPrediction(drawCanvas);
    });
  }
  
  function setupTabs() {
    tabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        activeMode = tab.dataset.mode;
        tabs.forEach((t) => t.classList.toggle("is-active", t === tab));
        uploadPanel.hidden = activeMode !== "upload";
        drawPanel.hidden = activeMode !== "draw";
      });
    });
  }
  
  async function runPrediction(sourceEl) {
    if (!model || !sourceEl) return;
  
    modelInputCtx.clearRect(0, 0, 28, 28);
    modelInputCtx.drawImage(sourceEl, 0, 0, 28, 28);
  
    const probs = tf.tidy(() => {
      let tensor = tf.browser.fromPixels(modelInputCanvas, 1).toFloat().div(255.0);
      if (invertToggle.checked) tensor = tf.sub(1.0, tensor);
      const batched = tensor.expandDims(0);
      const output = modelKind === "layers" ? model.predict(batched) : model.execute(batched);
      const outTensor = Array.isArray(output) ? output[0] : output;
      return Array.from(outTensor.dataSync());
    });
  
    renderProbabilities(probs);
  }
  
  async function loadModel() {
    setStatus("Завантаження моделі…", "loading");
    try {
      model = await tf.loadLayersModel(MODEL_URL);
      modelKind = "layers";
    } catch (layersErr) {
      try {
        model = await tf.loadGraphModel(MODEL_URL);
        modelKind = "graph";
      } catch (graphErr) {
        console.error("Layers error:", layersErr);
        console.error("Graph error:", graphErr);
        setStatus("Помилка завантаження моделі", "error");
        topLabelEl.textContent = "Перевірте ./model/model.json";
        return;
      }
    }
  
    tf.tidy(() => {
      const dummy = tf.zeros([1, 28, 28, 1], "float32");
      const res = modelKind === "layers" ? model.predict(dummy) : model.execute(dummy);
      if (Array.isArray(res)) res.forEach((t) => t.dispose());
      else if (res && res.dispose) res.dispose();
    });
  
    setStatus(`Модель готова (${modelKind})`, "ready");
  }
  
  fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      previewImg.src = reader.result;
      previewImg.hidden = false;
      previewImg.onload = () => {
        lastSource = previewImg;
        runPrediction(previewImg);
      };
    };
    reader.readAsDataURL(file);
  });
  
  invertToggle.addEventListener("change", () => {
    if (lastSource) runPrediction(lastSource);
  });
  
  initProbList();
  setupTabs();
  setupDrawing();
  loadModel();
  